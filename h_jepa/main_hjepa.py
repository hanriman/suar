import gc
import os

os.environ['MUJOCO_GL'] = 'egl'

from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from loguru import logger as logging
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

from hjepa_utils import create_world_model, hjepa_forward
from utils import (
    BatchNormRefreshCallback,
    GracefulSessionStop,
    ModelObjectCallBack,
    DebugArtifactCleanupCallback,
    PlanningEvalCallback,
    RESUME_FINGERPRINT_FILENAME,
    ResumeCheckpoint,
    ResumableDistributedSampler,
    collect_training_fingerprint,
    peek_resume_checkpoint_meta,
    read_resume_fingerprint,
    validate_resume_fingerprint,
    write_resume_fingerprint,
    write_train_status,
)
from final_probing_decoding_eval import FinalProbingDecodingEvalCallback
from data import (
    Compose,
    build_normalizer_artifact,
    build_hdf5_dataset,
    get_column_normalizer,
    save_normalizer_artifact,
)

# uuid
from datetime import datetime, timedelta
import uuid


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _is_rank_zero() -> bool:
    return int(os.environ.get("RANK", "0")) == 0 and int(
        os.environ.get("LOCAL_RANK", "0")
    ) == 0


def _resolve_trainer_precision(precision: str) -> str:
    if str(precision).lower() != "auto":
        return str(precision)
    if not torch.cuda.is_available():
        return "32-true"
    major, _ = torch.cuda.get_device_capability(0)
    if major >= 8 and torch.cuda.is_bf16_supported(including_emulation=False):
        return "bf16-mixed"
    return "16-mixed"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_suffix(f"{path.suffix}.tmp.{os.getpid()}")
    tmp_path.write_text(text)
    os.replace(tmp_path, path)


class GradClipModule(spt.Module):
    def _has_amp_scaler(self) -> bool:
        trainer = getattr(self, "_trainer", None)
        precision_plugin = getattr(trainer, "precision_plugin", None)
        return getattr(precision_plugin, "scaler", None) is not None

    def _apply_grad_clip(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        if gradient_clip_val is None:
            trainer = getattr(self, "_trainer", None)
            gradient_clip_val = getattr(trainer, "gradient_clip_val", None)
        if gradient_clip_val is None or float(gradient_clip_val) <= 0.0:
            return
        train_cfg = getattr(self, "_train_cfg", {}) or {}
        if not train_cfg.get("grad_clip_per_level", False):
            return super().clip_gradients(optimizer, gradient_clip_val, gradient_clip_algorithm)
        # grad_clip_per_level: each param group (level{N}) gets its own norm budget.
        for group in optimizer.param_groups:
            params = [p for p in group["params"] if p.grad is not None]
            if params:
                torch.nn.utils.clip_grad_norm_(params, float(gradient_clip_val))

    def clip_gradients(self, optimizer, gradient_clip_val=None, gradient_clip_algorithm=None):
        # Under 16-mixed AMP, spt.Module.training_step calls clip_gradients() BEFORE opt.step(),
        # while gradients are still multiplied by GradScaler's scale (e.g. 65536x). Defer clipping
        # to on_before_optimizer_step(), which Lightning runs AFTER scaler.unscale_(optimizer).
        if self._has_amp_scaler():
            pending = getattr(self, "_pending_amp_clip", None)
            if pending is None:
                pending = {}
                self._pending_amp_clip = pending
            raw_opt = getattr(optimizer, "optimizer", optimizer)
            pending[id(raw_opt)] = (gradient_clip_val, gradient_clip_algorithm)
            return
        self._apply_grad_clip(optimizer, gradient_clip_val, gradient_clip_algorithm)

    def on_train_batch_start(self, batch, batch_idx):
        ret = super().on_train_batch_start(batch, batch_idx)
        # Reclaim cyclic _CheckpointFrame / autograd graph garbage before peak forward allocations.
        if torch.cuda.is_available() and torch.cuda.memory_allocated() > 2 * (1024**3):
            gc.collect()
        return ret

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        pending = getattr(self, "_pending_amp_clip", None)
        if not pending:
            return
        raw_opt = getattr(optimizer, "optimizer", optimizer)
        entry = pending.pop(id(raw_opt), None)
        if entry is None:
            return
        clip_val, clip_algo = entry
        self._apply_grad_clip(raw_opt, clip_val, clip_algo)


class ResumableManager(spt.Manager):
    """spt.Manager that resumes from the run dir's `ResumeCheckpoint` file.

    With `resume_file` set, any start (new job id or SLURM requeue) loads it with full state
    when it exists and otherwise starts fresh (from `ckpt_path` if given). spt's own requeue
    index is never used then: it is keyed by SLURM job id, so a second run inside the same job
    would restore the first run's state. With `resume_file=None`, spt decides, except that a
    requeue preempted before spt's first epoch-end checkpoint starts fresh instead of raising.
    """

    def __init__(self, *args, resume_file: Path | None, **kwargs):
        super().__init__(*args, **kwargs)
        self.resume_file = None if resume_file is None else Path(resume_file)

    def _resolve_load_path(self, run_dir):
        if self.resume_file is not None:
            if self.resume_file.is_file():
                logging.info(f"Resuming full training state from {self.resume_file}")
                return str(self.resume_file), False
            logging.info(f"No resume file at {self.resume_file}; starting from ckpt_path={self.ckpt_path}")
            return (str(self.ckpt_path), self.weights_only) if self.ckpt_path else (None, None)
        try:
            return super()._resolve_load_path(run_dir)
        except RuntimeError as e:
            if "no last.ckpt" not in str(e):
                raise
            logging.warning(f"Requeue with nothing to resume from; starting fresh ({e})")
            return None, None


def build_hjepa_param_groups(model, cfg) -> list[dict]:
    """Build per-level AdamW parameter groups."""
    param_groups = []
    seen_ids: set[int] = set()

    for level in range(1, int(cfg.num_levels) + 1):
        level_cfg = cfg[f"level{level}"]
        wm_params = [
            p for p in model.get_level(level).parameters() if p.requires_grad
        ]
        seen_ids.update(id(p) for p in wm_params)
        param_groups.append(
            {
                "params": wm_params,
                "lr": float(level_cfg.lr),
                "name": f"level{level}",
            }
        )

    # Catch-all safeguard so no trainable parameter is ever silently omitted
    leftover = [p for p in model.parameters() if p.requires_grad and id(p) not in seen_ids]
    if leftover:
        param_groups.append(
            {
                "params": leftover,
                "lr": float(cfg.optimizer.lr),
                "name": "other",
            }
        )

    return param_groups


def _build_hjepa_optimizer_factory(model, cfg):
    optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
    optimizer_cfg.pop("warmup_ratio", None)

    def optimizer_factory(params):
        param_groups = build_hjepa_param_groups(model, cfg)
        rows = [
            (group["name"], group["lr"], len(group["params"]))
            for group in param_groups
        ]
        logging.info(f"HJEPA optimizer parameter groups: {rows}")
        return spt.optim.create_optimizer(param_groups, optimizer_cfg)

    return optimizer_factory


def _configure_runtime_performance():
    torch.set_float32_matmul_precision("high")

    if not torch.cuda.is_available():
        return

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _normalize_uint8_images_on_device(batch):
    for key, value in list(batch.items()):
        if not key.startswith("pixels"):
            continue
        if not torch.is_tensor(value) or value.dtype != torch.uint8:
            continue
        if value.ndim < 4 or value.size(-3) != 3:
            raise ValueError(
                f"Expected uint8 pixel tensor '{key}' to have channel-first RGB "
                f"shape (..., 3, H, W), got {tuple(value.shape)}"
            )

        view_shape = [1] * value.ndim
        view_shape[-3] = 3
        mean = value.new_tensor(IMAGENET_MEAN, dtype=torch.float32).view(*view_shape)
        std = value.new_tensor(IMAGENET_STD, dtype=torch.float32).view(*view_shape)
        normed = value.float()
        normed.div_(255.0).sub_(mean).div_(std)
        mask_key = key.replace("pixels", "valid_mask", 1)
        if mask_key in batch and torch.is_tensor(batch[mask_key]):
            vm = batch[mask_key].to(device=normed.device, dtype=normed.dtype)
            while vm.ndim < normed.ndim:
                vm = vm.unsqueeze(-1)
            normed.mul_(vm)
        batch[key] = normed


def _hjepa_training_forward(self, batch, stage, cfg):
    return hjepa_forward(
        self,
        batch,
        stage,
        cfg,
        normalize_batch=_normalize_uint8_images_on_device,
    )


def _build_val_dataloader(val_dataset, cfg) -> DataLoader:
    """Build a deterministic episode-mixed validation DataLoader (DDP-safe).

    Wrapping `val_dataset` in a seeded permutation `Subset` keeps validation deterministic
    across epochs and DDP ranks while preventing consecutive within-episode batch correlation
    that otherwise inflates batch-level `SIGReg` (~20x) and depresses `val/erank` (~4x).
    """
    val_cfg = OmegaConf.to_container(cfg.loader, resolve=True)
    val_cfg["shuffle"] = False
    val_cfg["drop_last"] = False
    # Never keep idle val workers pinned in /dev/shm after sanity validation.
    val_cfg["persistent_workers"] = False
    if int(val_cfg.get("num_workers", 0)) > 0:
        if val_cfg.get("prefetch_factor") is not None:
            val_cfg["prefetch_factor"] = min(2, int(val_cfg["prefetch_factor"]))
        if not val_cfg.get("multiprocessing_context"):
            val_cfg["multiprocessing_context"] = "spawn"
    else:
        val_cfg["prefetch_factor"] = None

    n_val = len(val_dataset)
    if n_val > 1:
        val_gen = torch.Generator().manual_seed(int(cfg.seed) + 17)
        val_perm = torch.randperm(n_val, generator=val_gen).tolist()
        val_source = Subset(val_dataset, val_perm)
    else:
        val_source = val_dataset
    return DataLoader(val_source, **val_cfg)


def _resolve_trainer_devices(trainer_cfg: dict) -> int:
    accel = str(trainer_cfg.get("accelerator", "auto")).lower()
    if accel == "cpu" or not torch.cuda.is_available():
        return 0
    raw = trainer_cfg.get("devices", "auto")
    if isinstance(raw, (list, tuple)):
        return len(raw)
    if str(raw).lower() == "auto":
        return max(1, torch.cuda.device_count())
    return max(0, int(raw))


@hydra.main(version_base=None, config_path="config/train", config_name=None)
def run(cfg):
    #########################
    ##  resume guardrails  ##
    #########################

    _configure_runtime_performance()

    rand_str = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    run_id = cfg.get("subdir") or rand_str
    ckpt_root = Path(os.getenv("HJEPA_HOME", str(swm.data.utils.get_cache_dir()))) / "ckpts"
    run_dir = ckpt_root / run_id
    resume_file = run_dir / "lightning_resume" / "last.ckpt"
    final_obj_ckpt = run_dir / f"{cfg.output_model_name}_object.ckpt"

    resume_mode = str(cfg.get("resume_mode", "fresh")).strip().lower()
    if resume_mode not in ("fresh", "require"):
        raise ValueError(
            f"Unsupported resume_mode={resume_mode!r}; expected 'fresh' or 'require' (auto is disabled)."
        )

    trainer_kwargs = OmegaConf.to_container(cfg.trainer, resolve=True)
    resolved_precision = _resolve_trainer_precision(
        trainer_kwargs.get("precision", "auto")
    )
    trainer_kwargs["precision"] = resolved_precision
    resolved_devices = _resolve_trainer_devices(trainer_kwargs)

    current_fingerprint = collect_training_fingerprint(
        cfg,
        resolved_precision=resolved_precision,
        resolved_mamba_backend=None,
        devices=resolved_devices,
    )

    resume_meta: dict | None = None
    if resume_mode == "fresh":
        existing = [p for p in (resume_file, final_obj_ckpt) if p.is_file()]
        if existing:
            raise RuntimeError(
                f"resume_mode='fresh', but existing checkpoint(s) already exist in {run_dir}: "
                f"{[str(p.relative_to(run_dir)) for p in existing]}. "
                "Refusing to overwrite prior training progress! Set resume_mode='require' to resume, "
                "or remove the existing run directory before starting fresh."
            )
    else:  # resume_mode == "require"
        if not resume_file.is_file():
            raise RuntimeError(
                f"resume_mode='require', but no resume checkpoint was found at {resume_file}. "
                "Verify your run directory / seed / dataset mode (or attach RESUME_FROM_KAGGLE_INPUT on Kaggle)."
            )
        saved_fp = read_resume_fingerprint(run_dir)
        if saved_fp is None:
            raise RuntimeError(
                f"resume_mode='require', but {run_dir / RESUME_FINGERPRINT_FILENAME} is missing! "
                "Refusing to assume GPU/schedule compatibility without a saved resume fingerprint."
            )
        validate_resume_fingerprint(saved_fp, current_fingerprint, run_dir=run_dir)
        resume_meta = peek_resume_checkpoint_meta(resume_file)
        logging.info(
            f"Verified resume state at {resume_file}: "
            f"epoch={resume_meta['epoch']}/{cfg.trainer.max_epochs}, "
            f"global_step={resume_meta['global_step']}, "
            f"gpu={current_fingerprint['gpu_name']} ({resolved_precision})"
        )

    #########################
    ##       dataset       ##
    #########################

    cache_dir = os.environ.get("HJEPA_HOME", None)

    dataset_cfg = {k: v for k, v in cfg.data.dataset.items() if k != "val_name"}
    val_total_transitions = dataset_cfg.pop("val_total_transitions", None)
    val_name = cfg.data.dataset.get("val_name", None)
    train_dataset = build_hdf5_dataset(dataset_cfg, cache_dir=cache_dir)

    val_dataset_cfg = {
        k: v for k, v in dataset_cfg.items()
        if k not in ("total_transitions", "data_path")
    }
    val_dataset_cfg["name"] = val_name
    if val_total_transitions is not None:
        val_dataset_cfg["total_transitions"] = int(val_total_transitions)
    val_dataset = build_hdf5_dataset(val_dataset_cfg, cache_dir=cache_dir)

    # Stored images already match img_size; uint8 pixels are normalized on device.
    extra_transforms = [
        get_column_normalizer(train_dataset, col, col)
        for col in cfg.data.dataset.keys_to_load
        if not col.startswith("pixels")
    ]
    transform = Compose(*extra_transforms)
    train_dataset.transform = transform
    val_dataset.transform = transform

    loader_kwargs = dict(OmegaConf.to_container(cfg.loader, resolve=True))
    train_shuffle = bool(loader_kwargs.pop("shuffle", True))
    train_drop_last = bool(loader_kwargs.get("drop_last", False))
    train_batch_size = int(loader_kwargs.get("batch_size", 1))
    if int(loader_kwargs.get("num_workers", 0)) > 0:
        if not loader_kwargs.get("multiprocessing_context"):
            loader_kwargs["multiprocessing_context"] = "spawn"
    else:
        loader_kwargs["prefetch_factor"] = None
    if resume_meta is not None and int(resume_meta.get("current_batch_processed", 0)) > 0:
        resume_epoch = int(resume_meta["epoch"])
        resume_sample_offset = int(resume_meta["current_batch_processed"]) * train_batch_size
        logging.info(
            f"Mid-epoch resume (epoch={resume_epoch}, batch={resume_meta['current_batch_processed']}): "
            f"configured ResumableDistributedSampler offset={resume_sample_offset}"
        )
    else:
        resume_epoch = None
        resume_sample_offset = 0
    train_sampler = ResumableDistributedSampler(
        train_dataset,
        shuffle=train_shuffle,
        seed=int(cfg.seed),
        drop_last=train_drop_last,
        resume_epoch=resume_epoch,
        resume_sample_offset=resume_sample_offset,
    )
    train = DataLoader(
        train_dataset,
        **loader_kwargs,
        sampler=train_sampler,
    )
    val = _build_val_dataloader(val_dataset, cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    normalizer_artifact = build_normalizer_artifact(cfg, train_dataset)
    world_model, losses = create_world_model(cfg)
    world_model.normalizer_artifact = normalizer_artifact
    models = {
        "model": world_model,
    }

    optimizers = {}
    hjepa_optimizer = _build_hjepa_optimizer_factory(world_model, cfg)
    scheduler = {"type": "LinearWarmupCosineAnnealingLR"}
    warmup_ratio = cfg.optimizer.get("warmup_ratio", None)
    if warmup_ratio is not None:
        def scheduler(optimizer, module):
            total_steps = int(module.trainer.estimated_stepping_batches)
            return spt.optim.create_scheduler(
                optimizer,
                {
                    "type": "LinearWarmupCosineAnnealingLR",
                    "warmup_steps": max(1, round(float(warmup_ratio) * total_steps)),
                    "max_steps": total_steps,
                },
                module,
            )

    scheduler_interval = "step" if warmup_ratio is not None else "epoch"
    for model_name in models.keys():
        optimizers[f"{model_name}_opt"] = {
            "modules": str(model_name),
            "optimizer": hjepa_optimizer,
            "scheduler": scheduler,
            "interval": scheduler_interval,
        }

    data_module = spt.data.DataModule(train=train, val=val)
    world_model = GradClipModule(
        **models,
        **losses,
        forward=partial(_hjepa_training_forward, cfg=cfg),
        optim=optimizers,
    )
    world_model._train_cfg = cfg
    world_model._output_model_name = cfg.output_model_name

    ##########################
    ##       training       ##
    ##########################

    spt.set(cache_dir=str(run_dir / "spt"))
    logging.info(f"🫆🫆🫆 Run ID: {run_id} 🫆🫆🫆")

    logger = None
    if cfg.wandb.enabled and not cfg.get("quick_debug", False):
        from lightning.pytorch.loggers import WandbLogger
        logger = WandbLogger(**cfg.wandb.config)
        logger.log_hyperparams(OmegaConf.to_container(cfg))
    else:
        # Without an explicit logger, Lightning defaults the CSVLogger to the cwd,
        # so concurrent jobs sharing one snapshot dir all write the same
        # lightning_logs/version_0/metrics.csv and corrupt each other's header
        # rewrites. Root it at the per-run run_dir instead.
        from lightning.pytorch.loggers import CSVLogger
        logger = CSVLogger(save_dir=str(run_dir), name="lightning_logs")

    run_dir.mkdir(parents=True, exist_ok=True)
    if _is_rank_zero():
        _atomic_write_text(run_dir / "config.yaml", OmegaConf.to_yaml(cfg))
        normalizer_path = save_normalizer_artifact(normalizer_artifact, run_dir)
        logging.info(f"Saved training normalizer artifact to {normalizer_path}")
        if resume_mode == "fresh":
            fp_path = write_resume_fingerprint(run_dir, current_fingerprint)
            logging.info(f"Locked training resume fingerprint at {fp_path}: {current_fingerprint}")

    lr_callback = pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step")
    object_dump_callback = ModelObjectCallBack(
        dirpath=run_dir,
        filename=cfg.output_model_name,
        epoch_interval=int(cfg.save_every_n_epochs),
    )
    debug_cleanup_callback = DebugArtifactCleanupCallback(
        enabled=bool(cfg.get("quick_debug", False)),
        run_dir=run_dir,
    )
    _pe = cfg.planning_eval
    planning_eval_callback = PlanningEvalCallback(
        enabled=bool(_pe.enabled),
        eval_cfg=_pe,
        run_dir=run_dir,
        seed=cfg.seed,
        output_subdir=_pe.output_subdir,
        run_on_train_end=bool(_pe.run_on_train_end),
        every_n_epochs=int(_pe.every_n_epochs),
    )
    final_probing_decoding_eval_cfg = cfg.final_probing_decoding_eval
    final_probing_decoding_eval_callback = FinalProbingDecodingEvalCallback(
        eval_cfg=final_probing_decoding_eval_cfg,
        run_dir=run_dir,
        output_subdir=final_probing_decoding_eval_cfg.get(
            "output_subdir",
            "final_probing_decoding_eval",
        ),
    )

    resume_every_steps = int(cfg.get("resume_every_n_steps", 500) or 0)
    resume_every_minutes = float(cfg.get("resume_every_n_minutes", 15.0) or 0.0)
    max_session_minutes = cfg.get("max_session_minutes", None)
    max_session_epochs = cfg.get("max_session_epochs", None)
    resume_enabled = (
        resume_mode == "require"
        or resume_every_steps > 0
        or resume_every_minutes > 0.0
        or max_session_minutes is not None
        or max_session_epochs is not None
    )
    resume_callbacks = (
        [
            ResumeCheckpoint(
                resume_file,
                every_n=resume_every_steps,
                every_n_minutes=resume_every_minutes,
                max_session_minutes=max_session_minutes,
                max_session_epochs=max_session_epochs,
            )
        ]
        if resume_enabled
        else []
    )
    # Refresh BatchNorm running stats before each validation epoch (eliminates Ep 0-5 BN eval drift)
    has_batchnorm = any(
        isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
        for m in world_model.model.modules()
    )
    bn_refresh_callbacks = (
        [
            BatchNormRefreshCallback(
                train_dataset=train_dataset,
                batch_size=min(32, int(cfg.loader.batch_size)),
                max_batches=16,
                seed=int(cfg.seed),
                normalize_batch=_normalize_uint8_images_on_device,
            )
        ]
        if has_batchnorm
        else []
    )
    # Only enable spt requeue_checkpoint on SLURM jobs (avoids 266 MiB/epoch last.ckpt bloat on Colab/Kaggle).
    spt.set(requeue_checkpoint=bool(os.environ.get("SLURM_JOB_ID")) and not resume_enabled)

    ddp_timeout_sec = cfg.get("ddp_timeout_sec", None)
    if (
        trainer_kwargs.get("strategy") == "ddp"
        and ddp_timeout_sec is not None
    ):
        from lightning.pytorch.strategies import DDPStrategy

        trainer_kwargs["strategy"] = DDPStrategy(
            find_unused_parameters=False,
            timeout=timedelta(seconds=int(ddp_timeout_sec)),
        )

    trainer = pl.Trainer(
        **trainer_kwargs,
        callbacks=[
            *bn_refresh_callbacks,
            debug_cleanup_callback,
            object_dump_callback,
            *resume_callbacks,
            planning_eval_callback,
            final_probing_decoding_eval_callback,
            lr_callback,
        ],
        logger=logger,
        enable_checkpointing=False,
    )

    manager_ckpt_path = run_dir / f"{cfg.output_model_name}_weights.ckpt"
    if cfg.get("quick_debug", False) or not manager_ckpt_path.exists():
        manager_ckpt_path = None

    manager = ResumableManager(
        resume_file=resume_file if resume_mode == "require" else None,
        trainer=trainer,
        module=world_model,
        data=data_module,
        seed=cfg.seed,
        ckpt_path=manager_ckpt_path,
    )

    try:
        manager()
    except GracefulSessionStop as stop:
        if _is_rank_zero():
            write_train_status(
                run_dir,
                status="paused",
                epoch=stop.epoch,
                global_step=stop.global_step,
                max_epochs=int(cfg.trainer.max_epochs),
                reason=stop.reason,
                boundary=stop.boundary,
            )
            logging.info(
                f"Session paused cleanly ({stop.reason}, boundary={stop.boundary}) at "
                f"epoch={stop.epoch}/{cfg.trainer.max_epochs}, global_step={stop.global_step}. "
                f"Resume checkpoint saved at {resume_file}."
            )
        return

    if _is_rank_zero():
        write_train_status(
            run_dir,
            status="completed",
            epoch=int(trainer.current_epoch),
            global_step=int(trainer.global_step),
            max_epochs=int(cfg.trainer.max_epochs),
            reason=None,
            boundary="completed",
        )
    return


if __name__ == "__main__":
    run()
