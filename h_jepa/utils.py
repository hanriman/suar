import json
import logging
import math
import os
import tempfile
import threading
import time
import torch
from datetime import datetime, timezone
from pathlib import Path
from lightning.pytorch.callbacks import Callback
from omegaconf import OmegaConf
from torch.utils.data.distributed import DistributedSampler

RESUME_FINGERPRINT_FILENAME = "resume_fingerprint.json"
TRAIN_STATUS_FILENAME = "train_status.json"
LOCKED_FINGERPRINT_KEYS = (
    "gpu_name",
    "gpu_count",
    "precision",
    "mamba_backend",
    "global_batch_size",
    "clip_start_stride",
    "max_epochs",
    "seed",
)


class GracefulSessionStop(Exception):
    """Internal control-flow signal raised after saving an atomic resume checkpoint
    so training pauses cleanly at a mid-epoch or epoch-end boundary without advancing
    incomplete epochs or saving premature final `*_object.ckpt` files.
    """

    def __init__(self, *, reason: str, epoch: int, global_step: int, boundary: str):
        self.reason = str(reason)
        self.epoch = int(epoch)
        self.global_step = int(global_step)
        self.boundary = str(boundary)
        super().__init__(
            f"GracefulSessionStop(reason={self.reason}, boundary={self.boundary}, "
            f"epoch={self.epoch}, global_step={self.global_step})"
        )


class ResumableDistributedSampler(DistributedSampler):
    """DistributedSampler that rotates the resumed epoch's per-rank shard by processed
    samples so mid-epoch resumes never replay batches `0..K-1` under single-GPU or DDP.
    """

    def __init__(
        self,
        dataset,
        num_replicas: int | None = None,
        rank: int | None = None,
        *,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        resume_epoch: int | None = None,
        resume_sample_offset: int = 0,
    ) -> None:
        self._explicit_num_replicas = num_replicas is not None
        self._explicit_rank = rank is not None
        super().__init__(
            dataset,
            num_replicas=1 if num_replicas is None else int(num_replicas),
            rank=0 if rank is None else int(rank),
            shuffle=shuffle,
            seed=int(seed),
            drop_last=drop_last,
        )
        self.resume_epoch = None if resume_epoch is None else int(resume_epoch)
        self.resume_sample_offset = max(0, int(resume_sample_offset))
        self._sync_distributed_state()

    def _sync_distributed_state(self) -> None:
        is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        if not self._explicit_num_replicas:
            self.num_replicas = torch.distributed.get_world_size() if is_dist else 1
        if not self._explicit_rank:
            self.rank = torch.distributed.get_rank() if is_dist else 0
        n_data = len(self.dataset)
        if self.drop_last and n_data % self.num_replicas != 0:
            self.num_samples = math.ceil((n_data - self.num_replicas) / self.num_replicas)
        else:
            self.num_samples = math.ceil(n_data / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def __len__(self) -> int:
        self._sync_distributed_state()
        return self.num_samples

    def __iter__(self):
        self._sync_distributed_state()
        rank_indices = list(super().__iter__())
        if (
            self.resume_epoch is not None
            and self.epoch == self.resume_epoch
            and self.resume_sample_offset > 0
            and len(rank_indices) > 0
        ):
            offset = int(self.resume_sample_offset) % len(rank_indices)
            if offset > 0:
                rank_indices = rank_indices[offset:] + rank_indices[:offset]
            self.resume_sample_offset = 0
        return iter(rank_indices)


def atomic_write_json(path: Path, payload: dict) -> Path:
    """Write JSON atomically via sibling temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, str(target))
        return target
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def atomic_torch_save_object(obj, path: Path) -> Path:
    """Write a torch object atomically via sibling temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, str(target))
        return target
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def cleanup_orphan_resume_tmps(resume_dir: Path) -> None:
    """Remove orphaned sibling `.tmp` files left by a prior hard disconnect."""
    resume_dir = Path(resume_dir)
    if not resume_dir.is_dir():
        return
    for p in list(resume_dir.glob("*.tmp")):
        try:
            p.unlink()
            logging.info(f"Removed orphaned temp checkpoint file: {p}")
        except OSError:
            pass


def collect_training_fingerprint(
    cfg,
    *,
    resolved_precision: str,
    resolved_mamba_backend: str | None,
    devices: int,
) -> dict:
    """Capture the hardware & training-schedule fingerprint locked across resumed sessions."""
    use_cuda = torch.cuda.is_available() and int(devices) > 0
    gpu_name = str(torch.cuda.get_device_name(0)) if use_cuda else "cpu"
    gpu_count = int(devices) if use_cuda else 0
    per_device_bs = int(cfg.loader.batch_size)
    global_bs = per_device_bs * max(1, int(devices))
    return {
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "precision": str(resolved_precision),
        "mamba_backend": "none" if resolved_mamba_backend is None else str(resolved_mamba_backend),
        "global_batch_size": global_bs,
        "clip_start_stride": int(cfg.data.dataset.get("clip_start_stride", 1)),
        "max_epochs": int(cfg.trainer.max_epochs),
        "seed": int(cfg.seed),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def validate_resume_fingerprint(
    expected: dict,
    current: dict,
    *,
    run_dir: Path | str | None = None,
) -> None:
    """Fail loud if hardware or locked schedule parameters changed between sessions."""
    mismatches: list[str] = []
    for key in LOCKED_FINGERPRINT_KEYS:
        if key not in expected:
            continue
        exp_val = expected[key]
        cur_val = current.get(key)
        if exp_val != cur_val:
            mismatches.append(f"  - {key}: expected={exp_val!r}, current={cur_val!r}")
    if not mismatches:
        return

    hints: list[str] = []
    hw_keys = {"gpu_name", "gpu_count", "precision", "mamba_backend"}
    if any(expected.get(k) != current.get(k) for k in hw_keys if k in expected):
        hints.append(
            f"GPU/precision mixing on resume is disabled. Reconnect to "
            f"{expected.get('gpu_name', '?')} ({expected.get('gpu_count', '?')} device(s), "
            f"precision={expected.get('precision', '?')}) to resume this run."
        )
    if "max_epochs" in expected and expected.get("max_epochs") != current.get("max_epochs"):
        hints.append(
            f"Keep MAX_EPOCHS fixed to {expected['max_epochs']} to preserve the "
            f"LinearWarmupCosineAnnealingLR curve; use MAX_SESSION_EPOCHS or "
            f"MAX_SESSION_MINUTES to control per-session length."
        )
    loc = f" for {run_dir}" if run_dir is not None else ""
    hint_block = ("\n" + "\n".join(hints)) if hints else ""
    raise RuntimeError(
        f"Resume fingerprint mismatch{loc}! Refusing to resume across incompatible hardware/settings:\n"
        + "\n".join(mismatches)
        + hint_block
    )


def write_resume_fingerprint(run_dir: Path, fingerprint: dict) -> Path:
    return atomic_write_json(Path(run_dir) / RESUME_FINGERPRINT_FILENAME, fingerprint)


def read_resume_fingerprint(run_dir: Path) -> dict | None:
    fp_path = Path(run_dir) / RESUME_FINGERPRINT_FILENAME
    if not fp_path.is_file():
        return None
    return json.loads(fp_path.read_text(encoding="utf-8"))


def write_train_status(
    run_dir: Path,
    *,
    status: str,
    epoch: int,
    global_step: int,
    max_epochs: int,
    reason: str | None = None,
    boundary: str | None = None,
) -> Path:
    payload = {
        "status": str(status),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "max_epochs": int(max_epochs),
        "reason": reason,
        "boundary": boundary,
        "updated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return atomic_write_json(Path(run_dir) / TRAIN_STATUS_FILENAME, payload)


def peek_resume_checkpoint_meta(ckpt_path: Path) -> dict:
    """Read loop counters from a Lightning resume checkpoint on CPU."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    loops = ckpt.get("loops", {})
    fit_loop = loops.get("fit_loop", {})
    ep_prog = fit_loop.get("epoch_progress", {}).get("current", {})
    bp = fit_loop.get("epoch_loop.batch_progress", {})
    return {
        "epoch": int(ckpt.get("epoch", 0)),
        "epochs_completed": int(ep_prog.get("completed", ckpt.get("epoch", 0))),
        "global_step": int(ckpt.get("global_step", 0)),
        "current_batch_processed": int(bp.get("current", {}).get("processed", 0)),
        "total_batch_processed": int(bp.get("total", {}).get("processed", 0)),
    }


def resolve_model_checkpoint_path(run_name: str, cache_dir: str | None):
    """Resolve a run name/path to an on-disk *_object.ckpt path."""
    run_path = Path(run_name).expanduser()
    if run_path.suffix == '.ckpt':
        if run_path.exists():
            return run_path

        if not run_path.is_absolute():
            import stable_worldmodel as swm

            cached_path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)
            if cached_path.exists():
                return cached_path

        raise FileNotFoundError(
            f'Checkpoint path does not exist: {run_path}. Launch pretraining first.'
        )

    if not run_path.exists():
        import stable_worldmodel as swm

        run_path = Path(cache_dir or swm.data.utils.get_cache_dir(), run_name)

    if run_path.is_dir():
        ckpt_files = list(run_path.glob('*_object.ckpt'))
        ckpt_files.sort(key=lambda x: x.stat().st_ctime, reverse=True)
        if not ckpt_files:
            raise FileNotFoundError(
                f'No *_object.ckpt found in directory: {run_path}'
            )
        return ckpt_files[0]

    path = Path(f'{run_path}_object.ckpt')
    if not path.exists():
        raise FileNotFoundError(
            f'Checkpoint path does not exist: {path}. Launch pretraining first.'
        )
    return path


def resolve_checkpoint_config_path(
    ckpt_path: str | Path,
    config_path: str | Path | None = None,
) -> Path:
    """Resolve the training config associated with a model checkpoint."""
    path = (
        Path(config_path).expanduser()
        if config_path is not None
        else Path(ckpt_path).expanduser().parent / "config.yaml"
    )
    if not path.exists():
        raise FileNotFoundError(f"Training config not found: {path}")
    return path


def load_training_config_for_checkpoint(
    ckpt_path: str | Path,
    config_path: str | Path | None = None,
):
    return OmegaConf.load(resolve_checkpoint_config_path(ckpt_path, config_path))


# ---------------------------------------------------------------------------
# Callbacks
# ---------------------------------------------------------------------------


class DebugArtifactCleanupCallback(Callback):
    """Delete environment dump artifacts as soon as they appear."""

    def __init__(self, enabled, run_dir, poll_interval=0.1):
        super().__init__()
        self.enabled = enabled
        self.run_dir = Path(run_dir)
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._thread = None

    def _cleanup_once(self):
        if not self.enabled:
            return

        candidate_dirs = {
            Path.cwd(),
            Path(__file__).resolve().parent,
            self.run_dir,
        }

        patterns = (
            "environment.json",
            "environment_v*.json",
            "requirements_frozen.txt",
            "requirements_frozen_v*.txt",
        )

        for directory in candidate_dirs:
            if not directory.exists():
                continue
            for pattern in patterns:
                for artifact_path in directory.glob(pattern):
                    if artifact_path.exists():
                        artifact_path.unlink()
                        logging.info(f"Removed debug artifact: {artifact_path}")

    def _watch_loop(self):
        while not self._stop_event.is_set():
            self._cleanup_once()
            self._stop_event.wait(self.poll_interval)

    def setup(self, trainer, pl_module, stage):
        if not self.enabled or stage != "fit":
            return
        self._cleanup_once()
        self._thread = threading.Thread(
            target=self._watch_loop,
            name="debug-artifact-cleaner",
            daemon=True,
        )
        self._thread.start()

    def teardown(self, trainer, pl_module, stage):
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join(timeout=2)
        self._cleanup_once()

    def on_exception(self, trainer, pl_module, exception):
        self._cleanup_once()


class ModelObjectCallBack(Callback):
    """Save the model object atomically per epoch and on true training completion."""

    def __init__(self, dirpath, filename='model_object', epoch_interval=1):
        super().__init__()
        self.dirpath, self.filename, self.epoch_interval = (
            Path(dirpath),
            filename,
            epoch_interval,
        )
        self._saved_final = False

    def _save_final(self, trainer, pl_module):
        if self._saved_final or not trainer.is_global_zero:
            return
        path = self.dirpath / f'{self.filename}_object.ckpt'
        atomic_torch_save_object(pl_module.model, path)
        self._saved_final = True
        logging.info(f'Saved final world model to {path}')

    @staticmethod
    def _training_completed(trainer) -> bool:
        max_epochs = getattr(trainer, "max_epochs", None)
        max_steps = getattr(trainer, "max_steps", None)
        reached_epochs = (
            max_epochs is not None
            and int(max_epochs) >= 0
            and int(trainer.current_epoch) >= int(max_epochs)
        )
        reached_steps = (
            max_steps is not None
            and int(max_steps) > 0
            and int(trainer.global_step) >= int(max_steps)
        )
        return bool(reached_epochs or reached_steps)

    def on_train_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        epoch = trainer.current_epoch + 1
        if epoch % self.epoch_interval == 0:
            path = self.dirpath / f'{self.filename}_epoch_{epoch}_object.ckpt'
            atomic_torch_save_object(pl_module.model, path)
            logging.info(f'Saved world model to {path}')
        if trainer.max_epochs is not None and epoch == trainer.max_epochs:
            self._save_final(trainer, pl_module)

    def on_train_end(self, trainer, pl_module):
        if self._training_completed(trainer):
            self._save_final(trainer, pl_module)


def _batches_done(trainer) -> int:
    """Train batches processed so far in this run, restored from a resume checkpoint."""
    return int(trainer.fit_loop.epoch_loop.batch_progress.total.processed)


def _spt_atomic_checkpoint_installed() -> bool:
    try:
        from lightning.pytorch.plugins.io.torch_plugin import TorchCheckpointIO

        return bool(getattr(TorchCheckpointIO.save_checkpoint, "_spt_atomic_patched", False))
    except Exception:
        return False


class ResumeCheckpoint(Callback):
    """Full training state (weights, optimizer, scheduler, loop counters) to `path`.

    Written atomically on:
      - every `every_n` train batches (if > 0),
      - every `every_n_minutes` wall-clock minutes (if > 0, DDP rank-0 synchronized),
      - every train epoch end, and
      - graceful session pause (`max_session_minutes` mid-epoch or `max_session_epochs` epoch end).
    """

    def __init__(
        self,
        path: Path,
        every_n: int = 500,
        *,
        every_n_minutes: float | None = 15.0,
        max_session_minutes: float | None = None,
        max_session_epochs: int | None = None,
    ):
        super().__init__()
        self.path = Path(path)
        self.every_n = max(0, int(every_n or 0))
        self.every_n_minutes = (
            float(every_n_minutes)
            if every_n_minutes is not None and float(every_n_minutes) > 0
            else 0.0
        )
        self.max_session_minutes = (
            float(max_session_minutes)
            if max_session_minutes is not None and float(max_session_minutes) > 0
            else None
        )
        self.max_session_epochs = (
            int(max_session_epochs)
            if max_session_epochs is not None and int(max_session_epochs) > 0
            else None
        )
        self._session_start_mono: float = time.monotonic()
        self._last_save_mono: float = self._session_start_mono
        self._epochs_completed_this_session: int = 0

    def on_train_start(self, trainer, pl_module):
        now = time.monotonic()
        self._session_start_mono = now
        self._last_save_mono = now
        self._epochs_completed_this_session = 0
        if trainer.is_global_zero:
            cleanup_orphan_resume_tmps(self.path.parent)

    def _broadcast_flags(self, trainer, flags: tuple[bool, bool]) -> tuple[bool, bool]:
        if getattr(trainer, "world_size", 1) > 1:
            broadcasted = trainer.strategy.broadcast(flags, src=0)
            return bool(broadcasted[0]), bool(broadcasted[1])
        return bool(flags[0]), bool(flags[1])

    def _save(self, trainer) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if _spt_atomic_checkpoint_installed():
            trainer.save_checkpoint(str(self.path))
        else:
            tmp = self.path.with_name(self.path.name + ".tmp")
            trainer.save_checkpoint(str(tmp))
            if trainer.is_global_zero:
                tmp.replace(self.path)
        self._last_save_mono = time.monotonic()
        if trainer.is_global_zero:
            logging.info(
                f"Resume checkpoint after train batch {_batches_done(trainer)} "
                f"(epoch={trainer.current_epoch}, global_step={trainer.global_step}) -> {self.path}"
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        batches_done = _batches_done(trainer)
        step_trigger = self.every_n > 0 and batches_done > 0 and (batches_done % self.every_n == 0)
        now = time.monotonic()
        time_trigger = (
            self.every_n_minutes > 0.0
            and (now - self._last_save_mono) >= self.every_n_minutes * 60.0
        )
        pause_trigger = (
            self.max_session_minutes is not None
            and (now - self._session_start_mono) >= self.max_session_minutes * 60.0
        )
        do_save, do_pause = self._broadcast_flags(
            trainer, (bool(step_trigger or time_trigger), bool(pause_trigger))
        )
        if do_pause:
            self._save(trainer)
            if getattr(trainer, "world_size", 1) > 1:
                trainer.strategy.barrier("graceful_session_stop_minutes")
            raise GracefulSessionStop(
                reason="max_session_minutes",
                epoch=int(trainer.current_epoch),
                global_step=int(trainer.global_step),
                boundary="mid_epoch",
            )
        if do_save:
            self._save(trainer)

    def on_train_epoch_end(self, trainer, pl_module):
        self._save(trainer)
        self._epochs_completed_this_session += 1
        completed_epoch = int(trainer.current_epoch) + 1
        max_epochs = getattr(trainer, "max_epochs", None)
        if (
            self.max_session_epochs is not None
            and self._epochs_completed_this_session >= self.max_session_epochs
            and (max_epochs is None or completed_epoch < int(max_epochs))
        ):
            if getattr(trainer, "world_size", 1) > 1:
                trainer.strategy.barrier("graceful_session_stop_epochs")
            raise GracefulSessionStop(
                reason="max_session_epochs",
                epoch=completed_epoch,
                global_step=int(trainer.global_step),
                boundary="epoch_end",
            )


class PlanningEvalCallback(Callback):
    """Run the planning eval at the end of training and, if `every_n_epochs` > 0, every
    `every_n_epochs` epochs; planner seed = model seed."""

    def __init__(
        self,
        *,
        enabled,
        eval_cfg,
        run_dir,
        seed,
        output_subdir="planning_eval",
        run_on_train_end=True,
        every_n_epochs=0,
    ):
        super().__init__()
        self.enabled = enabled
        self.eval_cfg = eval_cfg
        self.run_dir = Path(run_dir)
        self.seed = int(seed)
        self.output_subdir = output_subdir
        self.run_on_train_end = run_on_train_end
        self.every_n_epochs = int(every_n_epochs)
        self._last_eval_step = None

    @staticmethod
    def _set_planning_seed(cfg, seed):
        solver_cfg = cfg.solver
        if solver_cfg.get("solvers", None) is not None:
            for level_solver in solver_cfg.solvers.values():
                level_solver.seed = int(seed)
            return

        solver_cfg.seed = int(seed)

    def _log_metrics(self, trainer, metrics, step):
        logger = trainer.logger
        if logger is None:
            return

        prefix = f"planning_eval/{self.eval_cfg.config_name}"
        scalar_metrics = {}
        for key, value in metrics.items():
            if isinstance(value, bool):
                scalar_metrics[f"{prefix}/{key}"] = float(value)
            elif isinstance(value, (int, float)):
                scalar_metrics[f"{prefix}/{key}"] = value

        if scalar_metrics:
            logger.log_metrics(scalar_metrics, step=step)

    def _run_eval(self, trainer, pl_module, epoch):
        from planning_eval import load_eval_config, run_planning_eval

        cfg = load_eval_config(config_name=self.eval_cfg.config_name)
        cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
        overrides = self.eval_cfg.get("overrides", None)
        if overrides is not None:
            cfg = OmegaConf.merge(cfg, overrides)
        self._set_planning_seed(cfg, self.seed)

        module_states = [
            (module, module.training) for module in pl_module.model.modules()
        ]
        try:
            pl_module.model.eval()
            metrics = run_planning_eval(
                cfg,
                model=pl_module.model,
                results_dir=self.run_dir / self.output_subdir / f"epoch_{epoch:04d}",
            )
        finally:
            for module, was_training in module_states:
                module.train(was_training)

        self._log_metrics(trainer, metrics, trainer.global_step)

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if not self.enabled or not self.every_n_epochs or epoch % self.every_n_epochs:
            return

        trainer.strategy.barrier("planning_eval_epoch_start")
        if trainer.is_global_zero:
            self._run_eval(trainer, pl_module, epoch)
        trainer.strategy.barrier("planning_eval_epoch_end")
        self._last_eval_step = trainer.global_step

    def on_train_end(self, trainer, pl_module):
        if not self.enabled or not self.run_on_train_end or trainer.global_step <= 0:
            return
        if self._last_eval_step == trainer.global_step:
            return

        trainer.strategy.barrier("planning_eval_final_start")
        if trainer.is_global_zero:
            self._run_eval(trainer, pl_module, trainer.current_epoch + 1)
        trainer.strategy.barrier("planning_eval_final_end")


def _move_batch_to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device=device, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _move_batch_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        moved = [_move_batch_to_device(v, device) for v in obj]
        return tuple(moved) if isinstance(obj, tuple) else moved
    return obj


@torch.no_grad()
def refresh_batchnorm_stats(
    model: torch.nn.Module,
    dataloader_or_batches,
    *,
    max_batches: int = 16,
    normalize_batch=None,
    device: torch.device | str | None = None,
) -> int:
    """Recompute exact cumulative BatchNorm running_mean/running_var without side effects.

    Keeps the outer model in `eval()` mode (so Dropout and action queues remain
    strictly disabled) while putting ONLY `_BatchNorm` submodules into cumulative-average
    training mode (`momentum=None`). Synchronizes exact pooled mean/variance across DDP ranks
    unconditionally after the pass.

    Returns the number of batches processed.
    """
    bn_modules = [
        m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
    ]
    if not bn_modules:
        return 0

    dev = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    saved_modes = [(m, m.training) for m in model.modules()]
    saved_bn = [
        (
            bn,
            bn.momentum,
            bn.running_mean.clone() if bn.running_mean is not None else None,
            bn.running_var.clone() if bn.running_var is not None else None,
            bn.num_batches_tracked.clone() if bn.num_batches_tracked is not None else None,
        )
        for bn in bn_modules
    ]

    batches_run = 0
    try:
        model.eval()
        for bn in bn_modules:
            bn.reset_running_stats()
            bn.momentum = None
            bn.train()

        for batch_idx, raw_batch in enumerate(dataloader_or_batches):
            if max_batches is not None and batch_idx >= int(max_batches):
                break
            batch = _move_batch_to_device(raw_batch, dev)
            if normalize_batch is not None:
                normalize_batch(batch)
            from models.module import build_causal_padding_mask

            out = model.encode_hierarchical(batch)
            for level in range(1, int(getattr(model, "num_levels", 1)) + 1):
                jepa = model.get_level(level)
                emb = out.get(f"embed_{level}")
                act = out.get(f"action_{level}")
                if emb is None or act is None or emb.size(1) < 2:
                    continue
                vm = out.get(f"valid_mask_{level}", None)
                if vm is not None:
                    vm_b = vm.to(device=emb.device, dtype=torch.bool)
                    trans_mask = vm_b[:, :-1] & vm_b[:, 1:]
                    if bool(trans_mask.any().item()):
                        attn_mask = build_causal_padding_mask(vm_b[:, :-1])
                        jepa.predict(
                            emb[:, :-1],
                            act[:, :-1],
                            attn_mask=attn_mask,
                            valid_mask=trans_mask,
                        )
                else:
                    inner_pred = getattr(jepa.predictor, "predictor", jepa.predictor)
                    hist = min(
                        emb.size(1) - 1,
                        int(getattr(inner_pred, "num_frames", emb.size(1) - 1)),
                    )
                    if hist >= 1:
                        jepa.predict(emb[:, :hist], act[:, :hist])
            batches_run += 1

        # Restore any BN layer that received 0 valid updates (e.g. degenerate K_l == 1);
        # preserve cumulative num_batches_tracked on refreshed layers.
        for bn, _, prev_mean, prev_var, prev_n in saved_bn:
            tracked = (
                int(bn.num_batches_tracked.item())
                if bn.num_batches_tracked is not None
                else batches_run
            )
            if tracked <= 0:
                if bn.running_mean is not None and prev_mean is not None:
                    bn.running_mean.copy_(prev_mean)
                if bn.running_var is not None and prev_var is not None:
                    bn.running_var.copy_(prev_var)
                if bn.num_batches_tracked is not None and prev_n is not None:
                    bn.num_batches_tracked.copy_(prev_n)
            elif bn.num_batches_tracked is not None and prev_n is not None:
                bn.num_batches_tracked.copy_(prev_n)

        # Unconditional DDP sync of exact pooled mean and variance across all ranks
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            for bn in bn_modules:
                if bn.running_mean is not None and bn.running_var is not None:
                    mean_local = bn.running_mean.float().clone()
                    mean_global = mean_local.clone()
                    torch.distributed.all_reduce(mean_global, op=torch.distributed.ReduceOp.AVG)
                    var_with_shift = bn.running_var.float() + (mean_local - mean_global).square()
                    torch.distributed.all_reduce(var_with_shift, op=torch.distributed.ReduceOp.AVG)
                    bn.running_mean.copy_(mean_global.to(dtype=bn.running_mean.dtype))
                    bn.running_var.copy_(var_with_shift.to(dtype=bn.running_var.dtype))
    finally:
        for bn, old_m, _, _, _ in saved_bn:
            bn.momentum = old_m
        for m, was_training in saved_modes:
            m.train(was_training)

    return batches_run


class BatchNormRefreshCallback(Callback):
    """Refresh BatchNorm running stats before each validation epoch (eliminates train/eval BN lag).

    Runs on `on_validation_start` (skipping pre-training sanity checks), so validation, end-of-epoch
    router recalibration, and epoch/final `*_object.ckpt` dumps all see fresh, DDP-synced BN stats.
    """

    def __init__(
        self,
        *,
        train_dataset,
        batch_size: int = 32,
        max_batches: int = 16,
        seed: int = 42,
        normalize_batch=None,
    ):
        super().__init__()
        self.train_dataset = train_dataset
        self.batch_size = max(2, int(batch_size))
        self.max_batches = max(1, int(max_batches))
        self.seed = int(seed)
        self.normalize_batch = normalize_batch
        self.refresh_count = 0

    def _build_loader(self, epoch: int):
        from torch.utils.data import DataLoader, Subset

        n_total = len(self.train_dataset)
        world_size = (
            torch.distributed.get_world_size()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 1
        )
        if n_total < 2 * world_size:
            return []
        rank = (
            torch.distributed.get_rank()
            if torch.distributed.is_available() and torch.distributed.is_initialized()
            else 0
        )
        n_select = min(self.max_batches * self.batch_size * world_size, n_total)
        gen = torch.Generator().manual_seed(self.seed + int(epoch) * 997)
        perm = torch.randperm(n_total, generator=gen)[:n_select].tolist()
        shard_indices = perm[rank::world_size]
        if len(shard_indices) < 2:
            return []
        subset = Subset(self.train_dataset, shard_indices)
        return DataLoader(
            subset,
            batch_size=min(self.batch_size, len(subset)),
            shuffle=False,
            drop_last=len(subset) > self.batch_size and (len(subset) % self.batch_size == 1),
            num_workers=0,
            pin_memory=False,
        )

    def on_validation_start(self, trainer, pl_module):
        if getattr(trainer, "sanity_checking", False):
            return
        model = getattr(pl_module, "model", pl_module)
        epoch = int(getattr(trainer, "current_epoch", 0))
        loader = self._build_loader(epoch)
        if not loader:
            return
        dev = next(model.parameters()).device
        precision = str(getattr(trainer, "precision", "32-true"))
        use_amp = dev.type == "cuda" and precision in ("16-mixed", "bf16-mixed")
        amp_dtype = torch.bfloat16 if precision == "bf16-mixed" else torch.float16
        with torch.amp.autocast(
            device_type=dev.type if dev.type in ("cuda", "cpu") else "cpu",
            dtype=amp_dtype,
            enabled=use_amp,
        ):
            n_batches = refresh_batchnorm_stats(
                model,
                loader,
                max_batches=self.max_batches,
                normalize_batch=self.normalize_batch,
                device=dev,
            )
        if n_batches > 0:
            self.refresh_count += 1
            if getattr(trainer, "is_global_zero", True):
                logging.info(
                    f"[bn_refresh] epoch={epoch} refreshed BatchNorm running stats over {n_batches} batches."
                )
