"""Phase 0 Exit Criterion: Unmodified H-JEPA L=2 smoke forward/backward with zero unused params."""

from __future__ import annotations

from pathlib import Path
from omegaconf import OmegaConf
import pytest
import torch

from hjepa_utils import create_world_model, hjepa_forward


class _DummyTrainerModule(torch.nn.Module):
    def __init__(self, model, losses):
        super().__init__()
        self.model = model
        for k, v in losses.items():
            setattr(self, k, v)
        self.logged = {}

    def log_dict(self, d, **kwargs):
        self.logged.update(d)


def _make_pusht_l2_smoke_cfg():
    return OmegaConf.create(
        {
            "num_levels": 2,
            "img_size": 32,
            "patch_size": 8,
            "data": {
                "dataset": {
                    "level1": {"frameskip": 5, "num_steps": 4},
                    "level2": {"frameskip": 2, "num_steps": 4, "window_size": 1},
                }
            },
            "trainer": {"precision": "32-true"},
            "level1": {
                "lr": 5e-5,
                "wm": {
                    "history_size": 3,
                    "rollout_n": 1,
                    "rollout_loss_weight": 1.0,
                    "embed_dim": 64,
                    "use_proprio": False,
                    "action_dim": 2,
                },
                "encoder": {
                    "type": "vit",
                    "scale": "tiny",
                    "use_mask_token": False,
                    "grad_checkpointing": False,
                    "projector": {"type": "mlp"},
                },
                "predictor": {
                    "depth": 2,
                    "heads": 4,
                    "mlp_dim": 128,
                    "dim_head": 16,
                    "dropout": 0.0,
                    "emb_dropout": 0.0,
                    "hidden_dim": 64,
                    "projector": {"type": "mlp"},
                },
                "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
            },
            "level2": {
                "lr": 1e-5,
                "stride": 2,
                "window_size": 1,
                "wm": {
                    "history_size": 3,
                    "rollout_n": 1,
                    "rollout_loss_weight": 1.0,
                    "embed_dim": 64,
                    "use_proprio": False,
                },
                "encoder": {
                    "type": "latent_mlp",
                    "input_dim": 64,
                    "hidden_dim": 128,
                    "final_ln": False,
                    "output_dim": 64,
                    "projector": {"type": "identity"},
                },
                "action_encoder": {
                    "output_dim": 4,
                    "input_dim": 64,
                    "max_chunk": 3,
                    "queue_size": 100,
                },
                "action_embed": {"patch_embed": False, "input_dim": 4},
                "predictor": {
                    "depth": 2,
                    "heads": 4,
                    "mlp_dim": 128,
                    "dim_head": 16,
                    "dropout": 0.0,
                    "emb_dropout": 0.0,
                    "hidden_dim": 64,
                    "projector": {"type": "mlp"},
                },
                "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
            },
        }
    )


def test_unmodified_hjepa_l2_smoke_zero_unused_params():
    torch.manual_seed(42)
    cfg = _make_pusht_l2_smoke_cfg()
    world_model, losses = create_world_model(cfg)
    module = _DummyTrainerModule(world_model, losses)

    # Level-2 needs 7 level-1 frames for num_steps=4, stride=2
    batch = {
        "pixels_level1": torch.randn(4, 7, 3, 32, 32),
        "action_level1": torch.randn(4, 7, 10),
    }

    out = hjepa_forward(module, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    assert "erank_min" in out and torch.isfinite(out["erank_min"])

    out["loss"].backward()
    unused = [
        name for name, p in world_model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert unused == [], f"Unused parameters in baseline H-JEPA L=2: {unused}"


def test_grad_clip_module_defers_clipping_until_after_amp_unscale():
    """Under 16-mixed AMP, GradClipModule must NOT clip GradScaler-scaled gradients before unscale_()."""
    from lightning.pytorch.plugins.precision.precision import Precision
    from main_hjepa import GradClipModule

    class _FakeTrainer:
        def __init__(self, with_scaler: bool):
            plugin = Precision()
            plugin.scaler = object() if with_scaler else None
            self.precision_plugin = plugin
            self.gradient_clip_val = 1.0
            self.gradient_clip_algorithm = "norm"

    for per_level in (False, True):
        p1 = torch.nn.Parameter(torch.zeros(4))
        p2 = torch.nn.Parameter(torch.zeros(4))
        mod = GradClipModule(model=torch.nn.Identity(), forward=lambda s, b, st: {})
        mod._train_cfg = {"grad_clip_per_level": per_level}
        mod._trainer = _FakeTrainer(with_scaler=True)

        opt = torch.optim.SGD([{"params": [p1]}, {"params": [p2]}], lr=0.1)
        scale = 65536.0
        # True unscaled norm of each param group is 10.0; scaled norm is 655360.0
        p1.grad = torch.tensor([10.0, 0.0, 0.0, 0.0]) * scale
        p2.grad = torch.tensor([10.0, 0.0, 0.0, 0.0]) * scale

        # 1) spt.Module.training_step calls clip_gradients() BEFORE opt.step() -> MUST defer!
        mod.clip_gradients(opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
        assert float(p1.grad.norm().item()) == scale * 10.0
        assert float(p2.grad.norm().item()) == scale * 10.0

        # 2) Simulate Lightning scaler.unscale_(opt), then on_before_optimizer_step(opt)
        p1.grad.div_(scale)
        p2.grad.div_(scale)
        mod.on_before_optimizer_step(opt)

        if per_level:
            assert abs(float(p1.grad.norm().item()) - 1.0) < 1e-5
            assert abs(float(p2.grad.norm().item()) - 1.0) < 1e-5
        else:
            total_norm = float(torch.sqrt(p1.grad.square().sum() + p2.grad.square().sum()).item())
            assert abs(total_norm - 1.0) < 1e-5

        # 3) Without GradScaler (bf16-mixed / 32-true), clip_gradients() clips immediately
        mod._trainer = _FakeTrainer(with_scaler=False)
        p1.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])
        p2.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])
        mod.clip_gradients(opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
        if per_level:
            assert abs(float(p1.grad.norm().item()) - 1.0) < 1e-5
            assert abs(float(p2.grad.norm().item()) - 1.0) < 1e-5
        else:
            total_norm = float(torch.sqrt(p1.grad.square().sum() + p2.grad.square().sum()).item())
            assert abs(total_norm - 1.0) < 1e-5


def test_grad_clip_module_real_lightning_mixed_precision_manual_opt(tmp_path: Path):
    """Verify GradClipModule actually clips unscaled gradients inside real spt.Module + MixedPrecision."""
    import lightning as pl
    from lightning.pytorch.plugins.precision import MixedPrecision
    import stable_pretraining as spt
    from main_hjepa import GradClipModule

    spt.set(cache_dir=str(tmp_path / "spt"))
    norms = []

    class _ProbeGradClipModule(GradClipModule):
        def on_before_optimizer_step(self, optimizer):
            norms.append(("before_clip", float(self.model.weight.grad.norm().item())))
            super().on_before_optimizer_step(optimizer)
            norms.append(("after_clip", float(self.model.weight.grad.norm().item())))

    layer = torch.nn.Linear(4, 4, bias=False)

    def fwd(self, batch, stage):
        return {"loss": self.model(batch["x"]).sum()}

    mod = _ProbeGradClipModule(
        model=layer,
        forward=fwd,
        optim={"opt": {"modules": "model", "optimizer": "SGD"}},
    )
    mp = MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu", init_scale=1024.0))
    trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        max_epochs=1,
        accelerator="cpu",
        plugins=[mp],
        gradient_clip_val=1.0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    loader = torch.utils.data.DataLoader([{"x": torch.ones(4)} for _ in range(2)], batch_size=2)
    trainer.fit(mod, loader)
    assert len(norms) == 2
    assert norms[0] == ("before_clip", pytest.approx(8.0, rel=1e-4))
    assert norms[1] == ("after_clip", pytest.approx(1.0, rel=1e-4))


def test_compute_effective_rank_nonfinite_returns_nan_without_crashing():
    from loss import compute_effective_rank

    x_nan = torch.randn(8, 16)
    x_nan[3, 4] = float("nan")
    out_nan = compute_effective_rank(x_nan)
    assert torch.isnan(out_nan)

    x_inf = torch.randn(8, 16)
    x_inf[0, 0] = float("inf")
    out_inf = compute_effective_rank(x_inf)
    assert torch.isnan(out_inf)


def test_check_finite_step_losses_counts_per_step_not_per_level():
    from hjepa_utils import _check_finite_step_losses

    mod = torch.nn.Linear(2, 2)
    cfg = OmegaConf.create({"trainer": {"precision": "16-mixed"}})
    finite = torch.tensor(1.0)
    nan = torch.tensor(float("nan"))

    # Even with multiple non-finite levels on one step, streak increments by 1 per step.
    for expected_streak in range(1, 5):
        assert _check_finite_step_losses(mod, [(1, finite), (2, nan), (3, nan)], "fit", cfg) is False
        assert mod._nonfinite_fit_streak == expected_streak

    # A clean step resets the streak.
    assert _check_finite_step_losses(mod, [(1, finite), (2, finite), (3, finite)], "fit", cfg) is True
    assert mod._nonfinite_fit_streak == 0

    # 5 consecutive non-finite fit steps under 16-mixed must raise ValueError.
    for _ in range(4):
        assert _check_finite_step_losses(mod, [(1, finite), (2, nan)], "fit", cfg) is False
    with pytest.raises(ValueError, match="5 consecutive 16-mixed fit steps"):
        _check_finite_step_losses(mod, [(1, finite), (2, nan)], "fit", cfg)


def test_projected_encoder_chunked_checkpoint_matches_monolithic_grad_and_bn():
    import copy
    from models.encoders.hf_vit import create_hf_vit
    from models.jepa import ProjectedEncoder
    from models.module import build_projector

    torch.manual_seed(7)
    vit_ref = create_hf_vit(size="tiny", patch_size=8, image_size=32, grad_checkpointing=False)
    proj_ref = build_projector({"type": "mlp"}, input_dim=192, output_dim=64)
    enc_ref = ProjectedEncoder(vit_ref, proj_ref, encode_chunk_size=None)
    enc_chk = copy.deepcopy(enc_ref)
    enc_chk.encode_chunk_size = 3
    enc_ref.train()
    enc_chk.train()

    B, T = 3, 4
    pixels = torch.randn(B, T, 3, 32, 32)
    vm = torch.tensor(
        [
            [True, True, True, False],
            [True, True, False, False],
            [True, True, True, False],
        ],
        dtype=torch.bool,
    )  # n_valid = 8 > chunk_size=3 -> 3 chunks (3, 3, 2)
    w = torch.randn(B * T, 64)

    out_ref = enc_ref.encode_info({"pixels": pixels}, key="pixels", valid_mask=vm)["embed"]
    out_chk = enc_chk.encode_info({"pixels": pixels}, key="pixels", valid_mask=vm)["embed"]
    assert torch.allclose(out_ref, out_chk, atol=1e-5, rtol=1e-5)

    for m_ref, m_chk in zip(enc_ref.projector.modules(), enc_chk.projector.modules()):
        if isinstance(m_ref, torch.nn.modules.batchnorm._BatchNorm):
            assert torch.allclose(m_ref.running_mean, m_chk.running_mean, atol=1e-5, rtol=1e-5)
            assert torch.allclose(m_ref.running_var, m_chk.running_var, atol=1e-5, rtol=1e-5)

    (out_ref * w).sum().backward()
    (out_chk * w).sum().backward()

    for (n, p_ref), (_, p_chk) in zip(enc_ref.named_parameters(), enc_chk.named_parameters()):
        if p_ref.requires_grad:
            assert p_chk.grad is not None, f"Missing grad on chunked parameter {n}"
            assert torch.allclose(p_ref.grad, p_chk.grad, atol=1e-5, rtol=1e-5), (
                f"Grad mismatch on {n}: max diff {(p_ref.grad - p_chk.grad).abs().max().item()}"
            )


def test_fit_output_detaches_non_loss_tensors_and_drops_pixels():
    torch.manual_seed(11)
    # Baseline / VarClip H-JEPA
    cfg_base = _make_pusht_l2_smoke_cfg()
    m_base, l_base = create_world_model(cfg_base)
    mod_base = _DummyTrainerModule(m_base, l_base)
    batch_base = {
        "pixels_level1": torch.randn(4, 7, 3, 32, 32),
        "action_level1": torch.randn(4, 7, 10),
    }
    out_base = hjepa_forward(mod_base, batch_base, "fit", cfg_base, normalize_batch=lambda b: None)
    assert "pixels_level1" not in out_base
    assert out_base["loss"].requires_grad is True
    assert out_base["embed_1"].requires_grad is False
    assert out_base["embed_2"].requires_grad is False
    out_base["loss"].backward()
    assert all(p.grad is not None for p in m_base.parameters() if p.requires_grad)

    with torch.no_grad():
        val_base = hjepa_forward(
            mod_base,
            {
                "pixels_level1": torch.randn(4, 7, 3, 32, 32),
                "action_level1": torch.randn(4, 7, 10),
            },
            "validate",
            cfg_base,
            normalize_batch=lambda b: None,
        )
    assert "pixels_level1" not in val_base
    assert all(not v.requires_grad for v in val_base.values() if torch.is_tensor(v))
