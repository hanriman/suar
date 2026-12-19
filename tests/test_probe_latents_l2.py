"""Unit tests for Level-2 open-loop rollout and GD landscape audit in scripts/probe_latents.py."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
from omegaconf import OmegaConf
import pytest
import torch
from torch import nn

from hjepa_utils import create_world_model, hjepa_forward
from loss import SIGReg
from scripts.probe_latents import run_probe_latents


class ProbeFlatImgMLP(nn.Module):
    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, out_dim)

    def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        del interpolate_pos_encoding
        return self.proj(x.reshape(x.size(0), -1))


def _make_cfg(mode: str) -> OmegaConf:
    is_var_dt = mode in ("var_dt_seqenc", "var_dt_causal_segment")
    if mode == "var_dt_causal_segment":
        ae_cfg = {
            "type": "causal_segment",
            "output_dim": 4,
            "input_dim": 16,
            "d_model": 16,
            "nhead": 4,
            "ffn_dim": 32,
            "dropout": 0.0,
            "final_ln": False,
            "queue_size": 64,
        }
    else:
        ae_cfg = {
            "type": "sequence",
            "output_dim": 4,
            "input_dim": 16,
            "d_model": 16,
            "nhead": 4,
            "dropout": 0.0,
            "final_ln": False,
            "max_chunk": 5,
            "queue_size": 64,
        }

    return OmegaConf.create(
        {
            "num_levels": 2,
            "patch_size": 14,
            "img_size": 28,
            "suar": {
                "topdown_adaln": False,
                "use_anchor_age_emb": False,
                "variable_dt": is_var_dt,
                "dt_min": 2,
                "dt_max": 4,
                "homo_prob": 0.5,
                "dt_weights": None,
                "duration_num_freqs": 16,
                "dt_queue_capacity": 64,
            },
            "data": {
                "dataset": {
                    "variable_length": True,
                    "max_level1_frames": 16,
                    "level1": {"frameskip": 2},
                }
            },
            "level1": {
                "wm": {
                    "history_size": 3,
                    "rollout_n": 1,
                    "embed_dim": 16,
                    "use_proprio": False,
                    "action_dim": 2,
                    "detach_pred_target": False,
                },
                "encoder": {
                    "type": "mlp",
                    "input_dim": 3 * 4 * 4,
                    "hidden_dim": 16,
                    "output_dim": 16,
                    "projector": {"type": "identity"},
                },
                "predictor": {
                    "depth": 1,
                    "heads": 2,
                    "mlp_dim": 32,
                    "dim_head": 8,
                    "hidden_dim": 16,
                    "use_rope": True,
                    "projector": {"type": "identity"},
                },
                "action_embed": {"patch_embed": False, "input_dim": 4},
                "loss": {
                    "embed": {
                        "pred": {"enabled": True, "weight": 1.0},
                        "sigreg": {"enabled": True, "weight": 0.18},
                    }
                },
            },
            "level2": {
                "stride": 3,
                "window_size": 1,
                "wm": {
                    "history_size": 3,
                    "rollout_n": 1,
                    "embed_dim": 12,
                    "use_proprio": False,
                    "detach_pred_target": False,
                },
                "encoder": {
                    "type": "latent_mlp",
                    "input_dim": 16,
                    "hidden_dim": 24,
                    "output_dim": 12,
                    "final_ln": False,
                    "projector": {"type": "identity"},
                },
                "action_encoder": ae_cfg,
                "action_embed": {"patch_embed": False, "input_dim": 4},
                "predictor": {
                    "depth": 1,
                    "heads": 2,
                    "mlp_dim": 24,
                    "dim_head": 6,
                    "hidden_dim": 12,
                    "use_rope": True,
                    "projector": {"type": "identity"},
                },
                "loss": {
                    "embed": {
                        "pred": {"enabled": True, "weight": 1.0},
                        "sigreg": {"enabled": True, "weight": 0.18},
                    }
                },
            },
        }
    )


def _write_synthetic_h5(path: Path, n_eps: int = 6, ep_len: int = 32) -> None:
    rng = np.random.default_rng(123)
    total = n_eps * ep_len
    ep_lens = np.full((n_eps,), ep_len, dtype=np.int64)
    ep_offs = np.arange(n_eps, dtype=np.int64) * ep_len
    pixels = rng.integers(0, 256, size=(total, 4, 4, 3), dtype=np.uint8)
    actions = rng.normal(0.0, 1.0, size=(total, 2)).astype(np.float32)
    xy = rng.normal(0.0, 1.0, size=(total, 2)).astype(np.float32)
    with h5py.File(path, "w") as f:
        f.create_dataset("ep_len", data=ep_lens)
        f.create_dataset("ep_offset", data=ep_offs)
        f.create_dataset("pixels", data=pixels)
        f.create_dataset("action", data=actions)
        f.create_dataset("xy", data=xy)


@pytest.mark.parametrize(
    "mode,expected_dts",
    [
        ("fixed_s3_seqenc", ["dt3"]),
        ("var_dt_seqenc", ["dt2", "dt3", "dt4"]),
        ("var_dt_causal_segment", ["dt2", "dt3", "dt4"]),
    ],
)
def test_probe_latents_level2_rollout_and_gd_audit(
    tmp_path: Path,
    mode: str,
    expected_dts: list[str],
) -> None:
    torch.manual_seed(7)
    cfg = _make_cfg(mode)
    model, _ = create_world_model(cfg)
    model.get_level(1).encoder.encoder = ProbeFlatImgMLP(out_dim=16)
    model.train()

    # Run 2 training steps so adaLN-Zero unlocks and action queues populate naturally
    mod = SimpleNamespace(
        model=model,
        sigreg_level1=SIGReg(knots=17, num_proj=32),
        sigreg_level2=SIGReg(knots=17, num_proj=32),
        log_dict=lambda *a, **k: None,
        trainer=None,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    batch = {
        "pixels_level1": torch.randn(16, 16, 3, 4, 4),
        "action_level1": torch.randn(16, 16, 4),
        "valid_mask_level1": torch.ones(16, 16, dtype=torch.bool),
    }
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        out = hjepa_forward(mod, dict(batch), "fit", cfg, normalize_batch=lambda b: None)
        out["loss"].backward()
        opt.step()

    # Ensure every dt bucket has samples for deterministic test coverage
    if mode.startswith("var_dt"):
        for dt_val in (2, 3, 4):
            model.dt_action_queues.update(
                torch.randn(12, 1, 4),
                torch.full((12, 1), dt_val),
                valid_mask=torch.ones((12, 1), dtype=torch.bool),
            )
    else:
        model.get_level(2)._update_latent_action_queue(torch.randn(16, 4))

    ckpt_path = tmp_path / f"{mode}_object.ckpt"
    h5_path = tmp_path / "val.h5"
    out_json = tmp_path / f"{mode}_probe.json"
    torch.save(model.eval(), ckpt_path)
    _write_synthetic_h5(h5_path, n_eps=6, ep_len=32)

    report = run_probe_latents(
        ckpt_path=ckpt_path,
        h5_path=h5_path,
        device="cpu",
        frameskip=2,
        max_episodes=6,
        max_horizon=6,
        gd_steps=4,
        l2_gd_steps=5,
        l2_gd_horizon=3,
        out_path=out_json,
    )

    assert out_json.is_file()
    assert "level2_open_loop_rollout" in report
    assert "level2_gd_landscape_audit" in report
    assert sorted(report["level2_open_loop_rollout"].keys()) == expected_dts
    assert sorted(report["level2_gd_landscape_audit"].keys()) == expected_dts

    for dt_key in expected_dts:
        ro = report["level2_open_loop_rollout"][dt_key]
        assert math.isfinite(ro["mean_nmse"])
        assert math.isfinite(ro["h1_mse"])
        assert math.isfinite(ro["h1_nmse"])
        assert "1" in ro["horizons"]

        gd = report["level2_gd_landscape_audit"][dt_key]
        assert gd["n_audited"] > 0
        assert gd["queue_size"] > 0
        assert 0.0 <= gd["gt_in_clip_box_frac"] <= 1.0
        assert gd["init_grad_norm_mean"] > 0.0
        for key in (
            "horizon_mean",
            "queue_norm_mean",
            "queue_std_mean",
            "gt_action_norm_mean",
            "cost_gt_mean",
            "gd_final_mean",
            "gd_over_gt_ratio",
            "gt_planned_cosine_mean",
            "first_action_cosine_mean",
            "gt_first_subgoal_mse_mean",
            "gd_first_subgoal_mse_mean",
        ):
            assert math.isfinite(gd[key]), f"{mode} {dt_key} non-finite {key}={gd[key]}"
