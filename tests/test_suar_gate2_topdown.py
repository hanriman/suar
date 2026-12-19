"""Gate 2 unit tests: Direct Top-Down AdaLN causal anchor, stop-grad, parity, and solver hook."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from torch import nn

from hjepa_utils import compute_causal_topdown_cond, create_world_model, hjepa_forward
from loss import SIGReg
from models.encoders.seq_encoder import SequenceEncoder
from models.hjepa import HJEPA
from models.jepa import JEPA, ProjectedEncoder, ProjectedPredictor
from models.module import Embedder
from models.predictors.predictors import ARPredictor
from stable_worldmodel.solver import GradientSolver
from suar_solver import SuarLevelCostModel, SuarSolver


class _DummyFrameEncoder(nn.Module):
    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, out_dim)

    def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        del interpolate_pos_encoding
        return self.proj(x.reshape(x.size(0), -1))


class _DummyUpperEncoder(nn.Module):
    def __init__(self, in_dim: int = 16, out_dim: int = 12) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x: torch.Tensor, allow_cls_token: bool = True) -> torch.Tensor:
        del allow_cls_token
        return self.net(x)


def _make_gate2_hjepa(
    *,
    d1: int = 16,
    d2: int = 12,
    stride: int = 3,
    topdown_adaln: bool = True,
    use_anchor_age_emb: bool = False,
) -> HJEPA:
    enc1 = ProjectedEncoder(_DummyFrameEncoder(out_dim=d1), projector=nn.Identity())
    enc2 = ProjectedEncoder(_DummyUpperEncoder(in_dim=d1, out_dim=d2), projector=nn.Identity())

    pred1 = ProjectedPredictor(
        ARPredictor(
            num_frames=3,
            depth=1,
            heads=2,
            mlp_dim=32,
            input_dim=d1,
            hidden_dim=d1,
            dim_head=8,
            max_seq_len=32,
            use_rope=True,
        ),
        projector=nn.Identity(),
    )
    pred2 = ProjectedPredictor(
        ARPredictor(
            num_frames=3,
            depth=1,
            heads=2,
            mlp_dim=24,
            input_dim=d2,
            hidden_dim=d2,
            dim_head=6,
            max_seq_len=32,
            use_rope=True,
        ),
        projector=nn.Identity(),
    )
    act_emb1 = Embedder(input_dim=10, smoothed_dim=10, emb_dim=d1, mlp_scale=2, patch_embed=False)
    act_emb2 = Embedder(input_dim=4, smoothed_dim=4, emb_dim=d2, mlp_scale=2, patch_embed=False)
    act_enc2 = SequenceEncoder(input_dim=d1, output_dim=4, max_chunk=stride + 1, final_ln=False)

    jepa1 = JEPA(encoder=enc1, predictor=pred1, action_embed=act_emb1, level=1, action_queue_size=0)
    jepa2 = JEPA(
        encoder=enc2,
        predictor=pred2,
        action_embed=act_emb2,
        action_encoder=act_enc2,
        level=2,
        action_queue_size=16,
        action_queue_dim=4,
        temporal_stride=stride,
        temporal_window_size=1,
    )

    topdown_proj = None
    topdown_age_emb = None
    if topdown_adaln:
        topdown_proj = nn.Linear(d2, d1)
        nn.init.zeros_(topdown_proj.weight)
        nn.init.zeros_(topdown_proj.bias)
        if use_anchor_age_emb:
            topdown_age_emb = nn.Embedding(stride + 8, d1)
            nn.init.zeros_(topdown_age_emb.weight)

    return HJEPA([jepa1, jepa2], topdown_proj=topdown_proj, topdown_age_emb=topdown_age_emb)


def _make_dummy_cfg() -> OmegaConf:
    return OmegaConf.create(
        {
            "num_levels": 2,
            "level1": {
                "wm": {"history_size": 3, "rollout_n": 1, "detach_pred_target": False},
                "loss": {"embed": {"pred": {"enabled": True, "weight": 1.0}, "sigreg": {"enabled": True, "weight": 0.18}}},
            },
            "level2": {
                "stride": 3,
                "wm": {"history_size": 3, "rollout_n": 1, "detach_pred_target": False},
                "loss": {"embed": {"pred": {"enabled": True, "weight": 1.0}, "sigreg": {"enabled": True, "weight": 0.18}}},
            },
        }
    )


def _wrap_trainer_module(model: HJEPA) -> SimpleNamespace:
    return SimpleNamespace(
        model=model,
        sigreg_level1=SIGReg(knots=17, num_proj=32),
        sigreg_level2=SIGReg(knots=17, num_proj=32),
        log_dict=lambda *a, **k: None,
        trainer=None,
    )


def test_topdown_cond_strict_causality_stop_grad_and_padding():
    torch.manual_seed(0)
    B, T_trans, K2, D2, D1, stride = 2, 10, 4, 12, 16, 3
    proj = nn.Linear(D2, D1)
    age_emb = nn.Embedding(8, D1)

    z2 = torch.randn(B, K2, D2, requires_grad=True)
    vm2 = torch.tensor([[True, True, True, True], [True, True, False, False]])

    cond = compute_causal_topdown_cond(
        z2,
        num_l1_transitions=T_trans,
        stride=stride,
        topdown_proj=proj,
        topdown_age_emb=age_emb,
        valid_mask_2=vm2,
    )
    assert cond.shape == (B, T_trans, D1)

    # Strict causality: perturbing future Z^(2)_2 must NOT change steps t < 6
    z2_fut = z2.detach().clone()
    z2_fut[:, 2:, :] += 50.0
    cond_fut = compute_causal_topdown_cond(
        z2_fut,
        num_l1_transitions=T_trans,
        stride=stride,
        topdown_proj=proj,
        topdown_age_emb=age_emb,
        valid_mask_2=vm2,
    )
    assert torch.allclose(cond[0, :6], cond_fut[0, :6], atol=1e-6)
    assert not torch.allclose(cond[0, 6:], cond_fut[0, 6:], atol=1e-3)
    # Row 1 only has valid K2 indices [0, 1], so future padded k>=2 must never leak
    assert torch.allclose(cond[1], cond_fut[1], atol=1e-6)

    # Stop-gradient: backward must NOT reach z2, while reaching proj and age_emb
    cond.sum().backward()
    assert z2.grad is None
    assert proj.weight.grad is not None and proj.weight.grad.abs().sum().item() > 0.0
    assert age_emb.weight.grad is not None and age_emb.weight.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize("use_age", [False, True])
def test_gate2_zero_init_step0_parity_and_no_unused_params(use_age: bool):
    torch.manual_seed(42)
    base_model = _make_gate2_hjepa(topdown_adaln=False)
    td_model = copy.deepcopy(base_model)
    td_model.topdown_proj = nn.Linear(12, 16)
    nn.init.zeros_(td_model.topdown_proj.weight)
    nn.init.zeros_(td_model.topdown_proj.bias)
    if use_age:
        td_model.topdown_age_emb = nn.Embedding(11, 16)
        nn.init.zeros_(td_model.topdown_age_emb.weight)

    cfg = _make_dummy_cfg()
    vm1 = torch.ones((4, 10), dtype=torch.bool)
    vm1[3, 6:] = False
    batch = {
        "pixels_level1": torch.randn(4, 10, 3, 4, 4),
        "action_level1": torch.randn(4, 10, 10),
        "valid_mask_level1": vm1,
    }

    # Fix RNG before SIGReg projections for bit-level step-0 parity check
    m_base = _wrap_trainer_module(base_model)
    m_td = _wrap_trainer_module(td_model)
    torch.manual_seed(99)
    out_base = hjepa_forward(m_base, dict(batch), "fit", cfg, normalize_batch=lambda b: None)
    torch.manual_seed(99)
    out_td = hjepa_forward(m_td, dict(batch), "fit", cfg, normalize_batch=lambda b: None)

    assert torch.allclose(out_base["pred_loss_level1"], out_td["pred_loss_level1"], atol=1e-6)
    assert torch.allclose(out_base["loss"], out_td["loss"], atol=1e-6)

    # Step 0 backward: zero unused DDP params (adaLN-Zero yields 0 grad w.r.t. cond on step 0)
    out_td["loss"].backward()
    unused = [n for n, p in td_model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused trainable parameters detected: {unused}"

    # After 1 optimizer step unlocks ARPredictor's adaLN_modulation[-1], topdown_proj learns immediately
    opt = torch.optim.AdamW(td_model.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)
    out_td2 = hjepa_forward(m_td, dict(batch), "fit", cfg, normalize_batch=lambda b: None)
    out_td2["loss"].backward()
    unused2 = [n for n, p in td_model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused2 == [], f"Unused trainable parameters on step 1: {unused2}"
    assert td_model.topdown_proj.weight.grad.abs().sum().item() > 0.0
    if use_age:
        assert td_model.topdown_age_emb.weight.grad.abs().sum().item() > 0.0


def test_gate2_config_builds_topdown_proj_and_suar_solver_uses_anchor():
    from hydra import compose, initialize_config_dir
    from pathlib import Path

    cfg_dir = str(Path(__file__).resolve().parent.parent / "h_jepa" / "config" / "train")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name="fourroom_suar_gate2_adaln_s3")

    assert bool(cfg.suar.topdown_adaln) is True
    assert bool(cfg.suar.use_anchor_age_emb) is False
    assert cfg.output_model_name == "fourroom_suar_gate2_adaln_s3"
    assert cfg.planning_eval.config_name == "fourroom_suar_gate1_s3"

    # Build lightweight model via create_world_model with tiny stubbed backbone dims?
    # Here verify create_world_model wiring directly on a tiny synthetic config.
    tiny_cfg = OmegaConf.create(
        {
            "num_levels": 2,
            "patch_size": 14,
            "img_size": 28,
            "suar": {"topdown_adaln": True, "use_anchor_age_emb": False},
            "data": {
                "dataset": {
                    "variable_length": True,
                    "max_level1_frames": 16,
                    "level1": {"frameskip": 5},
                }
            },
            "level1": {
                "wm": {"history_size": 3, "rollout_n": 1, "embed_dim": 16, "use_proprio": False, "action_dim": 2},
                "encoder": {"type": "mlp", "input_dim": 4, "hidden_dim": 16, "output_dim": 16, "projector": {"type": "identity"}},
                "predictor": {"depth": 1, "heads": 2, "mlp_dim": 32, "dim_head": 8, "hidden_dim": 16, "use_rope": True, "projector": {"type": "identity"}},
                "action_embed": {"patch_embed": False, "input_dim": 10},
                "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.18}}},
            },
            "level2": {
                "stride": 3,
                "window_size": 1,
                "wm": {"history_size": 3, "rollout_n": 1, "embed_dim": 12, "use_proprio": False},
                "encoder": {"type": "latent_mlp", "input_dim": 16, "hidden_dim": 24, "output_dim": 12, "final_ln": False, "projector": {"type": "identity"}},
                "action_encoder": {"output_dim": 4, "input_dim": 16, "max_chunk": 4, "queue_size": 16},
                "action_embed": {"patch_embed": False, "input_dim": 4},
                "predictor": {"depth": 1, "heads": 2, "mlp_dim": 24, "dim_head": 6, "hidden_dim": 12, "use_rope": True, "projector": {"type": "identity"}},
                "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.18}}},
            },
        }
    )
    wm, _ = create_world_model(tiny_cfg)
    assert isinstance(wm.topdown_proj, nn.Linear)
    assert (wm.topdown_proj.in_features, wm.topdown_proj.out_features) == (12, 16)
    assert torch.count_nonzero(wm.topdown_proj.weight) == 0
    assert wm.topdown_age_emb is None

    # Verify SuarSolver invokes topdown_proj during Stage B rollout
    model = _make_gate2_hjepa(topdown_adaln=True, use_anchor_age_emb=True)
    with torch.no_grad():
        model.get_level(2).train()
        model.get_level(2)._update_latent_action_queue(torch.randn(16, 4))
        model.eval()
        model.topdown_proj.weight.fill_(0.05)

    calls = 0

    def _hook(_mod, _inp, _out):
        nonlocal calls
        calls += 1

    handle = model.topdown_proj.register_forward_hook(_hook)
    try:
        gd1 = GradientSolver(
            model=SuarLevelCostModel(model, level=1),
            n_steps=2,
            min_its=1,
            num_samples=2,
            device="cpu",
            seed=3,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": 0.05},
        )
        gd2 = GradientSolver(
            model=SuarLevelCostModel(model, level=2),
            n_steps=2,
            min_its=1,
            num_samples=2,
            device="cpu",
            seed=3,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": 0.05},
        )
        solver = SuarSolver({1: gd1, 2: gd2}, hjepa=model, h_fixed=2, dt_slider=3.0)
        solver.configure(
            action_space=gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32),
            n_envs=1,
            config=swm.HierarchicalPlanConfig(
                receding_horizon=1,
                levels=(
                    swm.PlanConfig(horizon=2, receding_horizon=1, action_block=5, pre_decay_horizon=2),
                    swm.PlanConfig(horizon=12, receding_horizon=1, action_block=1, action_dim=4, cost_last_n=1, horizon_one_goal_cost_space="upper"),
                ),
            ),
        )
        obs = torch.zeros(1, 1, 3, 4, 4)
        goal = torch.ones(1, 1, 3, 4, 4)
        solver.solve({"pixels": obs, "goal": goal}, steps_taken=0, eval_budget=50)
    finally:
        handle.remove()
    assert calls > 0, "Expected SuarSolver Stage B rollout to invoke topdown_proj"
