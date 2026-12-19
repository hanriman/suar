"""Gate 3 unit tests: variable-dt span sampler, duration embed, dt-bucketed queues, E2E & SuarSolver."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
from hydra import compose, initialize_config_dir
import numpy as np
import pytest
import stable_worldmodel as swm
import torch
from omegaconf import OmegaConf
from torch import nn

from hjepa_utils import create_world_model, hjepa_forward
from loss import SIGReg
from models.suar import DtBucketedActionQueue, LogDurationEmbedding, sample_variable_dt_spans
from planning_eval import load_eval_config, pop_solve_records
from stable_worldmodel.solver import GradientSolver
from suar_solver import SuarLevelCostModel, SuarSolver, build_suar_solver


def test_log_duration_embedding_zero_init_and_smoothness():
    emb = LogDurationEmbedding(emb_dim=16, num_freqs=16)
    log_dt = torch.tensor([[np.log(2.0), np.log(3.0), np.log(4.0)]], dtype=torch.float32)
    out0 = emb(log_dt)
    assert out0.shape == (1, 3, 16)
    assert torch.allclose(out0, torch.zeros_like(out0))

    with torch.no_grad():
        emb.mlp[-1].weight.normal_(std=0.05)
    log_dt_g = log_dt.clone().requires_grad_(True)
    out = emb(log_dt_g)
    assert not torch.allclose(out[:, 0], out[:, 1])
    out.sum().backward()
    assert log_dt_g.grad is not None and torch.isfinite(log_dt_g.grad).all()
    assert log_dt_g.grad.abs().sum().item() > 0.0


def test_sample_variable_dt_spans_homo_hetero_tail_and_padding():
    vm = torch.zeros((6, 16), dtype=torch.bool)
    lens = [16, 16, 15, 10, 6, 4]
    for i, l in enumerate(lens):
        vm[i, :l] = True

    gen = torch.Generator().manual_seed(7)
    b_mask, t_idx, cm, dt = sample_variable_dt_spans(
        vm, dt_min=2, dt_max=4, homo_prob=1.0, generator=gen
    )
    assert b_mask.shape == (6, 16)
    assert cm.shape == t_idx.shape
    assert dt.shape[1] == cm.shape[1] - 1

    for i, l in enumerate(lens):
        valid_pts = t_idx[i][cm[i]].tolist()
        assert valid_pts[0] == 0
        assert valid_pts[-1] <= l - 1
        assert all(valid_pts[k] < valid_pts[k + 1] for k in range(len(valid_pts) - 1))
        diffs = [valid_pts[k + 1] - valid_pts[k] for k in range(len(valid_pts) - 1)]
        assert all(2 <= d <= 4 for d in diffs), f"row {i}: invalid diffs {diffs}"
        # Every boundary is marked in b_mask and none beyond valid len
        assert b_mask[i, valid_pts].all()
        assert not b_mask[i, l:].any()
        # Tail rule: leftover frames after last boundary must be < dt_min (i.e., 0 or 1)
        assert (l - 1) - valid_pts[-1] < 2

    # Heterogeneous sampling covers multiple dt values
    _, _, _, dt_het = sample_variable_dt_spans(
        torch.ones((32, 16), dtype=torch.bool),
        dt_min=2,
        dt_max=4,
        homo_prob=0.0,
        generator=torch.Generator().manual_seed(13),
    )
    uniq = set(dt_het[dt_het > 0].unique().tolist())
    assert uniq == {2, 3, 4}


def test_dt_bucketed_action_queue_isolation_fifo_and_fallback():
    q = DtBucketedActionQueue(dt_min=2, dt_max=4, action_dim=4, capacity=6)
    q.train()
    acts = torch.zeros((2, 3, 4))
    acts[0, 0] = 2.0
    acts[0, 1] = 3.0
    acts[0, 2] = 99.0  # masked out
    acts[1, 0] = 2.5
    acts[1, 1] = 2.7
    acts[1, 2] = 4.0
    dt = torch.tensor([[2, 3, 4], [2, 2, 4]])
    vm = torch.tensor([[True, True, False], [True, True, True]])
    q.update(acts, dt, valid_mask=vm)

    q2 = q.get_queue(2, min_samples=2)
    assert q2 is not None and q2.shape == (3, 4)
    assert torch.allclose(q2.mean(dim=1), torch.tensor([2.0, 2.5, 2.7]))

    # Bucket 4 only has 1 valid entry (99.0 was masked out) -> fallback pools all valid entries
    q4_raw = q.get_queue(4, min_samples=1)
    assert q4_raw is not None and q4_raw.shape == (1, 4) and torch.allclose(q4_raw[0], torch.full((4,), 4.0))
    q4_fb = q.get_queue(4, min_samples=2)
    assert q4_fb is not None and q4_fb.shape == (5, 4)
    assert (q4_fb < 50.0).all()

    # Eval mode must not mutate queues
    q.eval()
    q.update(torch.full((1, 1, 4), -77.0), torch.tensor([[2]]), valid_mask=torch.tensor([[True]]))
    assert q.get_queue(2, min_samples=1).shape == (3, 4)


def _make_tiny_gate3_cfg() -> OmegaConf:
    return OmegaConf.create(
        {
            "num_levels": 2,
            "patch_size": 14,
            "img_size": 28,
            "suar": {
                "topdown_adaln": False,
                "use_anchor_age_emb": False,
                "variable_dt": True,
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
                    "level1": {"frameskip": 5},
                }
            },
            "level1": {
                "wm": {"history_size": 3, "rollout_n": 1, "embed_dim": 16, "use_proprio": False, "action_dim": 2, "detach_pred_target": False},
                "encoder": {"type": "mlp", "input_dim": 3 * 4 * 4, "hidden_dim": 16, "output_dim": 16, "projector": {"type": "identity"}},
                "predictor": {"depth": 1, "heads": 2, "mlp_dim": 32, "dim_head": 8, "hidden_dim": 16, "use_rope": True, "projector": {"type": "identity"}},
                "action_embed": {"patch_embed": False, "input_dim": 10},
                "loss": {"embed": {"pred": {"enabled": True, "weight": 1.0}, "sigreg": {"enabled": True, "weight": 0.18}}},
            },
            "level2": {
                "stride": 3,
                "window_size": 1,
                "wm": {"history_size": 3, "rollout_n": 1, "embed_dim": 12, "use_proprio": False, "detach_pred_target": False},
                "encoder": {"type": "latent_mlp", "input_dim": 16, "hidden_dim": 24, "output_dim": 12, "final_ln": False, "projector": {"type": "identity"}},
                "action_encoder": {"type": "causal_segment", "output_dim": 4, "input_dim": 16, "d_model": 16, "nhead": 4, "ffn_dim": 32, "dropout": 0.0, "final_ln": False, "queue_size": 64},
                "action_embed": {"patch_embed": False, "input_dim": 4},
                "predictor": {"depth": 1, "heads": 2, "mlp_dim": 24, "dim_head": 6, "hidden_dim": 12, "use_rope": True, "projector": {"type": "identity"}},
                "loss": {"embed": {"pred": {"enabled": True, "weight": 1.0}, "sigreg": {"enabled": True, "weight": 0.18}}},
            },
        }
    )


class _FlatImgMLP(nn.Module):
    def __init__(self, out_dim: int = 16) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * 4 * 4, out_dim)

    def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        del interpolate_pos_encoding
        return self.proj(x.reshape(x.size(0), -1))


def test_gate3_e2e_training_step_per_dt_metrics_and_no_unused_params():
    torch.manual_seed(0)
    cfg = _make_tiny_gate3_cfg()
    model, _ = create_world_model(cfg)
    # Replace level1 base encoder so forward accepts (B, T, 3, 4, 4)
    model.get_level(1).encoder.encoder = _FlatImgMLP(out_dim=16)
    model.train()

    mod = SimpleNamespace(
        model=model,
        sigreg_level1=SIGReg(knots=17, num_proj=32),
        sigreg_level2=SIGReg(knots=17, num_proj=32),
        log_dict=lambda *a, **k: None,
        trainer=None,
    )
    vm1 = torch.ones((8, 16), dtype=torch.bool)
    vm1[6, 10:] = False
    vm1[7, 5:] = False
    batch = {
        "pixels_level1": torch.randn(8, 16, 3, 4, 4),
        "action_level1": torch.randn(8, 16, 10),
        "valid_mask_level1": vm1,
    }

    out = hjepa_forward(mod, dict(batch), "fit", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    assert any(k.startswith("mse_loss_level2_dt") for k in out.keys())
    out["loss"].backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused trainable parameters: {unused}"

    # Step 1 unlocks ARPredictor's adaLN-Zero -> duration_embed receives non-zero gradient
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad(set_to_none=True)
    out2 = hjepa_forward(mod, dict(batch), "fit", cfg, normalize_batch=lambda b: None)
    out2["loss"].backward()
    assert model.duration_embed.mlp[-1].weight.grad.abs().sum().item() > 0.0
    assert model.dt_action_queues.get_queue(2, min_samples=1) is not None


def test_gate3_solver_dt_queue_fallback_and_auto_max_chunk_elapsed():
    cfg = _make_tiny_gate3_cfg()
    model, _ = create_world_model(cfg)
    model.get_level(1).encoder.encoder = _FlatImgMLP(out_dim=16)

    # Seed distinct dt=2 vs dt=4 buckets so we can verify queue selection directly
    model.train()
    model.dt_action_queues.update(
        torch.full((12, 1, 4), 0.2), torch.full((12, 1), 2), valid_mask=torch.ones((12, 1), dtype=torch.bool)
    )
    model.dt_action_queues.update(
        torch.full((12, 1, 4), 0.8), torch.full((12, 1), 4), valid_mask=torch.ones((12, 1), dtype=torch.bool)
    )
    model.eval()
    cost2 = SuarLevelCostModel(model, level=2)
    cost2.set_active_dt(2.0)
    assert torch.allclose(cost2.get_latent_action_queue(), torch.full((12, 4), 0.2))
    cost2.set_active_dt(4.0)
    assert torch.allclose(cost2.get_latent_action_queue(), torch.full((12, 4), 0.8))

    # Build SuarSolver with max_chunk_elapsed="auto", dt_slider=4.0, fallback_dt=2.0
    gd1 = GradientSolver(
        model=SuarLevelCostModel(model, level=1),
        n_steps=2, min_its=1, num_samples=2, device="cpu", seed=1,
        optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 0.05},
    )
    gd2 = GradientSolver(
        model=cost2,
        n_steps=2, min_its=1, num_samples=2, device="cpu", seed=1,
        optimizer_cls=torch.optim.AdamW, optimizer_kwargs={"lr": 0.05},
    )
    solver = SuarSolver(
        {1: gd1, 2: gd2},
        hjepa=model,
        h_fixed=2,
        dt_slider=4.0,
        fallback_dt=2.0,
        enable_trouble_fallback=True,
        k_stall=2,
        max_chunk_elapsed="auto",
        default_eps_arr=-1.0,
        default_tau_surp=1e6,
    )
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
    solver.solve({"pixels": obs, "goal": goal}, steps_taken=0, eval_budget=100)
    l2_init = [r for r in pop_solve_records(solver) if r["level"] == 2][0]
    assert l2_init["dt_plan"] == 4.0

    # Force stall after 2 ticks -> trouble fallback drops dt_plan to 2.0
    solver.env_states[0].subgoal = torch.full((12,), 10.0)
    solver.env_states[0].d_best = 10.0
    solver.solve({"pixels": obs, "goal": goal}, steps_taken=5, eval_budget=100)
    assert [r for r in pop_solve_records(solver) if r["level"] == 2] == []
    solver.solve({"pixels": obs, "goal": goal}, steps_taken=10, eval_budget=100)
    l2_fb = [r for r in pop_solve_records(solver) if r["level"] == 2][0]
    assert l2_fb["dt_plan"] == 2.0
    assert "stall" in l2_fb["wake_reason"]

    # Auto max_chunk_elapsed now equals ceil(2.0) = 2 ticks (even while progressing!)
    solver.env_states[0].subgoal = torch.full((12,), 10.0)
    solver.env_states[0].d_best = 10.0
    solver.env_states[0].elapsed = 1
    solver.env_states[0].stall_count = 0
    solver.solve({"pixels": obs, "goal": goal}, steps_taken=15, eval_budget=100)
    l2_to = [r for r in pop_solve_records(solver) if r["level"] == 2][0]
    assert "timeout" in l2_to["wake_reason"]


@pytest.mark.parametrize("name", ["fourroom_suar_l2", "pusht_suar_l2"])
def test_gate3_train_and_eval_configs_compose(name: str):
    cfg_dir = str(Path(__file__).resolve().parent.parent / "h_jepa" / "config" / "train")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        tcfg = compose(config_name=name)
    assert bool(tcfg.suar.variable_dt) is True
    assert bool(tcfg.suar.topdown_adaln) is False
    assert str(tcfg.level2.action_encoder.type) == "causal_segment"
    assert bool(tcfg.level2.action_encoder.final_ln) is False

    ecfg = load_eval_config(config_name=name)
    assert bool(ecfg.suar_plan.enable_trouble_fallback) is False
    assert str(ecfg.suar_plan.max_chunk_elapsed) == "auto"
    assert float(ecfg.suar_plan.alpha_arr) == 1.1
    if not torch.cuda.is_available():
        ecfg.solver.solvers.level1.device = "cpu"
        ecfg.solver.solvers.level2.device = "cpu"
    model, _ = create_world_model(_make_tiny_gate3_cfg())
    solver = build_suar_solver(ecfg, model)
    assert solver.max_chunk_elapsed_auto is True
    assert solver.enable_trouble_fallback is False


def test_gate3_seqenc_variant_variable_dt_forward_backward():
    cfg_dir = str(Path(__file__).resolve().parent.parent / "h_jepa" / "config" / "train")
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        tcfg = compose(config_name="fourroom_suar_l2_seqenc")
    assert bool(tcfg.suar.variable_dt) is True
    assert str(tcfg.level2.action_encoder.type) == "sequence"
    assert int(tcfg.level2.action_encoder.max_chunk) == 5

    cfg = _make_tiny_gate3_cfg()
    cfg.level2.action_encoder = OmegaConf.create(
        {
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
    )
    model, _ = create_world_model(cfg)
    model.get_level(1).encoder.encoder = _FlatImgMLP(out_dim=16)
    model.train()

    mod = SimpleNamespace(
        model=model,
        sigreg_level1=SIGReg(knots=17, num_proj=32),
        sigreg_level2=SIGReg(knots=17, num_proj=32),
        log_dict=lambda *a, **k: None,
        trainer=None,
    )
    vm1 = torch.ones((6, 16), dtype=torch.bool)
    vm1[4, 10:] = False
    vm1[5, 4:] = False
    batch = {
        "pixels_level1": torch.randn(6, 16, 3, 4, 4),
        "action_level1": torch.randn(6, 16, 10),
        "valid_mask_level1": vm1,
    }
    out = hjepa_forward(mod, dict(batch), "fit", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused trainable parameters: {unused}"
    assert model.dt_action_queues.get_queue(2, min_samples=1) is not None


def test_masked_sigreg_variable_k2_n_act_weighted_parity():
    torch.manual_seed(42)
    B, T, D = 128, 16, 192
    vm1 = torch.ones((B, T), dtype=torch.bool)
    vm2_fixed = torch.ones((B, 6), dtype=torch.bool)
    _, _, cm_var, _ = sample_variable_dt_spans(
        vm1, dt_min=2, dt_max=4, homo_prob=0.5, generator=torch.Generator().manual_seed(42)
    )

    sigreg = SIGReg(knots=17, num_proj=256, n_min=16)
    A = sigreg._sample_projections(D, torch.device("cpu"))

    # Unpadded 3D mask remains exact match to baseline (T, B, D) SIGReg
    z_unpad = torch.randn(B, 6, D) * 0.9 + 0.1
    l_unpad_masked = sigreg(z_unpad, mask=vm2_fixed, proj_matrix=A)
    l_unpad_base = sigreg(z_unpad.transpose(0, 1), proj_matrix=A)
    assert torch.allclose(l_unpad_masked, l_unpad_base, atol=1e-5, rtol=1e-5)

    # Variable K_2 at init-like std=0.2 stays >= 0.88x of fixed-stride s=3 (previously ~0.77x)
    z_fix_init = torch.randn(B, 6, D) * 0.2
    z_var_init = torch.randn(B, cm_var.size(1), D) * 0.2
    l_fix_init = float(sigreg(z_fix_init, mask=vm2_fixed, proj_matrix=A).item())
    l_var_init = float(sigreg(z_var_init, mask=cm_var, proj_matrix=A).item())
    assert l_var_init / l_fix_init >= 0.88, (
        f"Expected init-like variable-K2 SIGReg >= 0.88x fixed, got {l_var_init / l_fix_init:.4f}"
    )

    # Variable K_2 at trained-like std=0.9, shift=0.1 matches fixed-stride s=3 (~1.0x)
    z_fix_ep3 = torch.randn(B, 6, D) * 0.9 + 0.1
    z_var_ep3 = torch.randn(B, cm_var.size(1), D) * 0.9 + 0.1
    l_fix_ep3 = float(sigreg(z_fix_ep3, mask=vm2_fixed, proj_matrix=A).item())
    l_var_ep3 = float(sigreg(z_var_ep3, mask=cm_var, proj_matrix=A).item())
    ratio_ep3 = l_var_ep3 / l_fix_ep3
    assert 0.95 <= ratio_ep3 <= 1.08, (
        f"Expected trained-like variable-K2 SIGReg ~1.0x fixed, got {ratio_ep3:.4f}"
    )
