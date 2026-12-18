"""Gate 1 unit tests: SuarSolver closed-loop flares, calibration, smooth-min, and eval wiring."""

from __future__ import annotations

import copy
import math

import gymnasium as gym
import numpy as np
import pytest
import stable_worldmodel as swm
import torch
from torch import nn

from eval_config_utils import _build_policy_plan_config, _is_hierarchical_solver
from hierarchical_solver import build_hierarchical_solver
from models.encoders.seq_encoder import SequenceEncoder
from models.hjepa import HJEPA
from models.jepa import JEPA, ProjectedEncoder, ProjectedPredictor
from models.module import Embedder
from models.predictors.predictors import ARPredictor
from planning_eval import load_eval_config, pop_solve_records
from stable_worldmodel.solver import GradientSolver, Solver
from suar_solver import (
    SuarSolver,
    calibrate_suar_thresholds,
    compute_smooth_min_progress_cost,
)


class _PixelSliceEncoder(nn.Module):
    """Deterministic tiny pixel encoder reading first `out_dim` floats for controllable tests."""

    def __init__(self, out_dim: int = 8) -> None:
        super().__init__()
        self.out_dim = int(out_dim)
        self.bias = nn.Parameter(torch.zeros(self.out_dim))

    def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = False) -> torch.Tensor:
        del interpolate_pos_encoding
        flat = x.reshape(x.size(0), -1).float()
        if flat.size(1) < self.out_dim:
            pad = flat.new_zeros((flat.size(0), self.out_dim - flat.size(1)))
            flat = torch.cat([flat, pad], dim=1)
        return flat[:, : self.out_dim] + self.bias


class _SubspaceProjector(nn.Module):
    """Upper-level E^(2) keeping first `d2` coords of Z^(1) and nulling distractor tail."""

    def __init__(self, d1: int = 8, d2: int = 4) -> None:
        super().__init__()
        self.proj = nn.Linear(d1, d2, bias=False)
        with torch.no_grad():
            self.proj.weight.zero_()
            for i in range(min(d1, d2)):
                self.proj.weight[i, i] = 1.0

    def forward(self, x: torch.Tensor, allow_cls_token: bool = True) -> torch.Tensor:
        del allow_cls_token
        return self.proj(x)


class _ZeroStepPredictor(nn.Module):
    """Deterministic residual predictor whose 1-step prediction stays controllable for flare tests."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.use_rope = True
        self.max_seq_len = 32
        self.scale = nn.Parameter(torch.ones(()))
        self.act_proj = nn.Linear(dim, dim, bias=False)
        with torch.no_grad():
            self.act_proj.weight.zero_()

    def forward(self, emb: torch.Tensor, act_emb: torch.Tensor, attn_mask=None) -> torch.Tensor:
        del attn_mask
        return emb * self.scale + self.act_proj(act_emb)


def _make_tiny_suar_hjepa(
    *,
    d1: int = 8,
    d2: int = 4,
    action_block: int = 5,
    raw_action_dim: int = 2,
    l2_action_dim: int = 4,
    zero_step_predictor: bool = False,
    use_bn_on_l1: bool = False,
    use_rope: bool = True,
    l1_max_seq_len: int = 32,
) -> HJEPA:
    l1_proj = (
        nn.Sequential(nn.Linear(d1, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, d1))
        if use_bn_on_l1
        else nn.Identity()
    )
    enc1 = ProjectedEncoder(_PixelSliceEncoder(out_dim=d1), projector=l1_proj)
    enc2 = ProjectedEncoder(_SubspaceProjector(d1=d1, d2=d2), projector=nn.Identity())

    if zero_step_predictor:
        pred1 = _ZeroStepPredictor(d1)
        pred2 = _ZeroStepPredictor(d2)
    else:
        pred1 = ProjectedPredictor(
            ARPredictor(
                num_frames=3,
                depth=1,
                heads=2,
                mlp_dim=16,
                input_dim=d1,
                hidden_dim=d1,
                dim_head=max(4, d1 // 2),
                max_seq_len=l1_max_seq_len,
                use_rope=use_rope,
            ),
            projector=nn.BatchNorm1d(d1) if use_bn_on_l1 else nn.Identity(),
        )
        pred2 = ProjectedPredictor(
            ARPredictor(
                num_frames=3,
                depth=1,
                heads=2,
                mlp_dim=16,
                input_dim=d2,
                hidden_dim=d2,
                dim_head=max(4, d2 // 2),
                max_seq_len=32,
                use_rope=True,
            )
        )

    act_emb1 = Embedder(
        input_dim=action_block * raw_action_dim,
        smoothed_dim=action_block * raw_action_dim,
        emb_dim=d1,
        mlp_scale=2,
        patch_embed=False,
    )
    act_emb2 = Embedder(
        input_dim=l2_action_dim,
        smoothed_dim=l2_action_dim,
        emb_dim=d2,
        mlp_scale=2,
        patch_embed=False,
    )
    act_enc2 = SequenceEncoder(input_dim=d1, output_dim=l2_action_dim, max_chunk=4)

    jepa1 = JEPA(
        encoder=enc1,
        predictor=pred1,
        action_embed=act_emb1,
        level=1,
        action_queue_size=0,
    )
    jepa2 = JEPA(
        encoder=enc2,
        predictor=pred2,
        action_embed=act_emb2,
        action_encoder=act_enc2,
        level=2,
        action_queue_size=32,
        action_queue_dim=l2_action_dim,
        temporal_stride=3,
        temporal_window_size=1,
    )
    # Seed L2 empirical macro-action queue for GradientSolver priors & [q02, q98] bounds
    with torch.no_grad():
        gen = torch.Generator().manual_seed(11)
        samples = torch.randn(32, l2_action_dim, generator=gen)
        jepa2.train()
        jepa2._update_latent_action_queue(samples)
        jepa2.eval()

    model = HJEPA([jepa1, jepa2])
    model.eval()
    return model


def _make_plan_config(
    *,
    action_block: int = 5,
    l2_action_dim: int = 4,
    horizon_one_goal_cost_space: str = "upper",
) -> swm.HierarchicalPlanConfig:
    return swm.HierarchicalPlanConfig(
        receding_horizon=1,
        levels=(
            swm.PlanConfig(
                horizon=2,
                receding_horizon=1,
                action_block=action_block,
                pre_decay_horizon=2,
            ),
            swm.PlanConfig(
                horizon=12,
                receding_horizon=1,
                action_block=1,
                action_dim=l2_action_dim,
                cost_last_n=1,
                horizon_one_goal_cost_space=horizon_one_goal_cost_space,
            ),
        ),
    )


def _make_configured_suar_solver(
    model: HJEPA,
    *,
    n_envs: int = 1,
    raw_action_dim: int = 2,
    action_block: int = 5,
    n_steps: int = 2,
    num_samples: int = 4,
    horizon_one_goal_cost_space: str = "upper",
    **suar_kwargs,
) -> SuarSolver:
    from suar_solver import SuarLevelCostModel

    gd1 = GradientSolver(
        model=SuarLevelCostModel(model, level=1),
        n_steps=n_steps,
        min_its=1,
        num_samples=num_samples,
        device="cpu",
        seed=7,
        optimizer_cls=torch.optim.AdamW,
        optimizer_kwargs={"lr": 0.05},
    )
    gd2 = GradientSolver(
        model=SuarLevelCostModel(model, level=2),
        n_steps=n_steps,
        min_its=1,
        num_samples=num_samples,
        device="cpu",
        seed=7,
        optimizer_cls=torch.optim.AdamW,
        optimizer_kwargs={"lr": 0.05},
    )
    solver = SuarSolver({1: gd1, 2: gd2}, hjepa=model, **suar_kwargs)
    action_space = gym.spaces.Box(
        low=-1.0,
        high=1.0,
        shape=(n_envs, raw_action_dim),
        dtype=np.float32,
    )
    solver.configure(
        action_space=action_space,
        n_envs=n_envs,
        config=_make_plan_config(
            action_block=action_block,
            horizon_one_goal_cost_space=horizon_one_goal_cost_space,
        ),
    )
    return solver


def _make_obs_tensor(n_envs: int, vecs: list[list[float]], shape_hw: int = 4) -> torch.Tensor:
    out = torch.zeros((n_envs, 1, 3, shape_hw, shape_hw), dtype=torch.float32)
    for i, vec in enumerate(vecs):
        flat = out[i, 0].view(-1)
        flat[: len(vec)] = torch.tensor(vec, dtype=torch.float32)
    return out


def test_smooth_min_progress_cost_strictly_positive_grad_extreme_distances():
    # d_tau in [0.1, 500.0] previously caused negative/repulsive grads under weighted-mean cost.
    B, S, H, D = 2, 3, 4, 64
    target_dists = torch.tensor([0.1, 1.0, 50.0, 500.0], dtype=torch.float32)
    subgoal = torch.zeros((B, S, 1, D), dtype=torch.float32)

    z_data = torch.zeros((B, S, H, D), dtype=torch.float32)
    z_data[..., 0] = target_dists.sqrt().view(1, 1, H)
    z_lifted = z_data.clone().requires_grad_(True)

    cost, step_sq = compute_smooth_min_progress_cost(z_lifted, subgoal)
    assert cost.shape == (B, S)
    assert torch.isfinite(cost).all()
    assert torch.allclose(step_sq[0, 0], target_dists, atol=1e-4)

    gamma = 0.25 * D
    expected = -gamma * torch.logsumexp(-target_dists / gamma, dim=-1)
    assert torch.allclose(cost[0, 0], expected, atol=1e-5)

    cost.sum().backward()
    # d(cost)/d(d_tau) recovered from radial gradient d(cost)/d(z_0) / (2 * z_0)
    d_grad = z_lifted.grad[..., 0] / (2.0 * z_lifted.detach()[..., 0])
    assert torch.isfinite(d_grad).all()
    assert (d_grad > 0.0).all(), f"Expected strictly positive step grads, got {d_grad[0, 0]}"
    assert torch.allclose(d_grad.sum(dim=-1), torch.ones((B, S)), atol=1e-5)


@pytest.mark.parametrize("use_rope", [True, False])
def test_suar_calibration_finite_and_side_effect_free(use_rope: bool):
    torch.manual_seed(13)
    model = _make_tiny_suar_hjepa(
        d1=8,
        d2=4,
        use_bn_on_l1=True,
        use_rope=use_rope,
        l1_max_seq_len=3,  # deliberately < clip T=6 to prove calibration T_ctx=1 avoids overflow
    )
    model.train()  # leave in train mode to verify .training & BN running stats stay bit-identical

    pre_params = {k: v.detach().clone() for k, v in model.state_dict().items()}
    pre_modes = [m.training for m in model.modules()]

    rng = torch.Generator().manual_seed(19)
    vm1 = torch.ones((4, 6), dtype=torch.bool)
    vm1[0, 4:] = False  # 3 valid transitions (frames 0..3)
    vm1[1, 3:] = False  # 2 valid transitions (frames 0..2)
    # Rows 2..3 have 5 valid transitions each -> 3 + 2 + 5 + 5 = 15 transitions
    batches = [
        {
            "pixels_level1": torch.randint(0, 255, (4, 6, 3, 4, 4), generator=rng, dtype=torch.uint8),
            "action_level1": torch.randn(4, 6, 10, generator=rng),
            "valid_mask_level1": vm1,
        },
        {
            "pixels_level1": torch.randint(0, 255, (3, 6, 3, 4, 4), generator=rng, dtype=torch.uint8),
            "action_level1": torch.randn(3, 6, 10, generator=rng),
        },
    ]

    cal = calibrate_suar_thresholds(
        model,
        batches,
        alpha_arr=0.75,
        surprise_kappa=3.0,
        max_clips=5,  # takes all 4 from batch 0 + 1 from batch 1 -> 15 + 5 = 20 transitions
        normalize_batch=lambda b: b.update({"pixels_level1": b["pixels_level1"].float() / 255.0}),
    )

    assert cal.n_transitions == 20
    assert math.isfinite(cal.eps_arr) and cal.eps_arr > 0.0
    assert math.isfinite(cal.median_step_disp) and cal.median_step_disp > 0.0
    assert math.isclose(cal.eps_arr, 0.75 * cal.median_step_disp, rel_tol=1e-6)
    assert math.isfinite(cal.surp_mean) and cal.surp_mean >= 0.0
    assert math.isfinite(cal.surp_std) and cal.surp_std >= 0.0
    assert math.isclose(cal.tau_surp, cal.surp_mean + 3.0 * cal.surp_std, rel_tol=1e-6)
    assert math.isfinite(cal.calibrated_gamma) and cal.calibrated_gamma >= 1.0

    # Zero parameter or BatchNorm running-stat mutation & exact .training mode restoration
    for k, v in model.state_dict().items():
        assert torch.equal(v, pre_params[k]), f"Calibration mutated buffer/param {k}!"
    assert [m.training for m in model.modules()] == pre_modes


def test_suar_arrival_stall_timeout_and_fallback_triggers():
    model = _make_tiny_suar_hjepa(zero_step_predictor=True)
    goal_obs = _make_obs_tensor(1, [[10.0, 0.0, 0.0, 0.0]])

    # 1) Stall + enable_trouble_fallback=True drops dt_plan -> fallback_dt=2.0
    solver = _make_configured_suar_solver(
        model,
        n_envs=1,
        dt_slider=3.0,
        fallback_dt=2.0,
        enable_trouble_fallback=True,
        k_stall=2,
        delta_prog=0.02,
        max_chunk_elapsed=10,
        default_eps_arr=0.01,
        default_tau_surp=1e6,
    )
    obs0 = _make_obs_tensor(1, [[0.0, 0.0, 0.0, 0.0]])
    solver.solve({"pixels": obs0, "goal": goal_obs}, steps_taken=0, eval_budget=100)
    recs = pop_solve_records(solver)
    l2_recs = [r for r in recs if r["level"] == 2]
    assert len(l2_recs) == 1
    assert l2_recs[0]["wake_reason"] == "init"
    assert l2_recs[0]["dt_plan"] == 3.0

    # Force a subgoal far from obs0 so distance stays constant and stalls
    solver.env_states[0].subgoal = torch.tensor([5.0, 0.0, 0.0, 0.0])
    solver.env_states[0].d_best = 5.0

    # Tick 1 (stall_count=1 < k_stall=2): L2 must sleep
    solver.solve({"pixels": obs0, "goal": goal_obs}, steps_taken=5, eval_budget=100)
    l2_recs = [r for r in pop_solve_records(solver) if r["level"] == 2]
    assert len(l2_recs) == 0
    assert solver.env_states[0].stall_count == 1
    assert solver.env_states[0].elapsed == 1

    # Tick 2 (stall_count=2 >= k_stall=2): L2 wakes with "stall" & fallback_dt=2.0
    solver.solve({"pixels": obs0, "goal": goal_obs}, steps_taken=10, eval_budget=100)
    l2_recs = [r for r in pop_solve_records(solver) if r["level"] == 2]
    assert len(l2_recs) == 1
    assert l2_recs[0]["wake_reason"] == "stall"
    assert l2_recs[0]["dt_plan"] == 2.0
    assert solver.env_states[0].elapsed == 0
    assert solver.env_states[0].stall_count == 0

    # 2) Arrival flare with enable_trouble_fallback=True stays at dt_slider=3.0
    solver.env_states[0].subgoal = torch.tensor([3.0, 0.0, 0.0, 0.0])
    solver.env_states[0].d_best = 3.0
    obs_arrived = _make_obs_tensor(1, [[3.005, 0.0, 0.0, 0.0]])  # dist 0.005 <= eps_arr=0.01
    solver.solve({"pixels": obs_arrived, "goal": goal_obs}, steps_taken=15, eval_budget=100)
    l2_recs = [r for r in pop_solve_records(solver) if r["level"] == 2]
    assert len(l2_recs) == 1
    assert l2_recs[0]["wake_reason"] == "arrival"
    assert l2_recs[0]["dt_plan"] == 3.0

    # 3) Timeout flare after max_chunk_elapsed while strictly making progress each tick
    solver_to = _make_configured_suar_solver(
        model,
        n_envs=1,
        dt_slider=3.0,
        fallback_dt=2.0,
        enable_trouble_fallback=False,
        k_stall=99,
        delta_prog=0.02,
        max_chunk_elapsed=3,
        default_eps_arr=0.001,
        default_tau_surp=1e6,
    )
    solver_to.solve({"pixels": obs0, "goal": goal_obs}, steps_taken=0, eval_budget=100)
    pop_solve_records(solver_to)
    solver_to.env_states[0].subgoal = torch.tensor([10.0, 0.0, 0.0, 0.0])
    solver_to.env_states[0].d_best = 10.0

    for tick, x_val in [(1, 1.0), (2, 2.0)]:
        obs_prog = _make_obs_tensor(1, [[x_val, 0.0, 0.0, 0.0]])
        solver_to.solve({"pixels": obs_prog, "goal": goal_obs}, steps_taken=tick * 5, eval_budget=100)
        assert [r for r in pop_solve_records(solver_to) if r["level"] == 2] == []

    obs_prog3 = _make_obs_tensor(1, [[3.0, 0.0, 0.0, 0.0]])
    solver_to.solve({"pixels": obs_prog3, "goal": goal_obs}, steps_taken=15, eval_budget=100)
    l2_recs = [r for r in pop_solve_records(solver_to) if r["level"] == 2]
    assert len(l2_recs) == 1
    assert l2_recs[0]["wake_reason"] == "timeout"
    assert l2_recs[0]["dt_plan"] == 3.0  # enable_trouble_fallback=False keeps dt_slider


def test_suar_e2_surprise_immune_to_e2_nullspace_distractor():
    # E^(2) projects [z1[:4], z1[4:]] -> z1[:4]; perturbations on [4:] are in E^(2)'s nullspace.
    model = _make_tiny_suar_hjepa(d1=8, d2=4, zero_step_predictor=True)
    solver = _make_configured_suar_solver(
        model,
        n_envs=1,
        k_stall=10,
        max_chunk_elapsed=10,
        default_eps_arr=-1.0,  # isolate surprise from arrival
        default_tau_surp=0.5,
    )
    goal_obs = _make_obs_tensor(1, [[10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

    obs0 = _make_obs_tensor(1, [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    solver.solve({"pixels": obs0, "goal": goal_obs}, steps_taken=0, eval_budget=100)
    pop_solve_records(solver)

    # Pin expected controllable state from cached last_pred_z1 and inject huge distractor spike on [4:8]
    pred_ctrl = solver.env_states[0].last_pred_z1[:4].tolist()
    obs_distractor = _make_obs_tensor(1, [pred_ctrl + [100.0, -100.0, 50.0, -50.0]])
    solver.solve({"pixels": obs_distractor, "goal": goal_obs}, steps_taken=5, eval_budget=100)
    recs = pop_solve_records(solver)
    l2_recs = [r for r in recs if r["level"] == 2]
    l1_rec = next(r for r in recs if r["level"] == 1)
    assert len(l2_recs) == 0, "Distractor in E^(2) nullspace must NOT trigger L2 surprise wakeup"
    assert solver.env_states[0].last_e2_surprise < 1e-5
    assert l1_rec["e2_surprise"][0] < 1e-5

    # Now perturb controllable subspace [0:4] above tau_surp=0.5 -> surprise MUST fire
    pred_ctrl_2 = solver.env_states[0].last_pred_z1[:4].tolist()
    perturbed_ctrl = [pred_ctrl_2[0] + 2.0, pred_ctrl_2[1], pred_ctrl_2[2], pred_ctrl_2[3]]
    obs_physics_shock = _make_obs_tensor(1, [perturbed_ctrl + [0.0, 0.0, 0.0, 0.0]])
    solver.solve({"pixels": obs_physics_shock, "goal": goal_obs}, steps_taken=10, eval_budget=100)
    l2_recs = [r for r in pop_solve_records(solver) if r["level"] == 2]
    assert len(l2_recs) == 1
    assert "surprise" in l2_recs[0]["wake_reason"]
    assert solver.env_states[0].last_e2_surprise == pytest.approx(2.0, abs=1e-4)


@pytest.mark.parametrize("goal_space", ["upper", "lower"])
def test_suar_horizon_skip_preserves_upper_goal_space(goal_space: str):
    model = _make_tiny_suar_hjepa(zero_step_predictor=True)
    solver = _make_configured_suar_solver(
        model,
        n_envs=1,
        dt_slider=3.0,
        h_fixed=2,
        k_stall=20,
        max_chunk_elapsed=20,
        default_eps_arr=-1.0,
        default_tau_surp=1e6,
        horizon_one_goal_cost_space=goal_space,
    )
    obs = _make_obs_tensor(1, [[0.0, 0.0, 0.0, 0.0]])
    goal = _make_obs_tensor(1, [[5.0, 0.0, 0.0, 0.0]])

    # eval_budget=25 raw steps -> 5 ticks total at action_block=5
    # Tick 0 (steps=0, t_rem=5, ceil(5/3)=2): L2 runs once
    solver.solve({"pixels": obs, "goal": goal}, steps_taken=0, eval_budget=25)
    assert len([r for r in pop_solve_records(solver) if r["level"] == 2]) == 1
    assert not solver.env_states[0].in_horizon_skip

    # Tick 1 (steps=5, t_rem=4, ceil(4/3)=2): sleeping, not yet in skip
    solver.solve({"pixels": obs, "goal": goal}, steps_taken=5, eval_budget=25)
    assert len([r for r in pop_solve_records(solver) if r["level"] == 2]) == 0
    assert not solver.env_states[0].in_horizon_skip

    # Count E^(2) forward calls only during CostModel scoring across skip ticks 2..4
    l2_enc_calls = 0
    orig_forward = model.get_level(2).encoder.forward

    def _counting_enc(*args, **kwargs):
        nonlocal l2_enc_calls
        l2_enc_calls += 1
        return orig_forward(*args, **kwargs)

    # Ticks 2, 3, 4 (t_rem=3, 2, 1 -> H2=1): horizon skip stays latched with consistent goal space
    for step_idx in (10, 15, 20):
        l2_enc_calls = 0
        # Inside solve(), _encode_obs_and_goal calls encode_pointwise_all_levels(2 calls) + Stage C
        # calls E^(2) 0 times once subgoal=None; Stage B calls E^(2) during GD ONLY if goal_space=="upper"
        model.get_level(2).encoder.forward = _counting_enc
        try:
            solver.solve({"pixels": obs, "goal": goal}, steps_taken=step_idx, eval_budget=25)
        finally:
            model.get_level(2).encoder.forward = orig_forward

        recs = pop_solve_records(solver)
        l2_recs = [r for r in recs if r["level"] == 2]
        l1_rec = next(r for r in recs if r["level"] == 1)
        assert len(l2_recs) == 0
        assert solver.env_states[0].in_horizon_skip is True
        assert l1_rec["goal_in_upper_space"] is (goal_space == "upper")
        if goal_space == "upper":
            assert l2_enc_calls > 3  # 2 obs/goal + optional Stage C check + GD rollout projections
        else:
            expected_non_gd = 3 if step_idx == 10 else 2  # Stage C checks tick 2 before skip latches
            assert l2_enc_calls == expected_non_gd  # zero GD rollout E^(2) calls in lower space


def test_suar_every_step_replan_and_multi_env_selective_wakeup():
    model = _make_tiny_suar_hjepa(zero_step_predictor=True)
    goal_1 = _make_obs_tensor(1, [[8.0, 0.0, 0.0, 0.0]])
    obs_1 = _make_obs_tensor(1, [[0.0, 0.0, 0.0, 0.0]])

    # 1) Protocol compliance & every_step_replan=True wakes L2 every tick
    solver_every = _make_configured_suar_solver(model, n_envs=1, every_step_replan=True)
    assert isinstance(solver_every, Solver)
    for tick in range(4):
        solver_every.solve({"pixels": obs_1, "goal": goal_1}, steps_taken=tick * 5, eval_budget=100)
        l2_recs = [r for r in pop_solve_records(solver_every) if r["level"] == 2]
        assert len(l2_recs) == 1
        expected_reason = "init" if tick == 0 else "every_step"
        assert l2_recs[0]["wake_reason"] == expected_reason

    # 2) Multi-env selective wakeup (n_envs=3: env 0 arrival, env 1 sleeps, env 2 surprise)
    solver = _make_configured_suar_solver(
        model,
        n_envs=3,
        every_step_replan=False,
        default_eps_arr=0.25,
        default_tau_surp=5.0,
        k_stall=2,
        delta_prog=0.02,
    )
    assert isinstance(solver, Solver)

    obs0 = _make_obs_tensor(
        3,
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
    )
    goal3 = _make_obs_tensor(
        3,
        [
            [6.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0],
            [6.0, 0.0, 0.0, 0.0],
        ],
    )
    solver.solve({"pixels": obs0, "goal": goal3}, steps_taken=0, eval_budget=100)
    l2_init = [r for r in pop_solve_records(solver) if r["level"] == 2]
    assert len(l2_init) == 1
    assert l2_init[0]["env_indices"] == [0, 1, 2]

    # Set deterministic distinct subgoals so we can trigger exact per-env conditions on tick 1
    solver.env_states[0].subgoal = torch.tensor([4.0, 0.0, 0.0, 0.0])
    solver.env_states[0].d_best = 4.0
    solver.env_states[1].subgoal = torch.tensor([4.0, 0.0, 0.0, 0.0])
    solver.env_states[1].d_best = 4.0
    solver.env_states[2].subgoal = torch.tensor([4.0, 0.0, 0.0, 0.0])
    solver.env_states[2].d_best = 4.0
    saved_env1_subgoal = solver.env_states[1].subgoal.clone()

    pred0_ctrl = solver.env_states[0].last_pred_z1[:4]
    pred1_ctrl = solver.env_states[1].last_pred_z1[:4]
    pred2_ctrl = solver.env_states[2].last_pred_z1[:4]

    # Env 0 arrives at [4,0,0,0] -> arrival; Env 1 moves halfway ([2,0,0,0]) -> no flare;
    # Keep Env 0 & Env 1 surprise <= tau_surp by setting tau_surp=5.0 (> 4.0) and Env 2 +10.0 (> 5.0)
    del pred0_ctrl, pred1_ctrl
    obs1 = _make_obs_tensor(
        3,
        [
            [4.0, 0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0, 0.0],
            [float(pred2_ctrl[0].item()) + 10.0, 0.0, 0.0, 0.0],
        ],
    )
    solver.solve({"pixels": obs1, "goal": goal3}, steps_taken=5, eval_budget=100)
    l2_recs = [r for r in pop_solve_records(solver) if r["level"] == 2]
    assert len(l2_recs) == 1
    assert l2_recs[0]["env_indices"] == [0, 2]
    assert l2_recs[0]["wake_reasons"] == ["arrival", "surprise"]
    assert solver.level_solvers[2].n_envs == 3  # restored after partial-env solve
    assert solver.level_solvers[1].n_envs == 3

    # Sleeping Env 1 preserves its subgoal untouched & increments elapsed=1
    assert torch.equal(solver.env_states[1].subgoal, saved_env1_subgoal)
    assert solver.env_states[1].elapsed == 1
    assert solver.env_states[0].elapsed == 0
    assert solver.env_states[2].elapsed == 0


def test_suar_l1_horizon_invariant_to_dt_slider_and_compute_telemetry():
    model = _make_tiny_suar_hjepa(zero_step_predictor=False)
    obs = _make_obs_tensor(2, [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]])
    goal = _make_obs_tensor(2, [[5.0, 1.0, 0.0, 0.0], [6.0, 1.0, 0.0, 0.0]])

    l1_horizons = {}
    for dt_slider in (3.0, 5.0):
        solver = _make_configured_suar_solver(
            copy.deepcopy(model),
            n_envs=2,
            h_fixed=2,
            h_cap=12,
            dt_slider=dt_slider,
            n_steps=2,
            num_samples=4,
        )
        out = solver.solve({"pixels": obs, "goal": goal}, steps_taken=0, eval_budget=200)
        assert out["actions"].shape == (2, 2, 10)  # (n_envs, h_fixed=2, action_block*raw_act=10)

        recs = pop_solve_records(solver)
        assert pop_solve_records(solver) == []  # pop clears buffers cleanly

        l1_recs = [r for r in recs if r["level"] == 1]
        l2_recs = [r for r in recs if r["level"] == 2]
        assert len(l1_recs) == 1
        assert len(l2_recs) == 1

        l1_rec = l1_recs[0]
        l2_rec = l2_recs[0]
        l1_horizons[dt_slider] = l1_rec["horizon"]
        assert l1_rec["horizon"] == 2
        assert l1_rec["predictor_calls"] > 0
        assert l1_rec["estimated_tflops"] > 0.0
        assert all(v in (0, 1) for v in l1_rec["hit_max_iters"])

        expected_h2 = min(12, math.ceil(40 / dt_slider))  # 200 / 5 = 40 ticks -> 12 for s=3, 8 for s=5
        assert l2_rec["horizon"] == expected_h2
        assert l2_rec["dt_plan"] == dt_slider
        assert l2_rec["wake_reason"] == "init"
        assert l2_rec["predictor_calls"] > 0
        assert l2_rec["estimated_tflops"] > 0.0

    assert l1_horizons == {3.0: 2, 5.0: 2}


@pytest.mark.parametrize(
    "config_name,expected_goal_space",
    [
        ("fourroom_suar_gate1_s3", "upper"),
        ("pusht_suar_gate1_s3", "lower"),
    ],
)
def test_suar_gate1_eval_configs_hydra_compose(config_name: str, expected_goal_space: str):
    cfg = load_eval_config(config_name=config_name)
    assert _is_hierarchical_solver(cfg) is True

    plan_cfg = _build_policy_plan_config(cfg)
    assert isinstance(plan_cfg, swm.HierarchicalPlanConfig)
    assert plan_cfg.receding_horizon == 1
    assert plan_cfg.level1.horizon == 2
    assert plan_cfg.level1.pre_decay_horizon == 2
    assert plan_cfg.level2.horizon_one_goal_cost_space == expected_goal_space

    assert float(cfg.suar_plan.dt_slider) == 3.0
    assert bool(cfg.suar_plan.enable_trouble_fallback) is False
    assert int(cfg.suar_plan.h_fixed) == 2
    assert int(cfg.suar_plan.h_cap) == 12
    assert bool(cfg.suar_plan.auto_calibrate) is True

    if not torch.cuda.is_available():
        cfg.solver.solvers.level1.device = "cpu"
        cfg.solver.solvers.level2.device = "cpu"

    dummy_hjepa = _make_tiny_suar_hjepa()
    solver = build_hierarchical_solver(cfg, dummy_hjepa)
    assert isinstance(solver, SuarSolver)
    assert isinstance(solver, Solver)
    assert solver.dt_slider == 3.0
    assert solver.enable_trouble_fallback is False
    assert solver.h_fixed == 2


def test_suar_pusht_calibration_dataset_and_eval_environment_provenance(tmp_path):
    import importlib.metadata
    import json
    from planning_eval import save_eval_environment

    assert importlib.metadata.version("pymunk") == "7.3.0"
    pusht_cfg = load_eval_config(config_name="pusht_suar_gate1_s3")
    assert pusht_cfg.suar_plan.calibration_dataset == "pusht_expert_val"

    ckpt_path = tmp_path / "dummy_object.ckpt"
    ckpt_path.write_bytes(b"ckpt-bytes")
    norm_path = tmp_path / "normalizer.pt"
    norm_path.write_bytes(b"norm-bytes")
    pusht_cfg.policy = str(ckpt_path)
    pusht_cfg.cache_dir = str(tmp_path)

    env_path = save_eval_environment(tmp_path, pusht_cfg)
    payload = json.loads(env_path.read_text())
    assert payload["packages"]["pymunk"] == "7.3.0"
    assert payload["packages"]["torch"] == "2.7.1"
    assert payload["checkpoint"]["bytes"] == len(b"ckpt-bytes")
    assert payload["normalizer"]["bytes"] == len(b"norm-bytes")
