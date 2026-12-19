"""Suar closed-loop asynchronous two-level JEPA planner and offline threshold calibration."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any

from einops import rearrange
import gymnasium as gym
import hydra
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from hierarchical_solver import encode_upper_state, estimate_module_flops


def _to_normal_tensor(t: torch.Tensor, device: torch.device | str | None = None) -> torch.Tensor:
    """Detach and clone outside inference mode so saved waypoints work safely in autograd."""
    out = t.detach()
    if device is not None:
        out = out.to(device=device)
    return out.clone()


def _extract_latest_visual(value: Any, *, device: torch.device) -> torch.Tensor:
    """Normalize (B, [S,] [T,] C, H, W) visual observations to 4D (B, C, H, W) on `device`."""
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    t = t.to(device=device)
    if t.ndim >= 6:
        t = t[:, 0]
    if t.ndim == 5:
        t = t[:, -1]
    elif t.ndim != 4:
        raise ValueError(f"Expected 4D/5D/6D visual tensor, got shape {tuple(t.shape)}.")
    return t


def _extract_latest_proprio(value: Any, *, device: torch.device) -> torch.Tensor | None:
    """Normalize (B, [S,] [T,] D_p) proprio tensors to 2D (B, D_p) on `device`."""
    if value is None:
        return None
    t = value if torch.is_tensor(value) else torch.as_tensor(value)
    t = t.to(device=device)
    if t.ndim >= 4:
        t = t[:, 0]
    if t.ndim == 3:
        t = t[:, -1]
    elif t.ndim != 2:
        raise ValueError(f"Expected 2D/3D/4D proprio tensor, got shape {tuple(t.shape)}.")
    return t


def compute_smooth_min_progress_cost(
    z_lifted: torch.Tensor,
    subgoal: torch.Tensor,
    *,
    gamma: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute non-repulsive smooth-min closest-approach progress cost across rollout steps.

    Args:
        z_lifted: Predicted future embeddings of shape `(..., H, D)`.
        subgoal: Target waypoint broadcastable to `(..., 1, D)` or `(..., H, D)`.
        gamma: Smooth-min temperature. Defaults to `0.25 * D` (floored at `1e-6`).

    Returns:
        `(cost, step_sq_dists)` where `cost` has shape `(...)` and `step_sq_dists` has
        shape `(..., H)`. Because `d(cost)/d(d_tau) = softmax(-d / gamma)_tau` lies in `(0, 1)`,
        gradients with respect to per-step distances remain strictly non-repulsive.
    """
    if z_lifted.ndim < 2:
        raise ValueError(
            f"Expected z_lifted with shape (..., H, D), got {tuple(z_lifted.shape)}."
        )

    target = subgoal
    if target.ndim == 1:
        target = target.view(*([1] * (z_lifted.ndim - 1)), -1)
    else:
        while target.ndim < z_lifted.ndim:
            target = target.unsqueeze(-2)
    target = target.expand_as(z_lifted).detach()

    step_sq_dists = (z_lifted - target).square().sum(dim=-1)
    g = max(1e-6, float(gamma) if gamma is not None else 0.25 * float(z_lifted.size(-1)))
    cost = -g * torch.logsumexp(-step_sq_dists / g, dim=-1)
    return cost, step_sq_dists


@dataclass
class SuarCalibration:
    """Validation-calibrated thresholds and smooth-min temperature scale for SuarSolver."""

    eps_arr: float
    median_step_disp: float
    surp_mean: float
    surp_std: float
    tau_surp: float
    calibrated_gamma: float
    alpha_arr: float = 0.75
    surprise_kappa: float = 3.0
    n_transitions: int = 0

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SuarCalibration":
        return cls(
            eps_arr=float(data["eps_arr"]),
            median_step_disp=float(data["median_step_disp"]),
            surp_mean=float(data["surp_mean"]),
            surp_std=float(data["surp_std"]),
            tau_surp=float(data["tau_surp"]),
            calibrated_gamma=float(data["calibrated_gamma"]),
            alpha_arr=float(data.get("alpha_arr", 0.75)),
            surprise_kappa=float(data.get("surprise_kappa", 3.0)),
            n_transitions=int(data.get("n_transitions", 0)),
        )


def _pick_batch_key(batch: Mapping[str, Any], base: str) -> str | None:
    if f"{base}_level1" in batch:
        return f"{base}_level1"
    if base in batch:
        return base
    return None


@torch.no_grad()
def calibrate_suar_thresholds(
    model: nn.Module,
    dataloader_or_batches: Iterable[Mapping[str, Any]],
    *,
    alpha_arr: float = 0.75,
    surprise_kappa: float = 3.0,
    max_clips: int = 64,
    normalize_batch: Any = None,
    device: torch.device | str | None = None,
    predict_chunk_size: int = 512,
) -> SuarCalibration:
    """Calibrate arrival radius, E^(2)-filtered surprise threshold, and smooth-min gamma.

    Runs strictly in `.eval()` under `torch.no_grad()` and restores all submodule `.training`
    flags in a `finally` block so model weights and BatchNorm statistics remain untouched.
    """
    if int(max_clips) <= 0:
        raise ValueError(f"max_clips must be positive, got {max_clips}.")

    target_device = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    jepa1 = model.get_level(1)

    prev_training = [(m, m.training) for m in model.modules()]
    model.eval()
    disps: list[torch.Tensor] = []
    sq_disps: list[torch.Tensor] = []
    surprises: list[torch.Tensor] = []
    clips_seen = 0

    try:
        for raw_batch in dataloader_or_batches:
            if clips_seen >= int(max_clips):
                break
            batch = dict(raw_batch)
            if normalize_batch is not None:
                normalize_batch(batch)

            pix_key = _pick_batch_key(batch, "pixels")
            act_key = _pick_batch_key(batch, "action")
            if pix_key is None or act_key is None:
                raise KeyError(
                    "Calibration batch must contain 'pixels'/'action' or 'pixels_level1'/'action_level1'."
                )
            pro_key = _pick_batch_key(batch, "proprio")
            vm_key = _pick_batch_key(batch, "valid_mask")

            pixels = batch[pix_key]
            remaining = int(max_clips) - clips_seen
            take = min(int(pixels.size(0)), remaining)
            if take <= 0:
                break
            clips_seen += take

            pixels = pixels[:take].to(device=target_device)
            action = batch[act_key][:take].to(device=target_device)
            if action.ndim == 4:
                action = action.flatten(2)

            enc_info: dict[str, torch.Tensor] = {"pixels": pixels, "action": action}
            if pro_key is not None and batch[pro_key] is not None:
                enc_info["proprio"] = batch[pro_key][:take].to(device=target_device)

            B, T = pixels.shape[:2]
            if T < 2:
                continue

            if vm_key is not None and batch[vm_key] is not None:
                vm = batch[vm_key][:take].to(device=target_device, dtype=torch.bool)
                enc_info["valid_mask"] = vm
                trans_valid = vm[:, :-1] & vm[:, 1:]
            else:
                trans_valid = torch.ones((B, T - 1), device=target_device, dtype=torch.bool)

            if not bool(trans_valid.any().item()):
                continue

            l1_out = jepa1.encode(enc_info, key="pixels")
            z1 = l1_out["embed_0"]  # (B, T, D_1)
            act_emb = l1_out["action_0"][:, : T - 1]  # (B, T - 1, d_cond)
            y2 = encode_upper_state(model, 2, z1)  # (B, T, D_2)

            dy = y2[:, 1:] - y2[:, :-1]
            sq_step = dy.square().sum(dim=-1)[trans_valid]
            disp_step = sq_step.clamp_min(0.0).sqrt()

            # Match Stage B's 1-step rollout parity (T_ctx = 1, avoiding fixed-pos overflow)
            z1_valid = z1[:, :-1][trans_valid].unsqueeze(1)  # (N_val, 1, D_1)
            act_valid = act_emb[trans_valid].unsqueeze(1)  # (N_val, 1, d_cond)
            n_val = int(z1_valid.size(0))

            pred_chunks = []
            c_size = max(1, int(predict_chunk_size))
            for start in range(0, n_val, c_size):
                end = min(start + c_size, n_val)
                z_pred = jepa1.predict(z1_valid[start:end], act_valid[start:end])[:, 0, :]
                pred_chunks.append(z_pred)
            z1_pred = torch.cat(pred_chunks, dim=0)  # (N_val, D_1)

            y2_pred = encode_upper_state(model, 2, z1_pred)  # (N_val, D_2)
            y2_next = y2[:, 1:][trans_valid]
            e_t = torch.linalg.vector_norm(y2_next - y2_pred, dim=-1)

            disps.append(disp_step.detach().cpu().to(torch.float64))
            sq_disps.append(sq_step.detach().cpu().to(torch.float64))
            surprises.append(e_t.detach().cpu().to(torch.float64))
    finally:
        for mod, was_training in prev_training:
            mod.train(was_training)

    if not disps:
        raise ValueError(
            "calibrate_suar_thresholds collected 0 valid transitions from the provided data."
        )

    all_disp = torch.cat(disps, dim=0)
    all_sq = torch.cat(sq_disps, dim=0)
    all_surp = torch.cat(surprises, dim=0)

    median_disp = float(torch.median(all_disp).item())
    median_sq = float(torch.median(all_sq).item())
    surp_mean = float(all_surp.mean().item())
    surp_std = float(all_surp.std(unbiased=False).item())

    return SuarCalibration(
        eps_arr=float(alpha_arr) * median_disp,
        median_step_disp=median_disp,
        surp_mean=surp_mean,
        surp_std=surp_std,
        tau_surp=surp_mean + float(surprise_kappa) * surp_std,
        calibrated_gamma=max(1.0, 0.25 * median_sq),
        alpha_arr=float(alpha_arr),
        surprise_kappa=float(surprise_kappa),
        n_transitions=int(all_disp.numel()),
    )


class SuarLevelCostModel(nn.Module):
    """Per-level Costable wrapper over a single JEPA level with Suar cost & FLOP telemetry."""

    def __init__(self, hjepa: nn.Module, level: int) -> None:
        super().__init__()
        self.hjepa = hjepa
        self.level = int(level)
        self.model = hjepa.get_level(self.level)
        self.predictor_calls: int = 0
        self.estimated_flops: float = 0.0
        self._active_dt: float | None = None

    def set_active_dt(self, dt_val: float | None) -> None:
        self._active_dt = None if dt_val is None else float(dt_val)

    def reset_compute_counters(self) -> None:
        self.predictor_calls = 0
        self.estimated_flops = 0.0

    def get_latent_action_queue(self) -> torch.Tensor | None:
        if self.level == 2 and self._active_dt is not None:
            dt_queues = getattr(self.hjepa, "dt_action_queues", None)
            if dt_queues is not None:
                q = dt_queues.get_queue(self._active_dt)
                if q is not None:
                    return q
        return self.model.get_latent_action_queue()

    def _move_info_to_device(self, info_dict: dict, device: torch.device) -> dict:
        out = dict(info_dict)
        for k, v in list(out.items()):
            if torch.is_tensor(v) and v.device != device:
                out[k] = v.to(device)
        return out

    def rollout(self, info_dict: dict, action_candidates: torch.Tensor) -> dict:
        """Roll out `self.model.predictor` from `info_dict['embed_0']` over `action_candidates`."""
        if "embed_0" not in info_dict:
            raise KeyError("SuarLevelCostModel.rollout requires 'embed_0' in info_dict.")

        B, S, H_cand = action_candidates.shape[:3]
        with_grad = torch.is_grad_enabled()

        emb = info_dict["embed_0"]
        emb_seq = rearrange(emb, "b s t d -> (b s) t d").clone()

        act_flat = rearrange(action_candidates, "b s h a -> (b s) h a")
        act_emb = self.model.action_embed(act_flat)
        self.estimated_flops += estimate_module_flops(
            self.model.action_embed, B * S * H_cand, with_grad=with_grad
        )

        # Forward-compatible Gate 2 / Gate 3 hooks (inert in Gate 1 when absent on HJEPA)
        if self.level == 1 and "c_anchor" in info_dict:
            topdown_proj = getattr(self.hjepa, "topdown_proj", None)
            if topdown_proj is not None and info_dict["c_anchor"] is not None:
                c_in = info_dict["c_anchor"].reshape(B * S, -1, info_dict["c_anchor"].size(-1))[:, :1, :]
                td_cond = topdown_proj(c_in)
                topdown_age_emb = getattr(self.hjepa, "topdown_age_emb", None)
                if topdown_age_emb is not None and info_dict.get("anchor_elapsed") is not None:
                    base_age = info_dict["anchor_elapsed"].to(device=act_emb.device, dtype=torch.long)
                    base_age = base_age.reshape(B * S, -1)[:, :1]
                    step_offsets = torch.arange(H_cand, device=act_emb.device, dtype=torch.long).unsqueeze(0)
                    ages = (base_age + step_offsets).clamp(
                        min=0, max=int(topdown_age_emb.num_embeddings) - 1
                    )
                    td_cond = td_cond + topdown_age_emb(ages)
                act_emb = act_emb + td_cond

        if self.level == 2 and "dt_plan" in info_dict:
            duration_embed = getattr(self.hjepa, "duration_embed", None)
            if duration_embed is not None and info_dict["dt_plan"] is not None:
                dt_val = info_dict["dt_plan"]
                if torch.is_tensor(dt_val):
                    log_dt = dt_val.to(device=act_emb.device, dtype=act_emb.dtype).clamp_min(1.0).log()
                    if log_dt.ndim >= 2:
                        log_dt = log_dt.reshape(B * S, -1)
                else:
                    log_dt = torch.full(
                        (B * S, H_cand),
                        math.log(max(1.0, float(dt_val))),
                        device=act_emb.device,
                        dtype=act_emb.dtype,
                    )
                act_emb = act_emb + duration_embed(log_dt)

        pred_mod = getattr(self.model.predictor, "predictor", self.model.predictor)
        HS = (
            int(getattr(pred_mod, "max_seq_len", 32))
            if bool(getattr(pred_mod, "use_rope", False))
            else 1
        )

        for t in range(H_cand):
            ctx_len = min(t + 1, HS)
            emb_in = emb_seq[:, -ctx_len:]
            act_in = act_emb[:, t + 1 - ctx_len : t + 1]
            pred_next = self.model.predict(emb_in, act_in)[:, -1:]
            emb_seq = torch.cat([emb_seq, pred_next], dim=1)
            self.predictor_calls += 1
            self.estimated_flops += estimate_module_flops(
                self.model.predictor, B * S * ctx_len, with_grad=with_grad
            )

        out = dict(info_dict)
        out["predicted_embed_0"] = rearrange(emb_seq, "(b s) t d -> b s t d", b=B, s=S)
        return out

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        device = next(self.model.parameters()).device
        local_info = self._move_info_to_device(info_dict, device)
        rolled = self.rollout(local_info, action_candidates.to(device))

        if self.level == 1:
            pred_future = rolled["predicted_embed_0"][:, :, 1:, :]
            use_upper = bool(rolled.get("goal_embed_0_in_upper_space", True))
            if use_upper:
                pred_target = encode_upper_state(self.hjepa, 2, pred_future)
                self.estimated_flops += estimate_module_flops(
                    self.hjepa.get_level(2).encoder,
                    pred_future.size(0) * pred_future.size(1) * pred_future.size(2),
                    with_grad=torch.is_grad_enabled(),
                )
            else:
                pred_target = pred_future

            if bool(rolled.get("use_smooth_min", True)):
                cost, _ = compute_smooth_min_progress_cost(
                    pred_target,
                    rolled["goal_embed_0"],
                    gamma=rolled.get("smooth_min_gamma", None),
                )
                return cost

            mse_info = dict(rolled)
            mse_info["predicted_embed_0"] = torch.cat(
                [pred_target[:, :, :1, :].detach(), pred_target], dim=2
            )
            return self.model.criterion(mse_info)

        return self.model.criterion(rolled)


@dataclass
class SuarEnvState:
    """Mutable closed-loop state tracked per environment inside SuarSolver."""

    subgoal: torch.Tensor | None = None
    c_anchor: torch.Tensor | None = None
    elapsed: int = 0
    stall_count: int = 0
    d_best: float = float("inf")
    wake_l2: bool = True
    wake_reason: str = "init"
    last_pred_z1: torch.Tensor | None = None
    dt_plan: float = 3.0
    in_horizon_skip: bool = False
    last_e2_surprise: float = 0.0
    last_subgoal_dist: float = float("inf")


class SuarSolver:
    """Event-driven asynchronous two-level MPC solver (`Solver` protocol compatible)."""

    def __init__(
        self,
        level_solvers: Mapping[int, Any],
        hjepa: nn.Module,
        *,
        h_fixed: int = 2,
        h_cap: int = 12,
        dt_slider: float = 3.0,
        fallback_dt: float = 2.0,
        enable_trouble_fallback: bool = False,
        alpha_arr: float = 0.75,
        surprise_kappa: float = 3.0,
        k_stall: int = 2,
        delta_prog: float = 0.02,
        max_chunk_elapsed: int | str = 10,
        gamma_mode: str = "calibrated",
        every_step_replan: bool = False,
        default_eps_arr: float = 1.0,
        default_tau_surp: float = 1e6,
        default_gamma: float | None = None,
    ) -> None:
        if gamma_mode not in ("calibrated", "dim"):
            raise ValueError(f"Unsupported gamma_mode={gamma_mode!r}; expected 'calibrated' or 'dim'.")
        self.level_solvers = dict(level_solvers)
        self.hjepa = hjepa

        self.h_fixed = max(1, int(h_fixed))
        self.h_cap = max(1, int(h_cap))
        self.dt_slider = float(dt_slider)
        self.fallback_dt = float(fallback_dt)
        self.enable_trouble_fallback = bool(enable_trouble_fallback)

        self.alpha_arr = float(alpha_arr)
        self.surprise_kappa = float(surprise_kappa)
        self.k_stall = max(1, int(k_stall))
        self.delta_prog = float(delta_prog)
        self.max_chunk_elapsed_auto = isinstance(max_chunk_elapsed, str) and max_chunk_elapsed.lower() == "auto"
        self.max_chunk_elapsed = (
            max(1, math.ceil(float(dt_slider)))
            if self.max_chunk_elapsed_auto
            else max(1, int(max_chunk_elapsed))
        )
        self.gamma_mode = str(gamma_mode)
        self.every_step_replan = bool(every_step_replan)

        self.eps_arr = float(default_eps_arr)
        self.tau_surp = float(default_tau_surp)
        self.calibrated_gamma: float | None = (
            None if default_gamma is None else float(default_gamma)
        )
        self.calibration: SuarCalibration | None = None

        self._n_envs: int | None = None
        self._action_dim: int | None = None
        self._config: Any = None
        self._env_states: list[SuarEnvState] = []

    def set_calibration(self, calibration: SuarCalibration) -> None:
        """Apply offline validation calibration thresholds to this solver."""
        self.calibration = calibration
        self.eps_arr = float(calibration.eps_arr)
        self.tau_surp = float(calibration.tau_surp)
        self.calibrated_gamma = float(calibration.calibrated_gamma)

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        """Configure child gradient solvers and initialize per-env closed-loop state."""
        self._n_envs = int(n_envs)
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        for level in sorted(self.level_solvers):
            level_cfg = getattr(config, f"level{level}")
            self.level_solvers[level].configure(
                action_space=action_space,
                n_envs=self._n_envs,
                config=level_cfg,
                level=level,
            )
        self.reset()

    def reset(self) -> None:
        """Reset all per-environment subgoals, anchors, stall counters, and wakeup flags."""
        count = int(self._n_envs or 0)
        self._env_states = [SuarEnvState(dt_plan=self.dt_slider) for _ in range(count)]

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        if self._action_dim is None or self._config is None:
            return 0
        return self._action_dim * int(self._config.level1.action_block)

    @property
    def horizon(self) -> int:
        return self.h_fixed

    @property
    def env_states(self) -> list[SuarEnvState]:
        return self._env_states

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    def _model_device(self) -> torch.device:
        return next(self.hjepa.parameters()).device

    def _resolve_smooth_min_gamma(self, target_dim: int) -> float:
        if self.gamma_mode == "calibrated" and self.calibrated_gamma is not None:
            return max(1e-6, float(self.calibrated_gamma))
        return max(1e-6, 0.25 * float(target_dim))

    @torch.no_grad()
    def _encode_obs_and_goal(
        self, info_dict: dict
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if "pixels" not in info_dict or "goal" not in info_dict:
            raise KeyError("SuarSolver requires both 'pixels' and 'goal' in info_dict.")

        device = self._model_device()
        obs_pix = _extract_latest_visual(info_dict["pixels"], device=device)
        goal_pix = _extract_latest_visual(info_dict["goal"], device=device)
        obs_pro = _extract_latest_proprio(info_dict.get("proprio"), device=device)
        goal_pro = _extract_latest_proprio(info_dict.get("goal_proprio"), device=device)

        obs_emb = self.hjepa.encode_pointwise_all_levels(obs_pix, proprio=obs_pro)
        goal_emb = self.hjepa.encode_pointwise_all_levels(goal_pix, proprio=goal_pro)
        return (
            obs_emb[1].detach().clone(),
            obs_emb[2].detach().clone(),
            goal_emb[1].detach().clone(),
            goal_emb[2].detach().clone(),
        )

    def _select_dt_for_reason(self, wake_reason: str) -> float:
        tokens = set(wake_reason.split("+")) if wake_reason else set()
        if self.enable_trouble_fallback and bool(tokens & {"stall", "surprise", "timeout"}):
            return self.fallback_dt
        return self.dt_slider

    def _horizon_l2(self, t_rem_ticks: int, dt_plan: float) -> int:
        return min(self.h_cap, max(1, math.ceil(float(t_rem_ticks) / max(1e-6, float(dt_plan)))))

    def _evaluate_flares(
        self,
        *,
        y2_obs: torch.Tensor,
        t_rem_ticks: int,
    ) -> None:
        """Stage C: Check arrival, E^(2)-filtered physics surprise, stall, timeout, and skip."""
        for i, st in enumerate(self._env_states):
            if st.in_horizon_skip or st.subgoal is None:
                continue

            st.elapsed += 1
            d_cur = float(torch.linalg.vector_norm(y2_obs[i] - st.subgoal).item())
            st.last_subgoal_dist = d_cur

            if st.last_pred_z1 is not None:
                with torch.no_grad():
                    y2_pred_i = encode_upper_state(
                        self.hjepa, 2, st.last_pred_z1.unsqueeze(0)
                    ).squeeze(0)
                e_surp = float(torch.linalg.vector_norm(y2_obs[i] - y2_pred_i).item())
            else:
                e_surp = 0.0
            st.last_e2_surprise = e_surp

            if d_cur < (1.0 - self.delta_prog) * st.d_best:
                st.d_best = d_cur
                st.stall_count = 0
            else:
                st.stall_count += 1

            triggers: list[str] = []
            if self.every_step_replan:
                triggers.append("every_step")
            else:
                if d_cur <= self.eps_arr:
                    triggers.append("arrival")
                if e_surp > self.tau_surp:
                    triggers.append("surprise")
                if st.stall_count >= self.k_stall:
                    triggers.append("stall")
                max_elapsed_eff = (
                    max(1, math.ceil(float(st.dt_plan)))
                    if self.max_chunk_elapsed_auto
                    else self.max_chunk_elapsed
                )
                if st.elapsed >= max_elapsed_eff:
                    triggers.append("timeout")

            if triggers:
                st.wake_l2 = True
                st.wake_reason = "+".join(triggers)

            dt_eff = self._select_dt_for_reason(st.wake_reason) if st.wake_l2 else st.dt_plan
            if self._horizon_l2(t_rem_ticks, dt_eff) <= 1:
                st.in_horizon_skip = True
                st.wake_l2 = False
                st.wake_reason = "horizon_skip"
                st.subgoal = None

    def _run_l2_navigator(
        self,
        *,
        y2_obs: torch.Tensor,
        y2_goal: torch.Tensor,
        steps: int,
        eval_budget: int | None,
        t_rem_ticks: int,
        device: torch.device,
    ) -> None:
        """Stage A: Run conditional Level-2 GD only for waking envs not in horizon skip."""
        groups: dict[tuple[int, float], list[int]] = defaultdict(list)
        for i, st in enumerate(self._env_states):
            if st.in_horizon_skip or not st.wake_l2:
                continue
            dt_plan = self._select_dt_for_reason(st.wake_reason)
            h2 = self._horizon_l2(t_rem_ticks, dt_plan)
            if h2 <= 1:
                st.in_horizon_skip = True
                st.wake_l2 = False
                st.wake_reason = "horizon_skip"
                st.subgoal = None
                continue
            groups[(h2, dt_plan)].append(i)

        if not groups:
            return

        solver2 = self.level_solvers[2]
        prev_n_envs = solver2._n_envs
        try:
            for (h2, dt_plan), grp_indices in groups.items():
                idx_t = torch.as_tensor(grp_indices, device=device, dtype=torch.long)
                l2_info = {
                    "embed_0": y2_obs.index_select(0, idx_t).unsqueeze(1),
                    "goal_embed_0": y2_goal.index_select(0, idx_t).unsqueeze(1),
                    "dt_plan": float(dt_plan),
                }
                if hasattr(solver2.model, "reset_compute_counters"):
                    solver2.model.reset_compute_counters()
                if hasattr(solver2.model, "set_active_dt"):
                    solver2.model.set_active_dt(float(dt_plan))
                solver2._n_envs = len(grp_indices)
                res2 = solver2.solve(
                    info_dict=l2_info,
                    planning_horizon=h2,
                    steps_taken=steps,
                    eval_budget=eval_budget,
                )

                pred_l2 = _to_normal_tensor(res2["predictions"]["predicted_embed_0"], device=device)
                if getattr(solver2, "solve_records", None):
                    rec = solver2.solve_records[-1]
                    rec["hit_max_iters"] = [int(it >= solver2.n_steps) for it in rec["n_iters"]]
                    rec["predictor_calls"] = int(getattr(solver2.model, "predictor_calls", 0))
                    rec["estimated_tflops"] = float(
                        getattr(solver2.model, "estimated_flops", 0.0) / 1e12
                    )
                    rec["wake_reason"] = str(self._env_states[grp_indices[0]].wake_reason)
                    rec["wake_reasons"] = [
                        str(self._env_states[idx].wake_reason) for idx in grp_indices
                    ]
                    rec["dt_plan"] = float(dt_plan)
                    rec["env_indices"] = list(grp_indices)

                for j, env_i in enumerate(grp_indices):
                    st = self._env_states[env_i]
                    st.subgoal = _to_normal_tensor(pred_l2[j, 1], device=device)
                    obs_i = y2_obs[env_i].detach()
                    st.c_anchor = F.rms_norm(obs_i, (obs_i.size(-1),)).clone()
                    st.dt_plan = float(dt_plan)
                    st.elapsed = 0
                    st.stall_count = 0
                    st.d_best = float(torch.linalg.vector_norm(obs_i - st.subgoal).item())
                    st.last_subgoal_dist = st.d_best
                    st.wake_l2 = False
        finally:
            if hasattr(solver2.model, "set_active_dt"):
                solver2.model.set_active_dt(None)
            solver2._n_envs = prev_n_envs

    def _run_l1_driver(
        self,
        *,
        z1_obs: torch.Tensor,
        y2_obs: torch.Tensor,
        z1_goal: torch.Tensor,
        y2_goal: torch.Tensor,
        steps: int,
        eval_budget: int | None,
        t_rem_ticks: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Stage B: Run fixed-horizon Level-1 Progress Driver every tick across all envs."""
        h1 = min(self.h_fixed, t_rem_ticks)
        horizon_one_space = str(
            getattr(self._config.level2, "horizon_one_goal_cost_space", "upper")
        )

        groups: dict[bool, list[int]] = defaultdict(list)
        targets: list[torch.Tensor] = []
        for i, st in enumerate(self._env_states):
            if st.in_horizon_skip:
                use_upper = horizon_one_space == "upper"
                target_i = y2_goal[i] if use_upper else z1_goal[i]
            else:
                use_upper = True
                target_i = st.subgoal
            groups[use_upper].append(i)
            targets.append(target_i)

        solver1 = self.level_solvers[1]
        prev_n_envs = solver1._n_envs
        full_actions: torch.Tensor | None = None
        has_topdown = getattr(self.hjepa, "topdown_proj", None) is not None
        has_topdown_age = has_topdown and (
            getattr(self.hjepa, "topdown_age_emb", None) is not None
        )

        try:
            for use_upper, grp_indices in groups.items():
                idx_t = torch.as_tensor(grp_indices, device=device, dtype=torch.long)
                goal_batch = torch.stack([targets[idx] for idx in grp_indices], dim=0).unsqueeze(1)
                gamma = self._resolve_smooth_min_gamma(int(goal_batch.size(-1)))
                l1_info: dict[str, Any] = {
                    "embed_0": z1_obs.index_select(0, idx_t).unsqueeze(1),
                    "goal_embed_0": goal_batch,
                    "goal_embed_0_in_upper_space": bool(use_upper),
                    "use_smooth_min": True,
                    "smooth_min_gamma": float(gamma),
                }
                if has_topdown:
                    anchors = [self._env_states[idx].c_anchor for idx in grp_indices]
                    if all(a is not None for a in anchors):
                        l1_info["c_anchor"] = torch.stack(anchors, dim=0).unsqueeze(1)
                        if has_topdown_age:
                            l1_info["anchor_elapsed"] = torch.tensor(
                                [[self._env_states[idx].elapsed] for idx in grp_indices],
                                device=device,
                                dtype=torch.long,
                            )

                if hasattr(solver1.model, "reset_compute_counters"):
                    solver1.model.reset_compute_counters()
                solver1._n_envs = len(grp_indices)
                res1 = solver1.solve(
                    info_dict=l1_info,
                    planning_horizon=h1,
                    steps_taken=steps,
                    eval_budget=eval_budget,
                )

                act_grp = _to_normal_tensor(res1["actions"])
                if full_actions is None:
                    full_actions = act_grp.new_empty(
                        (self._n_envs, *act_grp.shape[1:])
                    )
                full_actions[grp_indices] = act_grp

                pred_l1 = _to_normal_tensor(res1["predictions"]["predicted_embed_0"], device=device)
                for j, env_i in enumerate(grp_indices):
                    self._env_states[env_i].last_pred_z1 = _to_normal_tensor(
                        pred_l1[j, 1], device=device
                    )

                if getattr(solver1, "solve_records", None):
                    rec = solver1.solve_records[-1]
                    rec["hit_max_iters"] = [int(it >= solver1.n_steps) for it in rec["n_iters"]]
                    rec["predictor_calls"] = int(getattr(solver1.model, "predictor_calls", 0))
                    rec["estimated_tflops"] = float(
                        getattr(solver1.model, "estimated_flops", 0.0) / 1e12
                    )
                    rec["env_indices"] = list(grp_indices)
                    rec["goal_in_upper_space"] = bool(use_upper)
                    rec["subgoal_dist"] = [
                        float(self._env_states[idx].last_subgoal_dist) for idx in grp_indices
                    ]
                    rec["e2_surprise"] = [
                        float(self._env_states[idx].last_e2_surprise) for idx in grp_indices
                    ]
        finally:
            solver1._n_envs = prev_n_envs

        return full_actions

    def solve(
        self,
        info_dict: dict,
        init_action: torch.Tensor | None = None,
        steps_taken: int | None = None,
        eval_budget: int | None = None,
    ) -> dict:
        """Execute Stage C flares, Stage A conditional L2 planning, and Stage B fixed-H1 MPC."""
        del init_action
        steps = 0 if steps_taken is None else int(steps_taken)
        if steps == 0 or len(self._env_states) != self._n_envs:
            self.reset()

        action_block = int(self._config.level1.action_block)
        if eval_budget is not None:
            rem_raw = max(1, int(eval_budget) - steps)
            t_rem_ticks = max(1, math.ceil(rem_raw / max(1, action_block)))
        else:
            t_rem_ticks = max(self.h_fixed, self.h_cap * max(1, math.ceil(self.dt_slider)))

        device = self._model_device()
        z1_obs, y2_obs, z1_goal, y2_goal = self._encode_obs_and_goal(info_dict)

        if steps > 0:
            self._evaluate_flares(y2_obs=y2_obs, t_rem_ticks=t_rem_ticks)

        self._run_l2_navigator(
            y2_obs=y2_obs,
            y2_goal=y2_goal,
            steps=steps,
            eval_budget=eval_budget,
            t_rem_ticks=t_rem_ticks,
            device=device,
        )

        actions = self._run_l1_driver(
            z1_obs=z1_obs,
            y2_obs=y2_obs,
            z1_goal=z1_goal,
            y2_goal=y2_goal,
            steps=steps,
            eval_budget=eval_budget,
            t_rem_ticks=t_rem_ticks,
            device=device,
        )
        return {"actions": actions}


def build_suar_solver(cfg: Any, model: Any) -> SuarSolver:
    """Construct `SuarSolver` with per-level `SuarLevelCostModel` and Hydra child solvers."""
    level_solvers = {}
    for level in (1, 2):
        cost_model = SuarLevelCostModel(hjepa=model, level=level)
        level_solvers[level] = hydra.utils.instantiate(
            cfg.solver.solvers[f"level{level}"], model=cost_model
        )

    plan_cfg = cfg.get("suar_plan", None) or {}
    raw_max_el = plan_cfg.get("max_chunk_elapsed", 10)
    max_chunk_elapsed = (
        raw_max_el
        if isinstance(raw_max_el, str) and raw_max_el.lower() == "auto"
        else int(raw_max_el)
    )
    return SuarSolver(
        level_solvers=level_solvers,
        hjepa=model,
        h_fixed=int(plan_cfg.get("h_fixed", 2)),
        h_cap=int(plan_cfg.get("h_cap", 12)),
        dt_slider=float(plan_cfg.get("dt_slider", 3.0)),
        fallback_dt=float(plan_cfg.get("fallback_dt", 2.0)),
        enable_trouble_fallback=bool(plan_cfg.get("enable_trouble_fallback", False)),
        alpha_arr=float(plan_cfg.get("alpha_arr", 0.75)),
        surprise_kappa=float(plan_cfg.get("surprise_kappa", 3.0)),
        k_stall=int(plan_cfg.get("k_stall", 2)),
        delta_prog=float(plan_cfg.get("delta_prog", 0.02)),
        max_chunk_elapsed=max_chunk_elapsed,
        gamma_mode=str(plan_cfg.get("gamma_mode", "calibrated")),
        every_step_replan=bool(plan_cfg.get("every_step_replan", False)),
    )
