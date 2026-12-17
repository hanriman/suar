"""Fast Offline 3-in-1 Latent X-Ray + GD Landscape Audit for H-JEPA / Suar checkpoints.

Evaluates a frozen world-model checkpoint on a held-out validation HDF5 dataset:
  1. Episode-disjoint closed-form RidgeCV state probing (R^2 & NMSE on pre_proj and post_proj).
  2. Multi-step open-loop rollout MSE & NMSE across horizons h = 1..20.
  3. Latent-to-spatial goal-distance monotonicity (Pearson r & Spearman rho across dt in {5,15,30,50,75}).
  4. GD planning-landscape audit (cost_gt vs GD_final, initial ||dC/da||, action cosine similarity,
     plus optional planning_compute.json hit_max_iters aggregation).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import h5py
import hdf5plugin  # noqa: F401
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
HJEPA_DIR = ROOT / "h_jepa"
for _p in (str(ROOT), str(HJEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if device_arg == "mps":
        if not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
            raise RuntimeError("MPS device requested but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    return torch.device(device_arg)


def _get_num_levels(model: torch.nn.Module) -> int:
    return int(getattr(model, "num_levels", 1))


def _get_level(model: torch.nn.Module, level: int) -> torch.nn.Module:
    return model.get_level(level) if hasattr(model, "get_level") else model


def _predictor_max_ctx(jepa: torch.nn.Module, default: int = 3) -> int:
    pred_mod = getattr(jepa.predictor, "predictor", jepa.predictor)
    if hasattr(pred_mod, "max_seq_len"):
        return int(pred_mod.max_seq_len)
    pos_emb = getattr(pred_mod, "pos_embedding", None)
    if pos_emb is not None:
        return int(pos_emb.size(1))
    return int(default)


def _normalize_pixels(pix_uint8: np.ndarray, device: torch.device) -> torch.Tensor:
    # (T, H, W, 3) uint8 -> (T, 3, H, W) ImageNet-normalized float32
    x = np.transpose(pix_uint8, (0, 3, 1, 2)).astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x).to(device)


def _normalize_col(arr: np.ndarray, col: str, normalizer: dict | None) -> np.ndarray:
    out = arr.astype(np.float32)
    if normalizer is None or "stats" not in normalizer or col not in normalizer["stats"]:
        return out
    st = normalizer["stats"][col]
    mean = np.asarray(st["mean"], dtype=np.float32)
    std = np.asarray(st["std"], dtype=np.float32)
    out = (out - mean) / np.where(std == 0, 1.0, std)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def _normalize_action(act: np.ndarray, normalizer: dict | None) -> np.ndarray:
    return _normalize_col(act, "action", normalizer)


@torch.no_grad()
def _encode_episode_features(
    model: torch.nn.Module,
    pixels_t: torch.Tensor,
    proprio_t: torch.Tensor | None = None,
    batch_size: int = 64,
) -> dict[int, dict[str, torch.Tensor]]:
    """Encode a single episode's Level-1 frames across all levels returning pre_proj and post_proj."""
    T = pixels_t.size(0)
    jepa1 = _get_level(model, 1)
    enc1 = jepa1.encoder
    pre1_list, post1_list, pix1_list, pro1_list = [], [], [], []
    is_fusion1 = hasattr(enc1, "pixel_encoder") and hasattr(enc1, "proprio_encoder")
    for s in range(0, T, batch_size):
        chunk = pixels_t[s : s + batch_size]
        if is_fusion1:
            if proprio_t is None:
                raise ValueError("FusionEncoder at level 1 requires proprio_t, but proprio was missing in HDF5.")
            p_chunk = proprio_t[s : s + batch_size]
            pix_emb = enc1.pixel_encoder(chunk, allow_cls_token=True)
            pro_emb = enc1.proprio_encoder(p_chunk, allow_cls_token=True)
            hid = torch.cat([pix_emb, pro_emb], dim=-1)
            proj = enc1.projector(hid)
            pix1_list.append(pix_emb.detach())
            pro1_list.append(pro_emb.detach())
        elif hasattr(enc1, "encoder") and hasattr(enc1, "projector"):
            raw = enc1.encoder(chunk, interpolate_pos_encoding=True)
            hid = raw.last_hidden_state[:, 0] if hasattr(raw, "last_hidden_state") else raw
            proj = enc1.projector(hid)
        else:
            proj = enc1(chunk)
            hid = proj
        pre1_list.append(hid.detach())
        post1_list.append(proj.detach())

    feats: dict[int, dict[str, torch.Tensor]] = {
        1: {
            "pre_proj": torch.cat(pre1_list, dim=0),
            "post_proj": torch.cat(post1_list, dim=0),
        }
    }
    prev_pixel = torch.cat(pix1_list, dim=0) if is_fusion1 else None
    prev_proprio = torch.cat(pro1_list, dim=0) if is_fusion1 else None
    num_levels = _get_num_levels(model)
    for lvl in range(2, num_levels + 1):
        jepa_l = _get_level(model, lvl)
        enc_l = jepa_l.encoder
        is_fusion_l = hasattr(enc_l, "pixel_encoder") and hasattr(enc_l, "proprio_encoder")
        if is_fusion_l:
            if prev_pixel is None or prev_proprio is None:
                raise ValueError(
                    f"FusionEncoder at level {lvl} requires pixel/proprio streams from level {lvl - 1}."
                )
            pix_emb = enc_l.pixel_encoder(prev_pixel, allow_cls_token=True)
            pro_emb = enc_l.proprio_encoder(prev_proprio, allow_cls_token=True)
            hid = torch.cat([pix_emb, pro_emb], dim=-1)
            proj = enc_l.projector(hid)
            prev_pixel = pix_emb.detach()
            prev_proprio = pro_emb.detach()
        elif hasattr(enc_l, "encoder") and hasattr(enc_l, "projector"):
            z_in = feats[lvl - 1]["post_proj"]
            hid = enc_l.encoder(z_in)
            proj = enc_l.projector(hid)
            prev_pixel = None
            prev_proprio = None
        else:
            z_in = feats[lvl - 1]["post_proj"]
            proj = enc_l(z_in)
            hid = proj
            prev_pixel = None
            prev_proprio = None
        feats[lvl] = {"pre_proj": hid.detach(), "post_proj": proj.detach()}
    return feats


def _ridge_probe(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, float]:
    """Episode-disjoint closed-form RidgeCV returning variance-weighted R^2, NMSE, and macro NMSE."""
    y_tr_2d = y_train if y_train.ndim == 2 else y_train[:, None]
    y_va_2d = y_val if y_val.ndim == 2 else y_val[:, None]
    tr_ok = np.isfinite(X_train).all(axis=1) & np.isfinite(y_tr_2d).all(axis=1)
    va_ok = np.isfinite(X_val).all(axis=1) & np.isfinite(y_va_2d).all(axis=1)
    X_tr, y_tr = X_train[tr_ok], y_train[tr_ok]
    X_va, y_va = X_val[va_ok], y_val[va_ok]
    if X_tr.shape[0] < 4 or X_va.shape[0] < 4:
        return {"r2": float("nan"), "nmse": float("nan"), "macro_nmse": float("nan")}
    alphas = np.logspace(-3, 4, 15)
    reg = RidgeCV(alphas=alphas)
    reg.fit(X_tr, y_tr)
    pred = reg.predict(X_va)
    y_v = y_va if y_va.ndim == 2 else y_va[:, None]
    p_v = pred if pred.ndim == 2 else pred[:, None]
    col_mse = np.mean((p_v - y_v) ** 2, axis=0)
    col_var = np.var(y_v, axis=0)
    # Per-column total variance avoids inflating the denominator with between-column mean offsets
    total_var = float(np.mean(col_var))
    mse = float(np.mean(col_mse))
    nmse = mse / max(total_var, 1e-8)
    r2 = 1.0 - nmse
    macro_nmse = float(np.mean(col_mse / np.maximum(col_var, 1e-8)))
    return {
        "r2": float(r2),
        "nmse": float(nmse),
        "macro_nmse": float(macro_nmse),
        "alpha": float(reg.alpha_),
    }


def _compute_l1_topdown_adaln_seq(
    model: torch.nn.Module,
    z0_l1: torch.Tensor,
    a_emb_seq: torch.Tensor,
) -> torch.Tensor | None:
    """Optional Level 2->1 top-down AdaLN conditioning for rollout/GD audits."""
    return None


def _compute_rollout_metrics(
    model: torch.nn.Module,
    ep_z1: list[torch.Tensor],
    ep_a1_emb: list[torch.Tensor],
    max_horizon: int = 20,
) -> dict[str, Any]:
    """Multi-step open-loop Level-1 rollout MSE & NMSE for h = 1..max_horizon."""
    jepa1 = _get_level(model, 1)
    max_ctx = _predictor_max_ctx(jepa1, default=3)
    per_h_sq: dict[int, list[float]] = {h: [] for h in range(1, max_horizon + 1)}
    var_accum: list[np.ndarray] = []

    with torch.no_grad():
        for z_seq, a_emb in zip(ep_z1, ep_a1_emb):
            T = z_seq.size(0)
            if T < 3:
                continue
            var_accum.append(z_seq.detach().cpu().numpy())
            H = min(max_horizon, T - 1)
            a_win = a_emb[:H].unsqueeze(0)  # (1, H, d)
            cur = z_seq[:1].unsqueeze(0)  # (1, 1, d)
            cond_list: list[torch.Tensor] = []
            for h in range(1, H + 1):
                cond_step = a_win[:, h - 1 : h]
                cond_list.append(cond_step)
                cond_cat = torch.cat(cond_list, dim=1)
                ctx = min(cur.size(1), max_ctx)
                x_in = cur[:, -ctx:]
                c_in = cond_cat[:, -ctx:]
                pred_next = jepa1.predict(x_in, c_in)[:, -1:]  # (1, 1, d)
                cur = torch.cat([cur, pred_next], dim=1)
                mse_h = float(F.mse_loss(pred_next[0, 0], z_seq[h]).item())
                per_h_sq[h].append(mse_h)

    if not var_accum:
        return {"horizons": {}, "mean_nmse": float("nan")}
    all_z = np.concatenate(var_accum, axis=0)
    z_var = max(float(np.var(all_z)), 1e-8)

    horizons = {}
    nmses = []
    for h, vals in per_h_sq.items():
        if vals:
            mse = float(np.mean(vals))
            nmse = mse / z_var
            horizons[str(h)] = {"mse": mse, "nmse": nmse, "count": len(vals)}
            nmses.append(nmse)
    return {"horizons": horizons, "mean_nmse": float(np.mean(nmses)) if nmses else float("nan")}


def _compute_monotonicity(
    ep_feats: list[dict[int, dict[str, torch.Tensor]]],
    ep_states: list[np.ndarray],
    num_levels: int,
    frameskip: int = 5,
    raw_deltas: tuple[int, ...] = (5, 15, 30, 50, 75),
) -> dict[str, Any]:
    """Pearson r & Spearman rho between latent L2 distance and spatial state L2 distance."""
    results: dict[str, Any] = {}
    for lvl in range(1, num_levels + 1):
        lat_dists, spa_dists = [], []
        by_dt: dict[str, dict[str, float]] = {}
        for dt_raw in raw_deltas:
            dt_l1 = max(1, int(round(dt_raw / frameskip)))
            ld_dt, sd_dt = [], []
            for feats, st in zip(ep_feats, ep_states):
                z = feats[lvl]["post_proj"].detach().cpu().numpy()
                T = min(z.shape[0], st.shape[0])
                if T <= dt_l1:
                    continue
                ld = np.linalg.norm(z[dt_l1:T] - z[: T - dt_l1], axis=-1)
                sd = np.linalg.norm(st[dt_l1:T] - st[: T - dt_l1], axis=-1)
                ld_dt.append(ld)
                sd_dt.append(sd)
            if ld_dt:
                ld_all = np.concatenate(ld_dt)
                sd_all = np.concatenate(sd_dt)
                lat_dists.append(ld_all)
                spa_dists.append(sd_all)
                if np.std(ld_all) > 1e-8 and np.std(sd_all) > 1e-8:
                    r_val = float(pearsonr(ld_all, sd_all)[0])
                    rho_val = float(spearmanr(ld_all, sd_all)[0])
                else:
                    r_val, rho_val = float("nan"), float("nan")
                by_dt[str(dt_raw)] = {"pearson_r": r_val, "spearman_rho": rho_val, "n": int(ld_all.size)}

        if lat_dists:
            ld_cat = np.concatenate(lat_dists)
            sd_cat = np.concatenate(spa_dists)
            if np.std(ld_cat) > 1e-8 and np.std(sd_cat) > 1e-8:
                r_all = float(pearsonr(ld_cat, sd_cat)[0])
                rho_all = float(spearmanr(ld_cat, sd_cat)[0])
            else:
                r_all, rho_all = float("nan"), float("nan")
        else:
            r_all, rho_all = float("nan"), float("nan")
        results[f"level{lvl}"] = {"pearson_r": r_all, "spearman_rho": rho_all, "by_dt": by_dt}
    return results


def _gd_landscape_audit(
    model: torch.nn.Module,
    ep_z1: list[torch.Tensor],
    ep_a1_raw: list[torch.Tensor],
    *,
    horizon: int = 4,
    gd_steps: int = 30,
    lr: float = 0.1,
    max_samples: int = 8,
    planning_compute_path: Path | None = None,
) -> dict[str, Any]:
    """Compare true-action cost_gt vs AdamW GD_final, initial ||dC/da||, and cosine similarity."""
    jepa1 = _get_level(model, 1)
    max_ctx = _predictor_max_ctx(jepa1, default=3)
    cost_gt_list, gd_final_list, init_grad_norms, cos_sims = [], [], [], []

    def _rollout_cost(z0: torch.Tensor, goal: torch.Tensor, act_seq: torch.Tensor) -> torch.Tensor:
        # act_seq: (1, H, d_raw)
        a_emb = jepa1.action_embed(act_seq)
        c_adaln = _compute_l1_topdown_adaln_seq(model, z0, a_emb)
        cond_seq = a_emb if c_adaln is None else (a_emb + c_adaln)
        cur = z0.unsqueeze(0).unsqueeze(0)  # (1, 1, d)
        for t in range(act_seq.size(1)):
            ctx = min(cur.size(1), max_ctx)
            pred_next = jepa1.predict(cur[:, -ctx:], cond_seq[:, max(0, t + 1 - ctx) : t + 1])[:, -1:]
            cur = torch.cat([cur, pred_next], dim=1)
        return F.mse_loss(cur[0, -1], goal)

    sampled = 0
    with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):
        for z_seq, a_seq in zip(ep_z1, ep_a1_raw):
            if sampled >= max_samples:
                break
            if z_seq.size(0) <= horizon:
                continue
            z0 = z_seq[0].detach()
            goal = z_seq[horizon].detach()
            a_gt = a_seq[:horizon].detach().unsqueeze(0)  # (1, H, d_raw)

            with torch.no_grad():
                c_gt = float(_rollout_cost(z0, goal, a_gt).item())

            a_opt = torch.zeros_like(a_gt, requires_grad=True)
            opt = torch.optim.AdamW([a_opt], lr=lr)
            init_gn = 0.0
            final_c = c_gt
            for step in range(gd_steps):
                opt.zero_grad()
                c = _rollout_cost(z0, goal, a_opt)
                c.backward()
                if step == 0 and a_opt.grad is not None:
                    init_gn = float(a_opt.grad.norm().item())
                opt.step()

            with torch.no_grad():
                if gd_steps > 0:
                    final_c = float(_rollout_cost(z0, goal, a_opt).item())
                cos = float(
                    F.cosine_similarity(
                        a_opt.detach().reshape(1, -1), a_gt.reshape(1, -1), eps=1e-8
                    ).item()
                )
            cost_gt_list.append(c_gt)
            gd_final_list.append(final_c)
            init_grad_norms.append(init_gn)
            cos_sims.append(cos)
            sampled += 1

    out: dict[str, Any] = {
        "n_audited": sampled,
        "cost_gt_mean": float(np.mean(cost_gt_list)) if cost_gt_list else float("nan"),
        "gd_final_mean": float(np.mean(gd_final_list)) if gd_final_list else float("nan"),
        "init_grad_norm_mean": float(np.mean(init_grad_norms)) if init_grad_norms else float("nan"),
        "gt_planned_cosine_mean": float(np.mean(cos_sims)) if cos_sims else float("nan"),
    }

    if planning_compute_path is not None and planning_compute_path.is_file():
        records = json.loads(planning_compute_path.read_text())
        hits = [
            h
            for r in records
            for h in (r.get("hit_max_iters") or [])
        ]
        if hits:
            out["hit_max_iters_fraction"] = float(np.mean(hits))
        tflops = [float(r["estimated_tflops"]) for r in records if "estimated_tflops" in r]
        if tflops:
            out["mean_solve_tflops"] = float(np.mean(tflops))
            out["total_tflops"] = float(np.sum(tflops))
    return out


def _summarize_dt_list(dts: list[int]) -> dict[str, Any]:
    if not dts:
        return {
            "count": 0,
            "mean_dt": float("nan"),
            "dt1_fraction": float("nan"),
            "dt_2_to_5_fraction": float("nan"),
            "dt_ge_10_fraction": float("nan"),
            "max_dt": 0,
        }
    n = len(dts)
    return {
        "count": int(n),
        "mean_dt": float(np.mean(dts)),
        "dt1_fraction": float(sum(1 for d in dts if d == 1) / n),
        "dt_2_to_5_fraction": float(sum(1 for d in dts if 2 <= d <= 5) / n),
        "dt_ge_10_fraction": float(sum(1 for d in dts if d >= 10) / n),
        "max_dt": int(max(dts)),
    }


def _rank_auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Rank-based Mann-Whitney AUC = P(score_pos > score_neg) + 0.5 * P(tie).

    Used to test whether the Level-2 router score separates event regimes better than
    chance (AUC=0.5). Ties receive average ranks. Returns NaN if either side is empty.
    """
    pos = np.asarray(pos, dtype=np.float64).ravel()
    neg = np.asarray(neg, dtype=np.float64).ravel()
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(allv.size, dtype=np.float64)
    ranks[order] = np.arange(1, allv.size + 1, dtype=np.float64)
    sorted_vals = allv[order]
    i = 0
    while i < sorted_vals.size:
        j = i + 1
        while j < sorted_vals.size and sorted_vals[j] == sorted_vals[i]:
            j += 1
        if j - i > 1:
            avg = (i + 1 + j) / 2.0
            ranks[order[i:j]] = avg
        i = j
    r_pos = ranks[: pos.size].sum()
    return float((r_pos - pos.size * (pos.size + 1) / 2.0) / (pos.size * neg.size))


def _compute_motion_alignment(
    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]],
    *,
    pause_rel_thresh: float = 0.15,
    turn_cos_thresh: float = 0.7071067811865476,  # cos(45 deg)
) -> dict[str, Any]:
    """Break down Level-2 boundaries by ground-truth motion regime (moving/straight/turn/stop_start/pause).

    Uses a scale-invariant speed threshold (`pause_rel_thresh * median(positive_speed)`) so the
    diagnostic works identically across FourRoom, Push-T, and normalized or pixel coordinates.
    """
    pos_speeds: list[np.ndarray] = []
    for xy_win, _, _ in windows:
        if xy_win.shape[0] < 3 or xy_win.shape[-1] < 2:
            continue
        xy2 = xy_win[:, :2]
        pv = np.isfinite(xy2[:-1]).all(axis=-1) & np.isfinite(xy2[1:]).all(axis=-1)
        if not pv.any():
            continue
        sp = np.linalg.norm(np.diff(np.nan_to_num(xy2, nan=0.0), axis=0), axis=-1)
        pos = sp[pv & (sp > 1e-6)]
        if pos.size > 0:
            pos_speeds.append(pos)

    if not pos_speeds:
        return {
            "speed_pause_threshold": float("nan"),
            "moving_boundary_rate": float("nan"),
            "moving_frames": 0,
            "pause_boundary_rate": float("nan"),
            "pause_frames": 0,
            "straight_boundary_rate": float("nan"),
            "straight_frames": 0,
            "turn_boundary_rate": float("nan"),
            "turn_frames": 0,
            "stop_start_boundary_rate": float("nan"),
            "stop_start_frames": 0,
            "turn_over_straight_ratio": float("nan"),
            "stop_start_over_straight_ratio": float("nan"),
            "moving_over_pause_ratio": float("nan"),
            "speed_score_spearman": float("nan"),
            "turn_base_rate": float("nan"),
            "straight_base_rate": float("nan"),
            "moving_base_rate": float("nan"),
            "pause_base_rate": float("nan"),
            "turn_lift": float("nan"),
            "straight_lift": float("nan"),
            "stop_start_lift": float("nan"),
            "moving_lift": float("nan"),
            "pause_lift": float("nan"),
            "turn_over_straight_lift_ratio": float("nan"),
            "pause_over_moving_lift_ratio": float("nan"),
            "score_turn_vs_straight_auc": float("nan"),
            "score_pause_vs_moving_auc": float("nan"),
            "score_stop_start_vs_straight_auc": float("nan"),
            "turn_score_mean": float("nan"),
            "straight_score_mean": float("nan"),
            "pause_score_mean": float("nan"),
            "moving_score_mean": float("nan"),
            "turn_score_median": float("nan"),
            "straight_score_median": float("nan"),
            "pause_score_median": float("nan"),
            "moving_score_median": float("nan"),
            "moving_chunks": _summarize_dt_list([]),
            "pause_chunks": _summarize_dt_list([]),
        }

    median_speed = float(np.median(np.concatenate(pos_speeds)))
    pause_thresh = max(1e-6, float(pause_rel_thresh) * median_speed)

    mov_hits = mov_tot = 0
    pau_hits = pau_tot = 0
    str_hits = str_tot = 0
    trn_hits = trn_tot = 0
    ss_hits = ss_tot = 0
    moving_chunk_dts: list[int] = []
    pause_chunk_dts: list[int] = []
    corr_speeds: list[np.ndarray] = []
    corr_scores: list[np.ndarray] = []
    turn_scores: list[np.ndarray] = []
    straight_scores: list[np.ndarray] = []
    stop_start_scores: list[np.ndarray] = []
    moving_scores: list[np.ndarray] = []
    pause_scores: list[np.ndarray] = []

    for xy_win, b2_full, s2_full in windows:
        T_use = xy_win.shape[0]
        if T_use < 3 or xy_win.shape[-1] < 2:
            continue
        xy2 = xy_win[:, :2]
        pair_valid = np.isfinite(xy2[:-1]).all(axis=-1) & np.isfinite(xy2[1:]).all(axis=-1)
        vel = np.diff(np.nan_to_num(xy2, nan=0.0), axis=0)  # (T_use - 1, 2)
        speed = np.linalg.norm(vel, axis=-1)
        moving = pair_valid & (speed >= pause_thresh)
        paused = pair_valid & (speed < pause_thresh)

        b_step = b2_full[1:T_use].astype(bool)
        if moving.any():
            mov_hits += int(b_step[moving].sum())
            mov_tot += int(moving.sum())
        if paused.any():
            pau_hits += int(b_step[paused].sum())
            pau_tot += int(paused.sum())

        score_step: np.ndarray | None = None
        if pair_valid.any():
            score_step = (
                s2_full[1:T_use].astype(np.float64)
                if s2_full is not None
                else b_step.astype(np.float64)
            )
            fin = pair_valid & np.isfinite(score_step)
            if fin.any():
                corr_speeds.append(speed[fin].astype(np.float64))
                corr_scores.append(score_step[fin])
                if s2_full is not None:
                    mv = moving & fin
                    if mv.any():
                        moving_scores.append(score_step[mv])
                    pv_match = paused & fin
                    if pv_match.any():
                        pause_scores.append(score_step[pv_match])

        if T_use >= 4:
            p2 = pair_valid[:-1] & pair_valid[1:]
            both_mov = p2 & moving[:-1] & moving[1:]
            stop_start = p2 & (moving[:-1] != moving[1:])
            denom = np.maximum(speed[:-1] * speed[1:], 1e-8)
            cos_theta = np.sum(vel[:-1] * vel[1:], axis=-1) / denom
            turn = both_mov & (cos_theta < float(turn_cos_thresh))
            straight = both_mov & (cos_theta >= float(turn_cos_thresh))

            b_step2 = b_step[1:]
            if straight.any():
                str_hits += int(b_step2[straight].sum())
                str_tot += int(straight.sum())
            if turn.any():
                trn_hits += int(b_step2[turn].sum())
                trn_tot += int(turn.sum())
            if stop_start.any():
                ss_hits += int(b_step2[stop_start].sum())
                ss_tot += int(stop_start.sum())

            if s2_full is not None and score_step is not None:
                score_step2 = score_step[1:]
                fin2 = p2 & np.isfinite(score_step2)
                if (turn & fin2).any():
                    turn_scores.append(score_step2[turn & fin2])
                if (straight & fin2).any():
                    straight_scores.append(score_step2[straight & fin2])
                if (stop_start & fin2).any():
                    stop_start_scores.append(score_step2[stop_start & fin2])

        # Per-chunk dt breakdown separated by moving vs paused chunks
        b_idx = np.flatnonzero(b2_full[:T_use].astype(bool))
        for k in range(len(b_idx) - 1):
            t0, t1 = int(b_idx[k]), int(b_idx[k + 1])
            dt = t1 - t0
            if dt <= 0:
                continue
            seg_valid = pair_valid[t0:t1]
            if not seg_valid.any():
                continue
            mov_frac = float(moving[t0:t1][seg_valid].mean())
            if mov_frac >= 0.5:
                moving_chunk_dts.append(dt)
            else:
                pause_chunk_dts.append(dt)

    f_mov = float(mov_hits / mov_tot) if mov_tot > 0 else float("nan")
    f_pau = float(pau_hits / pau_tot) if pau_tot > 0 else float("nan")
    f_str = float(str_hits / str_tot) if str_tot > 0 else float("nan")
    f_trn = float(trn_hits / trn_tot) if trn_tot > 0 else float("nan")
    f_ss = float(ss_hits / ss_tot) if ss_tot > 0 else float("nan")

    turn_over_str = (
        float(f_trn / f_str)
        if (np.isfinite(f_trn) and np.isfinite(f_str) and f_str > 1e-8)
        else float("nan")
    )
    ss_over_str = (
        float(f_ss / f_str)
        if (np.isfinite(f_ss) and np.isfinite(f_str) and f_str > 1e-8)
        else float("nan")
    )
    mov_over_pau = (
        float(f_mov / f_pau)
        if (np.isfinite(f_mov) and np.isfinite(f_pau) and f_pau > 1e-8)
        else float("nan")
    )

    sp_rho = float("nan")
    if corr_speeds:
        sp_cat = np.concatenate(corr_speeds)
        sc_cat = np.concatenate(corr_scores)
        if sp_cat.size >= 4 and np.std(sp_cat) > 1e-8 and np.std(sc_cat) > 1e-8:
            sp_rho = float(spearmanr(sp_cat, sc_cat)[0])

    def _safe_div(num: float, den: float) -> float:
        return (
            float(num / den)
            if (np.isfinite(num) and np.isfinite(den) and abs(den) > 1e-8)
            else float("nan")
        )

    def _cat_stats(chunks: list[np.ndarray]) -> tuple[np.ndarray, float, float]:
        if not chunks:
            return np.empty(0, dtype=np.float64), float("nan"), float("nan")
        arr = np.concatenate(chunks)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            return arr, float("nan"), float("nan")
        return arr, float(np.mean(arr)), float(np.median(arr))

    trn_str_tot = trn_tot + str_tot
    mov_pau_tot = mov_tot + pau_tot
    trn_str_ss_tot = trn_tot + str_tot + ss_tot
    turn_base = float(trn_tot / trn_str_tot) if trn_str_tot > 0 else float("nan")
    straight_base = float(str_tot / trn_str_tot) if trn_str_tot > 0 else float("nan")
    moving_base = float(mov_tot / mov_pau_tot) if mov_pau_tot > 0 else float("nan")
    pause_base = float(pau_tot / mov_pau_tot) if mov_pau_tot > 0 else float("nan")

    f_ts_overall = float((trn_hits + str_hits) / trn_str_tot) if trn_str_tot > 0 else float("nan")
    f_tss_overall = float((trn_hits + str_hits + ss_hits) / trn_str_ss_tot) if trn_str_ss_tot > 0 else float("nan")
    f_mp_overall = float((mov_hits + pau_hits) / mov_pau_tot) if mov_pau_tot > 0 else float("nan")

    # True Bayes lift = P(boundary | regime) / P(boundary) = P(regime | boundary) / P(regime).
    # Equals 1.0 for a regime-blind random router regardless of class imbalance.
    turn_lift = _safe_div(f_trn, f_ts_overall)
    straight_lift = _safe_div(f_str, f_ts_overall)
    stop_start_lift = _safe_div(f_ss, f_tss_overall)
    moving_lift = _safe_div(f_mov, f_mp_overall)
    pause_lift = _safe_div(f_pau, f_mp_overall)

    trn_sc, trn_sc_mean, trn_sc_med = _cat_stats(turn_scores)
    str_sc, str_sc_mean, str_sc_med = _cat_stats(straight_scores)
    ss_sc, _, _ = _cat_stats(stop_start_scores)
    mov_sc, mov_sc_mean, mov_sc_med = _cat_stats(moving_scores)
    pau_sc, pau_sc_mean, pau_sc_med = _cat_stats(pause_scores)

    return {
        "speed_pause_threshold": float(pause_thresh),
        "moving_boundary_rate": f_mov,
        "moving_frames": int(mov_tot),
        "pause_boundary_rate": f_pau,
        "pause_frames": int(pau_tot),
        "straight_boundary_rate": f_str,
        "straight_frames": int(str_tot),
        "turn_boundary_rate": f_trn,
        "turn_frames": int(trn_tot),
        "stop_start_boundary_rate": f_ss,
        "stop_start_frames": int(ss_tot),
        "turn_over_straight_ratio": turn_over_str,
        "stop_start_over_straight_ratio": ss_over_str,
        "moving_over_pause_ratio": mov_over_pau,
        "speed_score_spearman": sp_rho,
        "turn_base_rate": turn_base,
        "straight_base_rate": straight_base,
        "moving_base_rate": moving_base,
        "pause_base_rate": pause_base,
        "turn_lift": turn_lift,
        "straight_lift": straight_lift,
        "stop_start_lift": stop_start_lift,
        "moving_lift": moving_lift,
        "pause_lift": pause_lift,
        "turn_over_straight_lift_ratio": _safe_div(turn_lift, straight_lift),
        "pause_over_moving_lift_ratio": _safe_div(pause_lift, moving_lift),
        "score_turn_vs_straight_auc": _rank_auc(trn_sc, str_sc),
        "score_pause_vs_moving_auc": _rank_auc(pau_sc, mov_sc),
        "score_stop_start_vs_straight_auc": _rank_auc(ss_sc, str_sc),
        "turn_score_mean": trn_sc_mean,
        "straight_score_mean": str_sc_mean,
        "pause_score_mean": pau_sc_mean,
        "moving_score_mean": mov_sc_mean,
        "turn_score_median": trn_sc_med,
        "straight_score_median": str_sc_med,
        "pause_score_median": pau_sc_med,
        "moving_score_median": mov_sc_med,
        "moving_chunks": _summarize_dt_list(moving_chunk_dts),
        "pause_chunks": _summarize_dt_list(pause_chunk_dts),
    }


def run_probe_latents(
    ckpt_path: Path,
    h5_path: Path,
    *,
    device: str = "auto",
    frameskip: int = 5,
    max_episodes: int = 40,
    max_horizon: int = 20,
    gd_steps: int = 30,
    planning_compute_path: Path | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    dev = _resolve_device(device)
    model = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = model.to(dev).eval()

    normalizer = getattr(model, "normalizer_artifact", None)
    norm_file = ckpt_path.parent / "normalizer.pt"
    if normalizer is None and norm_file.is_file():
        normalizer = torch.load(norm_file, map_location="cpu", weights_only=False)

    # Preload non-pixel columns once for speed
    ep_pixels: list[torch.Tensor] = []
    ep_proprios: list[torch.Tensor] = []
    ep_actions_raw: list[torch.Tensor] = []
    ep_actions_emb: list[torch.Tensor] = []
    ep_states: list[np.ndarray] = []
    ep_distractors: list[np.ndarray] = []
    ep_targets: dict[str, list[np.ndarray]] = {}
    ep_feats: list[dict[int, dict[str, torch.Tensor]]] = []

    num_levels = _get_num_levels(model)
    jepa1 = _get_level(model, 1)
    needs_proprio = hasattr(jepa1.encoder, "pixel_encoder") and hasattr(jepa1.encoder, "proprio_encoder")
    with h5py.File(h5_path, "r") as f:
        ep_lens = f["ep_len"][:]
        ep_offs = f["ep_offset"][:]
        actions_all = f["action"][:]
        proprio_all = f["proprio"][:] if "proprio" in f else None
        if proprio_all is None and "qpos" in f and "qvel" in f:
            proprio_all = np.concatenate([f["qpos"][:, 2:], f["qvel"][:]], axis=-1)
        obs_all = f["observation"][:] if "observation" in f else None
        state_all = f["state"][:] if "state" in f else (f["xy"][:] if "xy" in f else None)
        xy_all = f["xy"][:] if "xy" in f else None
        distractor0_xy_all = f["distractor0_xy"][:] if "distractor0_xy" in f else None
        min_distractor_dist_all = f["min_distractor_dist"][:] if "min_distractor_dist" in f else None
        block_ori_all = f["block_ori"][:] if "block_ori" in f else None
        pixels_dset = f["pixels"]

        n_eps = min(len(ep_lens), int(max_episodes))
        for ep in range(n_eps):
            length = int(ep_lens[ep])
            off = int(ep_offs[ep])
            n_l1 = length // frameskip
            if n_l1 < 4:
                continue
            # Per-frame indexed HDF5 read (avoids strided hyperslab trap)
            pix_np = np.stack(
                [pixels_dset[off + k * frameskip] for k in range(n_l1)], axis=0
            )
            pix_t = _normalize_pixels(pix_np, dev)
            pro_t = None
            if proprio_all is not None:
                pro_np = _normalize_col(
                    proprio_all[off : off + n_l1 * frameskip : frameskip], "proprio", normalizer
                )
                pro_t = torch.from_numpy(pro_np).to(dev)
                ep_proprios.append(pro_t)
            elif needs_proprio:
                raise ValueError(f"Checkpoint uses FusionEncoder, but 'proprio' column missing in {h5_path}.")
            act_slice = _normalize_action(actions_all[off : off + n_l1 * frameskip], normalizer)
            act_blocks = torch.from_numpy(act_slice.reshape(n_l1, -1)).to(dev)
            with torch.no_grad():
                a_emb = jepa1.action_embed(act_blocks.unsqueeze(0))[0].detach()
            feats = _encode_episode_features(model, pix_t, proprio_t=pro_t)

            ep_pixels.append(pix_t)
            ep_actions_raw.append(act_blocks)
            ep_actions_emb.append(a_emb)
            ep_feats.append(feats)

            obs_l1 = (
                obs_all[off : off + n_l1 * frameskip : frameskip].astype(np.float32)
                if obs_all is not None
                else None
            )
            if state_all is not None:
                st_l1 = state_all[off : off + n_l1 * frameskip : frameskip].astype(np.float32)
                ep_states.append(st_l1)
                ep_targets.setdefault("state", []).append(st_l1)
                if st_l1.shape[-1] >= 7:
                    ep_targets.setdefault("agent_xy", []).append(st_l1[:, 0:2])
                    ep_targets.setdefault("block_xy", []).append(st_l1[:, 2:4])
                    ep_targets.setdefault("agent_vel", []).append(st_l1[:, 5:7])
            elif obs_l1 is not None and obs_l1.shape[-1] >= 28:
                # OGBench Cube observation layout: effector_pos [12:15], block_pos [19:22], block_ori [22:28]
                eff_pos = obs_l1[:, 12:15]
                blk_pos = obs_l1[:, 19:22]
                ep_states.append(np.concatenate([eff_pos, blk_pos], axis=-1))
                ep_targets.setdefault("effector_pos", []).append(eff_pos)
                ep_targets.setdefault("block_pos", []).append(blk_pos)
                if block_ori_all is None:
                    ep_targets.setdefault("block_ori", []).append(obs_l1[:, 22:28])
            else:
                ep_states.append(np.zeros((n_l1, 2), dtype=np.float32))

            if xy_all is not None:
                xy_l1 = xy_all[off : off + n_l1 * frameskip : frameskip].astype(np.float32)
                ep_targets.setdefault("xy", []).append(xy_l1)

            if distractor0_xy_all is not None:
                d0_l1 = distractor0_xy_all[off : off + n_l1 * frameskip : frameskip].astype(np.float32)
                ep_distractors.append(d0_l1)
                ep_targets.setdefault("distractor0_xy", []).append(d0_l1)

            if min_distractor_dist_all is not None:
                md_l1 = min_distractor_dist_all[off : off + n_l1 * frameskip : frameskip].astype(np.float32)
                if md_l1.ndim == 1:
                    md_l1 = md_l1[:, None]
                ep_targets.setdefault("min_distractor_dist", []).append(md_l1)

            if block_ori_all is not None:
                bo_l1 = block_ori_all[off : off + n_l1 * frameskip : frameskip].astype(np.float32)
                if bo_l1.ndim == 1:
                    bo_l1 = bo_l1[:, None]
                ep_targets.setdefault("block_ori", []).append(bo_l1)

    # 1. Episode-disjoint RidgeCV probing
    n_used = len(ep_feats)
    split = max(1, n_used // 2)
    probes: dict[str, Any] = {}
    for lvl in range(1, num_levels + 1):
        probes[f"level{lvl}"] = {}
        for rep_kind in ("pre_proj", "post_proj"):
            X_tr = np.concatenate(
                [ep_feats[i][lvl][rep_kind].detach().cpu().numpy() for i in range(split)], axis=0
            )
            X_va = np.concatenate(
                [ep_feats[i][lvl][rep_kind].detach().cpu().numpy() for i in range(split, n_used)], axis=0
            ) if split < n_used else X_tr
            probes[f"level{lvl}"][rep_kind] = {}
            for col_name, ep_list in ep_targets.items():
                y_tr = np.concatenate(ep_list[:split], axis=0)
                y_va = np.concatenate(ep_list[split:], axis=0) if split < n_used else y_tr
                probes[f"level{lvl}"][rep_kind][col_name] = _ridge_probe(X_tr, y_tr, X_va, y_va)

    # 2. Multi-step open-loop rollout MSE & NMSE
    ep_z1 = [f[1]["post_proj"] for f in ep_feats]
    rollout = _compute_rollout_metrics(model, ep_z1, ep_actions_emb, max_horizon=max_horizon)

    # 3. Latent-to-spatial goal-distance monotonicity
    monotonicity = _compute_monotonicity(ep_feats, ep_states, num_levels, frameskip=frameskip)

    # 4. GD planning-landscape audit
    gd_audit = _gd_landscape_audit(
        model,
        ep_z1,
        ep_actions_raw,
        gd_steps=gd_steps,
        planning_compute_path=planning_compute_path,
    )

    report = {
        "checkpoint": str(ckpt_path),
        "dataset": str(h5_path),
        "device": str(dev),
        "num_levels": int(num_levels),
        "episodes_evaluated": int(n_used),
        "ridge_probes": probes,
        "open_loop_rollout": rollout,
        "goal_monotonicity": monotonicity,
        "gd_landscape_audit": gd_audit,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fast Offline 3-in-1 Latent X-Ray + GD Landscape Audit")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to *_object.ckpt world model")
    parser.add_argument("--h5", type=Path, required=True, help="Path to held-out validation .h5 file")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--frameskip", type=int, default=5)
    parser.add_argument("--max-episodes", type=int, default=40)
    parser.add_argument("--max-horizon", type=int, default=20)
    parser.add_argument("--gd-steps", type=int, default=30)
    parser.add_argument("--planning-compute", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None, help="Output JSON report path")
    args = parser.parse_args()

    report = run_probe_latents(
        ckpt_path=args.ckpt,
        h5_path=args.h5,
        device=args.device,
        frameskip=args.frameskip,
        max_episodes=args.max_episodes,
        max_horizon=args.max_horizon,
        gd_steps=args.gd_steps,
        planning_compute_path=args.planning_compute,
        out_path=args.out,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
