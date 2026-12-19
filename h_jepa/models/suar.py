"""Suar Gate 3 modules: log-duration embedding, variable-dt span sampler, and dt-bucketed action queues."""

from __future__ import annotations

from collections.abc import Sequence
import math

import torch
from torch import nn


class LogDurationEmbedding(nn.Module):
    """Sinusoidal Fourier features of log(dt) followed by a 2-layer SiLU MLP with zero-init output."""

    def __init__(
        self,
        emb_dim: int,
        num_freqs: int = 16,
        hidden_dim: int | None = None,
        min_freq: float = 1.0,
        max_freq: float = 100.0,
    ) -> None:
        super().__init__()
        self.emb_dim = int(emb_dim)
        self.num_freqs = int(num_freqs)
        if self.num_freqs <= 0:
            raise ValueError(f"num_freqs must be positive, got {num_freqs}.")
        h_dim = int(hidden_dim) if hidden_dim is not None else max(64, self.emb_dim)

        freqs = torch.exp(
            torch.linspace(math.log(float(min_freq)), math.log(float(max_freq)), self.num_freqs)
        )
        self.register_buffer("freqs", freqs, persistent=True)

        self.mlp = nn.Sequential(
            nn.Linear(2 * self.num_freqs, h_dim),
            nn.SiLU(),
            nn.Linear(h_dim, self.emb_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, log_dt: torch.Tensor) -> torch.Tensor:
        """Encode `log_dt` of shape `(...,)` into `(..., emb_dim)`."""
        x = log_dt.to(dtype=self.freqs.dtype).unsqueeze(-1) * self.freqs
        feats = torch.cat([x.sin(), x.cos()], dim=-1).to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(feats)


def _normalize_dt_weights(
    dt_min: int,
    dt_max: int,
    weights: Sequence[float] | None,
) -> torch.Tensor:
    n = int(dt_max) - int(dt_min) + 1
    if n <= 0:
        raise ValueError(f"Invalid span range [{dt_min}, {dt_max}].")
    if weights is None:
        return torch.full((n,), 1.0 / n, dtype=torch.float32)
    if len(weights) != n:
        raise ValueError(f"Expected {n} dt_weights for [{dt_min}, {dt_max}], got {len(weights)}.")
    w = torch.tensor([float(v) for v in weights], dtype=torch.float32)
    if (w < 0).any() or float(w.sum().item()) <= 0.0:
        raise ValueError(f"dt_weights must be non-negative with positive sum, got {weights}.")
    return w / w.sum()


@torch.no_grad()
def sample_variable_dt_spans(
    valid_mask: torch.Tensor,
    *,
    dt_min: int = 2,
    dt_max: int = 4,
    homo_prob: float = 0.5,
    dt_weights: Sequence[float] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample monotonic variable-dt Level-2 boundary spans inside valid right-padded clips.

    Follows Suar spec §2.3:
      - Always anchors `t_0 = 0` for rows with at least 1 valid frame.
      - Draws `homo_prob` fraction of clips with a single repeated `dt` and the rest
        with heterogeneous per-step `dt_k in [dt_min, dt_max]`.
      - Appends the final valid frame `valid_len - 1` when `dt_min <= tail <= dt_max`.

    Returns:
        `(b_mask, t_idx, chunk_mask, dt)` on `valid_mask.device`:
          - `b_mask`: bool `(B, T)` boundary indicator.
          - `t_idx`: long `(B, K_max)` boundary tick indices (padded entries hold 0).
          - `chunk_mask`: bool `(B, K_max)` validity mask for boundary tokens.
          - `dt`: long `(B, K_max - 1)` jump durations `t_{k+1} - t_k` (0 on padded transitions).
    """
    if valid_mask.ndim != 2:
        raise ValueError(f"Expected 2D valid_mask (B, T), got {tuple(valid_mask.shape)}.")
    dt_lo = int(dt_min)
    dt_hi = int(dt_max)
    if dt_lo < 1 or dt_hi < dt_lo:
        raise ValueError(f"Require 1 <= dt_min <= dt_max, got [{dt_lo}, {dt_hi}].")

    B, T = valid_mask.shape
    device = valid_mask.device
    k_max = max(2, 1 + max(0, T - 1) // dt_lo)

    probs = _normalize_dt_weights(dt_lo, dt_hi, dt_weights)  # CPU float32
    valid_lens = valid_mask.to(dtype=torch.bool).long().sum(dim=1).cpu().tolist()

    b_cpu = torch.zeros((B, T), dtype=torch.bool)
    t_idx_cpu = torch.zeros((B, k_max), dtype=torch.long)
    cm_cpu = torch.zeros((B, k_max), dtype=torch.bool)
    dt_cpu = torch.zeros((B, k_max - 1), dtype=torch.long)

    dt_choices = torch.arange(dt_lo, dt_hi + 1, dtype=torch.long)
    is_homo = torch.rand((B,), generator=generator) < float(homo_prob)
    homo_dts = dt_choices[torch.multinomial(probs, num_samples=B, replacement=True, generator=generator)]

    for i in range(B):
        vlen = int(valid_lens[i])
        if vlen <= 0:
            continue
        last_idx = vlen - 1
        pts = [0]
        cur = 0
        if bool(is_homo[i].item()):
            step_fixed = int(homo_dts[i].item())
            while cur + step_fixed < vlen and len(pts) < k_max:
                cur += step_fixed
                pts.append(cur)
        else:
            step_draws = dt_choices[
                torch.multinomial(probs, num_samples=k_max, replacement=True, generator=generator)
            ]
            for j in range(k_max):
                step = int(step_draws[j].item())
                if cur + step >= vlen or len(pts) >= k_max:
                    break
                cur += step
                pts.append(cur)

        # Tail handling: include clip endpoint if remaining span lies in [dt_min, dt_max]
        tail = last_idx - cur
        if dt_lo <= tail <= dt_hi and len(pts) < k_max:
            pts.append(last_idx)

        n_pts = len(pts)
        for k, t_val in enumerate(pts):
            b_cpu[i, t_val] = True
            t_idx_cpu[i, k] = t_val
            cm_cpu[i, k] = True
            if k > 0:
                dt_cpu[i, k - 1] = t_val - pts[k - 1]

    return (
        b_cpu.to(device=device),
        t_idx_cpu.to(device=device),
        cm_cpu.to(device=device),
        dt_cpu.to(device=device),
    )


class DtBucketedActionQueue(nn.Module):
    """Per-dt FIFO empirical macro-action ring buffer for matched-dt GD initialization & clipping."""

    def __init__(
        self,
        dt_min: int,
        dt_max: int,
        action_dim: int,
        capacity: int = 1000,
    ) -> None:
        super().__init__()
        self.dt_min = int(dt_min)
        self.dt_max = int(dt_max)
        self.action_dim = int(action_dim)
        self.capacity = max(1, int(capacity))
        if self.dt_min < 1 or self.dt_max < self.dt_min:
            raise ValueError(f"Invalid dt range [{dt_min}, {dt_max}].")

        for dt_val in range(self.dt_min, self.dt_max + 1):
            self.register_buffer(f"queue_{dt_val}", torch.zeros((self.capacity, self.action_dim)))
            self.register_buffer(f"ptr_{dt_val}", torch.zeros((), dtype=torch.long))
            self.register_buffer(f"count_{dt_val}", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def update(
        self,
        actions: torch.Tensor,
        dt: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> None:
        """Append valid `(B, L, D)` macro-actions into their corresponding integer `dt` bucket."""
        if not self.training:
            return
        if actions.ndim != 3 or dt.ndim != 2:
            raise ValueError(
                f"Expected actions (B, L, D) and dt (B, L), got {tuple(actions.shape)} and {tuple(dt.shape)}."
            )
        if valid_mask is None:
            vm = dt > 0
        else:
            vm = valid_mask.to(device=dt.device, dtype=torch.bool) & (dt > 0)

        for dt_val in range(self.dt_min, self.dt_max + 1):
            sel = vm & (dt == dt_val)
            if not bool(sel.any().item()):
                continue
            vals = actions[sel].detach().to(
                device=getattr(self, f"queue_{dt_val}").device,
                dtype=getattr(self, f"queue_{dt_val}").dtype,
            )
            n = int(vals.size(0))
            q = getattr(self, f"queue_{dt_val}")
            ptr_buf = getattr(self, f"ptr_{dt_val}")
            cnt_buf = getattr(self, f"count_{dt_val}")
            if n >= self.capacity:
                q.copy_(vals[-self.capacity :])
                ptr_buf.zero_()
                cnt_buf.fill_(self.capacity)
                continue
            ptr = int(ptr_buf.item())
            end = ptr + n
            if end <= self.capacity:
                q[ptr:end] = vals
            else:
                first = self.capacity - ptr
                q[ptr:] = vals[:first]
                q[: n - first] = vals[first:]
            ptr_buf.fill_(end % self.capacity)
            cnt_buf.fill_(min(self.capacity, int(cnt_buf.item()) + n))

    def get_queue(self, dt_val: int | float, min_samples: int = 8) -> torch.Tensor | None:
        """Return valid empirical samples for integer `round(dt_val)` (falling back to all non-empty buckets)."""
        rounded = int(round(float(dt_val)))
        rounded = max(self.dt_min, min(self.dt_max, rounded))
        cnt = int(getattr(self, f"count_{rounded}").item())
        if cnt >= int(min_samples):
            return getattr(self, f"queue_{rounded}")[:cnt]

        pooled = []
        for k in range(self.dt_min, self.dt_max + 1):
            ck = int(getattr(self, f"count_{k}").item())
            if ck > 0:
                pooled.append(getattr(self, f"queue_{k}")[:ck])
        if not pooled:
            return None
        return torch.cat(pooled, dim=0)
