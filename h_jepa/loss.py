import torch
import torch.nn as nn
import torch.nn.functional as F


def init_module_weights(m, std=0.02):
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=std)
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class SIGReg(torch.nn.Module):
    """Sketch Isotropic Gaussian Regularizer with float32 safety, DDP broadcast,
    coalesced straight-through all-reduce, and valid-count-weighted masked support.
    """

    def __init__(self, knots=17, num_proj=1024, n_min=16):
        super().__init__()
        self.num_proj = int(num_proj)
        self.n_min = int(n_min)
        t = torch.linspace(0, 3, knots, dtype=torch.float32)
        dt = 3 / (knots - 1)
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        window = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t)
        self.register_buffer("phi", window)
        self.register_buffer("weights", weights * window)

    def _sample_projections(self, dim: int, device: torch.device) -> torch.Tensor:
        A = torch.randn(dim, self.num_proj, device=device, dtype=torch.float32)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.broadcast(A, src=0)
        return A / A.norm(p=2, dim=0).clamp_min(1e-12)

    def forward(
        self,
        proj: torch.Tensor,
        mask: torch.Tensor | None = None,
        n_min: int | None = None,
        proj_matrix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            proj: (T, B, D) when mask is None (baseline H-JEPA layout),
                  (N, D) for flat unmasked rows, or (..., D) matching mask shape.
            mask: Optional bool tensor of shape matching proj.shape[:-1]. When set,
                  computes flattened valid-count-weighted SIGReg over proj[mask].
            n_min: Minimum global valid rows required when mask is provided.
            proj_matrix: Optional (D, num_proj) unit projection matrix (for deterministic tests).
        """
        device_type = proj.device.type if proj.device.type in ("cuda", "cpu") else "cpu"
        min_rows = self.n_min if n_min is None else int(n_min)
        is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
        world_size = torch.distributed.get_world_size() if is_dist else 1

        with torch.amp.autocast(device_type=device_type, enabled=False):
            proj_f = proj.float()
            dim = proj_f.size(-1)
            A = (
                proj_matrix.to(device=proj_f.device, dtype=torch.float32)
                if proj_matrix is not None
                else self._sample_projections(dim, proj_f.device)
            )
            t = self.t.to(device=proj_f.device, dtype=torch.float32)
            phi = self.phi.to(device=proj_f.device, dtype=torch.float32)
            weights = self.weights.to(device=proj_f.device, dtype=torch.float32)

            if mask is not None:
                m = mask.to(device=proj_f.device, dtype=torch.bool)
                if proj_f.ndim == 3 and m.ndim == 2:
                    # Per-timestep masked Epps-Pulley over (B, T, D):
                    # Matches baseline (T, B, D) scaling (n_t <= B_global, never B_global * T)
                    # while keeping a single coalesced no_grad all_reduce and supporting uneven
                    # dynamic chunk lengths T across DDP ranks.
                    B, T, _ = proj_f.shape
                    M = A.size(1)
                    K = t.numel()
                    m_f = m.float()  # (B, T)
                    n_local_t = m_f.sum(dim=0)  # (T,)

                    x_t = (proj_f @ A).unsqueeze(-1) * t  # (B, T, M, K)
                    m_exp = m_f[:, :, None, None]
                    cos_sum_local = (x_t.cos() * m_exp).sum(dim=0)  # (T, M, K)
                    sin_sum_local = (x_t.sin() * m_exp).sum(dim=0)  # (T, M, K)

                    if is_dist:
                        with torch.no_grad():
                            t_max_tensor = torch.tensor([T], device=proj_f.device, dtype=torch.long)
                            torch.distributed.all_reduce(
                                t_max_tensor, op=torch.distributed.ReduceOp.MAX
                            )
                            T_max = int(t_max_tensor.item())
                        if T < T_max:
                            pad_t = T_max - T
                            n_local_t = F.pad(n_local_t, (0, pad_t))
                            zero_pad = proj_f.sum() * 0.0 + torch.zeros(
                                pad_t, M, K, device=proj_f.device, dtype=torch.float32
                            )
                            cos_sum_local = torch.cat([cos_sum_local, zero_pad], dim=0)
                            sin_sum_local = torch.cat([sin_sum_local, zero_pad], dim=0)
                        with torch.no_grad():
                            packed = torch.cat(
                                [
                                    torch.tensor([float(B)], device=proj_f.device, dtype=torch.float32),
                                    n_local_t.detach(),
                                    cos_sum_local.detach().reshape(-1),
                                    sin_sum_local.detach().reshape(-1),
                                ]
                            )
                            torch.distributed.all_reduce(packed)
                            b_global = float(packed[0].item())
                            n_global_t = packed[1 : 1 + T_max]
                            num_ecf = T_max * M * K
                            cos_sum_global = packed[1 + T_max : 1 + T_max + num_ecf].view(T_max, M, K)
                            sin_sum_global = packed[1 + T_max + num_ecf :].view(T_max, M, K)
                    else:
                        b_global = float(B)
                        n_global_t = n_local_t.detach()
                        cos_sum_global = cos_sum_local.detach()
                        sin_sum_global = sin_sum_local.detach()

                    active = n_global_t >= float(min_rows)
                    tail = (n_global_t > 0.0) & (~active)
                    bin_losses = []
                    bin_weights = []

                    if bool(active.any().item()):
                        n_act = n_global_t[active]  # (T_act,)
                        inv_n = (float(world_size) / n_act).view(-1, 1, 1)
                        cos_diff = cos_sum_local[active] * inv_n
                        sin_diff = sin_sum_local[active] * inv_n
                        cos_glob = cos_sum_global[active] / n_act.view(-1, 1, 1)
                        sin_glob = sin_sum_global[active] / n_act.view(-1, 1, 1)
                        cos_act = cos_diff + (cos_glob - cos_diff.detach())
                        sin_act = sin_diff + (sin_glob - sin_diff.detach())
                        err_act = (cos_act - phi).square() + sin_act.square()
                        stat_act = (err_act @ weights) * n_act.view(-1, 1)  # (T_act, M)
                        bin_losses.append(stat_act.mean(dim=-1))  # (T_act,)
                        bin_weights.append(n_act)  # (T_act,)

                    if bool(tail.any().item()):
                        n_tail_global = float(n_global_t[tail].sum().item())
                        if n_tail_global >= float(min_rows):
                            scale_tail = float(world_size) / n_tail_global
                            cos_t_diff = cos_sum_local[tail].sum(dim=0) * scale_tail
                            sin_t_diff = sin_sum_local[tail].sum(dim=0) * scale_tail
                            cos_t_glob = cos_sum_global[tail].sum(dim=0) / n_tail_global
                            sin_t_glob = sin_sum_global[tail].sum(dim=0) / n_tail_global
                            cos_tail = cos_t_diff + (cos_t_glob - cos_t_diff.detach())
                            sin_tail = sin_t_diff + (sin_t_glob - sin_t_diff.detach())
                            err_tail = (cos_tail - phi).square() + sin_tail.square()
                            # Cap tail bin multiplier at B_global so scale never inflates with T
                            tail_mult = min(n_tail_global, b_global)
                            stat_tail = (err_tail @ weights) * tail_mult
                            bin_losses.append(stat_tail.mean().unsqueeze(0))
                            bin_weights.append(n_global_t.new_tensor([tail_mult]))

                    if not bin_losses:
                        return proj_f.sum() * 0.0
                    all_losses = torch.cat(bin_losses, dim=0)
                    all_weights = torch.cat(bin_weights, dim=0)
                    return (all_losses * all_weights).sum() / all_weights.sum().clamp_min(1.0)

                valid_proj = proj_f[m]  # (n_local, D)
                n_local = int(valid_proj.size(0))
                if n_local > 0:
                    x_t = (valid_proj @ A).unsqueeze(-1) * t  # (n_local, M, K)
                    cos_local = x_t.cos().mean(dim=0)
                    sin_local = x_t.sin().mean(dim=0)
                else:
                    zero_scalar = proj_f.sum() * 0.0
                    cos_local = zero_scalar + torch.zeros(
                        self.num_proj, t.numel(), device=proj_f.device, dtype=torch.float32
                    )
                    sin_local = zero_scalar + torch.zeros(
                        self.num_proj, t.numel(), device=proj_f.device, dtype=torch.float32
                    )

                if is_dist:
                    with torch.no_grad():
                        packed = torch.cat(
                            [
                                torch.tensor([float(n_local)], device=proj_f.device, dtype=torch.float32),
                                (cos_local.detach() * float(n_local)).reshape(-1),
                                (sin_local.detach() * float(n_local)).reshape(-1),
                            ]
                        )
                        torch.distributed.all_reduce(packed)
                        n_global = float(packed[0].item())
                        num_ecf = cos_local.numel()
                        if n_global > 0.0:
                            cos_global = packed[1 : 1 + num_ecf].view_as(cos_local) / n_global
                            sin_global = packed[1 + num_ecf :].view_as(sin_local) / n_global
                        else:
                            cos_global = cos_local.detach()
                            sin_global = sin_local.detach()
                    if n_global < min_rows:
                        return proj_f.sum() * 0.0
                    scale_r = float(world_size) * float(n_local) / n_global
                    cos_scaled = scale_r * cos_local
                    sin_scaled = scale_r * sin_local
                    cos = cos_scaled + (cos_global - cos_scaled.detach())
                    sin = sin_scaled + (sin_global - sin_scaled.detach())
                    n_total = n_global
                else:
                    if n_local < min_rows:
                        return proj_f.sum() * 0.0
                    cos, sin = cos_local, sin_local
                    n_total = float(n_local)

                err = (cos - phi).square() + sin.square()
                statistic = (err @ weights) * n_total
                return statistic.mean()

            # Unmasked path: supports both (T, B, D) baseline layout and (N, D) flat layout.
            x_t = (proj_f @ A).unsqueeze(-1) * t
            sample_dim = -3 if proj_f.ndim >= 3 else 0
            cos_local = x_t.cos().mean(dim=sample_dim)
            sin_local = x_t.sin().mean(dim=sample_dim)
            n_local = int(proj_f.size(-2))

            if is_dist:
                with torch.no_grad():
                    packed = torch.cat(
                        [
                            torch.tensor([float(n_local)], device=proj_f.device, dtype=torch.float32),
                            (cos_local.detach() * float(n_local)).reshape(-1),
                            (sin_local.detach() * float(n_local)).reshape(-1),
                        ]
                    )
                    torch.distributed.all_reduce(packed)
                    n_global = float(packed[0].item())
                    num_ecf = cos_local.numel()
                    cos_global = packed[1 : 1 + num_ecf].view_as(cos_local) / n_global
                    sin_global = packed[1 + num_ecf :].view_as(sin_local) / n_global
                scale_r = float(world_size) * float(n_local) / n_global
                cos_scaled = scale_r * cos_local
                sin_scaled = scale_r * sin_local
                cos = cos_scaled + (cos_global - cos_scaled.detach())
                sin = sin_scaled + (sin_global - sin_scaled.detach())
                n_total = n_global
            else:
                cos, sin = cos_local, sin_local
                n_total = float(n_local)

            err = (cos - phi).square() + sin.square()
            statistic = (err @ weights) * n_total
            return statistic.mean()


@torch.no_grad()
def compute_effective_rank(
    features: torch.Tensor,
    mask: torch.Tensor | None = None,
    center: bool = False,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Compute uncentered RankMe effective rank in float32.

    Args:
        features: Tensor of shape (..., D).
        mask: Optional boolean mask of shape features.shape[:-1].
        center: False by default (uncentered RankMe per NadiJEPA spec).
    """
    device_type = features.device.type if features.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x = features.detach().float()
        if mask is not None:
            x = x[mask.to(device=x.device, dtype=torch.bool)]
        else:
            x = x.reshape(-1, x.size(-1))
        if x.size(0) < 2:
            return x.new_tensor(0.0)
        if not bool(torch.isfinite(x).all().item()):
            return x.new_tensor(float("nan"))
        if center:
            x = x - x.mean(dim=0, keepdim=True)
        # Use Gram/covariance or direct SVD; svdvals is fast for D <= 384.
        try:
            s = torch.linalg.svdvals(x)
        except RuntimeError:
            return x.new_tensor(float("nan"))
        if not bool(torch.isfinite(s).all().item()):
            return x.new_tensor(float("nan"))
        p = s / s.sum().clamp_min(eps)
        entropy = -(p * p.clamp_min(eps).log()).sum()
        return entropy.exp()


def sadl_supply_loss(
    features: torch.Tensor,
    mask: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Zero-parameter SADL-style log-variance supply guard against rank collapse."""
    device_type = features.device.type if features.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        x = features.float()
        if mask is not None:
            x = x[mask.to(device=x.device, dtype=torch.bool)]
        else:
            x = x.reshape(-1, x.size(-1))
        if x.size(0) < 2:
            return features.sum() * 0.0
        std = x.var(dim=0, unbiased=False).add(eps).sqrt()
        return F.relu(1.0 - std).mean()


class InverseDynamicsModel(nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.apply(init_module_weights)

    def forward(self, state_t, state_t_plus_1):
        return self.model(torch.cat([state_t, state_t_plus_1], dim=1))


class InverseDynamicsLoss(nn.Module):
    """MSE between the IDM action predicted from (z_t, z_t+1) and the raw action a_t."""

    def __init__(self, idm):
        super().__init__()
        self.idm = idm

    def forward(self, emb, action):
        """
        emb: (B, T, D), action: (B, T, A) or (B, T-1, A)
        """
        pred = self.idm(emb[:, :-1].flatten(0, 1), emb[:, 1:].flatten(0, 1))  # [B*(T-1), A]
        target = action[:, : emb.size(1) - 1].flatten(0, 1)  # [B*(T-1), A]
        return F.mse_loss(pred, target.detach())
