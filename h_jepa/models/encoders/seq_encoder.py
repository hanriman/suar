import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from loss import init_module_weights

from ..module import MLP


class PerStepMLP(nn.Module):
    """
    Effectively similar to a per-step Conv1d projection used in DINO-WM.
    Maps each token vector independently from input_dim -> d_model.
    """

    def __init__(self, input_dim: int, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape (B, L, input_dim)

        Returns:
            Tensor of shape (B, L, d_model)
        """
        return self.fc1(x)


class SequenceEncoder(nn.Module):
    """
    Encode a fixed or variable-length sequence chunk into one vector (CLS token).

    Inputs:
        inputs:       (B, T, L, input_dim)
        padding_mask: (B, T, L), where True = padding (ignore)

    Outputs:
        z: (B, T, output_dim)
    """

    def __init__(
        self,
        output_dim: int = 4,
        input_dim: int = 10,
        d_model: int = 64,
        nhead: int = 2,
        num_layers: int = 1,
        ff_mult: int = 2,
        dropout: float = 0.1,
        max_chunk: int = 15,
        norm_first: bool = True,
        final_ln: bool = True,
    ):
        super().__init__()

        self.max_chunk = max_chunk
        self.output_dim = output_dim
        self.input_dim = input_dim
        self.use_final_ln = bool(final_ln)

        self.step_mlp = PerStepMLP(input_dim=input_dim, d_model=d_model)

        self.pos = nn.Parameter(torch.zeros(max_chunk + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_mult * d_model,
            dropout=dropout,
            batch_first=True,
            norm_first=norm_first,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

        self.head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, output_dim),
        )

        self.final_ln = (
            nn.LayerNorm(output_dim, elementwise_affine=True, eps=1e-6)
            if self.use_final_ln
            else nn.Identity()
        )

    def forward(
        self,
        inputs: torch.Tensor,
        padding_mask: torch.Tensor = None,
    ):
        """
        Args:
            inputs: Tensor of shape (B, T, L, input_dim)
            padding_mask: Bool tensor of shape (B, T, L), where True = padding;
                None means every position is valid.

        Returns:
            z: (B, T, output_dim)
        """
        B, T, L, C = inputs.shape
        assert C == self.input_dim, (
            f"Last dim of inputs must be {self.input_dim}, got {C}"
        )

        if padding_mask is None:
            padding_mask = torch.zeros(B, T, L, dtype=torch.bool, device=inputs.device)

        x = inputs.reshape(B * T, L, C)
        m = padding_mask.reshape(B * T, L)

        x = self.step_mlp(x)

        pos = self.pos[1 : L + 1].unsqueeze(0)
        x = x + pos

        cls_tok = self.pos[0].unsqueeze(0).unsqueeze(0).expand(B * T, 1, -1)
        x = torch.cat([cls_tok, x], dim=1)

        pad_cls = torch.zeros(B * T, 1, dtype=torch.bool, device=x.device)
        src_key_padding_mask = torch.cat([pad_cls, m], dim=1)

        y = self.encoder(x, src_key_padding_mask=src_key_padding_mask)
        out = self.head(y[:, 0, :])

        z = self.final_ln(out)
        z = z.view(B, T, -1)
        return z


class FlattenedSequenceEncoder(nn.Module):
    """Adapt SequenceEncoder to JEPA's flattened state-encoder interface."""

    def __init__(self, **kwargs):
        super().__init__()
        self.encoder = SequenceEncoder(**kwargs)
        self.output_dim = self.encoder.output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "FlattenedSequenceEncoder expects shape (B*T, K, D), "
                f"got {tuple(x.shape)}"
            )
        return self.encoder(x[:, None])[:, 0]


class SequenceMLPEncoder(nn.Module):
    """Flatten each fixed-length chunk (B, T, L, C) and compress it with an MLP."""

    def __init__(self, output_dim, hidden_dims, input_dim, temporal_stride, final_ln=True, trunc_normal_init=False):
        super().__init__()
        (hidden_dim,) = hidden_dims
        self.output_dim = int(output_dim)
        self.net = MLP(
            input_dim=int(temporal_stride) * int(input_dim),
            hidden_dim=int(hidden_dim),
            output_dim=self.output_dim,
            norm_fn=None,
            act_fn=nn.ReLU,
            final_ln=bool(final_ln),
        )
        if trunc_normal_init:
            self.apply(init_module_weights)

    def forward(self, inputs, padding_mask=None):
        B, T, L, C = inputs.shape
        z = self.net(inputs.reshape(B * T, L * C))  # [B*T, output_dim]
        return z.reshape(B, T, self.output_dim)  # [B, T, output_dim]


def sinusoidal_pos_encoding(
    rel_pos: torch.Tensor, dim: int, base: float = 10000.0
) -> torch.Tensor:
    """Parameter-free sinusoidal intra-chunk positional encoding for unbounded rel_pos >= 0.

    Args:
        rel_pos: Integer tensor of shape (B, L).
        dim: Output feature dimension (even).
    Returns:
        pe: Float32 tensor of shape (B, L, dim).
    """
    half = dim // 2
    device = rel_pos.device
    inv_freq = torch.exp(
        -math.log(base)
        * torch.arange(0, half, device=device, dtype=torch.float32)
        / max(1, half)
    )
    angles = rel_pos.float().unsqueeze(-1) * inv_freq.view(1, 1, half)
    pe = torch.cat([angles.sin(), angles.cos()], dim=-1)
    if pe.size(-1) < dim:
        pe = F.pad(pe, (0, dim - pe.size(-1)))
    return pe


class CausalSegmentActionPooler(nn.Module):
    """1-layer Causal Segment-Masked Transformer action pooler A^(l).

    Pools unbounded variable-length action segments in one fused native SDPA pass
    (is_causal=False with explicit causal+segment boolean mask) and supports exact
    test-time prefix readout over [sg[a_exec], a_cand].
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        ffn_dim: int = 256,
        dropout: float = 0.0,
        final_ln: bool = True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        if self.d_model % self.nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.head_dim = self.d_model // self.nhead
        self.dropout = float(dropout)
        self.use_final_ln = bool(final_ln)

        self.in_proj = nn.Linear(self.input_dim, self.d_model)
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.attn_out = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(int(ffn_dim), self.d_model),
            nn.Dropout(self.dropout),
        )
        # When final_ln=False, normalize d_model BEFORE out_proj so the low-dim macro-action
        # preserves all output_dim DOF (direction + norm) while remaining O(1)-bounded for GD.
        self.pre_out_ln = (
            nn.Identity() if self.use_final_ln else nn.LayerNorm(self.d_model)
        )
        self.out_proj = nn.Linear(self.d_model, self.output_dim)
        self.final_ln = (
            nn.LayerNorm(self.output_dim, elementwise_affine=True, eps=1e-6)
            if self.use_final_ln
            else nn.Identity()
        )

    def _run_transformer(
        self,
        actions: torch.Tensor,
        rel_pos: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L, _ = actions.shape
        pe = sinusoidal_pos_encoding(rel_pos, self.d_model).to(dtype=actions.dtype)
        x = self.in_proj(actions) + pe

        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.nhead, self.head_dim).transpose(1, 2)

        drop = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop, is_causal=False
        )
        attn = attn.transpose(1, 2).reshape(B, L, self.d_model)
        x = x + self.attn_out(attn)
        x = x + self.ffn(self.norm2(x))
        pre_ln = getattr(self, "pre_out_ln", None)
        if pre_ln is not None:
            x = pre_ln(x)
        return self.final_ln(self.out_proj(x))

    @staticmethod
    def build_segment_metadata(
        b: torch.Tensor,
        t_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute vectorized (chunk_id, rel_pos, seg_mask) over actions a_{0:T-2}."""
        B, T = b.shape
        T_act = T - 1
        device = b.device
        chunk_id = (b[:, :T_act].long().cumsum(dim=1) - 1).clamp_min(0)
        t_start = t_idx.gather(1, chunk_id.clamp_max(t_idx.size(1) - 1))
        pos = torch.arange(T_act, device=device).unsqueeze(0)
        rel_pos = (pos - t_start).clamp_min(0)

        idx = torch.arange(T_act, device=device)
        causal = idx.unsqueeze(0) <= idx.unsqueeze(1)
        same_seg = chunk_id.unsqueeze(2) == chunk_id.unsqueeze(1)
        seg_mask = (causal.unsqueeze(0) & same_seg).unsqueeze(1)
        return chunk_id, rel_pos, seg_mask

    def forward(
        self,
        actions: torch.Tensor,
        b: torch.Tensor,
        t_idx: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool variable-length chunks in one fused GPU pass."""
        B, T = b.shape
        T_act = T - 1
        if T_act <= 0:
            empty = actions.new_zeros((B, 0, self.output_dim))
            return empty, empty

        act_in = actions[:, :T_act]
        _, rel_pos, seg_mask = self.build_segment_metadata(b, t_idx)
        a_pref = self._run_transformer(act_in, rel_pos, seg_mask)

        K = t_idx.size(1)
        if K < 2:
            a_chk = a_pref.new_zeros((B, 0, self.output_dim))
            return a_chk, a_pref

        trans_mask = chunk_mask[:, :-1] & chunk_mask[:, 1:]
        end_idx = (t_idx[:, 1:] - 1).clamp(min=0, max=T_act - 1)
        a_chk = a_pref.gather(1, end_idx.unsqueeze(-1).expand(-1, -1, self.output_dim))
        a_chk = a_chk * trans_mask.to(dtype=a_chk.dtype).unsqueeze(-1)
        return a_chk, a_pref

    def forward_prefix(self, actions_seq: torch.Tensor) -> torch.Tensor:
        """Single-pass causal prefix readout over a single chunk [a_exec, a_cand]."""
        B, L, _ = actions_seq.shape
        device = actions_seq.device
        rel_pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        causal = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))
        mask = causal.unsqueeze(0).unsqueeze(1).expand(B, 1, L, L)
        return self._run_transformer(actions_seq, rel_pos, mask)
