"""Module Implementations for Transformer-based Models"""

from einops import rearrange
import torch
from torch.nn import functional as F
import torch.nn as nn

from loss import init_module_weights


def build_projector(projector_cfg, *, input_dim: int, output_dim: int) -> nn.Module:
    projector_type = str(projector_cfg.get("type", "mlp")).lower()

    if projector_type == "identity":
        if int(input_dim) != int(output_dim):
            raise ValueError(
                "Identity projector cannot change feature size: "
                f"got input_dim={input_dim}, output_dim={output_dim}."
            )
        return nn.Identity()

    if projector_type == "layernorm":
        return nn.LayerNorm(output_dim)

    if projector_type == "mlp":
        norm_name = str(projector_cfg.get("norm", "batchnorm")).lower()
        if norm_name in ("batchnorm", "bn", "batchnorm1d"):
            norm_fn = nn.BatchNorm1d
        elif norm_name in ("layernorm", "ln"):
            norm_fn = nn.LayerNorm
        elif norm_name in ("none", "identity"):
            norm_fn = None
        else:
            raise ValueError(f"Unsupported MLP projector norm '{projector_cfg.get('norm')}'")
        return MLP(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=int(projector_cfg.get("hidden_dim", 2048)),
            norm_fn=norm_fn,
        )

    raise ValueError(f"Unsupported projector type '{projector_cfg.get('type')}'")


def modulate(x, shift, scale):
    """AdaLN-zero modulation"""
    return x * (1 + scale) + shift


class FeedForward(nn.Module):
    """FeedForward network used in Transformers"""

    def __init__(self, dim, hidden_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


def apply_rope_1d(q: torch.Tensor, k: torch.Tensor, base: float = 10000.0):
    """Apply 1D rotary positional embeddings to q, k of shape (B, H, T, D_head)."""
    T = q.size(-2)
    dim = q.size(-1)
    half = dim // 2
    if half == 0:
        return q, k
    inv_freq = 1.0 / (
        base ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / half)
    )
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    angles = torch.outer(pos, inv_freq)  # (T, half)
    cos = angles.cos().to(dtype=q.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=q.dtype)[None, None, :, :]

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x_rot = x[..., : 2 * half]
        x_pass = x[..., 2 * half :]
        x1, x2 = x_rot[..., :half], x_rot[..., half:]
        rotated = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
        return torch.cat([rotated, x_pass], dim=-1) if x_pass.numel() > 0 else rotated

    return _rotate(q), _rotate(k)


def build_causal_padding_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    """Build boolean causal + key-padding mask (B, 1, T, T) for native SDPA (is_causal=False).

    Diagonal entries are forced True so padded query rows never attend to zero keys (no NaNs).
    """
    if valid_mask.ndim != 2:
        raise ValueError(f"Expected valid_mask of shape (B, T), got {tuple(valid_mask.shape)}")
    B, T = valid_mask.shape
    device = valid_mask.device
    valid = valid_mask.to(dtype=torch.bool)
    causal = torch.tril(torch.ones(T, T, device=device, dtype=torch.bool))  # (T, T)
    key_valid = valid[:, None, :]  # (B, 1, T)
    mask = causal.unsqueeze(0) & key_valid  # (B, T, T)
    eye = torch.eye(T, device=device, dtype=torch.bool).unsqueeze(0)
    mask = mask | eye
    return mask.unsqueeze(1)  # (B, 1, T, T)


class Attention(nn.Module):
    """Scaled dot-product attention with causal masking and optional boolean attn_mask."""

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.0, use_rope: bool = False):
        super().__init__()
        inner_dim = dim_head * heads
        project_out = not (heads == 1 and dim_head == dim)
        self.heads = heads
        self.scale = dim_head**-0.5
        self.dropout = dropout
        self.use_rope = bool(use_rope)
        self.norm = nn.LayerNorm(dim)
        self.attend = nn.Softmax(dim=-1)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = (
            nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))
            if project_out
            else nn.Identity()
        )

    def forward(self, x, causal=True, attn_mask=None):
        """
        x : (B, T, D)
        attn_mask: Optional boolean/additive attention mask broadcastable to (B, H, T, T).
            When provided, is_causal=False is passed to SDPA (causality must be in attn_mask).
        """
        x = self.norm(x)
        drop = self.dropout if self.training else 0.0
        qkv = self.to_qkv(x).chunk(3, dim=-1)  # q, k, v: (B, heads, T, dim_head)
        q, k, v = (rearrange(t, "b t (h d) -> b h t d", h=self.heads) for t in qkv)
        if getattr(self, "use_rope", False):
            q, k = apply_rope_1d(q, k)
        if attn_mask is not None:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=drop, is_causal=False
            )
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=drop, is_causal=causal
            )
        out = rearrange(out, "b h t d -> b t (h d)")
        return self.to_out(out)


class ConditionalBlock(nn.Module):
    """Transformer block with AdaLN-zero conditioning"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0, use_rope: bool = False):
        super().__init__()

        self.attn = Attention(
            dim, heads=heads, dim_head=dim_head, dropout=dropout, use_rope=use_rope
        )
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )

        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c, attn_mask=None):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), attn_mask=attn_mask
        )
        x = x + gate_mlp * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class Block(nn.Module):
    """Standard Transformer block"""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0, use_rope: bool = False):
        super().__init__()

        self.attn = Attention(
            dim, heads=heads, dim_head=dim_head, dropout=dropout, use_rope=use_rope
        )
        self.mlp = FeedForward(dim, mlp_dim, dropout=dropout)
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, x, attn_mask=None):
        x = x + self.attn(self.norm1(x), attn_mask=attn_mask)
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    """Standard Transformer with support for AdaLN-zero blocks"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        depth,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        block_class=Block,
        use_rope: bool = False,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList([])

        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )

        self.output_proj = (
            nn.Linear(hidden_dim, output_dim)
            if hidden_dim != output_dim
            else nn.Identity()
        )

        for _ in range(depth):
            self.layers.append(
                block_class(
                    hidden_dim, heads, dim_head, mlp_dim, dropout, use_rope=use_rope
                )
            )

    def forward(self, x, c=None, attn_mask=None):
        x = self.input_proj(x)

        if c is not None:
            c = self.cond_proj(c)

        for block in self.layers:
            if isinstance(block, Block):
                x = block(x, attn_mask=attn_mask)
            else:
                x = block(x, c, attn_mask=attn_mask)
        x = self.norm(x)
        x = self.output_proj(x)
        return x


class Embedder(nn.Module):
    def __init__(
        self,
        input_dim=10,
        smoothed_dim=10,
        emb_dim=10,
        mlp_scale=4,
        patch_embed=True,
    ):
        super().__init__()
        self.patch_embed = (
            nn.Conv1d(input_dim, smoothed_dim, kernel_size=1, stride=1)
            if patch_embed
            else None
        )
        feature_dim = smoothed_dim if patch_embed else input_dim
        self.embed = nn.Sequential(
            nn.Linear(feature_dim, mlp_scale * emb_dim),
            nn.SiLU(),
            nn.Linear(mlp_scale * emb_dim, emb_dim),
        )

    def forward(self, x):
        """
        x: (B, T, D) or (B, T, C, D)
        """
        x = x.float()
        if self.patch_embed is not None:
            if x.dim() == 3:
                x = x.permute(0, 2, 1)
                x = self.patch_embed(x)
                x = x.permute(0, 2, 1)
            elif x.dim() == 4:
                b, t, c, d = x.shape
                x = x.reshape(b, t * c, d)
                x = x.permute(0, 2, 1)
                x = self.patch_embed(x)
                x = x.permute(0, 2, 1)
                x = x.reshape(b, t, c, -1)
            else:
                raise ValueError(f"Expected 3D or 4D input, got shape {tuple(x.shape)}")
        x = self.embed(x)
        return x


class MLP(nn.Module):
    """Simple MLP with optional normalization and activation"""

    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim=None,
        norm_fn=nn.LayerNorm,
        act_fn=nn.GELU,
        final_ln=False,
    ):
        super().__init__()
        out_dim = output_dim or input_dim
        norm_fn = norm_fn(hidden_dim) if norm_fn is not None else nn.Identity()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            norm_fn,
            act_fn(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.final_norm = nn.LayerNorm(out_dim) if final_ln else nn.Identity()
    
    def forward(self, x):
        """
        x: (B*T, D)
        """
        return self.final_norm(self.net(x))


class ResidualLatentMLP(nn.Module):
    """MLP for refining latent vectors."""

    def __init__(
        self,
        input_dim,
        hidden_dim=384,
        output_dim=None,
        act_fn=nn.GELU,
        final_ln=True,
        trunc_normal_init=False,
    ):
        super().__init__()
        out_dim = output_dim or input_dim
        self.input_norm = nn.LayerNorm(input_dim)
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = act_fn()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.final_norm = nn.LayerNorm(out_dim) if final_ln else nn.Identity()
        if trunc_normal_init:
            self.apply(init_module_weights)

    def forward(self, x):
        x = self.input_norm(x)
        x = self.fc1(x)
        x = self.act(x)
        x = self.fc2(x)
        return self.final_norm(x)


class CLSDecoder(nn.Module):
    def __init__(
        self,
        cls_dim=384,
        img_size=224,
        patch_size=16,
        dim=256,
        heads=8,
        depth=3,
    ):
        super().__init__()

        self.num_patches = (img_size // patch_size) ** 2
        patch_dim = patch_size * patch_size * 3

        # Learnable queries with better initialization
        self.queries = nn.Parameter(torch.zeros(1, self.num_patches, dim))
        nn.init.normal_(self.queries, std=0.02)

        # Project CLS token
        self.cls_proj = nn.Sequential(
            nn.Linear(cls_dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

        # Multiple cross-attention layers
        self.layers = nn.ModuleList()

        for _ in range(depth):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "cross_attn": nn.MultiheadAttention(
                            dim, heads, batch_first=True
                        ),
                        "norm1": nn.LayerNorm(dim),
                        "mlp": nn.Sequential(
                            nn.Linear(dim, dim * 4),
                            nn.GELU(),
                            nn.Linear(dim * 4, dim),
                        ),
                        "norm2": nn.LayerNorm(dim),
                    }
                )
            )

        # Final projection to pixels
        self.to_pixels = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, patch_dim),
        )

        self.patch_size = patch_size

    def forward(self, x):
        """
        x: (B*T, D) with T optional
        """
        B = x.size(0)
        P = self.num_patches

        # Project and expand CLS token
        kv = self.cls_proj(x).unsqueeze(1)  # (B, 1, h)
        q = self.queries.expand(B, -1, -1)  # (B, P, h)

        # Cross-attention layers with residuals
        for layer in self.layers:
            attn_out = layer["cross_attn"](q, kv, kv)[0]
            q = layer["norm1"](q + attn_out)
            mlp_out = layer["mlp"](q)
            q = layer["norm2"](q + mlp_out)

        # Project to pixels
        patches = self.to_pixels(q)  # (B, P, patch_dim)
        patches = patches.reshape(B, P, self.patch_size, self.patch_size, 3)

        # Reshape to image
        H = W = int(self.num_patches**0.5)
        patches = patches.reshape(B, H, W, self.patch_size, self.patch_size, 3)
        img = patches.permute(0, 5, 1, 3, 2, 4)
        img = img.reshape(B, 3, H * self.patch_size, W * self.patch_size)

        return img
