"""Phase 0 Exit Criterion: Fork-safe HDF5Dataset, masked ARPredictor, and mask_token-free ViT."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader

from models.encoders.hf_vit import create_hf_vit
from models.module import build_causal_padding_mask
from models.predictors.predictors import ARPredictor, CausalTransformerPredictor
from stable_worldmodel.data.dataset import HDF5Dataset


def _make_synthetic_h5(path: Path, ep_lengths: list[int], img_size: int = 16) -> None:
    total = sum(ep_lengths)
    offsets = np.cumsum([0] + ep_lengths[:-1]).astype(np.int64)
    rng = np.random.default_rng(0)
    with h5py.File(path, "w") as f:
        f.create_dataset("ep_len", data=np.asarray(ep_lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        pixels = rng.integers(0, 255, size=(total, img_size, img_size, 3), dtype=np.uint8)
        f.create_dataset("pixels", data=pixels, chunks=(1, img_size, img_size, 3))
        f.create_dataset("action", data=rng.standard_normal((total, 2)).astype(np.float32))
        f.create_dataset("state", data=rng.standard_normal((total, 7)).astype(np.float32))


def test_hdf5_fork_safe_and_per_frame_indexed_reads(tmp_path: Path):
    h5_file = tmp_path / "toy_pusht.h5"
    _make_synthetic_h5(h5_file, [45, 50, 40])

    ds = HDF5Dataset(
        name="toy_pusht",
        cache_dir=tmp_path,
        keys_to_load=["pixels", "action", "state"],
        keys_to_cache=["action", "state"],
        keys_to_merge={"agent_xy": {"key": "state", "start": 0, "end": 2}},
        level1={"frameskip": 5, "num_steps": 4},
        level2={"frameskip": 2, "num_steps": 4, "window_size": 1},
    )
    # After __init__ + merge_col, file handle must be closed for fork safety
    assert ds.h5_file is None

    # Verify per-frame indexed read matches reference contiguous slice [::frameskip]
    sample = ds[0]
    with h5py.File(h5_file, "r") as f:
        ref_pix = torch.from_numpy(f["pixels"][0:35:5]).permute(0, 3, 1, 2)
    assert torch.equal(sample["pixels_level1"], ref_pix)

    # Multi-worker DataLoader test (exercises __getstate__ / forked PID reopen)
    loader = DataLoader(ds, batch_size=4, num_workers=2, persistent_workers=False)
    batch = next(iter(loader))
    assert batch["pixels_level1"].shape == (4, 7, 3, 16, 16)
    assert batch["action_level1"].shape == (4, 7, 10)


def test_ar_predictor_masked_sdpa_and_rope():
    torch.manual_seed(0)
    B, T, D = 3, 10, 64
    pred = ARPredictor(
        num_frames=3,
        max_seq_len=32,
        depth=2,
        heads=4,
        dim_head=16,
        mlp_dim=128,
        input_dim=D,
        hidden_dim=D,
        dropout=0.0,
    ).eval()

    x = torch.randn(B, T, D)
    c = torch.randn(B, T, D)

    # Unpadded all-True mask must match baseline is_causal=True exactly
    valid_all = torch.ones(B, T, dtype=torch.bool)
    mask_all = build_causal_padding_mask(valid_all)
    y_base = pred(x, c)
    y_masked = pred(x, c, attn_mask=mask_all)
    assert torch.allclose(y_base, y_masked, atol=1e-6, rtol=1e-6)

    # Right-padded sequence: valid prefix must not depend on padded tail & zero NaNs
    valid_pad = torch.ones(B, T, dtype=torch.bool)
    valid_pad[0, 5:] = False
    valid_pad[1, 3:] = False
    mask_pad = build_causal_padding_mask(valid_pad)

    x_alt = x.clone()
    x_alt[0, 5:] = 999.0
    x_alt[1, 3:] = -999.0
    y_pad1 = pred(x, c, attn_mask=mask_pad)
    y_pad2 = pred(x_alt, c, attn_mask=mask_pad)
    assert torch.isfinite(y_pad1).all()
    assert torch.allclose(y_pad1[0, :5], y_pad2[0, :5], atol=1e-6)
    assert torch.allclose(y_pad1[1, :3], y_pad2[1, :3], atol=1e-6)

    # Optional RoPE toggle works cleanly for arbitrary lengths > 32
    pred_rope = ARPredictor(
        num_frames=3,
        depth=2,
        heads=4,
        dim_head=16,
        mlp_dim=128,
        input_dim=D,
        hidden_dim=D,
        use_rope=True,
    ).eval()
    assert pred_rope.pos_embedding is None
    y_rope = pred_rope(torch.randn(2, 40, D), torch.randn(2, 40, D))
    assert y_rope.shape == (2, 40, D) and torch.isfinite(y_rope).all()


def test_hf_vit_no_unused_mask_token():
    vit = create_hf_vit(
        size="tiny",
        patch_size=8,
        image_size=32,
        use_mask_token=False,
        grad_checkpointing=False,
    )
    x = torch.randn(2, 3, 32, 32)
    out = vit(x, interpolate_pos_encoding=True).last_hidden_state[:, 0]
    out.sum().backward()
    unused = [n for n, p in vit.named_parameters() if p.requires_grad and p.grad is None]
    assert unused == [], f"Unused ViT parameters found: {unused}"


def test_causal_transformer_predictor_attn_mask_and_padding_isolation():
    torch.manual_seed(0)
    D, A, T = 32, 4, 8
    pred = CausalTransformerPredictor(
        input_dim=D,
        action_dim=A,
        depth=2,
        heads=4,
        dim_head=8,
        mlp_ratio=2.0,
        max_seq_len=16,
        dropout=0.0,
        emb_dropout=0.0,
    ).eval()

    x = torch.randn(2, T, D)
    c = torch.randn(2, T, A)
    mask_full = build_causal_padding_mask(torch.ones(2, T, dtype=torch.bool))
    y_nomask = pred(x, c)
    y_masked = pred(x, c, attn_mask=mask_full)
    assert torch.allclose(y_nomask, y_masked, atol=1e-6)

    valid = torch.tensor([[True] * 5 + [False] * 3, [True] * 3 + [False] * 5])
    mask_pad = build_causal_padding_mask(valid)
    x_alt = x.clone()
    x_alt[0, 5:] += 100.0
    x_alt[1, 3:] -= 50.0
    y_pad1 = pred(x, c, attn_mask=mask_pad)
    y_pad2 = pred(x_alt, c, attn_mask=mask_pad)
    assert torch.isfinite(y_pad1).all()
    assert torch.allclose(y_pad1[0, :5], y_pad2[0, :5], atol=1e-6)
    assert torch.allclose(y_pad1[1, :3], y_pad2[1, :3], atol=1e-6)
