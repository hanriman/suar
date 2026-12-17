"""Phase 0 Exit Criterion: 2-rank gloo DDP SIGReg parity, zero c10d warnings, clean DDP."""

from __future__ import annotations

from datetime import timedelta
import os
from pathlib import Path
import sys
import warnings

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
HJEPA_DIR = ROOT / "h_jepa"
for _p in (str(ROOT), str(HJEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from loss import SIGReg  # noqa: E402


def _ddp_sigreg_worker(rank: int, world_size: int, init_file: str, out_file: str):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(1234)
        D = 32
        T = 4
        B_total = 16
        # Shared deterministic input & linear layer across ranks
        linear = torch.nn.Linear(D, D)
        ddp_linear = DDP(linear, find_unused_parameters=False)

        x_full = torch.randn(B_total, T, D)
        # Split evenly for unmasked (T, B, D) parity test
        x_rank = x_full[rank * (B_total // 2) : (rank + 1) * (B_total // 2)]

        # Deterministic projection matrix (rank 0 draws; SIGReg broadcasts if None,
        # here we test BOTH broadcast path and fixed-A exact gradient parity).
        sigreg = SIGReg(knots=17, num_proj=128)
        A = torch.randn(D, 128)
        A = A / A.norm(p=2, dim=0)

        # 1) Unmasked DDP forward/backward with warning capture (tests broadcast + STE)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out_rank = ddp_linear(x_rank)
            loss_bcast = sigreg(out_rank.transpose(0, 1))
            loss_bcast.backward()
        c10d_warns = [str(w.message) for w in caught if "allreduce_" in str(w.message)]
        ddp_linear.zero_grad()

        # 2) Unmasked exact gradient parity against single-process global batch
        out_rank = ddp_linear(x_rank)
        loss_ddp = sigreg(out_rank.transpose(0, 1), proj_matrix=A)
        loss_ddp.backward()
        grad_w_ddp = linear.weight.grad.detach().clone()
        grad_b_ddp = linear.bias.grad.detach().clone()
        ddp_linear.zero_grad()

        # 3) Masked DDP with UNEVEN valid counts across ranks (rank 0: 10 rows, rank 1: 30 rows)
        mask_full = torch.zeros(B_total, T, dtype=torch.bool)
        mask_full[:8, :1] = True   # 8 valid on rank 0
        mask_full[0, 1:3] = True   # +2 = 10 valid on rank 0
        mask_full[8:, :] = True    # 32 valid on rank 1
        mask_rank = mask_full[rank * (B_total // 2) : (rank + 1) * (B_total // 2)]

        out_rank = ddp_linear(x_rank)
        loss_masked_ddp = sigreg(out_rank, mask=mask_rank, proj_matrix=A)
        loss_masked_ddp.backward()
        grad_w_masked_ddp = linear.weight.grad.detach().clone()
        grad_b_masked_ddp = linear.bias.grad.detach().clone()
        ddp_linear.zero_grad()

        # 4) Masked DDP with DIFFERENT dynamic chunk lengths T across ranks (rank 0: T=3, rank 1: T=6)
        x_dyn_full = torch.randn(B_total, 6, D)
        mask_dyn_full = torch.zeros(B_total, 6, dtype=torch.bool)
        mask_dyn_full[:8, :3] = True
        mask_dyn_full[8:, :6] = True
        if rank == 0:
            x_dyn_rank = x_dyn_full[:8, :3]
            m_dyn_rank = mask_dyn_full[:8, :3]
        else:
            x_dyn_rank = x_dyn_full[8:, :6]
            m_dyn_rank = mask_dyn_full[8:, :6]
        out_dyn = ddp_linear(x_dyn_rank)
        loss_dyn_ddp = sigreg(out_dyn, mask=m_dyn_rank, proj_matrix=A)
        loss_dyn_ddp.backward()
        grad_w_dyn_ddp = linear.weight.grad.detach().clone()

        if rank == 0:
            torch.save(
                {
                    "c10d_warns": c10d_warns,
                    "loss_ddp": float(loss_ddp.item()),
                    "grad_w_ddp": grad_w_ddp,
                    "grad_b_ddp": grad_b_ddp,
                    "loss_masked_ddp": float(loss_masked_ddp.item()),
                    "grad_w_masked_ddp": grad_w_masked_ddp,
                    "grad_b_masked_ddp": grad_b_masked_ddp,
                    "loss_dyn_ddp": float(loss_dyn_ddp.item()),
                    "grad_w_dyn_ddp": grad_w_dyn_ddp,
                    "x_full": x_full,
                    "mask_full": mask_full,
                    "x_dyn_full": x_dyn_full,
                    "mask_dyn_full": mask_dyn_full,
                    "A": A,
                    "state_dict": linear.state_dict(),
                },
                out_file,
            )
    finally:
        dist.destroy_process_group()


def test_sigreg_2rank_gloo_ddp_parity(tmp_path: Path):
    init_file = str(tmp_path / "ddp_init")
    out_file = str(tmp_path / "ddp_out.pt")

    mp.spawn(
        _ddp_sigreg_worker,
        args=(2, init_file, out_file),
        nprocs=2,
        join=True,
    )

    res = torch.load(out_file, map_location="cpu", weights_only=False)
    assert len(res["c10d_warns"]) == 0, f"Unexpected c10d warnings: {res['c10d_warns']}"

    # Single-process reference for BOTH unmasked and uneven-masked global batches
    D = 32
    ref_linear = torch.nn.Linear(D, D)
    ref_linear.load_state_dict(res["state_dict"])
    sigreg = SIGReg(knots=17, num_proj=128)
    x_full = res["x_full"]
    mask_full = res["mask_full"]
    A = res["A"]

    # Unmasked reference
    out_full = ref_linear(x_full)
    loss_ref = sigreg(out_full.transpose(0, 1), proj_matrix=A)
    loss_ref.backward()
    assert abs(res["loss_ddp"] - float(loss_ref.item())) < 1e-5
    assert torch.allclose(res["grad_w_ddp"], ref_linear.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(res["grad_b_ddp"], ref_linear.bias.grad, atol=1e-5, rtol=1e-5)

    # Uneven-masked reference
    ref_linear.zero_grad()
    out_full = ref_linear(x_full)
    loss_masked_ref = sigreg(out_full, mask=mask_full, proj_matrix=A)
    loss_masked_ref.backward()
    assert abs(res["loss_masked_ddp"] - float(loss_masked_ref.item())) < 1e-5
    assert torch.allclose(
        res["grad_w_masked_ddp"], ref_linear.weight.grad, atol=1e-5, rtol=1e-5
    )
    assert torch.allclose(
        res["grad_b_masked_ddp"], ref_linear.bias.grad, atol=1e-5, rtol=1e-5
    )

    # Uneven dynamic-T reference (rank 0 T=3 vs rank 1 T=6)
    ref_linear.zero_grad()
    out_dyn_full = ref_linear(res["x_dyn_full"])
    loss_dyn_ref = sigreg(out_dyn_full, mask=res["mask_dyn_full"], proj_matrix=A)
    loss_dyn_ref.backward()
    assert abs(res["loss_dyn_ddp"] - float(loss_dyn_ref.item())) < 1e-5
    assert torch.allclose(
        res["grad_w_dyn_ddp"], ref_linear.weight.grad, atol=1e-5, rtol=1e-5
    )


def test_sigreg_n_min_guard():
    sigreg = SIGReg(knots=17, num_proj=64, n_min=16)
    x = torch.randn(2, 4, 16, requires_grad=True)
    mask = torch.zeros(2, 4, dtype=torch.bool)
    mask[0, :3] = True  # only 3 < 16 valid rows
    loss = sigreg(x, mask=mask)
    assert float(loss.item()) == 0.0
    loss.backward()
    assert x.grad is not None and torch.all(x.grad == 0.0)
