"""Download & verify public NadiJEPA datasets, eval trajectories, and official H-JEPA checkpoints.

All downloads are public and anonymous (no Hugging Face token required).
Supports:
  - FourRoom Distractors (`--env fourroom`): official `jepa-world-models/h-jepa` dataset
    (`fourroom_tp35_d1.h5`, `fourroom_tp35_d1_val.h5`, `SHA256SUMS`) and 50-task eval suite.
  - Push-T (`--env pusht`): either original 18,487-episode `pusht_full` (`quentinll/lewm-pusht`
    + `jepa-world-models/h-jepa`, auto-decompressed with `unzstd --rm`), 10,000-episode
    `pusht10k` (`Hanifanrn/pusht-10k`, `.zst`-compressed + `block_ori` pre-augmented), or
    5,000-episode `pusht5k` (`Hanifanrn/pusht-5k`), plus `eval_trajs/pusht/goal_offset_75_val.pt`
    and automatic `block_ori` column verification.
  - Official pretrained Arm 1a checkpoints (`--official-ckpt <train_cfg> --seed <42|43|44>`).
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys

from huggingface_hub import hf_hub_download

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _download_if_missing(
    *,
    repo_id: str,
    repo_type: str,
    filename: str,
    local_dir: Path,
    downloader=hf_hub_download,
) -> Path:
    target = local_dir / filename
    if target.exists():
        print(f"Cached: {target} ({target.stat().st_size / 1e6:.1f} MB)")
        return target
    print(f"Downloading {repo_id}/{filename} ...")
    downloader(
        repo_id=repo_id,
        repo_type=repo_type,
        filename=filename,
        local_dir=str(local_dir),
    )
    return target


def verify_sha256sums(data_dir: Path) -> None:
    """Verify SHA-256 digests listed in `data_dir / 'SHA256SUMS'` for files present on disk."""
    sums_path = data_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return
    checked = 0
    for raw_line in sums_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            continue
        expected_hex, rel_name = parts[0].lower(), parts[1].lstrip("*").strip()
        target = data_dir / rel_name
        if not target.is_file():
            continue
        h = hashlib.sha256()
        with target.open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        actual_hex = h.hexdigest().lower()
        if actual_hex != expected_hex:
            raise ValueError(
                f"SHA-256 mismatch for {target}: expected {expected_hex}, got {actual_hex}"
            )
        print(f"SHA-256 OK: {rel_name}")
        checked += 1
    if checked == 0:
        print(f"No matching files found for {sums_path}; skipped SHA-256 check.")


def _ensure_unzstd() -> None:
    if shutil.which("unzstd") is None:
        subprocess.run(
            ["bash", "-lc", "apt-get update -qq && apt-get install -y -qq zstd"],
            check=True,
        )


def _decompress_zst(zst_path: Path, data_dir: Path) -> None:
    _ensure_unzstd()
    subprocess.run(["unzstd", "--rm", str(zst_path)], cwd=data_dir, check=True)


def _extract_tar_zst(tar_zst_path: Path, data_dir: Path) -> None:
    _ensure_unzstd()
    subprocess.run(["tar", "-I", "unzstd", "-xf", str(tar_zst_path), "-C", str(data_dir)], check=True)
    tar_zst_path.unlink(missing_ok=True)


def download_dataset_assets(
    *,
    env: str,
    data_dir: Path,
    assets_dir: Path,
    dataset_mode: str | None = None,
    ckpt_store: Path | None = None,
    official_ckpt: str | None = None,
    hf_ckpt_repo: str | None = None,
    hf_ckpt_subdir: str | None = None,
    hf_model_name: str | None = None,
    seed: int = 42,
    skip_train_h5: bool = False,
    downloader=hf_hub_download,
) -> None:
    """Download datasets, eval trajectories, and optional official or custom HF checkpoints."""
    if env not in ("pusht", "fourroom", "ant", "cube"):
        raise ValueError(f"Unsupported env={env!r}; expected 'pusht', 'fourroom', 'ant', or 'cube'.")

    default_modes = {
        "pusht": "pusht_full",
        "fourroom": "fourroom_full",
        "ant": "ant_full",
        "cube": "cube_full",
    }
    mode = dataset_mode or default_modes[env]
    data_dir = Path(data_dir)
    assets_dir = Path(assets_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # 1. Optional official pretrained Arm 1a checkpoint + normalizer.pt
    if official_ckpt:
        if ckpt_store is None:
            raise ValueError("--ckpt-store is required when --official-ckpt is set.")
        ckpt_store = Path(ckpt_store)
        ckpt_store.mkdir(parents=True, exist_ok=True)
        for fname in (f"{official_ckpt}_object.ckpt", "normalizer.pt"):
            hf_rel = f"{env}/{official_ckpt}/seed{seed}/{fname}"
            _download_if_missing(
                repo_id="jepa-world-models/h-jepa",
                repo_type="model",
                filename=hf_rel,
                local_dir=ckpt_store,
                downloader=downloader,
            )

    # 1b. Optional custom Hugging Face checkpoint repo + normalizer.pt (placed in ckpt_store/env/model/seed{seed})
    if hf_ckpt_repo:
        if ckpt_store is None:
            raise ValueError("--ckpt-store is required when --hf-ckpt-repo is set.")
        model_name = hf_model_name or official_ckpt
        if not model_name:
            raise ValueError("--hf-model-name is required when --hf-ckpt-repo is set.")
        ckpt_store = Path(ckpt_store)
        dest_dir = ckpt_store / env / model_name / f"seed{seed}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        subdir = (hf_ckpt_subdir or f"{mode}/{model_name}/seed{seed}").strip("/")
        stage_dir = ckpt_store / "_hf_stage"
        for fname in (f"{model_name}_object.ckpt", "normalizer.pt"):
            target = dest_dir / fname
            if target.exists():
                print(f"Cached: {target} ({target.stat().st_size / 1e6:.1f} MB)")
                continue
            hf_rel = f"{subdir}/{fname}" if subdir else fname
            staged = _download_if_missing(
                repo_id=hf_ckpt_repo,
                repo_type="model",
                filename=hf_rel,
                local_dir=stage_dir,
                downloader=downloader,
            )
            if staged.exists() and staged.resolve() != target.resolve():
                shutil.move(str(staged), str(target))
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)

    # 2. Environment-specific dataset HDF5s + fixed 50-task eval trajectories
    if env == "fourroom":
        if mode not in ("fourroom_full", "fourroom_mini"):
            raise ValueError(
                f"Unsupported dataset_mode={mode!r} for fourroom; expected 'fourroom_full' or 'fourroom_mini'."
            )
        files = (
            ("fourroom_tp35_d1_val.h5", "SHA256SUMS")
            if skip_train_h5
            else ("fourroom_tp35_d1.h5", "fourroom_tp35_d1_val.h5", "SHA256SUMS")
        )
        for fname in files:
            _download_if_missing(
                repo_id="jepa-world-models/h-jepa",
                repo_type="dataset",
                filename=fname,
                local_dir=data_dir,
                downloader=downloader,
            )
        _download_if_missing(
            repo_id="jepa-world-models/h-jepa",
            repo_type="dataset",
            filename="eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt",
            local_dir=assets_dir,
            downloader=downloader,
        )
        verify_sha256sums(data_dir)
        return

    if env == "ant":
        if mode not in ("ant_full", "ant_mini"):
            raise ValueError(
                f"Unsupported dataset_mode={mode!r} for ant; expected 'ant_full' or 'ant_mini'."
            )
        files = (
            ("visual_antmaze_medium_stitch_val.h5", "SHA256SUMS")
            if skip_train_h5
            else (
                "visual_antmaze_medium_explore_stitch_train.h5",
                "visual_antmaze_medium_stitch_val.h5",
                "SHA256SUMS",
            )
        )
        for fname in files:
            _download_if_missing(
                repo_id="jepa-world-models/h-jepa",
                repo_type="dataset",
                filename=fname,
                local_dir=data_dir,
                downloader=downloader,
            )
        _download_if_missing(
            repo_id="jepa-world-models/h-jepa",
            repo_type="dataset",
            filename="eval_trajs/ant/expert_grid_d3_n50.pt",
            local_dir=assets_dir,
            downloader=downloader,
        )
        verify_sha256sums(data_dir)
        return

    if env == "cube":
        if mode not in ("cube_full", "cube_mini"):
            raise ValueError(
                f"Unsupported dataset_mode={mode!r} for cube; expected 'cube_full' or 'cube_mini'."
            )
        train_h5 = data_dir / "cube_single_expert_train.h5"
        val_h5 = data_dir / "cube_single_expert_val.h5"
        raw_h5 = data_dir / "cube_single_expert.h5"
        raw_tar = data_dir / "cube_single_expert.tar.zst"
        need_split = not val_h5.is_file() or (not skip_train_h5 and not train_h5.is_file())
        if need_split:
            if not raw_h5.is_file():
                if not raw_tar.is_file():
                    _download_if_missing(
                        repo_id="quentinll/lewm-cube",
                        repo_type="dataset",
                        filename="cube_single_expert.tar.zst",
                        local_dir=data_dir,
                        downloader=downloader,
                    )
                if raw_tar.is_file():
                    _extract_tar_zst(raw_tar, data_dir)
            if raw_h5.is_file():
                train_h5.unlink(missing_ok=True)
                val_h5.unlink(missing_ok=True)
                import os

                split_env = {**os.environ, "HJEPA_HOME": str(data_dir)}
                subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts" / "data" / "split_cube.py")],
                    cwd=REPO_ROOT,
                    env=split_env,
                    check=True,
                )
                raw_h5.unlink(missing_ok=True)
        else:
            print("Cached Cube splits found; skipping cube_single_expert.tar.zst download.")

        _download_if_missing(
            repo_id="jepa-world-models/h-jepa",
            repo_type="dataset",
            filename="eval_trajs/ogbench/goal_offset_20_pickup_val.pt",
            local_dir=assets_dir,
            downloader=downloader,
        )
        return

    # Push-T (`pusht_full`, `pusht10k`, or `pusht5k`)
    if mode not in ("pusht_full", "pusht10k", "pusht5k"):
        raise ValueError(
            f"Unsupported dataset_mode={mode!r} for pusht; expected 'pusht_full', 'pusht10k', or 'pusht5k'."
        )

    pusht_subset_downloaded = False
    if mode == "pusht5k":
        files = (
            ("pusht_expert_val.h5", "SHA256SUMS")
            if skip_train_h5
            else ("pusht_expert_train.h5", "pusht_expert_val.h5", "SHA256SUMS")
        )
        for fname in files:
            existed_before = (data_dir / fname).exists()
            _download_if_missing(
                repo_id="Hanifanrn/pusht-5k",
                repo_type="dataset",
                filename=fname,
                local_dir=data_dir,
                downloader=downloader,
            )
            if fname.endswith(".h5") and not existed_before:
                pusht_subset_downloaded = True
    elif mode == "pusht10k":
        train_h5 = data_dir / "pusht_expert_train.h5"
        train_zst = data_dir / "pusht_expert_train.h5.zst"
        if not skip_train_h5:
            if not train_h5.exists():
                if not train_zst.exists():
                    _download_if_missing(
                        repo_id="Hanifanrn/pusht-10k",
                        repo_type="dataset",
                        filename="pusht_expert_train.h5.zst",
                        local_dir=data_dir,
                        downloader=downloader,
                    )
                    pusht_subset_downloaded = True
            else:
                print(f"Cached: {train_h5} ({train_h5.stat().st_size / 1e6:.1f} MB)")
        else:
            print("Eval-only mode (--skip-train-h5) -> skipping pusht_expert_train.h5 download.")

        for fname in ("pusht_expert_val.h5", "SHA256SUMS"):
            existed_before = (data_dir / fname).exists()
            _download_if_missing(
                repo_id="Hanifanrn/pusht-10k",
                repo_type="dataset",
                filename=fname,
                local_dir=data_dir,
                downloader=downloader,
            )
            if fname.endswith(".h5") and not existed_before:
                pusht_subset_downloaded = True

        # Verify SHA-256 BEFORE decompressing .zst (SHA256SUMS hashes pusht_expert_train.h5.zst)
        verified_marker = data_dir / ".pusht10k_sha256_verified"
        if pusht_subset_downloaded or not verified_marker.exists():
            verify_sha256sums(data_dir)
            verified_marker.write_text("ok\n", encoding="utf-8")
        else:
            print("Cached pusht10k files already SHA-256 verified; skipping re-hash.")

        if not skip_train_h5 and not train_h5.exists() and train_zst.exists():
            _decompress_zst(train_zst, data_dir)
    else:
        if not skip_train_h5:
            train_h5 = data_dir / "pusht_expert_train.h5"
            train_zst = data_dir / "pusht_expert_train.h5.zst"
            if not train_h5.exists():
                if not train_zst.exists():
                    _download_if_missing(
                        repo_id="quentinll/lewm-pusht",
                        repo_type="dataset",
                        filename="pusht_expert_train.h5.zst",
                        local_dir=data_dir,
                        downloader=downloader,
                    )
                if train_zst.exists():
                    _decompress_zst(train_zst, data_dir)
            else:
                print(f"Cached: {train_h5} ({train_h5.stat().st_size / 1e6:.1f} MB)")
        else:
            print("Eval-only mode (--skip-train-h5) -> skipping pusht_expert_train.h5 download.")

        _download_if_missing(
            repo_id="jepa-world-models/h-jepa",
            repo_type="dataset",
            filename="pusht_expert_val.h5",
            local_dir=data_dir,
            downloader=downloader,
        )

    _download_if_missing(
        repo_id="jepa-world-models/h-jepa",
        repo_type="dataset",
        filename="eval_trajs/pusht/goal_offset_75_val.pt",
        local_dir=assets_dir,
        downloader=downloader,
    )

    if mode == "pusht5k":
        verified_marker = data_dir / ".pusht5k_sha256_verified"
        if pusht_subset_downloaded or not verified_marker.exists():
            verify_sha256sums(data_dir)
            verified_marker.write_text("ok\n", encoding="utf-8")
        else:
            print("Cached pusht5k HDF5s already SHA-256 verified before block_ori patch; skipping re-hash.")

    # Ensure block_ori column exists in Push-T HDF5 files (required by base/pusht.yaml)
    from scripts.data.add_pusht_block_ori import add_block_ori

    for h5_name in ("pusht_expert_train.h5", "pusht_expert_val.h5"):
        h5_p = data_dir / h5_name
        if h5_p.is_file():
            add_block_ori(h5_p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NadiJEPA datasets and official H-JEPA assets.")
    parser.add_argument("--env", choices=["pusht", "fourroom", "ant", "cube"], required=True)
    parser.add_argument(
        "--dataset-mode",
        choices=[
            "pusht_full",
            "pusht10k",
            "pusht5k",
            "fourroom_full",
            "fourroom_mini",
            "ant_full",
            "ant_mini",
            "cube_full",
            "cube_mini",
        ],
        default=None,
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--assets-dir", type=Path, default=REPO_ROOT / "h_jepa" / "assets")
    parser.add_argument("--ckpt-store", type=Path, default=None)
    parser.add_argument("--official-ckpt", type=str, default=None)
    parser.add_argument("--hf-ckpt-repo", type=str, default=None)
    parser.add_argument("--hf-ckpt-subdir", type=str, default=None)
    parser.add_argument("--hf-model-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-train-h5", action="store_true")
    args = parser.parse_args()

    download_dataset_assets(
        env=args.env,
        data_dir=args.data_dir,
        assets_dir=args.assets_dir,
        dataset_mode=args.dataset_mode,
        ckpt_store=args.ckpt_store,
        official_ckpt=args.official_ckpt,
        hf_ckpt_repo=args.hf_ckpt_repo,
        hf_ckpt_subdir=args.hf_ckpt_subdir,
        hf_model_name=args.hf_model_name,
        seed=args.seed,
        skip_train_h5=args.skip_train_h5,
    )


if __name__ == "__main__":
    main()
