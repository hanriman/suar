# Suar

**Suar** (*beacon / signal flare*) is a minimalist $L=2$ variable-jump hierarchical JEPA world model with closed-loop event-driven MPC (`MSE + SIGReg`, no learned router, no Mamba-2 chunker, no auxiliary routing losses).

It builds cleanly on the battle-tested `H-JEPA` / `VarClip` / `stable_worldmodel` backbone, seeded cleanly from the `nadijepa` codebase while preserving compatibility with pretrained Hugging Face `H-JEPA` and `VarClip` checkpoints.

## Environment Setup (`uv`)

```bash
uv sync --python 3.11 --extra train --extra pusht --group dev
.venv/bin/pytest tests/ -v
```

## Staged Validation Plan

1. **Gate 1 — `SuarSolver` Planner Verification (0h training):**
   Evaluate the asynchronous `SuarSolver` ($H_{\text{fixed}} = 2$ `smooth-min` Progress Driver + validation-calibrated **Arrival**, **Stall**, and $E^{(2)}$-filtered **Surprise** flares) on existing `1b_varclip_s3_l2` checkpoints (`fourroom_suar_gate1_s3`, `pusht_suar_gate1_s3`), or run the standalone Kaggle/Colab notebook [notebooks/gate1_eval.ipynb](notebooks/gate1_eval.ipynb):
   ```bash
   # Download FourRoom validation data + 1b_varclip_s3_l2 checkpoint from Hugging Face
   .venv/bin/python scripts/data/download_dataset.py \
     --env fourroom \
     --dataset-mode fourroom_full \
     --data-dir "$HJEPA_HOME" \
     --assets-dir "$PWD/h_jepa/assets" \
     --ckpt-store "$HJEPA_HOME/ckpts" \
     --hf-ckpt-repo Hanifanrn/nadijepa-checkpoints \
     --hf-ckpt-subdir fourroom_mini/1b_varclip_s3_l2/seed42 \
     --hf-model-name fourroommini_1b_varclip_s3_l2 \
     --seed 42 \
     --skip-train-h5

   cd h_jepa
   ../.venv/bin/python eval.py --config-name fourroom_suar_gate1_s3 \
     policy="$HJEPA_HOME/ckpts/fourroom/fourroommini_1b_varclip_s3_l2/seed42/fourroommini_1b_varclip_s3_l2_object.ckpt"
   ```
2. **Gate 2 — Direct Top-Down AdaLN Isolation (1 short run, ~5h):**
   Test `1b_varclip_s3_l2 + Direct Top-Down AdaLN` (`RMSNorm(sg[Z^(2)])` + zero-init AdaLN) against `1b_varclip_s3_l2` (`val_p1 = 0.0318`, `open_loop_nmse = 0.141`, `SR = 40.0%`).
3. **Gate 3 — Full Suar $L=2$ Prototype & Benchmark Matrix:**
   Variable-$\Delta t$ $L=2$ training ($\phi_{\Delta t}(\log \Delta t)$, `CausalSegmentActionPooler`, $\Delta t$-bucketed queues) evaluated across FourRoom Distractors, Push-T, and OGBench Cube against `1a` (`LeWM L=1`, `H-JEPA L=2/L=3`) and matched `1b_varclip` controls.

See [docs/SUAR_SPEC.md](docs/SUAR_SPEC.md) for the complete architecture, calibration equations, and implementation checklist.
