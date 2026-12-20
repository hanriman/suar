# Suar — Compiled Experimental Results

Summary of all verified empirical results across **Gate 1**, **Gate 2**, and **Gate 3**. For the reverse-chronological run log see [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md); for the research plan see [experiment_design.md](experiment_design.md); for the original design spec see [SUAR_SPEC.md](SUAR_SPEC.md).

---

## Executive Summary

| Gate | Hypothesis Tested | Best Result vs. Matched Control | Verdict |
| :--- | :--- | :--- | :---: |
| **Gate 1** *(0h train)* | Event-driven `SuarSolver` (`H_fixed=2`, `smooth-min`, flares + `dt`-matched refresh) saves compute without hurting SR | **`46.0%`** (`23/50`) at **`95.52` TFLOPs/ep** vs. `1b_varclip_s3_l2` sync **`40.0%`** (`153.35` TFLOPs/ep) and `NadiJEPA v3` Mamba **`44.0%`** (`173.20` TFLOPs/ep) | ✅ **PASS** |
| **Gate 2** *(`250k`, `4 ep`)* | Zero-loss Direct Top-Down AdaLN (`RMSNorm(sg[Z^(2)])` → `F^(1)`) improves L1 dynamics | **`0.0%`** (`0/50`), `val_p1=0.1631`, `val_p2=0.2394` vs. control **`38.0%`** (`19/50`), `val_p1=0.0486`, `val_p2=0.0795` (`p < 1e-5`) | ❌ **FAIL (CUT)** |
| **Gate 3** *(`250k`, `4 ep`)* | Pure bottom-up Variable-$\Delta t$ `suar_l2` ($\Delta t \in \{2,3,4\}$, `CausalSegmentActionPooler`, `duration_embed`) matches fixed `s=3` | **`10.0%`** (`fb=true`) / **`4.0%`** (`dt=3, fb=false`), `val_p1=0.0691`, `val_p2(dt3)=0.1121` vs. control **`38.0%`** (`19/50`) | ❌ **FAIL at `250k/4ep`** |

---

## 1. Reference Baselines

| Run | Env | `val_p1` | `open_loop_nmse` | SR (%) | L1 TFLOPs/ep | L2 TFLOPs/ep | Total TFLOPs/ep | L2 Calls/ep | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `1b_varclip_s3_l2` | FourRoom-Mini | `0.0318` | `0.141` | `40.0%` | `27.73` | `125.62` | `153.35` | `38.00` | Fixed-stride `s=3`, sync `HierarchicalSolver` (`H1=3`) |
| `NadiJEPA v3` (Mamba + Router) | FourRoom-Mini | — | — | `44.0%` | — | — | `173.20` | — | Prior dynamic-chunking attempt |
| Official `H-JEPA L=2` | FourRoom / Push-T | — | — | `81.3%` / `45.3%` | — | — | — | — | Paper mean (`s42` Push-T `48.0%` on `pymunk==7.3.0`) |
| Official `H-JEPA L=3` | FourRoom / Push-T | — | — | `96.0%` / `17.3%` | — | — | — | — | Paper mean |

---

## 2. Gate 1 — `SuarSolver` Planner Ablations (0h Training, Frozen Checkpoints)

All runs evaluated on **50 fixed FourRoom Distractors tasks** (`fourroom_tp35_cross2_goal75_n50_d1.pt`, `seed=42`, Kaggle GPU, `eval_budget=210` env steps = 42 ticks).

| Model | `H_FIXED` | `max_chunk_elapsed` | `alpha_arr` | `every_step` | `chunk` | SR (%) | Mean Steps (succ) | L1 TF/ep | L2 TF/ep | Total TF/ep | Per-Env L2 Wakes/ep | Non-init Flare Shares (`arr / stall / surp / ref`) | Time (min) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `fourroom_varclip_s3` | `2` | `10` | `0.75` | `False` | `1` | `26.0%` (`13/50`) | `204.5` | `14.60` | `52.97` | `67.57` | `12.56` | `3.3% / 66.1% / 37.2% / 0.2%` | `102.6` |
| `fourroom_varclip_s3` | `2` | `10` | `0.75` | `False` | `5` | `24.0%` (`12/50`) | `204.3` | `14.80` | `52.40` | `67.19` | `12.38` | `1.9% / 66.4% / 40.2% / 0.4%` | `98.2` |
| `fourroom_varclip_s3` | `3` | `10` | `0.75` | `False` | `5` | `24.0%` (`12/50`) | `199.7` | `29.77` | `53.57` | `83.34` | `12.50` | `2.1% / 71.5% / 34.1% / 0.0%` | `116.2` |
| `fourroom_varclip_s3` | `3` | `10` | `0.75` | `True` | `5` | `42.0%` (`21/50`) | **`185.2`** | `29.22` | `174.17` | `203.40` | `39.00` | `every_step 100%` | `224.0` |
| **`fourroom_varclip_s3`** | **`2`** | **`3`** | **`1.1`** | **`False`** | **`5`** | **`46.0%` (`23/50`)** | `186.3` | **`14.61`** | **`80.91`** | **`95.52`** | **`18.16`** | **`26.8% / 25.2% / 27.0% / 45.7%`** | `118.2` |
| `fourroom_official_s2` *(non-RoPE)* | `2` | `2` | `1.1` | `False` | `5` | `80.0%` (`40/50`) | `179.5` | `9.19` | `43.72` | `52.91` | `39.44` | `87.6% / 0.3% / 54.8% / 1.5%` | `174.4` |

### Key Gate 1 Findings
1. **`smooth-min` works:** `every_step=True` (`H_FIXED=3`) achieved **`42.0%`** vs. `40.0%` sync baseline (solving faster at `185.2` mean steps).
2. **`H_FIXED=2` was not the failure mode:** Raising `H_FIXED` from `2` to `3` with `max_chunk_elapsed=10` did not recover SR (`26.0% → 24.0%`).
3. **Stale sleep was the bottleneck:** Capping L2 sleep to the jump duration (`max_chunk_elapsed=3`) and widening `alpha_arr` (`0.75 → 1.1`, `eps_arr: 1.692 → 2.482`) jumped SR **`26.0% → 46.0%`** (**McNemar exact `p = 0.0309`**, `14` gained vs. `4` lost), tied `every_step=True` (`42.0%`, `p = 0.7744`) at **`-53.0%` total compute**, and beat `1b_varclip_s3_l2` (**`-37.7%` total / `-47.3%` L1**) and `NadiJEPA v3` Mamba (**`-44.8%` total**).
4. **Calibration sensitivity on `s=2`:** `fourroom_official_s2` matched official `H-JEPA L2` SR (`80.0%` at `num_samples=100` vs. `81.3%` paper mean), but `alpha_arr=1.1` (`eps_arr=4.01`) and `tau_surp=1.54` caused L2 to wake on **`39.44 / ~40` ticks** (no real sleeping savings). Its `52.91` TFLOPs/ep reflects non-RoPE `HS=1` rather than L2 sleep.

---

## 3. Gate 2 & Gate 3 — Matched FourRoom Training Runs (`250k`, `4 ep`, Kaggle `T4 x2`)

All runs used **identical** training budgets (`seed=42`, `max_epochs=4`, `bs=64×2=128`, `16-mixed`, `total_transitions=250000`, `n_eval=50`, `pymunk=7.3.0`, `torch=2.7.1+cu126`) and `SuarSolver` (`H_FIXED=2`, `alpha_arr=1.1`, `gamma_mode=calibrated`).

| Arm | `val_p1` (Ep 3) | `val_p2` (Ep 3) | `dt=2 / 3 / 4` MSE | `loss_l1` | `loss_l2` | `erank_l1` | `surp_mean` | `SR%` | L1 TF/ep | L2 TF/ep | Total TF/ep | Wakes/ep | Mean L2 Iters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1b_varclip_s3`** *(control, `SeqEnc`)* | **`0.0486`** | **`0.0795`** | `— / 0.0795 / —` | **`0.799`** | `1.115` | `27.1` | `1.902` | **`38.0%` (`19/50`)** | `16.59` | `85.68` | `102.27` | `15.58` | `45.9` |
| **`gate2_adaln_s3`** *(+ Top-Down AdaLN)* | `0.1631` | `0.2394` | `— / 0.2394 / —` | `0.871` | `1.203` | `31.4` | `4.137` | **`0.0%` (`0/50`)** | `19.97` | `96.70` | `116.68` | `20.46` | — |
| **`suar_l2`** *(`fb=true`, `88.6%` at `dt=2`)* | `0.0691` | `0.1086` | `0.0901 / 0.1121 / 0.1343` | `0.822` | **`1.034`** | `28.8` | `2.385` | `10.0%` (`5/50`) | `16.26` | `111.44` | `127.70` | `20.46` | `35.7` |
| **`suar_l2`** *(`fb=false`, `100%` at `dt=3`)* | `0.0691` | `0.1086` | `0.0901 / 0.1121 / 0.1343` | `0.822` | **`1.034`** | `28.8` | `2.385` | **`4.0%` (`2/50`)** | `17.24` | `68.40` | **`85.63`** | `16.42` | `35.7` |

### Epoch-by-Epoch Validation Curves

| Arm | Metric | Sanity | Ep 0 | Ep 1 | Ep 2 | Ep 3 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`1b_varclip_s3`** | `val_p1` | `0.0698` | `0.2149` | `0.1051` | `0.0546` | **`0.0486`** |
| **`gate2_adaln_s3`** | `val_p1` | `0.0898` | `0.2272` | `0.1997` | `0.1744` | `0.1631` |
| **`suar_l2`** | `val_p1` | `0.0862` | `0.2218` | `0.1588` | `0.0819` | `0.0691` |
| **`1b_varclip_s3`** | `val_p2` | `0.0902` | `0.2344` | `0.1556` | `0.0850` | **`0.0795`** |
| **`gate2_adaln_s3`** | `val_p2` | `0.0912` | `0.2295` | `0.2461` | `0.2453` | `0.2394` |
| **`suar_l2`** | `val_p2` | `0.0943` | `0.2067` | `0.1951` | `0.1232` | `0.1086` |

### Key Gate 2 & Gate 3 Findings
1. **Gate 2 (Direct Top-Down AdaLN) — CUT (`p < 1e-5`, `19` vs. `0`):** Only 1 config bit changed (`suar.topdown_adaln`). Injecting a changing, 0–2-tick-stale stop-gradiented state vector into Level 1's action-conditioning AdaLN slot stalled `val_p1` at `0.1631` (`3.4×` worse), cascaded to `val_p2=0.2394` (`3.0×` worse), and collapsed SR to `0.0%`.
2. **Gate 3 (`suar_l2`) — `dt=2.0` lock-in found, *and* model gap remained (`p < 1e-5`, `19` vs. `0` at `dt=3`):**
   - With `enable_trouble_fallback=true` + `max_chunk_elapsed="auto"` + `k_stall=2`, **`88.6%` (`906/1,023`)** of per-env L2 calls locked onto `dt=2.0`, shrinking `H_cap=12` reach to `120` env steps.
   - Re-evaluating the exact same `suar_l2` checkpoint at `100%` `dt=3.0` (`enable_trouble_fallback=false`) still gave **`4.0%` (`2/50`)** SR (`stall=58.1%`).
   - Training itself was healthy and monotonic with ordered per-$\Delta t$ MSE (`dt2=0.0901`, `dt3=0.1121`, `dt4=0.1343`), **but** at `250k / 4 ep` it lagged `1b_varclip_s3` by `+42%` `val_p1` (`0.0691`), `+41%` `val_p2(dt=3)` (`0.1121`), and stopped L2 GD early (`35.7` vs `45.9` iters).
   - **Why `loss_l2` looked lower (`1.034` vs `1.115`):** Confirmed as `MaskedSIGReg` variable-`K_2` bin dilution — `sigreg_l2` was already `47.31` vs `54.40` (`0.87×`) at step 0 and `5.14` vs `5.75` (`0.89×`) at Ep 3 due to unweighted averaging across `8` variable-fill slots vs `6` full slots (`erank_level2` was unaffected: `30.68` vs `30.64`). Fixed with `n_act`-weighted bin averaging in [loss.py](../h_jepa/loss.py) (`28eeb35`).

---

## 4. Current Plan & Go / No-Go Bar

- **Active Next Run (Choice A, Option 1 — Kaggle `T4 x2`, commit `64aa24d`):** [notebooks/kaggle/fourroom_e2e_test.ipynb](../notebooks/kaggle/fourroom_e2e_test.ipynb) runs `suar_l2_seqenc` (proven `SequenceEncoder` + `variable_dt + duration_embed`, fixed `MaskedSIGReg`) on `250k`, `7 ep`, `seed=42`, `enable_trouble_fallback=false`, with automated L1+L2 X-Ray & Level-2 GD audits (`scripts/probe_latents.py`), `dt=3` (Ep 4 & Ep 7) + `dt=4` (Ep 7) evals, and a separate deduplicated `*_best_last_ckpts.zip` (+ `normalizer.pt`).
  - **Go (scale Variable-$\Delta t$ to `1M` / Colab `L4`):** Closes the gap to `1b_varclip_s3` at `dt=3` (`38.0%` Ep-4 / `46.0%` 7-ep ref) **and** `dt=4` improves FourRoom reach/SR (or compute at equal SR).
  - **No-Go (cut Variable-$\Delta t$, commit to Option B `SuarSolver`):** Still trails badly at `dt=3` or `dt=4` adds no benefit → add blind-periodic L2 refresh control, fix `s=2` calibration (`fourroom_official_s2`), and run `pusht_official_s2`.
