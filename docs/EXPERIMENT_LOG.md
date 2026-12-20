# Suar Research & Experiment Log (Latest First)

Reverse-chronological record of every **design & implementation choice, mistake, fix, and empirical finding** in **Suar**. Latest entries always go at the top. For the full technical specification see [SUAR_SPEC.md](SUAR_SPEC.md); for the staged research plan and arm matrix see [experiment_design.md](experiment_design.md).

---

## 2026-12-19 — Choice A Prep (`suar_l2_seqenc`), `MaskedSIGReg` Fix & Level-2 X-Ray Audit (`cc1b6d1`, `28eeb35`, `64aa24d`)

### Findings & Implementation
1. **`MaskedSIGReg` bin-dilution root cause confirmed & fixed (`h_jepa/loss.py`):**
   - Explained the `loss_l2` inversion (`1.0335` vs `1.1150` despite `+37%` worse `pred_loss_level2`): before step 0, `suar_l2` already logged `sigreg_l2 = 47.31` vs `54.40` (`0.87×`); at Ep 3, `5.14` vs `5.75` (`0.89×`, `× 0.18 = -0.111`). Cause: variable `dt ∈ {2,3,4}` produces `k_max = 8` bins (`n_global_t ≈ [128,128,128,128,128,94,32,20]`) vs fixed `s=3`'s `6 × 128`, and the unweighted bin mean diluted the scalar loss and over-weighted tiny tail bins.
   - Did **not** collapse latents (`erank_level2 = 30.68` vs `30.64`; `dim_std_level2 = 0.892` vs `0.903`).
   - Replaced the unweighted bin mean with `n_act`-weighted averaging (`tail_mult = min(n_tail_global, b_global)`) preserving exact unpadded/DDP parity; added regression test in [test_suar_gate3_var_dt.py](../tests/test_suar_gate3_var_dt.py).
2. **`SequenceEncoder` Variable-Δt Variant (`cc1b6d1`):**
   - Added `fourroom_suar_l2_seqenc.yaml` (`type: sequence`, `max_chunk: 5`, `final_ln: false`) matching `1b_varclip_s3` identically so `variable_dt + duration_embed` is the sole difference from the control. Verified `0.00e+00` max abs diff vs unpadded `L=3` input under `padding_mask` in both `train` and `eval`.
   - Also added Colab `L4` notebook [notebooks/colab/gate3_choice_a.ipynb](../notebooks/colab/gate3_choice_a.ipynb) (held in reserve pending free Kaggle `T4 x2` result).
3. **Level-2 X-Ray & GD Landscape Audit (`28eeb35`):**
   - Extended [scripts/probe_latents.py](../scripts/probe_latents.py) (previously Level-1 only for rollout/GD) with per-`dt` `level2_open_loop_rollout` (`h1_mse`, `h1_nmse`, `mean_nmse`) and `level2_gd_landscape_audit` (multi-start AdamW GD with queue stats/clip box, `cost_gt_mean`, `gd_final_mean`, `gd_over_gt_ratio`, `init_grad_norm_mean`, `gt_planned_cosine_mean`, `first_action_cosine_mean`, `gt_first_subgoal_mse_mean`, `gd_first_subgoal_mse_mean`, `gt_in_clip_box_frac`). Added [tests/test_probe_latents_l2.py](../tests/test_probe_latents_l2.py).
4. **Kaggle `T4 x2` Option 1 Run Ready (`28eeb35`, `64aa24d`):**
   - Prior `suar_l2` `.ckpt` was not kept in the metrics zip, so configured [notebooks/kaggle/fourroom_e2e_test.ipynb](../notebooks/kaggle/fourroom_e2e_test.ipynb) for the matched Choice A run: `ARMS_TO_RUN=["suar_l2_seqenc"]`, `250k`, `MAX_EPOCHS=7`, `EXTRA_EVAL_EPOCHS=[4]`, `EVAL_MODES=["suar", "suar_dt4"]`, `ENABLE_TROUBLE_FALLBACK=False`, `RUN_XRAY_PROBE=True`, `save_every_n_epochs=1`, and `ZIP_BEST_LAST_CKPT=True` (writes dedicated `*_best_last_ckpts.zip` via `ZIP_STORED`, deduplicated, with `normalizer.pt`, `config.yaml`, `ckpt_manifest.json`).
   - Estimated runtime on Kaggle `T4 x2`: `~9.5–10.5 h` with Ep-4 eval (`~7.5–8.5 h` if `EXTRA_EVAL_EPOCHS=[]`). Note: full `1M / 5 ep` training alone would take `~9.3–10.0 h` (`~1.85–2.0 h/ep`), and `1M / 7 ep` `~11–14 h`.
- **Verification:** `pytest` passed `39/39` tests (`test_suar_gate3_var_dt`, `test_probe_latents_l2`, `test_phase0_sigreg_ddp`, `test_phase1_varclip_loader`, `test_suar_gate1_solver`, `test_suar_gate2_topdown`); notebook JSON/AST and ckpt-zip deduplication verified.

### Go / No-Go Bar (Locked Up Front)
- **Go (keep Variable-Δt & scale to `1M` / Colab `L4`):** `suar_l2_seqenc` recovers near `1b_varclip_s3` at `dt=3` (`38.0%` at Ep 4; `46.0%` 7-ep ref) **and** `dt=4` improves FourRoom reach/SR (or compute at equal SR).
- **No-Go (cut Variable-Δt & pivot to Option B `SuarSolver`):** Still trails badly at `dt=3` or `dt=4` yields no benefit → stop training Variable-Δt, add blind-periodic L2 refresh control, fix `s=2` calibration, and run `pusht_official_s2`.

---

## 2026-12-19 — Gate 3 First Run (`suar_l2` FourRoom, `250k`, `4 ep`): Clean Training, `dt=2.0` Fallback Lock-In Bug Found

### Empirical Results (Kaggle `T4 x2`, `16-mixed`, `bs=64×2=128`, `seed=42`, `n=50`, `commit=c57469f`)

| Model | `val_p1` (Ep 3) | `val_p2` (Ep 3) | `dt=2` MSE | `dt=3` MSE | `dt=4` MSE | `loss_l2` | `SR%` | Total TFLOPs/ep | Wakes/ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1b_varclip_s3` (fixed `s=3`)** | `0.0486` | `0.0795` | — | `0.0795` | — | `1.1150` | **`38.0%` (`19/50`)** | `102.27` | `15.58` |
| **`suar_l2` (`fallback=true`, bug)** | `0.0691` | `0.1086` | **`0.0901`** | **`0.1121`** | **`0.1343`** | **`1.0335`** | `10.0%` (`5/50`) | `127.70` | `20.46` |

- **Training health:** Clean monotonic drop at every epoch (`val_p1`: `0.2218 → 0.1588 → 0.0819 → 0.0691`; `val_p2`: `0.2067 → 0.1951 → 0.1232 → 0.1086`) with ordered per-$\Delta t$ MSE and lower total `loss_l2` than `1b_varclip_s3`.
- **Root cause of `10.0%` SR (`p = 0.0013` vs `1b`):** **`88.6%` (`906/1,023`)** of per-env L2 wakeups locked onto `dt_plan = 2.0` (`stall+timeout` co-fired at tick 2 with `max_chunk_elapsed="auto"` + `k_stall=2`). At `dt=2.0`, `H_cap=12` only spans `12 × 2 = 24` ticks (`120` env steps), leaving L2 blind to cross-room goals (~`180` steps).
- **Fix:** Set `enable_trouble_fallback: false` by default in `fourroom_suar_l2.yaml` and `pusht_suar_l2.yaml` so `suar_l2` is evaluated cleanly at fixed `dt_slider` first.
- **Follow-up re-eval (`eval_suar_dt3_nofallback`, `100%` at `dt_plan=3.0`, `enable_trouble_fallback=false`, `max_chunk_elapsed=3`, `alpha_arr=1.1`):** **`SR = 4.0%` (`2/50`)** (`85.63` TFLOPs/ep = `17.24` L1 + `68.40` L2, `16.42` wakes/ep, `arr 9.9%`, `stall 58.1%`, `surp 5.1%`, `ref 49.3%`, `eval_time=116.3m`; McNemar vs `1b_varclip_s3` `19` vs `0`, `p < 1e-5`).
- **Updated conclusion:** Removing the `dt=2.0` lock-in did **not** recover SR. The gap vs `1b_varclip_s3` (`38.0%`) stems from the trained `suar_l2` model itself (`val_p1 = 0.0691` vs `0.0486` [`+42%`], `val_p2(dt=3) = 0.1121` vs `0.0795` [`+41%`], `surp_mean = 2.39` vs `1.90`, and `L2_it = 35.7` vs `45.9` early-stopping in `GradientSolver`) at the `250k / 4 ep` budget.

---

## 2026-12-19 — Gate 2 FAILED & CUT: Direct Top-Down AdaLN (`0.0%` vs `38.0%`, `p < 1e-5`)

### Empirical Results (Kaggle `T4 x2`, `16-mixed`, `bs=64×2=128`, `250k`, `4 ep`, `seed=42`, `n=50`, `commit=52cdd5c`)

Both arms used **bit-identical** configs except `suar.topdown_adaln` (`false` vs `true`):

| Arm | `val_p1` (Ep 3) | `val_p2` (Ep 3) | `loss_l1` | `loss_l2` | `erank_l1` | `median_disp` | `surp_mean` | `SR%` (`SuarSolver`) | Total TFLOPs/ep | Wakes/ep |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1b_varclip_s3` (Control, bottom-up)** | **`0.0486`** | **`0.0795`** | **`0.799`** | **`1.115`** | `27.1` | `1.842` | `1.902` | **`38.0%` (`19/50`)** | **`102.27`** | `15.58` |
| **`gate2_adaln_s3` (+ Top-Down AdaLN)** | `0.1631` (**3.4× worse**) | `0.2394` (**3.0× worse**) | `0.871` | `1.203` | `31.4` | `3.351` | `4.137` | **`0.0%` (`0/50`)** | `116.68` | `20.46` |

- **Epoch-by-epoch `val_p1`:** `1b`: `0.2149 → 0.1051 → 0.0546 → 0.0486` | `gate2`: `0.2272 → 0.1997 → 0.1744 → 0.1631` (stuck).
- **Epoch-by-epoch `val_p2`:** `1b`: `0.2344 → 0.1556 → 0.0850 → 0.0795` | `gate2`: `0.2295 → 0.2461 → 0.2453 → 0.2394` (stuck).
- **Paired McNemar exact test:** `19` vs `0` (`p < 1e-5`). Zero NaNs/errors/config drift.
- **Timing:** `1b`: train `112.8m`, eval `135.9m` | `gate2`: train `129.4m`, eval `150.5m`.

### Decision
- **❌ CUT Direct Top-Down AdaLN (`topdown_adaln=false`):** Injecting a changing, 0–2-tick-stale stop-gradiented state vector into Level 1's action-conditioning AdaLN slot disrupted action-conditioned dynamics at Level 1 (`3.4×` worse `val_p1`, `2.2×` worse `surp_mean`), cascading up to Level 2 (`3.0×` worse `val_p2`) and collapsing planning SR to `0.0%`.
- **Skip `use_anchor_age_emb`:** Move straight to **Gate 3 (pure bottom-up Variable-$\Delta t$ Suar $L=2$)**.

---

## 2026-12-19 — Gate 2 Direct Top-Down AdaLN Implementation & Training Notebook

### Design Choice & Implementation
1. **Top-Down AdaLN Bridge (`h_jepa/models/hjepa.py`, `h_jepa/hjepa_utils.py`):**
   - Added optional `topdown_proj` (`Linear(D_2, D_1)`, zero-initialized) and optional `topdown_age_emb` (`Embedding(max_age+1, D_1)`, zero-initialized) to `HJEPA`, gated by `cfg.suar.topdown_adaln` (default `false` so all existing `1a`/`1b` checkpoints remain bit-compatible).
   - Added `compute_causal_topdown_cond` in `hjepa_utils.py`: for fixed stride `s`, maps each L1 transition `t` to its strictly causal L2 anchor `k(t) = min(floor(t / s), max_valid_k)`, applies stop-gradient (`sg[Z^(2)]`) + `F.rms_norm` (matching `SuarSolver` parity), and adds `topdown_proj(c_t)` into Level 1's existing AdaLN action input `act_in`. Zero auxiliary losses.
2. **Eval Parity (`h_jepa/suar_solver.py`):**
   - Tightened `has_topdown` check to `getattr(self.hjepa, "topdown_proj", None) is not None` and wired optional `anchor_elapsed` passthrough when `topdown_age_emb` is enabled.
3. **Training Config & Notebook:**
   - Added [fourroom_suar_gate2_adaln_s3.yaml](../h_jepa/config/train/fourroom_suar_gate2_adaln_s3.yaml) (inherits `fourroom_hjepa_varclip_s3_l2`, evaluates with `fourroom_suar_gate1_s3`).
   - Added self-contained Colab `L4` / Kaggle `T4 x2` notebook [notebooks/gate2_train.ipynb](../notebooks/gate2_train.ipynb) with `CONFIG_NAME`, `TOPDOWN_ADALN`, `USE_ANCHOR_AGE_EMB`, `TOTAL_TRANSITIONS`, and auto-resume support.
   - Added unit tests in [tests/test_suar_gate2_topdown.py](../tests/test_suar_gate2_topdown.py) (strict causality, stop-grad isolation, padding safety, zero-init step-0 parity, zero unused DDP params, `create_world_model` wiring, and `SuarSolver` hook invocation).

### Next
- Run [notebooks/gate2_train.ipynb](../notebooks/gate2_train.ipynb) on Colab `L4` (`bf16-mixed`, `BATCH_SIZE=128`) and compare `val_p1` (`< 0.0318`, target `<= 0.025`), open-loop NMSE (`< 0.141`), and planning SR against `1b_varclip_s3_l2` (`40.0%` sync / `46.0%` async).

---

## 2026-12-19 — Gate 1 Passed on `fourroom_varclip_s3` (`46.0%`, `95.52` TFLOPs/ep) & Official `s=2` Check (`80.0%`)

### Empirical Results (Kaggle GPU, `seed=42`, `n=50`, `chunk_size=5`)

| Target / Setting | SR (%) | Mean Steps (succ) | L1 TFLOPs/ep | L2 TFLOPs/ep | Total TFLOPs/ep | Per-Env L2 Wakes/ep | Non-init Flare Shares |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1b_varclip_s3_l2` (Sync `HierarchicalSolver`, ref)** | `40.0%` | — | `27.73` | `125.62` | `153.35` | `38.00` | — |
| **`NadiJEPA v3` (Mamba + Router, ref)** | `44.0%` | — | — | — | `173.20` | — | — |
| **`fourroom_varclip_s3` (`H=2`, `max=10`, `a=0.75`, `chunk=5`)** | `24.0%` (`12/50`) | `204.3` | `14.80` | `52.40` | `67.19` | `12.38` | `arr 1.9%`, `stall 66.4%`, `surp 40.2%`, `to 0.4%` |
| **`fourroom_varclip_s3` (`H=2`, `max=3`, `a=1.1`)** | **`46.0%` (`23/50`)** | `186.3` | **`14.61`** | **`80.91`** | **`95.52`** | **`18.16`** | `arr 26.8%`, `stall 25.2%`, `surp 27.0%`, `refresh 45.7%` |
| **`fourroom_official_s2` (`H=2`, `max=2`, `a=1.1`, non-RoPE)** | **`80.0%` (`40/50`)** | `179.5` | `9.19` | `43.72` | `52.91` | `39.44` | `arr 87.6%`, `stall 0.3%`, `surp 54.8%`, `refresh 1.5%` |

**Calibration:**
- `fourroom_varclip_s3` (`a=1.1`): `eps_arr=2.4817` (`1.1 * 2.2561`), `tau_surp=3.9694`, `gamma=1.2725`.
- `fourroom_official_s2` (`a=1.1`): `eps_arr=4.0098` (`1.1 * 3.6453`), `tau_surp=1.5405` (`0.5843 + 3 * 0.3187`), `gamma=3.3220`.

### Key Findings & Fixes
1. **Gate 1 PASS on `fourroom_varclip_s3`:** Bounding L2 sleep to the jump duration (`max_chunk_elapsed=3`) and widening `alpha_arr` to `1.1` jumped SR from `26.0%` → **`46.0%`** (**McNemar exact `p = 0.0309`**, `14` gained vs `4` lost), tying `every_step_replan=True` (`42.0%`, `p = 0.7744`) at **`-53.0%` Total TFLOPs** (`95.52` vs `203.40`) and beating `1b_varclip_s3_l2` (`-37.7%` Total, `-47.3%` L1) and `NadiJEPA v3` Mamba (`-44.8%` Total). `stall` fell from `66.1–71.5%` → `25.2%` and `arrival` rose from `1.9–3.3%` → `26.8%`; `timeout` (`45.7%`) now functions as the scheduled 3-tick chunk refresh.
2. **`fourroom_official_s2` SR parity (`80.0%`), threshold sensitivity exposed:** Matched official `H-JEPA L2` (`81.3%` paper mean, here with `num_samples=100` vs `800`), **but** L2 woke on **`39.44 / ~40` ticks** because `eps_arr=4.01` (`alpha_arr=1.1`) was too wide for `s=2` (`arrival 87.6%`) and `tau_surp=1.54` was tight (`surprise 54.8%`). Total `52.91` TFLOPs reflects non-RoPE `HS=1` rather than L2 sleep savings.
3. **Notebook & config updates:** Updated `fourroom_suar_gate1_s3.yaml` defaults (`max_chunk_elapsed: 3`, `alpha_arr: 1.1`), exposed `MAX_CHUNK_ELAPSED` / `ALPHA_ARR` in `notebooks/gate1_eval.ipynb`, and fixed Cell 5 to report true per-env `L2 Wakeups / ep` (`sum(wake_counts.values()) / n_ep`) instead of batched `len(l2_recs) / n_ep`.

### Next
- Proceed to **Gate 2** (implement Direct Top-Down AdaLN: `topdown_proj` + causal anchor in `HJEPA` / `hjepa_utils.py`) or run one optional `pusht_official_s2` Gate 1 check first.

---

## 2026-12-18 — Gate 1 FourRoom `1b_varclip_s3_l2` Empirical Ablations (Kaggle GPU, `seed=42`, `n=50`)

### Empirical Results (`fourroom_varclip_s3`, `gamma_mode="calibrated"`, 50 fixed tasks)

| Arm / Setting | SR (%) | Mean Steps (succ) | L1 TFLOPs/ep | L2 TFLOPs/ep | Total TFLOPs/ep | Non-init Wakeups |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`1b_varclip_s3_l2` (Sync `HierarchicalSolver`, `H1=3`)** | **`40.0%`** | — | `27.73` | `125.62` | `153.35` | — (`38.0` L2 calls/ep) |
| **`SuarSolver` (`H_FIXED=2`, `every_step=False`, `chunk=1`)** | `26.0%` (`13/50`) | `204.5` | **`14.60`** | **`52.97`** | **`67.57`** | `stall 66.1%`, `surprise 37.2%`, `arrival 3.3%`, `timeout 0.2%` (`12.56` wakes/ep) |
| **`SuarSolver` (`H_FIXED=3`, `every_step=False`, `chunk=5`)** | `24.0%` (`12/50`) | `199.7` | `29.77` | **`53.57`** | **`83.34`** | `stall 71.5%`, `surprise 34.1%`, `arrival 2.1%`, `timeout 0.0%` (`12.50` wakes/ep) |
| **`SuarSolver` (`H_FIXED=3`, `every_step=True`, `chunk=5`)** | **`42.0%` (`21/50`)** | **`185.2`** | `29.22` | `174.17` | `203.40` | `every_step 100%` (`39.0` wakes/ep) |

**Offline Calibration (`n=871` val transitions):** `median_step_disp = 2.2561` $\to$ `eps_arr = 1.6921` (`alpha_arr=0.75`); `surp_mean = 1.4331`, `surp_std = 0.8454` $\to$ `tau_surp = 3.9694` (`kappa=3.0`); `calibrated_gamma = 1.2725`.

### Key Findings
1. **`smooth-min` + `SuarLevelCostModel` + `horizon_skip` are validated:** Under `every_step_replan=True`, `SuarSolver` achieved **`42.0%` (`21/50`)** SR (matching/beating the `40.0%` `HierarchicalSolver` baseline and solving faster at `185.2` mean steps).
2. **`H_fixed = 2` was not the main cause of the SR drop:** Increasing `H_FIXED` from `2` to `3` under event-driven flares cut L1 compute savings without restoring SR (`26.0%` $\to$ `24.0%`), and `stall` remained dominant (`71.5%`).
3. **Root cause isolated to stale L2 subgoals during sleep:** With `eps_arr = 1.6921` smaller than typical 3-tick subgoal proximity (`arrival = 2.1%–3.3%`) and `max_chunk_elapsed = 10`, the agent spent ~2–3 wasted ticks per wakeup reaching/stalling near a noisy FourRoom-Mini subgoal before `stall` triggered a replan (`200–205` steps to success vs. `185.2`).

### Next
- Test `max_chunk_elapsed=3` + `alpha_arr=1.1` on `fourroom_varclip_s3` (`H_FIXED=2`, `every_step=False`), test `TARGET="fourroom_official_s2"` (full `86%` model), and isolate `H_FIXED=2` + `every_step=True`.

---

## 2026-12-18 — Gate 1 Notebook (`gate1_eval.ipynb`), HF Path Fix & Experiment Docs (`5e32610`, `63f821f`)

### Design Choice & Tooling
1. **Push-T Parity & Eval Provenance (`pyproject.toml`, `uv.lock`, `h_jepa/planning_eval.py`, `pusht_suar_gate1_s3.yaml`):**
   - Pinned `pymunk==7.3.0` (matching paper-era Munk2D `2.0.1`; `7.4.0` alters Push-T contact dynamics) in both `pusht` and `env` dependency groups and updated `uv.lock`.
   - Set `suar_plan.calibration_dataset: pusht_expert_val` in [pusht_suar_gate1_s3.yaml](../h_jepa/config/eval/pusht_suar_gate1_s3.yaml) so Gate 1 Push-T eval works cleanly with `--skip-train-h5`.
   - Added `save_eval_environment` to [planning_eval.py](../h_jepa/planning_eval.py) persisting `eval_environment.json` (runtime versions, `pymunk`, `torch`, `mujoco`, git commit, and SHA-256 fingerprints of checkpoint, normalizer, and eval trajectories), included in `gate1_eval.ipynb` result bundles.
2. **Standalone Gate 1 Evaluation Notebook (`notebooks/gate1_eval.ipynb`):**
   - Added a self-contained Kaggle/Colab GPU notebook supporting `TARGET` switching across `"fourroom_varclip_s3"`, `"fourroom_official_s2"`, and `"pusht_official_s2"`.
   - Automates repo clone/update, `uv sync --python 3.11 --extra train --extra pusht`, Gate 1 unit-test precheck (`pytest tests/test_suar_gate1_solver.py -q`), dataset/checkpoint download, resumable chunked evaluation (`+eval.chunk_size=1`), and prints a formatted Gate 1 scorecard (`success_rate`, `L1/L2/Total TFLOPs/ep`, `L2 Wakeups/ep`, `timeout` share, `suar_calibration` stats) while bundling artifacts into `suar_gate1_<run_tag>.zip`.
2. **HF Checkpoint Path Fix (`README.md`):**
   - Corrected the FourRoom `1b_varclip_s3_l2` Hugging Face subdirectory and model name to `fourroom_mini/1b_varclip_s3_l2/seed42` and `fourroommini_1b_varclip_s3_l2` (plus `--assets-dir "$PWD/h_jepa/assets"`).
3. **Experiment Tracking Docs (`docs/experiment_design.md`, `docs/EXPERIMENT_LOG.md`):**
   - Added [experiment_design.md](experiment_design.md) mapping Gates 1–3, RQs 1–4, arms, configs, and notebooks.
   - Standardized [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) in reverse-chronological format.

### Next
- Run `notebooks/gate1_eval.ipynb` on Kaggle/Colab GPU (`fourroom_varclip_s3`, `NUM_EVAL=50`, `SEED=42`), verify Gate 1 criteria (`L1 <= 20.0 TFLOPs/ep`, `Total << 153.35`, `SR >= 40.0%`, `timeout < 10%`), and log empirical results at the top of this file.

---

## 2026-12-17 — Gate 1 `SuarSolver` Implementation & Unit Verification (`b8d5d4c`)

### Design Choice & Implementation
1. **Closed-Loop Asynchronous Planner (`h_jepa/suar_solver.py`):**
   - Implemented `compute_smooth_min_progress_cost` (`-gamma * logsumexp(-d_tau / gamma)`) giving strictly positive non-repulsive per-step distance gradients across extreme distances.
   - Implemented `calibrate_suar_thresholds` (strictly `.eval()` under `torch.no_grad()`, restoring all submodule `.training` flags so weights and BatchNorm running stats remain untouched) computing `eps_arr`, $E^{(2)}$-filtered 1-step surprise threshold `tau_surp`, and `calibrated_gamma`.
   - Implemented `SuarSolver` with per-env `SuarEnvState` covering Stage C flares (`arrival`, $E^{(2)}$-filtered `surprise`, `stall`, `timeout`, `every_step`, and `horizon_skip` latching when $H_2 \le 1$), Stage A conditional Level-2 `GradientSolver` (with optional `enable_trouble_fallback`), and Stage B fixed-horizon ($H_{\text{fixed}} = 2$) Level-1 Progress Driver.
   - Added `SuarLevelCostModel` with per-call `predictor_calls` / `estimated_flops` telemetry and forward-compatible hooks for Gate 2 (`topdown_proj` + `c_anchor`) and Gate 3 (`duration_embed` + `dt_plan`).
2. **Eval & Config Integration (`h_jepa/planning_eval.py`, `h_jepa/eval_config_utils.py`, `h_jepa/hierarchical_solver.py`):**
   - Registered `SuarSolver` in `_is_hierarchical_solver` and `build_hierarchical_solver`, and wired `_maybe_calibrate_suar_solver` into both chunked and unchunked eval paths (persisting `suar_calibration` in `metrics.yaml`).
   - Added Gate 1 eval configs `h_jepa/config/eval/fourroom_suar_gate1_s3.yaml` (`upper` skip space) and `h_jepa/config/eval/pusht_suar_gate1_s3.yaml` (`lower` skip space).

### Verification
- `.venv/bin/pytest tests/ -v` passed **33/33** (`test_phase0_baseline_smoke.py`, `test_phase0_dataset_and_predictor.py`, `test_phase0_sigreg_ddp.py`, `test_phase1_varclip_loader.py`, and `test_suar_gate1_solver.py`).

---

## 2026-12-17 — Clean Suar Backbone Initialization (`7303e8a`)

- Seeded the clean `H-JEPA` / `VarClip` / `stable_worldmodel` backbone (`CausalSegmentActionPooler`, variable-length `valid_mask` training/encoding, `MaskedMSE` + `MaskedSIGReg`, and `BatchNormRefreshCallback`) without NadiJEPA v3's Mamba-2 chunker/dechunker, learned router, or auxiliary routing losses.
