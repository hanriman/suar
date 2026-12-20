# Suar Experiment Design & Research Flow

A practical guide to **what each experiment proves, which model arms answer each Research Question, and which notebook/config runs each step**. For architectural math and implementation specs, see [SUAR_SPEC.md](SUAR_SPEC.md); for reverse-chronological implementation and empirical run history, see [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

---

## 1. Big-Picture Research Flow

All Suar runs keep the **two-term `MSE + SIGReg` objective**, `ViT-Tiny` + `BatchNorm1d(2048)` heads, `E^(2)` pointwise `identity`-projected upper encoder, and 50-task MPC evaluation protocol **identical**, progressively isolating:
1. **Closed-loop event-driven planner (`SuarSolver`)** on frozen checkpoints (Gate 1, 0h training).
2. **Direct Top-Down AdaLN Bridge** (`RMSNorm(sg[Z^(2)])` + zero-init linear, Gate 2, ~5h training).
3. **Variable-$\Delta t$ $L=2$ world model** ($\phi_{\Delta t}(\log \Delta t)$ + `CausalSegmentActionPooler` + $\Delta t$-bucketed queues, Gate 3).

```mermaid
flowchart TD
    subgraph G1["Gate 1 — SuarSolver Planner Verification (0h Training, Frozen Checkpoints)"]
        G1A["1. FourRoom 1b_varclip_s3_l2 (seed 42)<br/>notebooks/gate1_eval.ipynb (fourroom_varclip_s3)"] --> G1B["Check Gate 1 Criteria:<br/>L1 <= 20 TFLOPs/ep, Total << 153.35,<br/>SR >= 40.0%, timeout < 10%"]
        G1B --> G1C["2. Official H-JEPA L2 Checks (seed 42)<br/>fourroom_official_s2 & pusht_official_s2"]
    end

    G1C -->|"Gate 1 Passes"| G2

    subgraph G2["Gate 2 — Direct Top-Down AdaLN Isolation (1 Short Run, ~5h)"]
        G2A["1b_varclip_s3_l2 + Direct Top-Down AdaLN (FourRoom, seed 42)<br/>Compare vs. 1b_varclip_s3_l2 (val_p1=0.0318, NMSE=0.141, SR=40.0%)"] --> G2B{"val_p1 <= 0.025<br/>& NMSE/SR Gain?"}
        G2B -->|"No"| G2C["Test use_anchor_age_emb<br/>or Cut Top-Down AdaLN"]
    end

    G2B -->|"Yes"| G3
    G2C --> G3

    subgraph G3["Gate 3 — Full Suar L=2 Prototype & 2x2 Benchmark Matrix"]
        G3A["Pilot (Kaggle T4 x2) & 2x2 Isolation (Colab L4/A100 bf16-mixed)<br/>{Fixed Stride 1b, Variable-dt Suar} x {Sync H-JEPA, Async SuarSolver}"]
        G3B["Benchmarks: FourRoom Distractors, Push-T, OGBench Cube<br/>vs. 1a (LeWM L=1, H-JEPA L=2/L=3), every_step_replan & joint_gd"]
        G3A --> G3B
    end
```

### Why This Order?
1. **Gate 1 (0h Training):** Proves on already-trained `1b_varclip_s3_l2` and official `H-JEPA L2` checkpoints that `SuarSolver` ($H_{\text{fixed}} = 2$ `smooth-min` Driver + **Arrival**, **Stall**, and $E^{(2)}$-**Surprise** flares) cuts Level-1 compute to $\le 20$ TFLOPs/ep and slashes total compute well below `153.35` TFLOPs/ep with zero SR regression **before** spending any training hours.
2. **Gate 2 (~5h Training):** Isolates whether zero-loss Direct Top-Down AdaLN (`RMSNorm(sg[Z^(2)_{k(t)}])`) measurably improves Level-1 dynamics (`val_p1 < 0.0318`, open-loop rollout NMSE `< 0.141`, and planning SR `> 40.0%`) before committing to full variable-$\Delta t$ training.
3. **Gate 3 (Full Matrix):** Cleanly separates the **training architecture** (`Fixed Stride 1b` vs. `Variable-Δt Suar`) from the **test-time planner** (`Sync H-JEPA` vs. `Async SuarSolver`) in a 2×2 design alongside `1a` baselines across FourRoom Distractors, Push-T, and OGBench Cube.

---

## 2. Research Questions & Which Arms Answer Them

| RQ | Research Question | Arms Compared (How It Is Answered) | Primary Evidence / Metrics | Notebooks / Configs Providing the Answer |
| :--- | :--- | :--- | :--- | :--- |
| **RQ1** | **Compute-Efficiency Without SR Regression (`SuarSolver`):** Can asynchronous event-driven L2 wakeups + constant-horizon $H_{\text{fixed}}=2$ L1 Driver slash planning FLOPs without losing SR%? | **Frozen-checkpoint planner comparison (Gate 1):**<br>• **`Sync H-JEPA`** (`HierarchicalSolver` baseline on `1b_varclip_s3_l2`, `153.35` TFLOPs/ep)<br>• **`SuarSolver` (Event-Driven)** (`h_fixed=2`, `every_step_replan=false`)<br>• **`SuarSolver` (`every_step_replan=true`)** *(isolates $H_{\text{fixed}}=2$ savings from sparse L2 wakeups)* | • 50-task closed-loop SR%<br>• L1 TFLOPs/ep ($\le 20.0$ target vs. `27.73`), L2 TFLOPs/ep, Total TFLOPs/ep (`<< 153.35`)<br>• L2 wakeups/ep (vs. `38.0`), `wake_reason` shares (`timeout < 10%`) | • [gate1_eval.ipynb](../notebooks/gate1_eval.ipynb)<br>• [fourroom_suar_gate1_s3.yaml](../h_jepa/config/eval/fourroom_suar_gate1_s3.yaml)<br>• [pusht_suar_gate1_s3.yaml](../h_jepa/config/eval/pusht_suar_gate1_s3.yaml) |
| **RQ2** | **$E^{(2)}$-Nullspace Distractor Immunity:** Does computing physics surprise in $E^{(2)}$-projected space prevent false L2 wakeups caused by uncontrollable distractors? | **FourRoom Distractors flare diagnostics (Gate 1 + Gate 3):**<br>• **`SuarSolver` (`E^(2)` surprise)** on FourRoom Distractors (`fourroom_tp35_d1`)<br>• **Unit & rollout checks** verifying distractor teleports do not correlate with `surprise` wakeups | • `surprise` wakeup rate & correlation with distractor teleports<br>• `arrival` dominance vs. `stall` / `timeout` | • [gate1_eval.ipynb](../notebooks/gate1_eval.ipynb)<br>• [test_suar_gate1_solver.py](../tests/test_suar_gate1_solver.py) |
| **RQ3** | **Zero-Loss Top-Down Conditioning:** Does injecting `RMSNorm(sg[Z^(2)])` via zero-init AdaLN improve Level-1 prediction and closed-loop control without a Mamba-2 dechunker? | **Matched stride-3 training isolation (Gate 2):**<br>• **`1b_varclip_s3_l2`** *(control: bottom-up only)*<br>• **`1b_varclip_s3_l2 + Direct Top-Down AdaLN`** *(proposed)*<br>• **`+ use_anchor_age_emb`** *(conditional ablation if Gate 2 is flat)* | • `val_p1` (`< 0.0318`, target $\le 0.025$)<br>• Open-loop rollout NMSE (`< 0.141`)<br>• 50-task planning SR% (`> 40.0%`) | • Gate 2 train config *(planned)*<br>• [fourroom_hjepa_varclip_s3_l2.yaml](../h_jepa/config/train/fourroom_hjepa_varclip_s3_l2.yaml) |
| **RQ4** | **Breaking the $L=2$ vs. $L=3$ Horizon Trade-Off (`Variable-Δt` Suar):** Can a single $L=2$ model trained with $\Delta t \in [2..5]$ + $\phi_{\Delta t}(\log \Delta t)$ match $L=3$ on long mazes while keeping $L=2$ manipulation precision? | **2×2 Matrix + `1a` Anchors (Gate 3):**<br>• **`{Fixed Stride 1b, Variable-Δt Suar} × {Sync H-JEPA, Async SuarSolver}`**<br>• **`1a_lewm`** (`L=1`), **`1a_baseline_l2`** (`L=2`), **`1a_baseline_l3`** (`L=3`)<br>• **`fixed_slider` + `trouble_fallback`** vs. **`joint_gd`** | • Planning SR% on FourRoom Distractors, Push-T, and OGBench Cube<br>• Per-$\Delta t$ `val_p2` across $\Delta t \in \{2,3,4,5\}$<br>• Total TFLOPs/ep & `stall` share | • Gate 3 train/eval configs *(planned)*<br>• Upstream `1a` configs (`*_lewm.yaml`, `*_hjepa_l2.yaml`, `*_hjepa_l3.yaml`) |

---

## 3. Master Experiment Matrix & Required Notebooks

> Status legend: `✅ Done` = finished · `🟡 Partial` = code/subset ready · `--` = not started.

### A. Pre-Flight Verification & Unit Tests (CPU)

| Status | Purpose | Scope | Command / Test Suite | Notes |
| :---: | :--- | :--- | :--- | :--- |
| ✅ Done | Gate 1 planner contract, calibration, flares, Phase 0/1 backbone & L2 X-Ray audit | CPU unit & DDP parity (`39` targeted tests) | `.venv/bin/pytest tests/test_suar_gate*.py tests/test_phase*.py tests/test_probe_latents_l2.py` | `39 passed` (includes `MaskedSIGReg` `n_act`-weighted parity, `pymunk==7.3.0`, and L2 rollout/GD audits) |

### B. Staged Validation Matrix (Gate 1 → Gate 2 → Gate 3)

| Status | Gate | Run / Arm | Benchmark | Platform & Budget | Exact Config / Target | Seeds | RQs Answered | Notebook / Entrypoint & Key Setting |
| :---: | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| ✅ Done | **Gate 1** *(Calib)* | **`SuarSolver` on `1b_varclip_s3_l2`** | FourRoom Distractors | Kaggle `T4`/`P100` *(0h train, eval only)* | `TARGET="fourroom_varclip_s3"` (`fourroom_suar_gate1_s3`) | `42` | RQ1, RQ2 | [gate1_eval.ipynb](../notebooks/gate1_eval.ipynb) (**PASS:** `max=3, a=1.1, H=2`: **`46.0%` SR**, **`95.52` TFLOPs/ep**, `18.16` wakes/ep) |
| ✅ `s42` | **Gate 1** *(Calib)* | **`SuarSolver` on `H-JEPA L2`** | FourRoom Distractors | Kaggle `T4` *(0h train, eval only)* | `TARGET="fourroom_official_s2"` (`fourroom_suar_gate1_s3`) | `42` *(+ `43, 44`)* | RQ1, RQ2 | [gate1_eval.ipynb](../notebooks/gate1_eval.ipynb) (`max=2, a=1.1, H=2`: **`80.0%` SR**, `39.44` wakes/ep — `a=1.1` too loose for `s=2`) |
| 🟡 Ready | **Gate 1** *(Calib)* | **`SuarSolver` on `H-JEPA L2`** | Push-T | Kaggle `T4` / Colab `T4`/`L4` *(0h train, eval only)* | `TARGET="pusht_official_s2"` (`pusht_suar_gate1_s3`) | `42` *(+ `43, 44`)* | RQ1 | [gate1_eval.ipynb](../notebooks/gate1_eval.ipynb) (`dt_slider=2.0`, `H_FIXED=2`; test `H_FIXED=3` if stall high) |
| ✅ Done | **Gate 1** *(Abl)* | **`SuarSolver` (`every_step_replan`)** | FourRoom Distractors | Kaggle `T4`/`P100` *(0h train, eval only)* | `TARGET="fourroom_varclip_s3"` + `EVERY_STEP_REPLAN=True` | `42` | RQ1 | [gate1_eval.ipynb](../notebooks/gate1_eval.ipynb) (`H_FIXED=3`: **`42.0%` SR**, `203.40` TFLOPs/ep) |
| ❌ Fail | **Gate 2** *(Main)* | **`1b_varclip_s3_l2 + Top-Down AdaLN`** | FourRoom Distractors | Kaggle `T4 x2` (`16-mixed`, `250k`, `4 ep`) | `fourroom_suar_gate2_adaln_s3` vs `1b_varclip_s3` | `42` | RQ3 | **CUT:** `val_p1` `0.1631` vs `0.0486`, `val_p2` `0.2394` vs `0.0795`, SR `0.0%` vs `38.0%` (`p < 1e-5`) |
| ⏭ Cut | **Gate 2** *(Abl)* | **`+ use_anchor_age_emb`** | FourRoom Distractors | — | — | — | RQ3 | Skipped after Gate 2 regressed severely; keep Suar bottom-up only |
| ❌ Fail | **Gate 3** *(Pilot)* | **`Variable-Δt Suar L=2` Pilot** | FourRoom Distractors | Kaggle `T4 x2` (`16-mixed`, `250k`, `4 ep`) | `fourroom_suar_l2` ($\Delta t \in \{2,3,4\}$ 50/50 homo/hetero) | `42` | RQ4 | **FAIL at `250k/4ep`:** `val_p1=0.0691`, `val_p2(dt3)=0.1121`, SR `10.0%` (`fb=True`) / `4.0%` (`dt=3, fb=False`) vs `1b` `38.0%` |
| 🟡 Ready | **Gate 3** *(Choice A)* | **`suar_l2_seqenc` (`SequenceEncoder` + `var_dt`)** | FourRoom Distractors | Kaggle `T4 x2` (`16-mixed`, `250k`, `7 ep`) | `fourroom_suar_l2_seqenc` (fixed `MaskedSIGReg`, `fb=False`) | `42` | RQ4 | [kaggle/fourroom_e2e_test.ipynb](../notebooks/kaggle/fourroom_e2e_test.ipynb) (`64aa24d`): Ep-4 & Ep-7 `dt=3`, Ep-7 `dt=4`, L1+L2 X-Ray, best+last ckpt zip |
| `--` | **Gate 3** *(Matrix)* | **2×2 Matrix + `1a` Anchors** | FourRoom Distractors | Colab `L4`/`A100` (`bf16-mixed`) | `fourroom_suar_l2` vs. `1b_varclip`, `1a_lewm`, `1a_l2`, `1a_l3` | `42, 43, 44` | RQ1–RQ4 | `{Fixed 1b, Variable-Δt Suar} × {Sync, Async SuarSolver}` + `joint_gd` eval |
| `--` | **Gate 3** *(Matrix)* | **2×2 Matrix + `1a` Anchors** | Push-T | Colab `L4`/`A100` (`bf16-mixed`) | `pusht_suar_l2` vs. `1b_varclip`, `1a_lewm`, `1a_l2`, `1a_l3` | `42, 43, 44` | RQ1, RQ4 | Pin `pymunk==7.3.0`; evaluate `H_fixed = 2` vs `3` & `trouble_fallback` |
| `--` | **Gate 3** *(Matrix)* | **2×2 Matrix + `1a` Anchors** | OGBench Cube | Colab `L4`/`A100` (`bf16-mixed`) | `cube_suar_l2` vs. `1b_varclip`, `1a_lewm`, `1a_l2`, `1a_l3` | `42, 43, 44` | RQ1, RQ4 | Proprio + visual `FusionEncoder` (`d_a = 5`) |

---

## 4. Notebook & Config Directory Guide

| Asset | Platform | Role | When to Run |
| :--- | :--- | :--- | :--- |
| [gate1_eval.ipynb](../notebooks/gate1_eval.ipynb) | Kaggle `T4`/`P100` or Colab `T4`/`L4` | Clones `hanriman/suar`, syncs `uv`, runs Gate 1 unit tests, downloads val dataset + HF checkpoint, runs resumable `eval.py`, prints scorecard & zips outputs | Gate 1 frozen-checkpoint planner checks (`fourroom_varclip_s3`, `fourroom_official_s2`, `pusht_official_s2`) |
| [gate2_train.ipynb](../notebooks/gate2_train.ipynb) | Colab `L4` / Kaggle `T4 x2` | Full Gate 2 Direct Top-Down AdaLN training + end-of-training `SuarSolver` eval & probing, with Drive/working auto-resume and per-cell + total timers | *(Superseded — Gate 2 CUT)* |
| [colab/gate3_choice_a.ipynb](../notebooks/colab/gate3_choice_a.ipynb) | Colab `L4` (`bf16-mixed`, `bs=128`) | Choice A full-scale notebook (`1M / 7 ep`): `suar_l2_seqenc`, `suar_l2`, and matched `1b_varclip_s3` control with Drive persistence, `dt=3/4` eval, and timers | **Held in reserve** — run only if Kaggle `250k` Choice A passes Go bar |
| [kaggle/fourroom_e2e_test.ipynb](../notebooks/kaggle/fourroom_e2e_test.ipynb) | Kaggle `T4 x2` | End-to-end matched FourRoom arm runner (`suar_l2_seqenc`, `suar_l2`, `1b_varclip_s3`, `gate2_adaln_s3`) with Ep-4 mid-run eval, `dt=3/4`, automated L1+L2 X-Ray probes (`scripts/probe_latents.py`), timers, metrics zip, and deduplicated best+last checkpoint zip | **Next run** (Option 1: `suar_l2_seqenc`, `250k / 7 ep`, `~9.5–10.5 h`) |
| [kaggle/pusht_e2e_test.ipynb](../notebooks/kaggle/pusht_e2e_test.ipynb) | Kaggle `T4 x2` | End-to-end matched Push-T arm comparison (`pymunk==7.3.0`, `pusht10k`/`pusht5k`/`pusht_full`) × (`sync`, `suar`) with `val_p1`/`val_p2`, SR%, FLOPs, flares, and timers | Fast matched Push-T pilot & arm comparison on Kaggle |
| [fourroom_suar_gate1_s3.yaml](../h_jepa/config/eval/fourroom_suar_gate1_s3.yaml) | Eval config | Gate 1 FourRoom eval (`SuarSolver`, `h_fixed=2`, `dt_slider=3.0`, `horizon_one_goal_cost_space=upper`, `auto_calibrate=true`) | Used by `gate1_eval.ipynb` / CLI `eval.py` for FourRoom Gate 1 |
| [pusht_suar_gate1_s3.yaml](../h_jepa/config/eval/pusht_suar_gate1_s3.yaml) | Eval config | Gate 1 Push-T eval (`SuarSolver`, `h_fixed=2`, `dt_slider=3.0`, `horizon_one_goal_cost_space=lower`, `auto_calibrate=true`) | Used by `gate1_eval.ipynb` / CLI `eval.py` for Push-T Gate 1 |
| [fourroom_hjepa_varclip_s3_l2.yaml](../h_jepa/config/train/fourroom_hjepa_varclip_s3_l2.yaml) | Train config | Fixed-stride $s=3$ `VarClip` control (`val_p1 = 0.0318`, `NMSE = 0.141`, `SR = 40.0%`) | Gate 2 reference control & base for Direct Top-Down AdaLN |

---

## 5. Current Status & Immediate Next Action

- **Completed:** **Gate 1 PASSED** (`46.0%` SR, `95.52` TFLOPs/ep on 7-ep `1b_varclip_s3` ckpt; `38.0%` SR on fresh `250k/4ep` ckpt). **Gate 2 FAILED & CUT** (`0.0%` vs `38.0%`, `p < 1e-5`). **Gate 3 Pilot (`suar_l2` w/ `CausalSegmentActionPooler`, `250k/4ep`) FAILED** (`10.0%` `fb=True` / `4.0%` `dt=3, fb=False` vs `38.0%`); `MaskedSIGReg` variable-`K_2` bin dilution confirmed and fixed (`28eeb35`), and Level-2 X-Ray + GD landscape audit added to [scripts/probe_latents.py](../scripts/probe_latents.py).
- **Next (Option 1 ready at `64aa24d`):** Run [notebooks/kaggle/fourroom_e2e_test.ipynb](../notebooks/kaggle/fourroom_e2e_test.ipynb) (`suar_l2_seqenc`, `250k`, `7 ep`, `fb=False`, Ep-4 & Ep-7 X-Ray + `dt=3`/`dt=4` evals, best+last ckpt zip) and apply the Go/No-Go bar: scale to `1M` / Colab `L4` only if `dt=3` closes the gap to `1b` **and** `dt=4` improves FourRoom reach/SR; otherwise cut Variable-$\Delta t$ and pivot to Option B (`SuarSolver` + blind-periodic refresh control + `s=2` calibration + `pusht_official_s2`).
