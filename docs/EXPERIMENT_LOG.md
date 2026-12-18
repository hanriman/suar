# Suar — Experiment Log

Tracks staged validation runs across **Gate 1**, **Gate 2**, and **Gate 3** as defined in [SUAR_SPEC.md](SUAR_SPEC.md).

---

## Reference Baselines

| Run | Env | `val_p1` | `open_loop_nmse` | SR (%) | L1 TFLOPs/ep | Total TFLOPs/ep | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1b_varclip_s3_l2` | FourRoom Distractors | `0.0318` | `0.141` | `40.0%` | — | `153.3` | Fixed-stride $s=3$ control |
| `1a_baseline_l2` (paper / repro) | Push-T | — | — | `45.3%` / `34.7%` | — | — | Official H-JEPA $L=2$ |
| `1a_baseline_l3` | FourRoom / Push-T | — | — | `96.0%` / `17.3%` | — | — | Official H-JEPA $L=3$ |

---

## Gate 1 — `SuarSolver` Planner Verification (0h Training)

**Goal:** Isolate asynchronous `SuarSolver` flares (`arrival`, `stall`, $E^{(2)}$-filtered `surprise`, `timeout`) and the fixed-horizon Level-1 Progress Driver ($H_{\text{fixed}} = 2$) on frozen `1b_varclip_s3_l2` checkpoints (`dt_slider = 3.0`, `enable_trouble_fallback = false`).

**Pass Criteria:**
- Level-1 planner compute $\le 20$ TFLOPs/ep (`h_fixed = 2`).
- Total TFLOPs/ep decisively below `153.3` TFLOPs/ep (`1b_varclip_s3_l2`).
- Clean `wake_reason` breakdown (`arrival` dominant, `surprise` immune to $E^{(2)}$-nullspace distractors, `timeout < 10%`) and zero SR regression.

| Date | Config | Checkpoint | `num_eval` | SR (%) | L1 TFLOPs/ep | L2 TFLOPs/ep | Total TFLOPs/ep | `arrival` / `stall` / `surprise` / `timeout` (%) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| — | `fourroom_suar_gate1_s3` | `fourroom_hjepa_varclip_s3_l2` (`seed42`) | 50 | — | — | — | — | — | Pending |
| — | `pusht_suar_gate1_s3` | `pusht_hjepa_varclip_s3_l2` (`seed42`) | 50 | — | — | — | — | — | Pending |

### Gate 1 Calibration & Observations
* _Add `suar_calibration` values (`eps_arr`, `tau_surp`, `calibrated_gamma`) and key observations here._

---

## Gate 2 — Direct Top-Down AdaLN Isolation (~5h Training)

**Goal:** Test whether zero-loss Direct Top-Down AdaLN (`RMSNorm(sg[Z^(2)])` + zero-init linear) improves Level-1 dynamics over plain `1b_varclip_s3_l2` (`val_p1 = 0.0318`, `open_loop_nmse = 0.141`, `SR = 40.0%`).

**Pass Criteria:** `val_p1 < 0.0318` (target $\le 0.025$), measurable open-loop rollout NMSE and SR improvement.

| Date | Run Name | Env | `val_p1` | `open_loop_nmse` | SR (%) | Notes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| — | `fourroom_suar_gate2_adaln_s3` | FourRoom Distractors | — | — | — | `RMSNorm(sg[Z^(2)])` + zero-init AdaLN | Pending |

---

## Gate 3 — Full Suar $L=2$ Prototype & Benchmark Matrix

**Goal:** Evaluate variable-$\Delta t$ $L=2$ training ($\phi_{\Delta t}(\log \Delta t)$, `CausalSegmentActionPooler`, $\Delta t$-bucketed queues) across FourRoom Distractors, Push-T, and OGBench Cube.

| Date | Run Name | Env | Solver | `val_p1` | `val_p2` | SR (%) | Total TFLOPs/ep | Notes | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| — | — | — | — | — | — | — | — | — | Pending |
