# Suar — Architecture & Implementation Design Specification

**Project Name:** **Suar** (*suar* — Indonesian for *beacon / signal flare*)
**Scope:** Minimalist $L = 2$ Variable-Jump, Bidirectional Hierarchical JEPA World Model with Closed-Loop Event-Driven Control
**Status:** Design Specification (v1.0.1 — Clean-Slate Successor to NadiJEPA v3)
**Primary Benchmarks:** FourRoom Distractors, Push-T, OGBench Cube ($L = 2$ trained; benchmarked against pretrained Official H-JEPA $L = 2$ and $L = 3$)

---

## 1. Executive Thesis & Motivation

Original **H-JEPA** forces every environment, trajectory phase, and planning tick onto a rigid fixed stride ($s = 2$: 10 raw frames at $L = 2$, 20 raw frames at $L = 3$) and a strictly one-way (bottom-up) world model. This creates an architectural depth trade-off: $L = 2$ preserves fine manipulation precision (Push-T 45.3% paper / 34.7% reproduced) but lacks lookahead on long-horizon mazes (FourRoom 81.3%), whereas $L = 3$ solves long mazes (FourRoom 96.0%) at the cost of collapsing fine contact manipulation (Push-T 17.3%).

**NadiJEPA v3** attempted to solve this by bolting H-Net-style Dynamic Chunking onto H-JEPA (2-layer Mamba-2 outer encoder, detached Momentum-Surprise router, EMA quantile bisection, `ScalarDurationHead`, Mamba-2 `ResidualDechunker`, and 3 auxiliary losses). Controlled FourRoom-Mini ablations revealed three structural flaws in v3:

* **Detached routing did not earn its complexity:** Under matched stride-3 controls, v3 tied fixed-stride VarClip statistically (44.0% vs. 40.0%) while burning higher total compute (173.2 vs. 153.3 TFLOPs/ep) and pinning 72.8% of chunks onto the `min_chunk_dt = 2` cooldown floor.
* **L2 compute savings bled into L1:** Stretching upper chunk spans inflated Level-1 subgoal horizons to `L1_h = 4–5`, pushing Level-1 planner cost from 13.4–27.7 TFLOPs/ep up to 78.4–103.2 TFLOPs/ep.
* **Training-time routing is ill-posed without goals:** Reward-free offline trajectories have no single "correct" boundary; trying to predict boundaries via an action-free router during training introduces circularity, calibration fragility, and auxiliary loss overhead.

**Suar** strips away every v3 heuristic and replaces them with four first-principles mechanisms while returning to LeWorldModel / H-JEPA's minimalist **two-term objective (`MSE + SIGReg`)**:

1. **Native $\Delta t$-Conditioned Upper World Model:** Train Level 2 across random variable jump spans ($\Delta t \in [2 \dots 5]$ ticks, i.e. 10–25 raw frames; configurable up to 6 / 30 frames) with explicit duration conditioning $\phi_{\Delta t}(\log \Delta t_k)$—allowing a **single $L = 2$ model** to span both H-JEPA $L = 2$'s contact precision and H-JEPA $L = 3$'s macro lookahead.
2. **Direct Top-Down AdaLN Bridge (Zero Extra Loss):** Feed the active causal Level-2 state directly down into Level 1's predictor via `RMSNorm(sg[Z^(2)])` + zero-initialized AdaLN projection—retaining Level-1 dynamics gains without a Mamba-2 dechunker or $\mathcal{L}_{\text{dechunk}}$.
3. **Fixed-Horizon Progress Driver ($O(1)$ L1 Compute):** Lock Level-1 MPC to a constant tiny lookahead ($H_{\text{fixed}} = 2$, or `3` for manipulation) using a strictly positive-gradient `smooth-min` closest-approach cost, completely decoupling Level-1 compute from Level-2 jump length.
4. **Zero-Parameter Bottom-Up Wakeups ("Flares"):** Eliminate the learned router and duration head. Level 2 drops a top-down beacon ($z_{\text{sub}}^{(2)}$) and sleeps until real-world bottom-up feedback fires one of three calibrated triggers: **Arrival**, **Stall**, or **$E^{(2)}$-Filtered Physics Surprise**.

---

## 2. Architecture & Training Specification ($L = 2$)

### 2.1 Single-Pass Training Dataflow

```text
INPUTS (Variable-length HDF5 clip, 1 tick = 5 raw env steps, T = 16, B = 128)
  Pixels o_{0:T-1}   : float [B, T, 3, 224, 224]     Validity mask m^(1) : bool [B, T]
  Raw actions a_{0:T-2} : float [B, T-1, 5 * d_a]

1. POINTWISE BOTTOM-UP ENCODING
   o_{0:T-1} ──► E^(1) (ViT-Tiny + BN1d Projector) ──► Z^(1) [B, T, 192]
   a_{0:T-2} ──► A^(1) (Primitive Action MLP)      ──► A^(1) [B, T-1, d_a1]
   Z^(1)     ──► E^(2) (Pointwise MLP w=1 + identity) ► Y^(2) [B, T, 192]  (distractor-filtered)

2. VARIABLE-JUMP PARTITIONING (No learned router)
   Sample monotonic spans t_0 < t_1 < ... < t_{K-1} within valid m^(1) (Δt_k ∈ [Δ_min..Δ_max])
   ├─ Boundary states : Z^(2)_k = Y^(2)_{t_k}         [B, K_2, 192], mask m^(2) [B, K_2]
   ├─ Jump durations  : Δt_k = t_{k+1} - t_k          [B, K_2-1] ──► φ_Δt(log Δt_k) [B, K_2-1, d_cond]
   └─ Macro-actions   : A^(2)_k = CausalSegPooler(A^(1), seg_mask) ──► [B, K_2-1, 4]  (4-DOF)

3. LEVEL-2 PREDICTION (Δt-Conditioned ARPredictor)
   cond_k = act_emb(A^(2)_k) + φ_Δt(log Δt_k)
   Ẑ^(2)_{1:K-1} = F^(2)(Z^(2)[:, :-1], cond, attn_mask(m^(2)))        [B, K_2-1, 192]
   L_L2 = MaskedMSE(Ẑ^(2), Z^(2)[:, 1:]) + λ_sig · MaskedSIGReg(Z^(2), m^(2))

4. DIRECT TOP-DOWN BRIDGE & LEVEL-1 PREDICTION
   Causal anchor: k(t) = max{k : t_k <= t}   (strictly causal; zero future leakage)
   c_t = RMSNorm(sg[ Z^(2)_{k(t)} ])         [B, T-1, 192]  (+ optional φ_age(t - t_{k(t)}))
   Ẑ^(1)_{1:T-1} = F^(1)(Z^(1)[:, :-1], A^(1) + zero_proj_adaln(c_t), attn_mask(m^(1)))
   L_L1 = MaskedMSE(Ẑ^(1), Z^(1)[:, 1:]) + λ_sig · MaskedSIGReg(Z^(1), m^(1))

TOTAL OBJECTIVE:  L_total = L_L1 + L_L2
```

### 2.2 Module & Tensor Specification (FourRoom / Push-T / OGBench Cube)

| Module | Layer / Block Definition | Input Shape & Type | Output Shape & Type | Notes |
| --- | --- | --- | --- | --- |
| **Inputs** | Fork-safe variable-length HDF5 clip (`T = 16`, `min_frames = 4`, `clip_start_stride = 3`) | `o`: `float [B, 16, 3, 224, 224]`<br>`a`: `float [B, 15, 5·d_a]`<br>`m^(1)`: `bool [B, 16]` | — | `d_a = 2` (FourRoom/Push-T), `5` (Cube); right-aligned padding |
| **L1 Encoder ($E^{(1)}$)** | `ViT-Tiny` (12L, 3H, `p=14`, `[CLS]`, `use_mask_token=False`) + 1-layer MLP Projector (`BatchNorm1d(2048)` $\to$ `192`) | `o`: `[B, T, 3, 224, 224]` | `Z^(1)`: `float [B, T, 192]` | Chunk-checkpointed (`encode_chunk_size=128` on < 60 GB GPUs); paired with `BatchNormRefreshCallback` |
| **L1 Action Enc ($A^{(1)}$)** | Linear / MLP primitive encoder | `a`: `[B, T-1, 5·d_a]` | `A^(1)`: `float [B, T-1, d_a1]` | Encodes 5 raw steps per tick |
| **L2 Encoder ($E^{(2)}$)** | Pointwise MLP (`w = 1`, action-free) + `identity` Projector | `Z^(1)`: `[B, T, 192]` | `Y^(2)`: `float [B, T, 192]` | Single-frame goal encoding parity `< 1e-6`; strips uncontrollable distractors without BN target drift |
| **Span Partitioner** | Vectorized monotonic span sampler (no learnable weights) | `m^(1)`: `bool [B, T]` | `t_idx`: `int [B, K_2]`<br>`m^(2)`: `bool [B, K_2]`<br>`Δt`: `int [B, K_2-1]` | Always anchors `t_0 = 0`; samples variable spans in `[Δ_min..Δ_max]` |
| **Duration Embed ($\phi_{\Delta t}$)** | Sinusoidal Fourier features (16–32 freqs) of $\log(\Delta t_k)$ + 2-layer MLP (`SiLU`), **zero-init final linear** | `log(Δt)`: `float [B, K_2-1]` | `e_dt`: `float [B, K_2-1, d_cond]` | Added directly to `F^(2)` AdaLN conditioning; smooth w.r.t. $\Delta t$ for optional joint GD |
| **L2 Action Pooler ($A^{(2)}$)** | 1-layer Causal Segment-Masked Transformer (`d=128`, 4H, FFN `256`, SinEmb `rel_pos`, `pre_out_ln`, `final_ln=False` $\to$ `Linear(128, 4)`) | `A^(1)`: `[B, T-1, d_a1]`<br>`seg_mask`: `bool [B, 1, T-1, T-1]` | `A^(2)`: `float [B, K_2-1, 4]` | 4-DOF readout (`final_ln=False`) |
| **L2 Predictor ($F^{(2)}$)** | $\Delta t$-Conditioned `ARPredictor` (FourRoom: `4L/8H/1024`; Push-T & Cube: `6L/16H/2048`; `w=192`, 1D RoPE + AdaLN) + `BN1d` Projector | `Z^(2)[:, :-1]`, `A^(2)`, `e_dt`, `m^(2)` | `Ẑ^(2)`: `float [B, K_2-1, 192]` | Explicit `attn_mask` (`is_causal=False`); updates $\Delta t$-bucketed empirical macro-action ring buffer |
| **Top-Down Bridge** | Causal anchor gather ($k(t) = \max\{k : t_k \le t\}$) + `RMSNorm(sg[·])` + `Linear(192, d_cond)` (**zero-init**) | `Z^(2)`: `[B, K_2, 192]` | `c_t`: `float [B, T-1, d_cond]` | Zero auxiliary loss; optional `use_anchor_age_emb` ($\phi_{\text{age}}(t - t_{k(t)})$) gated on Gate 2 |
| **L1 Predictor ($F^{(1)}$)** | Causal `ARPredictor` (`6L/16H/2048`, `w=192`, 10% dropout, 1D RoPE + AdaLN) + `BN1d` Projector | `Z^(1)[:, :-1]`, `A^(1)`, `c_t`, `m^(1)` | `Ẑ^(1)`: `float [B, T-1, 192]` | Predicts 1 tick (5 raw steps) ahead |

Config baselines (encoder, projector, predictor widths, and $\lambda_{\text{sig}}$) match H-JEPA / LeWM parity across FourRoom, Push-T, and OGBench Cube.

### 2.3 Span Sampling Policy (Training)

To ensure sufficient Level-2 transitions per `T = 16` clip while covering long jumps cleanly:

* **Default range:** Start at $\Delta t_k \in \{2, 3, 4\}$ (10–20 raw frames, covering the full H-JEPA $L=2$ to $L=3$ spectrum) with **50% homogeneous-$\Delta t$ clips + 50% heterogeneous-$\Delta t$ clips** before expanding to `dt_max = 5` (weighted `[0.35, 0.30, 0.20, 0.15]`) or `dt_max = 6`.
* **Tail handling:** Starting at `t_0 = 0`, advance `t_{k+1} = t_k + Δt_k` while `t_{k+1} < valid_len`. If the remaining tail satisfies `2 <= (valid_len - 1) - t_k <= dt_max`, append the final valid frame `valid_len - 1` so clip endpoints are never wasted.
* **$\Delta t$-Bucketed Empirical Action Ring Buffer:** Maintain separate fixed-size FIFO buffers `(1000, 4)` per integer $\Delta t \in [\Delta_{\min}, \Delta_{\max}]$ populated during training from valid transitions, ensuring test-time GD initialization matches the exact $\Delta t$ being planned.

### 2.4 Loss Function & Normalization Parity

$$\mathcal{L}_{\text{total}} = \sum_{\ell \in \{1, 2\}} \left( \operatorname{MaskedMSE}\!\left(\hat{Z}^{(\ell)},\; Z^{(\ell)}_{:, 1:},\; m^{(\ell)}_{\text{trans}}\right) + \lambda_{\text{sig}} \cdot \operatorname{MaskedSIGReg}\!\left(Z^{(\ell)},\; m^{(\ell)}\right) \right)$$

* **$\lambda_{\text{sig}}$:** `0.18` (FourRoom), `0.09` (Push-T, OGBench Cube) — float32 Epps–Pulley test ($M = 1024$ projections, rank-0 broadcast, DDP valid-count weighting, `n_min = 16`).
* **BatchNorm Refresh:** Retain `BatchNorm1d(2048)` projectors + DDP-synced `BatchNormRefreshCallback` before every `validate()` and checkpoint dump to prevent Step-0 static-background collapse and Ep 0–5 eval drift.
* **Deleted from NadiJEPA v3:** `OuterMambaEncoder`, `MomentumSurpriseRouter`, `CosineRouter`, `ResidualDechunker`, `ScalarDurationHead`, `mamba2_wrapper.py`, $\mathcal{L}_{\text{surp}}$, $\mathcal{L}_{\text{ratio}}$, $\mathcal{L}_{\text{dechunk}}$, $\mathcal{L}_{\text{dur}}$, and `H_chk` dual-stream injection.

---

## 3. Test-Time Closed-Loop Control (`SuarSolver`)

All model weights are **frozen** at test time. Control executes as an asynchronous two-level MPC loop (1 tick = 5 real environment steps).

### 3.1 Offline Validation-Quantile Calibration

Before evaluation (persisted in eval artifacts alongside checkpoint metadata), run a single no-grad pass over held-out validation episodes:

1. **Arrival Radius ($\epsilon_{\text{arr}}$):**

$$\epsilon_{\text{arr}} = \alpha_{\text{arr}} \cdot \operatorname{median}\!\left(\left\|y_{t+1}^{(2)} - y_t^{(2)}\right\|_2\right) \qquad (\text{default } \alpha_{\text{arr}} = 0.75)$$

2. **$E^{(2)}$-Filtered Physics Surprise Threshold ($\tau_{\text{surp}}$):**
Compute 1-step teacher-forced prediction error **projected through $E^{(2)}$**:

$$e_t = \left\|y_{t+1}^{(2)} - E^{(2)}\!\left(\hat{z}_{t+1}^{(1)}\right)\right\|_2, \qquad \tau_{\text{surp}} = \mu_e + \kappa \sigma_e \qquad (\text{default } \kappa = 3.0)$$

3. **Smooth-Min Temperature Scale ($\gamma$):**

$$\gamma_{\text{cal}} = \max\!\left(1.0,\; 0.25 \cdot \operatorname{median}\!\left(\left\|y_{t+1}^{(2)} - y_t^{(2)}\right\|_2^2\right)\right)$$

### 3.2 Per-Tick Execution Loop ($t = 0, \dots, T_{\text{budget}} - 1$)

**Initialization ($t = 0$):** Encode $o_0, o_g$ pointwise bottom-up to $(z_0^{(1)}, y_0^{(2)})$ and $(g^{(1)}, g^{(2)})$, and set `wake_L2 = True`, `wake_reason = "init"`.

#### Stage A — Conditional Level-2 Navigator (Runs *only* for envs where `wake_L2 == True` and not in horizon skip)

1. **Select Planning Jump Size ($\Delta t_{\text{plan}}$):**
   - *Mode 1 — `fixed_slider` + Trouble Fallback (Default):* Set $\Delta t_{\text{plan}} = \Delta t_{\text{slider}}$. When `enable_trouble_fallback=True` and `wake_reason` includes `"stall"`, `"surprise"`, or `"timeout"`, drop to `fallback_dt` (`2.0`) for that replan.
   - *Mode 2 — `joint_gd` (Gate 3+ Ablation):* Jointly optimize continuous $\log \Delta t$ and $a^{(2)}$ within empirical queue bounds.
2. **Horizon Decay & Level-Skip:**

$$H_2 = \min\!\left(H_{\text{cap}},\; \max\!\left(1,\; \left\lceil \frac{T_{\text{rem}}}{\Delta t_{\text{plan}}} \right\rceil\right)\right) \qquad (H_{\text{cap}} = 12)$$

If $H_2 = 1$, latch level-skip and preserve `horizon_one_goal_cost_space` (`upper` vs. `lower`) cleanly across all remaining ticks.
3. **Trajectory Optimization (`GradientSolver`):** Initialize $N = 100$ parallel candidate plans and run AdamW through frozen $F^{(2)}$ minimizing $\|\hat{z}_{H_2}^{(2)} - g^{(2)}\|_2^2$.
4. **Latch Beacon & Causal Top-Down Anchor:** Set $z_{\text{sub}}^{(2)} = \hat{z}_1^{(2),*}$, $c_{\text{anchor}} = \operatorname{RMSNorm}(y_t^{(2)})$, reset `elapsed = 0`, `stall_count = 0`, $D_{\text{best}} = \|y_t^{(2)} - z_{\text{sub}}^{(2)}\|_2$, `wake_L2 = False`.

#### Stage B — Fixed-Horizon Level-1 Progress Driver (Runs every tick, $O(1)$ Compute)

1. **Constant Tiny Horizon:** $H_1 = \min(H_{\text{fixed}}, T_{\text{rem}})$ with $H_{\text{fixed}} = 2$ (FourRoom) or `2–3` (Push-T / Cube), strictly invariant to $\Delta t_{\text{plan}}$.
2. **Smooth-Min Closest-Approach Objective:** Minimize:

$$d_\tau = \left\|E^{(2)}\!\left(\hat{z}_\tau^{(1)}\right) - z_{\text{sub}}^{(2)}\right\|_2^2, \qquad \mathcal{C}_{\text{prog}}^{(1)} = -\gamma \operatorname{logsumexp}_{\tau=1}^{H_1}\!\left(-\frac{d_\tau}{\gamma}\right)$$

3. **Cache 1-Step Prediction:** Record winning action $a_0^{(1),*}$ and its 1-step expectation $\hat{z}_{t+1}^{(1)}$.

#### Stage C — Evaluate Bottom-Up Flares (On $t > 0$ before Stage A)

Compute $D_t = \|y_t^{(2)} - z_{\text{sub}}^{(2)}\|_2$ and $e_t = \|y_t^{(2)} - E^{(2)}(\hat{z}_{t}^{(1)})\|_2$, increment `elapsed += 1`, update `d_best`/`stall_count` using $\delta_{\text{prog}} = 0.02$, and set `wake_L2 = True` if any flare triggers (`arrival`, `surprise`, `stall`, `timeout`).

---

## 4. Known Failure Modes & Built-In Guardrails

| Failure Mode | Observable Symptom | Baked-In Guardrail | Verification Gate |
| --- | --- | --- | --- |
| **Hallucinated L2 teleporting (OOD 4D actions)** | Low L2 GD cost, immediate repeated L1 stalls | `fixed_slider` default; empirical ring-buffer initialization and `[q02, q98]` GD clipping | Gate 3 |
| **2-step Driver trapped in local minima** | High `stall` share at doorways / T-block contact | Automatic fallback to $\Delta t_{\text{plan}} = 2.0$ upon trouble wakeups; test `H_fixed = 3` if needed | Gate 1 |
| **FourRoom distractor false wakeups** | `surprise` wakeups correlate with blue-dot teleports | Compute surprise in $E^{(2)}$-projected space | Gate 1 |
| **Wakeup thrashing or blindness** | L2 wakeup rate > 75% or frequent timeouts | Validation-quantile calibration for $\epsilon_{\text{arr}}$, $(\mu_e, \sigma_e)$, and $\gamma_{\text{cal}}$ | Gate 1 |
| **Long-jump compression blur & clip starvation** | Per-$\Delta t$ `val_p2` spikes sharply at $\Delta t \ge 5$ | Start with $\Delta t \in \{2,3,4\}$ (50/50 homo/hetero), log per-$\Delta t$ val MSE | Gate 3 |
| **Stale Direct Top-Down AdaLN anchor** | `val_p1` / rollout NMSE fails to beat `1b_varclip_s3_l2` | Isolate in Gate 2 (`val_p1 < 0.0318`, `NMSE < 0.139`); add $\phi_{\text{age}}$ only if needed | Gate 2 |

---

## 5. GPU-Efficient Staged Validation Plan (Budget-First)

### Gate 1 — Planner Contract Verification (0h Training)

* **Goal:** Validate `SuarSolver` (Fixed-Horizon Progress Driver + Arrival / Stall / $E^{(2)}$-Surprise flares) on saved fixed-stride checkpoints (`1b_varclip_s3_l2` / `1b_varclip_l2`) across 50 fixed tasks.
* **Pass Criteria:**
  - Level-1 planner compute drops below **$\le 20$ TFLOPs/ep** (`H_fixed = 2`).
  - Total TFLOPs/ep drops decisively below `1b_varclip_s3_l2` (**153.3 TFLOPs/ep**) with clean `wake_reason` breakdown (`arrival` dominant, `surprise` immune to $E^{(2)}$-nullspace distractors, `timeout` < 10%) and zero SR regression.

### Gate 2 — Direct Top-Down AdaLN Isolation (1 Short Run, ~5h)

* **Goal:** Test whether zero-loss Direct Top-Down AdaLN improves Level-1 dynamics over plain `1b_varclip_s3_l2` (`val_p1 = 0.0318`, `NMSE = 0.141`, `SR = 40.0%`).
* **Pass Criteria:** `val_p1` drops substantially below `0.0318` (target $\le 0.025$), with measurable open-loop rollout NMSE and planning SR improvement. If flat, evaluate `use_anchor_age_emb` or cut Top-Down AdaLN before Gate 3.

### Gate 3 — Full Suar $L = 2$ Prototype & Benchmark Matrix

* **Pilot (Kaggle T4 x2) & Full Matrix (Colab L4/A100 `bf16-mixed`):**
  Clean 2×2 unconfounded isolation (`{Fixed Stride 1b, Variable-Δt Suar} × {Sync H-JEPA, Async SuarSolver}`) alongside `1a_lewm`, `1a_baseline_l2`, `1a_baseline_l3`, `every_step_replan`, and `joint_gd` eval-only ablations.

---

## 6. Design Review Amendments (v1.0.1)

Applied prior to implementation after cross-checking against the NadiJEPA empirical logs:

1. **Corrected Gate 2 Baseline Bar:** Plain `1b_varclip_s3_l2` achieved `val_p1 = 0.0318`, `open_loop_nmse = 0.141`, `SR = 40.0%` (`0.0394` was `1b_varclip_l2` at `s=2`). Gate 2 compares against `0.0318 / 0.141`.
2. **$E^{(2)}$ Projector Parity (`identity`):** Upper state encoder $E^{(2)}$ uses `projector.type: identity` (matching H-JEPA `fourroom_hjepa_l2.yaml`) instead of `BatchNorm1d`, preventing BN running-stat drift in the L2 prediction target space $Y^{(2)}$.
3. **Calibrated `smooth-min` Temperature ($\gamma$):** Default `gamma_mode: calibrated` computes $\gamma_{\text{cal}} = \max(1.0, 0.25 \cdot \operatorname{median}(\|\Delta y^{(2)}\|_2^2))$ during validation calibration (with `gamma_mode: dim` toggle for $0.25 D$). Monitor `stall` share at $H_{\text{fixed}} = 2$ vs. `3`.
4. **Span Sampling Curriculum for Gate 3:** Start with $\Delta t \in \{2, 3, 4\}$ using 50% homogeneous-$\Delta t$ clips (matching `fixed_slider` rollouts) and 50% heterogeneous-$\Delta t$ clips before stretching to `dt_max = 5/6`.
5. **Gate 1 on Fixed-Stride Checkpoints:** Fixed-stride checkpoints use `SequenceEncoder` (`max_chunk = stride + 1`) and no `duration_embed`, so Gate 1 runs with `enable_trouble_fallback: false` (`dt_slider = 3.0` matching `s=3`) to cleanly isolate the asynchronous `SuarSolver` flare controller + $H_{\text{fixed}} = 2$ Progress Driver at 0h training cost.
6. **Empirical Queue Bounds (`[q02, q98]`):** `GradientSolver` already clips candidate actions to `[q02, q98]` of the empirical action queue; keep `joint_gd` strictly secondary until `fixed_slider` passes Gate 3.
