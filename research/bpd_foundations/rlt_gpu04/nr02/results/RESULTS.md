# BPD-NR02: Numerical Perturbation Amplification Results (Root 1262410)

## Scope, Evidence Tier, and Scientific Boundaries

- **Experiment ID**: `BPD-NR02` (starting from verified NR01 commit `047df32ec1b5b93a4a1e38a7316dfcb2c2e206da`).
- **Pinned GPU-04 core source SHA-256 (LF-canonical)**: `f98816de5df5bd5b1b4c297ced1b2642870c3469e49cd55bcb5669c46fc68b63` (historical `experiment.py`, `rlt_gpu01/gym.py`, `rlt01/lens.py`, `fdn03/causal.py`, and `trm_sudoku.py` untouched).
- **Evidence tier**: Post-readout engineering diagnostic within **one already-exposed root (`1262410`)** (`new independent n = 0`). All 102 full diagnostic fits are repeated measurements within root `1262410`. Crossed checkpoints and all Phase 2 perturbations are explicitly labeled **synthetic diagnostic interventions**.
- **Scientific status**: Confirmation remains **SEALED**. The original RLT-GPU-04 registered verdict (`+0.586 pp`, failed shuffle veto, EvalMath `PILOT_EFFECT_BELOW_FLOOR`, BLOCKED) remains completely unchanged.

---

## Executive Causal Finding

**The historical `-50.78125 pp` cross-host swing on root `1262410` is NOT a GPU hardware effect, NOT a recurrent forward-pass instability, and NOT an intervention-geometry failure. It is 100% caused by an AdamW optimization bifurcation during the 96-step direction-lens fit triggered by the tiny `||Δ||₂ = 7.34 × 10⁻⁶` CPU teacher-weight difference, and then magnified ~6× by the discrete train static baseline-selection switch (`grid4 → grid0`).**

Specifically:

1. **Zero GPU hardware causality (Phase 1)**:
   - Running the verified **5080 CPU checkpoint (`coherent_A`)** on the **RTX 3050** reproduces the historical 5080 outcome **to the exact single count on all 14 held arms and all 7 train selection arms** (`selected=grid4`, `adaptive=28/128`, `grid4=22/128`, `grid0=19/128`, `shuffle=28/128`, `primary=+4.6875 pp`, 3/3 byte-identical repeats).
   - Running the verified **3050 CPU checkpoint (`coherent_B`)** on the **RTX 3050** reproduces the historical 3050 outcome **to the exact single count on all 14 held arms and exact argmax flip counts** (`141/159/90` flips on held `grid0`/`grid4`/`adaptive`, `selected=grid0`, `adaptive=17/128`, `grid0=76/128`, `grid4=14/128`, `primary=-46.09375 pp`, 3/3 byte-identical repeats).
2. **Teacher weights (`7.34 × 10⁻⁶`), not prefix states (`7.17 × 10⁻⁴`), causally reproduce the historical instability**:
   - Despite `||Δ_prefix||₂` being **~98× larger** than `||Δ_teacher||₂`, swapping only prefix states (`crossed_A_teacher_B_prefix`) stays in the `grid4` basin (`+2.34375 pp`, `adaptive=26/128`, `grid4=23/128`, `grid0=20/128`).
   - Swapping only the `7.34 × 10⁻⁶` teacher-weight difference (`crossed_B_teacher_A_prefix`) causally reproduces the entire catastrophic transition (`selected=grid0`, `adaptive=17/128`, `grid0=82/128`, `grid4=14/128`, `primary=-50.78125 pp`, `-55.47 pp` swing).
3. **Pure recurrent forward propagation is well-conditioned (zero pre-refit flips across all 102 fits)**:
   - Under coherent A's frozen lens and allocators (before refitting), **zero argmax flips** occur on any key train or held arm across all 102 fits (`0` flips even at `4×` perturbations: `2.94 × 10⁻⁵` teacher weights and `2.87 × 10⁻³` prefix states). Every fit retains `pre_refit selected=grid4` and `primary=+4.6875 pp`.
   - Forward empirical gain at `1.0×` is modest and smooth: `L0: 0× → H1: 33.1× → L1: 29.5× → L1_edit: 28.1× → H2: 102.8× → L2: 118.7× → adaptive logits: 97.3×` (`max_abs = 8.0 × 10⁻⁵` vs tightest held adaptive margin `0.0222`).
4. **Sharp AdamW direction-lens bifurcation (steps 44–64) + discrete selection amplification**:
   - During the 96-step AdamW direction-lens fit, `||θ_lens(t) − θ_A(t)||₂` grows gently through step 32 (`3.95e-8 → 5.38e-5`), crosses an optimization separatrix between steps 44 and 54 (at step 52 `grad_norm` jumps `1.51 → 3.40`), explodes **~2,850×** by step 64 (`0.1534`), and collapses into a second attractor (`grid0` train loss drops by `-4.30` nats; `||θ_lens(95) − θ_A(95)||₂ = 0.960`, a **~1.3 × 10⁵×** parameter amplification and **~4.5 × 10⁶–1.1 × 10⁷×** logit amplification).
   - Once in the `grid0` attractor, fixed-`grid4` contrast shifts only `-2.34 pp` (`28→17` vs `22→14`), whereas the discrete train selection switch (`grid4` `8/40→2/40` vs `grid0` `4/40→21–23/40`) adds **`-42.19` to `-53.12 pp`**.
5. **Generic basin-boundary instability (triggered by norm-matched random directions too)**:
   - In the measured `B − A` teacher-weight direction, the bifurcation occurs already at **`0.5×`** (`3.70 × 10⁻⁶`, `-42.97 pp`), persists at **`1.0×`** (`-50.78 pp`) and **`2.0×`** (`-32.03 pp`), and folds back to the `grid4` basin at **`4.0×`** (`+3.91 pp`) — characteristic of a folded nonlinear separatrix.
   - Norm-matched **random** directions with near-zero cosine (`|cos| < 0.03`) to `B − A` also fall into the exact same `grid0` attractor (`-35` to `-45 pp`): `1/8` at `1.0×`, `3/8` at `2.0×`, `1/8` at `4.0×` for `teacher_weights`, and `1/8` at each of `1.0×`, `2.0×`, `4.0×` for `prefix_states`. Thus the instability is a **structural ill-conditioning of the 96-step AdamW lens optimization on root `1262410`**, not an adversarial property unique to the exact `B − A` vector.

---

## Observed CPU Displacement `Δ = B − A`

Verified bundles:
- **A (5080 CPU reference)**: SHA-256 `6feecd356d899bebb69fc014030c147ffa88e4af34a2c81fb36968419c647aaf`
- **B (3050 CPU reference)**: SHA-256 `d5fa3b6f2f6536b6b563dd5b26de2fc8c0f6e13c62658376db7e7146957b747b`
- Discrete inputs (`tokens`, `train_state`, `held_state`) and all initial `Lens` weights (`E.weight`, `D.weight`, `R.weight`) are byte-identical.

| Family | Active Tensors | `‖Δ‖₂` | `max_abs(Δ)` | Relative `L2` |
| --- | --- | --- | --- | --- |
| `teacher_weights` | 6 / 11 | `7.337597e-06` | `8.046627e-07` | `3.119705e-07` |
| `prefix_states` (`train_H/L`, `held_H/L`) | 4 / 4 | `7.173550e-04` | `1.185276e-04` | `4.891871e-06` |

---

## Phase 1: Shared-Checkpoint GPU Controls (12 fits on RTX 3050)

![Phase 1 Controls](../plots/phase1_controls.svg)

| Condition | Synthetic? | 3× Exact Repeat? | Train `grid0` / `grid4` | Selected | Held `adaptive` | Held `shuffle` | Held `grid0` | Held `grid4` | Primary (pp) | Pre-Refit Primary (pp) | `‖θ_lens − θ_A‖₂` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Historical 5080 (ref) | No | — | 4/40, 8/40 | `grid4` | 28/128 | 28/128 | 19/128 | 22/128 | `+4.6875` | — | — |
| `coherent_A` (on 3050) | No | Yes (3/3) | 4/40, 8/40 | `grid4` | 28/128 | 28/128 | 19/128 | 22/128 | `+4.6875` | `+4.6875` (ref) | `0.0000` |
| Historical 3050 (ref) | No | — | 21/40, 2/40 | `grid0` | 17/128 | 17/128 | 76/128 | 14/128 | `-46.0938` | — | — |
| `coherent_B` (on 3050) | No | Yes (3/3) | 21/40, 2/40 | `grid0` | 17/128 | 17/128 | 76/128 | 14/128 | `-46.0938` | `+4.6875` | `0.9597` |
| `crossed_A_teacher_B_prefix` | **Yes** | Yes (3/3) | 4/40, 7/40 | `grid4` | 26/128 | 27/128 | 20/128 | 23/128 | `+2.3438` | `+4.6875` | `0.3405` |
| `crossed_B_teacher_A_prefix` | **Yes** | Yes (3/3) | 23/40, 2/40 | `grid0` | 17/128 | 17/128 | 82/128 | 14/128 | `-50.7812` | `+4.6875` | `0.9346` |

All 14 held arms of `coherent_A` on RTX 3050 match the historical RTX 5080 counts identically (`grid0=19, grid1=4, grid2=7, grid3=30, grid4=22, constant=6, adaptive=28, shuffle=28, wrong_target=0, clean=0, sham0..3=0`). All 14 held arms of `coherent_B` match the historical RTX 3050 replay identically (`grid0=76, grid1=16, grid2=5, grid3=20, grid4=14, constant=2, adaptive=17, shuffle=17, wrong_target=0, clean=0, sham0..3=0`), with identical argmax flip counts (`141/159/90` on held `grid0`/`grid4`/`adaptive`).

---

## Phase 2: Numerical Perturbation Landscape (90 fits)

![Perturbation-Response Curves](../plots/perturbation_response_curves.svg)

### Family 1: `teacher_weights` (A prefix fixed)

| Scale | Realized `‖δ‖₂` | Meas Pre (pp) | Meas Post (pp) | Meas Sel | Meas `d95` | Rand Median (pp) | Rand Range (pp) | Rand `grid0` Switches | Rec Fwd (pp) | Opt Div (pp) | Sel Amp (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.25×` | `1.870e-06` | `+4.69` | `+4.69` | `grid4` | `0.0216` | `+4.69` | `[+3.12, +4.69]` | `0/8` (0.0%) | `0.00` | `0.00` | `0.00` |
| `0.50×` | `3.699e-06` | `+4.69` | **`-42.97`** | **`grid0`** | `1.0932` | `+3.91` | `[+2.34, +4.69]` | `0/8` (0.0%) | `0.00` | `-8.59` | `-39.06` |
| `1.00×` | `7.338e-06` | `+4.69` | **`-50.78`** | **`grid0`** | `0.9346` | `+4.30` | `[-41.41, +4.69]` | **`1/8`** (12.5%) | `0.00` | `-2.34` | `-53.12` |
| `2.00×` | `1.468e-05` | `+4.69` | **`-32.03`** | **`grid0`** | `0.9098` | `+1.95` | `[-41.41, +4.69]` | **`3/8`** (37.5%) | `0.00` | `-0.78` | `-35.94` |
| `4.00×` | `2.935e-05` | `+4.69` | `+3.91` | `grid4` | `0.0466` | `+3.52` | `[-35.16, +4.69]` | **`1/8`** (12.5%) | `0.00` | `-0.78` | `0.00` |

### Family 2: `prefix_states` (A teacher fixed)

| Scale | Realized `‖δ‖₂` | Meas Pre (pp) | Meas Post (pp) | Meas Sel | Meas `d95` | Rand Median (pp) | Rand Range (pp) | Rand `grid0` Switches | Rec Fwd (pp) | Opt Div (pp) | Sel Amp (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `0.25×` | `1.794e-04` | `+4.69` | `+3.12` | `grid4` | `0.1870` | `+4.69` | `[+0.78, +4.69]` | `0/8` (0.0%) | `0.00` | `-1.56` | `0.00` |
| `0.50×` | `3.587e-04` | `+4.69` | `+1.56` | `grid4` | `0.5202` | `+4.69` | `[+1.56, +4.69]` | `0/8` (0.0%) | `0.00` | `-3.12` | `0.00` |
| `1.00×` | `7.174e-04` | `+4.69` | `+2.34` | `grid4` | `0.3405` | `+2.73` | `[-40.62, +4.69]` | **`1/8`** (12.5%) | `0.00` | `-2.34` | `0.00` |
| `2.00×` | `1.435e-03` | `+4.69` | `+1.56` | `grid4` | `0.3875` | `+3.12` | `[-44.53, +4.69]` | **`1/8`** (12.5%) | `0.00` | `-3.12` | `0.00` |
| `4.00×` | `2.869e-03` | `+4.69` | `+4.69` | `grid4` | `0.0257` | `+4.30` | `[-45.31, +4.69]` | **`1/8`** (12.5%) | `0.00` | `0.00` | `0.00` |

See [all_fits_table.csv](all_fits_table.csv) and [all_fits_table.json](all_fits_table.json) for all 102 individual fit records.

---

## Phase 3: Locating Amplification & Behavioral Transition Scales

![Mechanism Decomposition](../plots/amplification_decomposition.svg)

![Optimizer Bifurcation Trajectory](../plots/optimizer_bifurcation_trajectory.svg)

![Stage-by-Stage Amplification Ratios](../plots/stage_amplification_ratios.svg)

### Empirical Stage Amplification (`‖Δ_out‖₂ / ‖Δ_in‖₂` at `1.0×` Measured)

| Stage | `teacher_weights` Pre-Refit | `teacher_weights` Post-Refit | `prefix_states` Pre-Refit | `prefix_states` Post-Refit |
| --- | --- | --- | --- | --- |
| `L0` | `0.00×` | `2.67 × 10⁶×` | `0.44×` | `1.13 × 10⁴×` |
| `H1` | `33.1×` | `1.69 × 10⁶×` | `1.94×` | `1.29 × 10⁴×` |
| `L1` | `29.5×` | `2.72 × 10⁶×` | `1.53×` | `1.97 × 10⁴×` |
| `L1_edit` | `28.1×` | `4.99 × 10⁶×` | `1.61×` | `2.70 × 10⁴×` |
| `H2` | `102.8×` | `3.86 × 10⁶×` | `2.97×` | `1.80 × 10⁴×` |
| `L2` | `118.7×` | `6.86 × 10⁶×` | `2.96×` | `2.47 × 10⁴×` |
| Held `adaptive` logits | `97.3×` | `4.54 × 10⁶×` | `4.29×` | `2.44 × 10⁴×` |
| Held `grid0` logits | — | `1.09 × 10⁷×` | — | `6.16 × 10⁴×` |
| Frozen `Lens` params | — | `1.27 × 10⁵×` | — | `4.75 × 10²×` |
| `tan0` cosine to A | `1.000000` | `0.9264` | `1.000000` | `0.9861` |
| `tan1` cosine to A | `1.000000` | `0.9294` | `1.000000` | `0.9890` |

### Behavioral Transition Thresholds

| Transition Event | `teacher_weights` (`‖δ‖₂`) | `prefix_states` (`‖δ‖₂`) |
| --- | --- | --- |
| First pre-refit argmax flip (frozen A lens) | **None observed** (`> 2.94 × 10⁻⁵`) | **None observed** (`> 2.87 × 10⁻³`) |
| First post-refit argmax flip (held adaptive) | `0.25×` (`1.85 × 10⁻⁶`; 1–10 flips) | `0.25×` (`1.79 × 10⁻⁴`; 1–35 flips) |
| First static baseline selection switch (`grid4 → grid0`) | `0.50×` measured (`3.70 × 10⁻⁶`); `1.00×` random (`7.36 × 10⁻⁶`) | `1.00×` random (`7.17 × 10⁻⁴`); never in measured up to `4.0×` |
| First `≥ 10 pp` primary effect swing | `0.50×` measured (`3.70 × 10⁻⁶`, `-47.66 pp`); `1.00×` random (`7.36 × 10⁻⁶`, `-46.09 pp`) | `1.00×` random (`7.17 × 10⁻⁴`, `-45.31 pp`) |

### Geometry & Logit Margin Verification

- **Chord/geometry certificates**: Passed on all `102 × 14 = 1,428` held arm evaluations. Worst-case `max_geometry_err = 1.431 × 10⁻⁶` (`max_chord0 = 9.537 × 10⁻⁷`, `max_chord1 = 1.431 × 10⁻⁶` vs `1e-4` limit); `h_equal = True` and `head_error = 0.0` on every fit.
- **Coherent A top-two margins**: Held `adaptive` mean `6.272`, min `0.0222` (11/2560 endpoints `< 0.1`); held `grid0` mean `6.397`, min `0.0036`. Pre-refit max logit perturbations (`≤ 1.5 × 10⁻³`) remain safely below these margins; only after the AdamW trajectory diverges (`post_logit_l2 ~ 33–48`) do `56–159` endpoints cross decision boundaries.

---

## Execution, Watchdog, and Resource Record

- **GPU & lease**: `NVIDIA GeForce RTX 3050 Laptop GPU`, real 3 GiB VRAMorama lease `779f7efa` (admitted live and released cleanly on exit).
- **Software**: `Python 3.12.5`, `torch 2.10.0+cu128`, `CUDA 12.8`, `numpy 2.3.5`, FP32, TF32 disabled, math SDPA, deterministic algorithms, 1 CPU thread.
- **Excluded CUDA smoke**: Passed (`exit=0`, 5/5 smoke fits); direction parity `max_logit_error = 5.01e-6`, `max_grad_error = 8.94e-8`, `argmax_equal = True`; allocation parity `max_logit_error = 1.24e-5`, `max_grad_error = 1.12e-8`, `argmax_equal = True`.
- **Full NR02 run (`102/102` fits)**: Wall time `3,226.4 s` (`53.8 min` total including smoke and cooldowns vs `120 min` cap; `nr02-full` `3,201.6 s`).
- **Watchdog maxima (`1,549` telemetry samples)**:
  - Max GPU temperature: **`75 °C`** (cooldown target `71 °C`, hard stop `82 °C`).
  - Peak PyTorch CUDA allocator: **`82.91 MB`** allocated / **`100.66 MB`** reserved (vs `2 GiB` ceiling); minimum free VRAM **`3,726 MiB`**.
  - Peak host process-tree working set: **`1,598.5 MiB`** (vs `4 GiB` ceiling); minimum free host RAM **`7.94 GiB`**.
  - Peak output directory size: **`13.74 MiB`** (vs `2 GiB` ceiling).
  - Zero guard, geometry, nonfinite, or provenance failures.
