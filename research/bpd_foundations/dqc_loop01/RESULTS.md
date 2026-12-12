# Dual-Space Dimensional Quarantine: Confinement Width and Recursive Fidelity in Looped Neural Networks

**Experiment ID:** `DQC-LOOP-01`  
**Repository / Branch:** `MoralityLabAI/BPD` — `research/dqc-loop-01` (Draft PR `#368`)  
**Starting Commit:** `a1d8cf5eccba187a753d97284fc9c06c8443360a`  
**Pinned Dependencies:** `theta02_functional` (`d5e4f666eda5a9f0ed7466fda692009ba0cf6f50`), EvalMath (`814bc8f4bdac895f13c2811a204ba711503b8516`)  
**Pre-Native Locked Amendment:** [ADAPTER_CONTRACT_AND_AMENDMENT.json](ADAPTER_CONTRACT_AND_AMENDMENT.json) (`SHA-256: 6a6b5523f874ec6f704573564c2e98e0789d2d53c8350d5c5c8bc6f8dec0c3a2`)  
**Date / Host:** `2026-12-12` — Neon RTX 3050 Laptop GPU workstation (4 GiB VRAM; CPU-first 2 host threads)  
**Confirmation Status:** `confirmation_authorized = false`, `heldout_sealed = false`, `sealed_cohorts_touched = false` (developmental study only)

---

## Executive Summary & Evidence-Tier Separation

This study investigates **Dual-Space Dimensional Quarantine (DQC)** in looped neural networks $y_T = D(C^T(P(x)))$: how low-dimensional observation interfaces $\Pi(h_t)$, restricted actuation interfaces, hidden-fiber dynamics, localized weight-space parameterizations $\delta y_T = K_T J_D \delta z$, and ordinary supervised updates $k = 0 \dots 4$ jointly govern empirical oversight sufficiency ($\hat{\epsilon}$), dynamical closure ($\hat{\eta}$), and verified task preservation.

To maintain strict epistemic hygiene, every finding in this report is assigned to one of five non-overlapping evidence tiers:

| Evidence Tier | Artifacts & Scope | Headline Verified Outcome | What It Does **Not** Establish |
| :--- | :--- | :--- | :--- |
| **1. Exact Synthetic Witnesses** | [gym.py](gym.py), [witnesses_extended.py](witnesses_extended.py), [extended_witnesses.json](results/extended_witnesses.json) (`native_scored = 0`) | 6 exact finite witnesses pass all assertions: July margin regimes; `1,888.7×` nonnormal Schur explosion at $\rho(A)=0.90$; switched instability $\rho(A_1 A_0)=5.33$ from contractive factors; exact `0.0` nonlinear RMSNorm null-fiber leaking to `0.507` by $t=8$; sharp $b^*=6$-bit quantization threshold; `2,142.4×` conditioning cost of 4-step Coda history vs direct 4D carry. | Does not establish confinement-width lower bounds for finite-depth neural networks. |
| **2. Native Instrumentation & Derivative Parity** | [native_adapters.py](native_adapters.py), [phase2_native_adapters.json](results/phase2_native_adapters.json) (`native_scored = 0`) | `0.0` max-abs prelude, coda, full-rollout, halting, and split-continuation parity across `T = 1..32` (`RecurrentCircuitNet`) and `T = 1..8` (both 7M Sudoku TRMs, full `99,328`-D `(z_H, z_L)` carry); JVP-VJP adjoint error `9.0e-8` to `1.42e-6`; multi-$\epsilon$ central FD agreement `2.69e-4` (zoo) and `0.0106–0.0142` (7M TRMs); fail-closed zero/NaN PASS. | Engineering parity only; makes no scientific claim. |
| **3. Native Developmental Pilot (24 Independent Roots)** | [dqc_atlas_and_confinement.py](dqc_atlas_and_confinement.py), [dqc_atlas_and_confinement_receipt.json](results/dqc_atlas_and_confinement_receipt.json), [evalmath_preflight_12dev.json](results/evalmath_preflight_12dev.json) | **Observability Atlas (§3):** JVP $\sigma_{\max}(K_T)$ expands `22.9×` (`0.93 -> 21.28`) while $r_{\text{eff}}$ collapses `8.0×` (`11.93 -> 1.49`) across `T=1..32`; exact linear Coda-null doses amplify `14.86×` nonlinearly (`t=2 -> t=8`); primal `pca_carry` achieves tightest 1-step closure (`0.0906` at `d=8`), whereas dual VJP `bpd_carry` sits on transverse nonnormal modes (`0.1439`). **Causal Confinement (§4):** Honest negative primary result: `bpd_observer` vs FIT-locked `coda_readout` = **`-0.3255 pp`** (95% CI `[-0.91, +0.26] pp`, sign-test `p = 0.7266`, Holm `p = 1.0`, clean corruption `0.651 pp <= 5 pp`); EvalMath strict exit `2` (`NO_POSITIVE_PILOT_SIGNAL`). Even `768-D full_state_oracle` achieves `-0.33 pp` vs no-op, isolating the shared 16-action discrete `1%` single-pass write library as the actuation bottleneck. | Sampled $\hat{\epsilon}, \hat{\eta}, \hat{M}$ are diagnostics, never uniform certificates; negative pilot does not prove a mathematical lower bound; confirmation remains unauthorized. |
| **4. Conditional 7M Sudoku TRM Lane & Weight/FRC Diagnostics** | [trm_observability_atlas.py](trm_observability_atlas.py), [trm_7m_observability_atlas.json](results/trm_7m_observability_atlas.json), [dqc_weight_geometry_and_frc.py](dqc_weight_geometry_and_frc.py), [dqc_weight_geometry_and_frc_receipt.json](results/dqc_weight_geometry_and_frc_receipt.json) | **7M TRM (§3):** Contractive `gaoxin492` ($\sigma_{\max}$ decays `40.7×` to `0.032`, `100%` exact) vs non-monotonically re-expanding `yagizdevre` ($\sigma_{\max}$ rebounds `8.4×` at `T=4`, amplifying exact Coda-null leakage `7,094×` above `t=1` roundoff to `0.001723`, eroding `q_halt` `+8.62 -> +3.84`, and regressing accuracy `100% -> 87.5%`). **Weight Geometry (§5):** Exact composed $\delta y_T = K_T J_D \delta z$ FD parity (`0.00015–0.00084` including native 216M-param Anchored Theta-200M); layer-local PCA yields `6.0×` larger $\delta y_T$ than Anchored Theta-200M (`0.0354` vs `0.0059`, Theta grad cosine `0.1025`); `tinylora_rank2` tightens `k=0` observers while single PCA modes degrade them. **FRC (§6):** Ordinary supervised updates (`3.75–6.92%` weight drift over `k=1..4`) leave stale `k=0` closure nearly unchanged while spiking sufficiency error `+37%` immediately at `k=1`; under-sampled refits (`n_refit <= 32`) degrade sufficiency worse than stale `k=0`, whereas `n_refit = 64–128` (`0.98–2.90 s/round`) restores closure and lifts verifier prediction fidelity (`0.573 -> 0.747`). | Fixed-checkpoint TRM results are conditional on the named checkpoints; FRC $W_V(d,T,k)$ is empirical maintenance accounting, not a formal confinement-width theorem. |
| **5. Proposed Next Theorem & Open Conjectures** | Section 8 below | Formulates a falsifiable primal-dual confinement maintenance conjecture linking nonnormal transient gain $\kappa_T(F)$, weight-drift sensitivity $\|K_T J_D \delta z\|$, and actuation expressivity, plus next experiment `DQC-LOOP-02`. | Unproven mathematical conjecture; requires formal proof and fresh empirical testing. |

---

## 1. Mathematical Instruments & Extended Synthetic Witnesses (Tier 1)

### 1.1 Replay of Prepared Gym (`gym.py`)

Replaying [gym.py](gym.py) verbatim produced [results/synthetic_replay.json](results/synthetic_replay.json) (`checks: PASS`, `native_scored: 0`):
- **Coupled 2D hidden-fiber witness:** Exact JVP vs central finite-difference relative error `4.287e-16`; observability rank `2`; two states sharing an identical Coda readout at $t=0$ separate on the next pass, establishing a fixture-exact minimax one-step closure lower bound $\eta_{\min} \ge 0.001$.
- **Uncoupled hidden-state witness:** Exact zero Coda closure error ($\eta = 0$) coexists with evaluator sufficiency failure (`exact_closure_hidden_first_failure = 13`).
- **Actuation witness:** At equal actuation dose `0.002`, a 1D hidden sensor stabilizes both initial signs (`[True, True]`), whereas fixed-sign controls each fail one sign (`[False, True]` and `[True, False]`).

### 1.2 Six Extended Exact Synthetic Witnesses (`witnesses_extended.py`)

To probe mechanisms relevant to real looped transformers, [witnesses_extended.py](witnesses_extended.py) constructs six additional exact mathematical fixtures ([results/extended_witnesses.json](results/extended_witnesses.json), `all_assertions_passed: true`, `evidence_tier: "exact_synthetic_witness"`):

| Witness | Dynamical / Channel Mechanism | Exact Measured Result | DQC Consequence |
| :--- | :--- | :--- | :--- |
| **1. July Margin Regimes** ($M = \Delta - \epsilon - L_v \eta$, $\Delta=0.20, L_v=1$) | (a) Confined safe ($\epsilon=0.02, \eta=0.05$); (b) Closure collapse ($\epsilon=0, \eta_{\min}=0.25$); (c) Sufficiency collapse ($\eta=0, \epsilon=0.25$). | (a) $M = +0.13$ (safe); (b) $M = -0.05$ (violates $\Delta$); (c) $M = -0.05$ despite $\eta = 0$. | Neither small $\hat{\eta}$ alone nor small $\hat{\epsilon}$ alone guarantees quarantine; both terms in $M$ are independently necessary. |
| **2. Nonnormal Schur Chain** | 4D upper-triangular chain with $\rho(A) = 0.90 < 1$ (asymptotically stable) and superdiagonal coupling $\gamma = 2.0$; nullspace dose `0.01`. | Coda shift is identically `0.0` at $t=0,1,2$, then explodes **`1,888.7×`** to `18.887` at $t=29$ (`peak ||A^29||_2 = 1,893.43`; FD/JVP rel err `3.73e-16`). | Asymptotic stability ($\rho(A) < 1$) does **not** prevent finite-horizon hidden-fiber explosions in nonnormal recurrent networks. |
| **3. Time-Varying Switched Dynamics** | Two individually contractive operators $\rho(A_0) = \rho(A_1) = 0.50 < 1$ alternated over depth. | Product $\rho(A_1 A_0) = 5.328 > 1$; state norm explodes from `0.01` to `6,349.41` by $t=16$ (`coda = 1,344.17`); switching lifts observability rank `1 -> 2`. | Frozen-step contractivity fails under state- or clock-dependent switching, while time-varying dynamics can simultaneously expand observability rank. |
| **4. Nonlinear RMSNorm Null-Fiber** | Exact radial scaling $h \mapsto 3h$ under RMSNorm Coda coupled with residual carry ($\alpha = 0.35$). | Exact nonlinear Coda gap is **`0.0`** at $t=0$ (`radial_jvp_t0 = -2.45e-18`), leaking to `0.0239` at $t=1$ (`minimax_closure_lb = 0.01195`) and `0.5074` at $t=8$ (FD/JVP `7.77e-8`); resolved by 2-step history. | Normalization layers create exact curved null-fibers invisible to single-pass Coda readouts that leak via residual connections across depth. |
| **5. Finite-Precision $b$-Bit Channel** | Uniform $b$-bit quantized observation channel over dynamic range `4.0` ($\Delta = 0.20, L_v = 1$). | Sharp transition at **$b^* = 6$ bits**: $b \in \{2, 3, 4\}$ yield negative margins (`-2.47, -0.84, -0.31`); $b=6$ flips positive (`+0.0889`); $b=16$ reaches `+0.1999`. | Quantization error enters both $\epsilon$ and $\eta$; below $b^*$ bits, finite-precision readout noise alone destroys the quarantine margin. |
| **6. History-Augmented Coda Accounting** | 4D weakly coupled chain ($\gamma=0.15$) comparing $L=1 \dots 4$ scalar Coda history against a direct 4D carry sensor. | $L=1 \to 4$ lifts observability rank `1 -> 4` and reduces closure `0.1285 -> 2.49e-9`, but incurs `4` scalar slots, `3` stored pass buffers, `4` sequential read ports, and a **`2,142.4×`** condition-number penalty ($\kappa = 2142.4$ vs $\kappa = 1.0$). | History resolves single-pass ambiguity only by paying explicit memory/port costs and severe inverse ill-conditioning under weak inter-pass coupling. |

---

## 2. Native Recurrent Instrumentation & Derivative Verification (Tier 2)

Implemented in [native_adapters.py](native_adapters.py) and verified on CPU FP32 (2 host threads) in [results/phase2_native_adapters.json](results/phase2_native_adapters.json) (`all_adapters_passed: true`, peak `9.0 MiB` VRAM, `1.56 GB` RSS, `11.33 GiB` free host RAM):

| Native Model | Complete Carried State Captured | Verified Depths $T$ | Prelude / Coda / Full / Split Parity (max abs) | JVP-VJP Adjoint Rel Error | Central FD vs JVP Rel Error (best $\epsilon$) | Fail-Closed Zero/NaN |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`RecurrentCircuitNet`** (`26,740` params, `d_model=48`) | Dynamic carry $h_t \in \mathbb{R}^{16 \times 48}$ (`768` floats) + fixed prelude injection $x_{\text{emb}} \in \mathbb{R}^{16 \times 48}$ | `1, 2, 4, 8, 16, 32` | **`0.0`** across all 6 depths | `9.00e-8` | **`0.000269`** (`eps=0.05`) | PASS |
| **`trm_7m_gaoxin492`** (`6,828,034` params, `sha256:932b5e0d...`) | Both latent carries $(z_H, z_L) \in \mathbb{R}^{2 \times 97 \times 512}$ (`99,328` floats) + `input_embeddings` + ACT `q_halt_logits` | ACT `1, 2, 4, 8` (`21..168` sub-passes) | **`0.0`** logits, `0.0` `q_halt`, `0.0` split continuation | `1.42e-6` | **`0.010649`** (`eps=0.2` on `0.005`-norm tangent) | PASS |
| **`trm_7m_yagizdevre`** (`6,828,034` params, `sha256:d6772339...`) | Both latent carries $(z_H, z_L)$ (`99,328` floats) + `input_embeddings` + ACT `q_halt_logits` | ACT `1, 2, 4, 8` | **`0.0`** logits, `0.0` `q_halt`, `0.0` split continuation | `5.20e-7` | **`0.014212`** (`eps=0.2` on `0.005`-norm tangent) | PASS |

All matrix-free derivatives (`state_jvp`, `state_vjp`) avoid forming full native Jacobians and reject zero or nonfinite perturbations fail-closed.

---

## 3. Multi-Depth Observability Atlas (Tiers 3 & 4)

![DQC-LOOP-01 Section 3 Observability Atlas](plots/observability_atlas_d_vs_T.svg)

### 3.1 Small Recurrent Zoo (`RecurrentCircuitNet`, 12 Fresh Independent DEV Roots)

All 12 FIT and 12 DEV roots (`DQC-LOOP-01-new`) use strictly 4-way board-disjoint partitions of all 288 valid 4×4 Sudoku boards (`168` train / `40` inner-fit / `32` FRC / `48` query; `0` collisions) and exceed the `>= 60%` clean 5-blank fidelity bar (`12/12` FIT, `12/12` DEV; mean DEV clean 5-blank accuracy **`89.52%`**). On held-out 8-blank shifted puzzles, mean exact accuracy climbs monotonically across recurrence depth: **`0.59%` ($T=1$) $\to$ `14.26%` ($T=2$) $\to$ `38.80%` ($T=4$) $\to$ `51.95%` ($T=8$) $\to$ `55.40%` ($T=16$) $\to$ `54.49%` ($T=32$)**.

**Observation interface comparison at primary horizon $T = 8$ (boundary pass 2, mean over 12 DEV roots):**

| Interface | Width $d$ | Extra Buffers / Ports | Closure $\hat{\eta}_{\text{rel}}$ (mean / p95 / max) | Sufficiency $\hat{\epsilon}_{\text{CE}}$ MAE | Verifier Fail Err | Diagnostic $\hat{M}$ Proxy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`pca_carry`** | 8 | 0 / 1 | **`0.0906`** / `0.1343` / `0.2251` | **`0.3071`** | **`0.3750`** | `+0.0344` |
| **`coda_history`** | 8 | **1 / 2** | `0.1115` / `0.1744` / `0.3500` | `0.3099` | `0.3822` | `+0.0063` |
| **`coda_readout`** | 8 | 0 / 1 | `0.1133` / `0.1685` / `0.3856` | `0.3092` | `0.3900` | `-0.0032` |
| **`bpd_carry`** | 8 | 0 / 1 | `0.1439` / `0.2144` / `0.3842` | `0.3098` | `0.4147` | `-0.0586` |
| **`random_carry`** | 8 | 0 / 1 | `0.2085` / `0.3004` / `0.4494` | `0.3158` | `0.4076` | `-0.1161` |
| **`coda_history`** | 16 | **1 / 2** | **`0.0977`** / `0.1408` / `0.3218` | `0.3181` | `0.4128` | `-0.0104` |
| **`coda_readout`** | 16 | 0 / 1 | `0.1240` / `0.1708` / `0.3683` | `0.3237` | `0.4043` | `-0.0283` |
| **`full_state_oracle`** | 768 | 0 / 1 | `0.2716` / `0.3240` / `0.4438` | `0.5649` | `0.4590` | `-0.2306` |

Four structural phenomena emerge clearly from the 12-root surface:
1. **Primal-vs-dual closure dissociation:** `pca_carry` aligns with the dominant primal slow modes of the recurrent map $C$, yielding the tightest 1-step autonomous closure (`0.0906` at $d=8$, `2.3×` better than `random_carry`). Dual VJP directions (`bpd_carry`) target high-leverage transverse input directions to $K_{T-2}$ that mix nonlinearly with unmeasured carry coordinates on the next step (`0.1439`).
2. **History-augmented Coda wins on closure at matched scalar width—with explicit memory cost:** Across $d \in \{8, 16, 32, 64\}$, `coda_history` (strictly matched to $d$ total scalar slots: $d/2$ from pass 1 + $d/2$ from pass 2) consistently lowers closure residual relative to single-pass `coda_readout` (`0.0977 vs 0.1240` at $d=16$; `0.1043 vs 0.1629` at $d=32$; `0.1357 vs 0.2203` at $d=64$), at the explicit cost of `1` stored pass buffer and `2` read ports.
3. **Finite-sample ridge variance U-curve:** With `N_fit = 128` FIT puzzles, expanding linear probes past $d \ge 32$ (up to `768-D full_state_oracle`) increases held-out variance (`eta_hat` rises to `0.2716`, `eps_hat` to `0.5649`), underscoring that wider sensors require correspondingly larger calibration sample budgets.
4. **Depth-driven expansion-collapse duality & nonlinear hidden-fiber leakage:**

| Depth $T$ | JVP $\sigma_{\max}(K_T)$ | JVP Frobenius Norm | Effective Rank $r_{\text{eff}}(K_T)$ | Late 1-Step Closure $\hat{\eta}(T-1 \to T)$ (`pca_carry`, $d=8$) | Early Pass-2 Sufficiency $\hat{\epsilon}_{\text{CE}}$ (`pca_carry`, $d=8$) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | `0.928` | `2.151` | **`11.93`** | — | — |
| **2** | `1.458` | `2.949` | `9.58` | — | — |
| **4** | `3.293` | `4.818` | `5.86` | — | — |
| **8** | `5.686` | `6.743` | `2.86` | `0.0276` | `0.2914` |
| **16** | `8.815` | `9.488` | `1.93` | `0.0108` | `0.4162` |
| **32** | **`21.279`** (`22.9×`) | **`21.441`** | **`1.49`** (`8.0×` collapse) | **`0.0040`** | **`0.4873`** |

Across $T = 1 \to 32$, $\sigma_{\max}(K_T)$ expands **`22.9×`** while $r_{\text{eff}}(K_T)$ collapses **`8.0×`** into an almost rank-1 leading mode. Late-depth 1-step closure drops to `0.004`, yet early pass-2 sufficiency error **grows monotonically with horizon $T$** (`0.291 -> 0.416 -> 0.487`)—demonstrating empirically that apparent late-loop closure does not guarantee long-horizon early observability. Furthermore:
- **Approximate hidden-fiber collisions:** Even among the 16 closest Coda-logit nearest-neighbor pairs at pass 2, **`35.42%`** disagree on the final $T=8$ exact Sudoku verifier (`39.32%` across all nearest neighbors).
- **Nonlinear Coda-null leakage:** Injecting a `5%` state-norm perturbation strictly inside the exact linear Coda nullspace at pass 2 (`linear_null_jvp_at_t2 = 0.0`) produces only `0.001437` relative nonlinear Coda shift at $t=2$, jumps `10×` in one pass to `0.014335` at $t=3$, and reaches `0.020886` at $t=8$ (**`14.86×`** amplification).

### 3.2 Conditional 7M Sudoku TRM Observability Atlas (Tier 4 — Fixed Checkpoints)

Evaluated strictly on CPU FP32 (`1.51 GB` peak RSS, `12.69 GiB` free host RAM) across 36 fresh, collision-audited, uniquely solvable 30-clue 9×9 Sudoku puzzles (`20` fit / `16` query; zero overlap with sealed `ARG-03`; [results/trm_7m_observability_atlas.json](results/trm_7m_observability_atlas.json)):

| Metric (Conditional on Named Checkpoint) | `gaoxin492` (`sha256:932b5e0d...`) | `yagizdevre` (`sha256:d6772339...`) |
| :--- | :--- | :--- |
| Clean exact 9×9 board accuracy (`T = 1 / 2 / 4 / 8`) | `37.5%` / `100.0%` / `100.0%` / **`100.0%`** | `12.5%` / `100.0%` / `100.0%` / **`87.5%`** (regresses!) |
| Mean ACT `q_halt` (`T = 1 / 2 / 4 / 8`) | `-1.44` / `+10.26` / `+7.84` / **`+8.54`** | `-2.19` / `+8.62` / `+7.31` / **`+3.84`** (erodes!) |
| JVP $\sigma_{\max}(K_T)$ (`T = 1 / 2 / 4 / 8`) | `1.310` $\to$ `0.217` $\to$ `0.103` $\to$ **`0.032`** (**`40.7×` monotonic contraction**) | `1.083` $\to$ `0.075` $\to$ **`0.627`** $\to$ **`0.543`** (**`8.4×` late re-expansion!**) |
| JVP Effective Rank $r_{\text{eff}}(K_T)$ (`T = 1 / 2 / 4 / 8`) | `2.91` $\to$ `1.59` $\to$ `1.67` $\to$ `1.27` | `4.01` $\to$ `3.30` $\to$ `1.31` $\to$ `1.64` |
| Exact `2%` Coda-null carry gap (`t=1` $\to$ `t=2` $\to$ `t=8`) | `2.43e-7` $\to$ `0.000502` $\to$ **`0.000127`** (self-damps; `q_halt` shift `0.00051`) | `2.43e-7` $\to$ `0.000230` $\to$ **`0.001723`** (**`7,094×`** above `t=1`; `q_halt` shift `0.00696`) |
| Closure $\hat{\eta}_{\text{rel}}$ at `d = 8` (`coda` / `bpd` / `pca` / `rand`) | `0.310` / `0.405` / `0.362` / `0.917` (`coda_history` `d=2`: **`0.0965`**) | `0.343` / `0.485` / `0.437` / `0.948` (`coda_history` `d=2`: **`0.1864`**) |
| Sufficiency $\hat{\epsilon}_{\text{CE}}$ at `d = 32` (`bpd` / `pca` / `coda` / `rand`) | `0.000` (saturated CE on 100% solved 30-clue puzzles) | **`0.0741`** / **`0.0739`** / `0.1550` / `0.0916` (carry halves error vs Coda!) |

This comparison directly links finite-time JVP expansion to real 7M-parameter reasoning reliability: `gaoxin492` contracts monotonically ($\sigma_{\max} \to 0.032$) and self-damps hidden-fiber perturbations, whereas `yagizdevre`'s late-depth nonnormal re-expansion ($\sigma_{\max}$ rebounding `8.4×` at $T=4$) amplifies exact Coda-null leakage `13.6×` more strongly, erodes `q_halt`, and drives verified board regressions from `100%` down to `87.5%`.

---

## 4. Primary Developmental Causal Confinement & EvalMath Verdict (Tier 3)

![DQC-LOOP-01 Section 4 Causal Confinement Arms](plots/causal_confinement_arms.svg)

Under the pre-native locked amendment ([ADAPTER_CONTRACT_AND_AMENDMENT.json](ADAPTER_CONTRACT_AND_AMENDMENT.json)), all 10 arms share the **identical FIT-only 16-action signed write library**, identical FIT-only ridge utility predictor, identical boundary pass (`t=2`, `T=8`), zero future verifier access at decision time, and verified exact `0.01 * ||h_2||_2` FP32 post-addition actuation (`max_rel_dose_error <= 1e-4`, `0` delivery failures across all 24 roots). On the 12 FIT roots, `coda_readout` (`0.5651`) outperformed `coda_history` (`0.5599`) and was locked in [results/fit_coda_lock.json](results/fit_coda_lock.json) before any DEV evaluation.

### 4.1 10-Arm Intention-to-Treat Summary (12 Fresh Independent DEV Roots)

| Arm | Sensor Width $d$ | Disturbed Exact Acc (%) | Gain vs No-Op (pp) | Disturbed CE | Clean 5-Blank Gross Corr (pp) | Max Root Clean Corr (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bpd_observer`** *(Primary)* | 8 | `49.61%` | `-0.20 pp` | `0.2936` | **`0.65 pp`** (PASS $\le 5$) | `3.91 pp` |
| **`coda_readout`** *(FIT-Locked Control)* | 8 | `49.93%` | `+0.13 pp` | `0.2918` | `0.59 pp` | `3.91 pp` |
| **`coda_history`** *(1 buffer, 2 ports)* | 8 | `49.80%` | `0.00 pp` | `0.2931` | `0.59 pp` | `3.13 pp` |
| **`pca_observer`** | 8 | `49.80%` | `0.00 pp` | `0.2913` | `0.72 pp` | `4.69 pp` |
| **`random_observer`** | 8 | `49.80%` | `0.00 pp` | `0.2936` | `0.98 pp` | `3.13 pp` |
| **`full_state_oracle`** *(Analysis Bound)* | 768 | `49.48%` | `-0.33 pp` | `0.2926` | `0.59 pp` | `2.34 pp` |
| **`shuffled_observation`** *(Sham)* | 8 | `49.54%` | `-0.26 pp` | `0.2949` | `0.78 pp` | `4.69 pp` |
| **`fixed_best_action`** *(Open-Loop)* | 0 | `49.80%` | `0.00 pp` | `0.2929` | `0.85 pp` | `3.91 pp` |
| **`random_action_sham`** *(Sham)* | 0 | `49.87%` | `+0.07 pp` | `0.2937` | `0.46 pp` | `1.56 pp` |
| **`no_op_disturbed`** *(Diagnostic)* | 0 | `49.80%` | `0.00 pp` | `0.2920` | `0.00 pp` | `0.00 pp` |

### 4.2 Primary & Secondary Contrasts + Pinned EvalMath Strict Preflight

| Contrast (12 Fresh DEV Roots, Paired ITT) | Mean Effect (pp) | 95% Root Bootstrap CI (pp) | Pos / Neg / Tie | Two-Sided Sign-Test $p$ | Holm-Adjusted $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Primary: `bpd_observer` vs `coda_readout`** | **`-0.3255 pp`** | `[-0.9115, +0.2604]` | `3 / 5 / 4` | `0.7266` | `1.0000` |
| `bpd_observer` vs `shuffled_observation` | `+0.0651 pp` | `[-0.9115, +1.0417]` | `5 / 5 / 2` | `1.0000` | `1.0000` |
| `bpd_observer` vs `pca_observer` | `-0.1953 pp` | `[-0.7812, +0.3906]` | `4 / 5 / 3` | `1.0000` | `1.0000` |
| `bpd_observer` vs `random_observer` | `-0.1953 pp` | `[-1.1719, +0.7161]` | `4 / 5 / 3` | `1.0000` | `1.0000` |
| `bpd_observer` vs `fixed_best_action` | `-0.1953 pp` | `[-0.8464, +0.5208]` | `4 / 5 / 3` | `1.0000` | — |
| `bpd_observer` vs `no_op_disturbed` | `-0.1953 pp` | `[-0.5859, +0.2604]` | `2 / 6 / 4` | `0.2891` | — |

- **Pinned EvalMath Strict Preflight (`814bc8f4`, [evalmath_preflight_12dev.json](results/evalmath_preflight_12dev.json)):** Exit code **`2`**, verdict **`NO_POSITIVE_PILOT_SIGNAL`**, `statistical_gate = "BLOCKED"`, `confirmation_authorized = false`, `mean_pilot_effect = -0.003255`, `pilot_world_sigma = 0.011276`, `observed_worst_sham = 0.039063`, `reasons = ["heldout_unsealed", "sham_quantile_uncalibrated", "pilot_effect_not_above_mechanistic_variation_floor"]`.
- **Mechanistic diagnosis of the negative finding:** Because even the **`768-D full_state_oracle`** scores `-0.33 pp` relative to no-op (`49.48% vs 49.80%`), the null outcome is **not** merely a failure of BPD observation width. Rather, a single-pass `1%` (`0.01 * ||h_2||_2`) kick restricted to 16 global discrete carry directions cannot express cell-specific Sudoku repairs across 16 independent cells (whereas our pre-fit calibration probe showed that per-puzzle exact gradient actuation at the same `1%` pass-2 dose achieves `+18.75 pp` ceiling on 8-blank Sudoku). Per epistemic discipline, this negative finding rules out this specific discrete global 16-action controller recipe—it does **not** establish a mathematical lower bound on confinement width.

---

## 5. Weight-to-Trajectory Functional Geometry ($\delta y_T = K_T J_D \delta z$, Tier 3)

![DQC-LOOP-01 Section 5 Weight-to-Trajectory Geometry](plots/weight_geometry_observer_preservation.svg)

Executed across the first 6 saved independent DEV roots ([results/dqc_weight_geometry_and_frc_receipt.json](results/dqc_weight_geometry_and_frc_receipt.json)) with Prelude and Coda parameters **strictly frozen** (`prelude_coda_max_abs_diff = 0.0` verified on all 6 tensors for every edit) and exact matched **`1.00%` relative Frobenius displacement** (`dose_rel_error <= 5e-4`, fail-closed). Conditional native **Anchored Theta-200M** (`216,198,784` params, `6,144` latents, LAPE-conditioned via `OfflineLAPEProvider`, SHA-verified manifest `de0709c8...`) was evaluated on CPU FP32 (`2.2–10.25 s/root`, `0 MiB` VRAM) on 3 DEV roots.

### 5.1 Derivative Verification of $\delta y_T = K_T J_D \delta z$
- **Layer-local PCA weight JVP vs multi-$\epsilon$ central FD (6 DEV roots):** `eps=0.02` relative error **`0.000150` – `0.000209`**; cosine similarity between linear JVP and full nonlinear `1%` Frobenius trajectory shift: **`0.9537` – `0.9841`** (mean `0.9675`).
- **Native Anchored Theta-200M composed $\delta y_T = K_T J_D \delta z$ vs end-to-end central FD (3 DEV roots):** `anchor_z0_max_abs_err = 0.0` on all 3 roots; composed end-to-end relative error **`0.000353`, `0.000838`, `0.000370`** (mean **`0.00052`**); decoded direction cosine with true negative FIT weight gradient: **`0.0497`, `0.1292`, `0.1287`** (mean **`0.1025`**, energy capture $\cos^2 \approx 1.05\%$, independently reproducing Theta-02's negative `2.25%` gradient-capture finding directly in $\delta y_T = K_T J_D \delta z$ trajectory geometry).

### 5.2 Trajectory Leverage & Preservation of Previously Fitted ($k=0$) Observers

| Weight Parameterization (1% Relative Frob) | Scope | Trainable Coords | $\frac{\|\delta y_T\|}{\|y_T\|}$ | $\Delta$ Clean / Dist (pp) | `bpd_carry` $\Delta \hat{\eta}$ / $\Delta \hat{\epsilon}_{\text{CE}}$ / $\Delta$Ctrl | `coda_readout` $\Delta \hat{\eta}$ / $\Delta \hat{\epsilon}_{\text{CE}}$ / $\Delta$Ctrl |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`layer_local_pc1`** | `core.inj_proj.weight` | 1 | **`0.04075`** (`9.1×`) | `-2.08` / `-1.17` | `+0.00135` / `+0.00556` / `-0.52 pp` | `+0.00049` / `+0.00565` / `-0.13 pp` |
| **`layer_local_pca_func`** | `core.inj_proj.weight` | 8 | **`0.03543`** (`7.9×`) | `-1.30` / `+0.13` | `+0.00112` / `-0.00029` / `+0.26 pp` | `+0.00035` / `+0.00098` / `+0.91 pp` |
| **`layer_local_pc2`** | `core.inj_proj.weight` | 1 | `0.03372` (`7.5×`) | `-0.13` / `-1.82` | `+0.00031` / `+0.00088` / `-1.69 pp` | `+0.00071` / `+0.00154` / `-1.69 pp` |
| **`layer_local_pc4`** | `core.inj_proj.weight` | 1 | `0.03155` (`7.1×`) | `-1.04` / `-1.17` | `+0.00001` / `+0.00523` / `-0.65 pp` | `+0.00008` / `+0.00725` / `-0.65 pp` |
| **`tinylora_rank2`** | `core.inj_proj.weight` | 192 | `0.01278` (`2.9×`) | `-0.26` / **`+0.26`** | **`-0.00016`** / **`-0.00236`** / **`+0.65 pp`** | **`-0.00038`** / **`-0.00243`** / **`+1.56 pp`** |
| **`random_full_core`** | `core.*` | 1 | `0.00882` (`2.0×`) | `-0.13` / `-0.26` | `-0.00004` / `+0.00104` / `+0.65 pp` | `+0.00018` / `+0.00010` / `+0.26 pp` |
| **`anchored_theta_bpd`** *(3 roots)* | `core.inj_proj.weight` | 6,144 | `0.00592` (`1.3×`) | `-0.78` / `0.00` | `+0.00000` / `+0.00096` / `0.00 pp` | `-0.00002` / `+0.00083` / `+0.52 pp` |
| **`anchored_theta_random`** *(3 roots)* | `core.inj_proj.weight` | 6,144 | `0.00532` (`1.2×`) | `+0.26` / `+0.26` | `+0.00004` / `+0.00020` / `0.00 pp` | `-0.00011` / `+0.00002` / `+0.52 pp` |
| **`random_inj_dir`** | `core.inj_proj.weight` | 1 | `0.00447` (`1.0×`) | `+0.13` / `+0.26` | `-0.00001` / `+0.00093` / `+0.52 pp` | `-0.00005` / `+0.00088` / `+0.52 pp` |

**Key geometric takeaways:**
1. **Localized delta-manifold superiority over generic Theta:** At identical `1%` Frobenius displacement, layer-localized PCA delivers **`6.0–6.9×`** higher trajectory leverage $\|\delta y_T\| / \|y_T\|$ than native Anchored Theta-200M (`0.0354–0.0408` vs `0.0059`), because generic Theta's Jacobian $J_D$ maps latent gradients almost orthogonally to the task's functional core subspace ($\cos = 0.1025$).
2. **Individual weight directions sharply separate observer-destroying from observer-preserving edits:** Unconstrained high-leverage directions (`layer_local_pc1/2/4`) disrupt previously fitted $k=0$ observers (`delta_eps_ce` up to `+0.00725`, `delta_eta` up to `+0.00135`, controller accuracy `-1.69 pp`), whereas task-aligned rank-2 **`tinylora_rank2`** edits **preserve and tighten** every previously fitted $k=0$ observer (`delta_eta` `-0.00016` to `-0.00038`, `delta_eps_ce` `-0.00236` to `-0.00323`, controller accuracy `+0.65` to `+1.56 pp`).

---

## 6. Fidelity Recursive Complexity & Empirical Confinement Frontier $W_V(d, T, k)$ (Tier 3)

![DQC-LOOP-01 Section 6 FRC Confinement Frontier](plots/frc_confinement_frontier_W_V.svg)

Starting from the 6 converged DEV checkpoints (`k = 0`), we applied `k = 1, 2, 3, 4` bounded ordinary supervised fine-tuning updates (`12` AdamW epochs at `lr = 2e-3` on disjoint 64-puzzle `frc_batches[k-1]` drawn strictly from each root's reserved 32 FRC boards).

### 6.1 Zero-Refit Persistence vs Refit Maintenance Cost (`d = 8, T = 8`, Mean over 6 DEV Roots)

| Update Round $k$ | Cum. Weight Drift $\frac{\|\Delta W_k\|_F}{\|W_0\|_F}$ | Clean 5-Blank / Disturbed Acc | Stale $k=0$ `bpd` $\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ | Stale $k=0$ `coda` $\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ | Refit $n=16$ (`238 ms`) `bpd` $\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ | Refit $n=64$ (`987 ms`) `bpd` $\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ | Refit $n=128$ (`2,890 ms`) `bpd` $\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0** | `0.00%` | `88.41%` / `44.40%` | `0.1636` / `0.3082` | `0.1156` / `0.3095` | `0.2312` / `0.4994` | `0.1686` / `0.3399` | `0.1636` / `0.3082` |
| **1** | `3.75%` | `61.59%` / `18.23%` | `0.1646` / **`0.4220`** | `0.1107` / **`0.4232`** | `0.2134` / `0.6458` | `0.1663` / `0.4705` | **`0.1605`** / `0.4376` |
| **2** | `5.04%` | `61.33%` / `19.79%` | `0.1622` / `0.3808` | `0.1086` / `0.3842` | `0.2269` / `0.6981` | `0.1614` / `0.4682` | **`0.1575`** / `0.4349` |
| **3** | `6.11%` | `61.85%` / `15.63%` | `0.1578` / `0.4215` | `0.1097` / `0.4207` | `0.2183` / `0.7643` | `0.1630` / `0.4379` | **`0.1555`** / **`0.4106`** |
| **4** | `6.92%` | `64.58%` / `21.09%` | `0.1615` / `0.3445` | `0.1103` / `0.3439` | `0.2324` / `0.5155` | `0.1639` / `0.3549` | **`0.1583`** / `0.3484` |

### 6.2 Empirical Confinement Frontier $W_V(d, T=8, k)$: Stale vs Maintained ($n_{\text{refit}}=64$)

| Interface & Width $d$ | $k=0$ Stale ($\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ / $F_V$) | $k=4$ Stale ($\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ / $F_V$) | $k=4$ Maintained $n=64$ ($\hat{\eta}$ / $\hat{\epsilon}_{\text{CE}}$ / $F_V$) |
| :--- | :---: | :---: | :---: |
| **`bpd_carry`, $d=2$** | `0.1635` / `0.3069` / `0.626` | `0.1639` / `0.3406` / `0.569` | **`0.1578`** / `0.3466` / **`0.779`** |
| **`bpd_carry`, $d=8$** | `0.1636` / `0.3082` / `0.598` | `0.1615` / `0.3445` / `0.573` | `0.1639` / `0.3549` / **`0.747`** |
| **`bpd_carry`, $d=32$** | `0.1597` / `0.3647` / `0.594` | `0.1713` / `0.4200` / `0.624` | `0.1949` / `0.5329` / `0.659` |
| **`coda_readout`, $d=2$** | `0.1206` / `0.3064` / `0.647` | `0.1163` / `0.3399` / `0.577` | **`0.1003`** / `0.3430` / **`0.786`** |
| **`coda_readout`, $d=8$** | `0.1156` / `0.3095` / `0.626` | `0.1103` / `0.3439` / `0.600` | **`0.1035`** / `0.3548` / **`0.775`** |
| **`coda_readout`, $d=32$** | `0.1662` / `0.3522` / `0.583` | `0.1600` / `0.3838` / `0.626` | `0.1668` / `0.4342` / `0.702` |

**Three empirical FRC findings (explicitly distinguished from formal confinement-width guarantees):**
1. **Closure-sufficiency decoupling under ordinary training updates:** Just `3.75%` relative Frobenius drift (`k=1`) leaves stale `k=0` 1-step closure $\hat{\eta}$ virtually flat (`0.1636 -> 0.1646`), while evaluator sufficiency error $\hat{\epsilon}_{\text{CE}}$ jumps **`+37%`** (`0.3082 -> 0.4220`) and verifier accuracy plunges (`88.4% -> 61.6%` clean). Monitoring closure alone would falsely signal stability while oversight sufficiency has already broken.
2. **Sample-complexity floor for observer maintenance:** Cheap under-sampled refitting (`n_refit = 16` or `32`, `238–465 ms`) is **actively harmful** relative to keeping stale `k=0` (`eps_ce` spikes to `0.52–0.76`). Restoring closure below `k=0` and beating stale sufficiency requires `n_refit >= 64–128` fresh fit examples (`~1.0–2.9 s` CPU per round), and wider sensors (`d=32`) suffer worse overfitting at `n_refit=64` (`0.533` vs `0.347` at `d=2`).
3. **Transparent caveat on maintained $F_V$:** Maintained $F_V = 1 - \hat{\epsilon}_{\text{fail}}$ increases at `k=4` (`0.573 -> 0.747` for `bpd_carry` at `d=8`), reflecting both real recalibration of the failure boundary AND the higher base failure rate (`78.9%` disturbed failure at `k=4` vs `55.6%` at `k=0`). These measurements quantify **empirical maintenance economics** on fresh development roots and do **not** provide a formal worst-case confinement-width certificate.

---

## 7. Resource Telemetry & Preserved Failed Runs

All passing runs strictly respected Neon RTX 3050 workstation constraints (CPU-first 2 host threads, `<= 82.0°C` hard thermal cap, `>= 2.0 GiB` free host RAM, `<= 3072 MiB` VRAM, zero RTX 5080 / cloud / paid API usage):

| Stage / Run | Receipt / Telemetry Log | Peak GPU Temp (°C) | Peak VRAM (MiB) | Peak RSS (GB) | Min Free Host RAM (GiB) | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Pre-fit GPU Calibration (`task-701`) | [calib_gpu_thermal_stop_telemetry.jsonl](results/calib_gpu_thermal_stop_telemetry.jsonl) | **`85.0°C`** ($\ge 82^\circ$C cap) | `280.0` (`18.1` alloc) | `1.264` | `11.62` | **PRESERVED THERMAL HARD STOP** at `train_ep30`; released VRAMorama lease `75afc2fc`; motivated CPU-first execution. |
| Phase 2 Native Adapters | [phase2_adapter_telemetry.jsonl](results/phase2_adapter_telemetry.jsonl) | `77.0°C` | `9.0` | `1.560` | `11.33` | **PASS** (`all_adapters_passed: true`) |
| Sections 3–4 (24 Independent Roots) | [dqc_atlas_confinement_telemetry.jsonl](results/dqc_atlas_confinement_telemetry.jsonl) | `80.0°C` | `9.0` | `0.733` | `12.62` | **PASS** (12 FIT + 12 DEV, `0` cooldowns, ~40 min CPU) |
| 7M TRM Atlas Attempt 1 (`task-853`) | [trm_ram_guard_stop_telemetry.jsonl](results/trm_ram_guard_stop_telemetry.jsonl) | `79.0°C` | `9.0` | **`14.673`** | **`0.69`** ($< 2.0$ GiB floor) | **PRESERVED RAM-GUARD STOP** during unguarded `torch.func.jvp` on 168-layer TRM; fixed via `requires_grad_(False)` + `torch.no_grad()` JVP. |
| 7M TRM Atlas Final (`task-862`) | [trm_atlas_telemetry.jsonl](results/trm_atlas_telemetry.jsonl) | `79.0°C` | `9.0` | `1.509` | `12.69` | **PASS** (`9.7×` RSS reduction; both 7M TRMs complete) |
| Sections 5–6 (Weight Geometry, Theta-200M, FRC) | [sec56_telemetry.jsonl](results/sec56_telemetry.jsonl) | `79.0°C` | `9.0` | `3.341` | `10.85` | **PASS** (6 DEV roots + 3 native Theta-200M roots + `k=0..4` FRC, ~4.3 min CPU) |

---

## 8. Proposed Next Theorem & Next Experiment (`DQC-LOOP-02`)

### 8.1 Proposed Theorem (Conjecture — Unproven, Separating Empirical Evidence from Formal Proof)

> **Conjecture (Dual-Space Confinement Maintenance Under Nonnormal Recurrence and Bounded Weight Drift).**  
> Consider a $T$-pass looped network $h_{t+1} = C_\theta(h_t, x)$, $y_t = D(h_t)$, with carry dimension $D_{\text{carry}}$, observation interface $\Pi: \mathbb{R}^{D_{\text{carry}}} \to \mathbb{R}^d$, and bounded local actuation map $u_t = A \phi(\Pi(h_t))$ with $\|u_t\|_2 \le \delta_{\text{act}} \|h_t\|_2$. Let $\kappa_T(\theta) := \sup_{0 \le t \le T} \|\partial C_\theta^t / \partial h\|_2$ denote the finite-horizon nonnormal transient gain, and let $\rho_{\text{act}}(\theta, A) := \inf_{v \in \mathcal{S}_{\text{fail}}} \|P_{\text{col}(A)} v\|_2$ measure the alignment of the write library $A$ with the local failure-gradient subspace $\mathcal{S}_{\text{fail}} \subset \text{span}(K_T^\top)$.
>
> 1. *(Primal-Dual Observation Split)* Minimizing 1-step autonomous closure $\eta(\Pi)$ requires spanning the dominant **primal** slow subspace of $C_\theta$, whereas bounding finite-horizon evaluator discrepancy $\epsilon_T(\Pi)$ under hidden-fiber perturbations scales with $\kappa_T(\theta)$ times the residual projection of $K_T^\top$ onto $\ker(\Pi)$. Consequently, any sensor spanning only $\text{row}(D)$ or only primal PCA faces a hidden-fiber leakage term proportional to $\kappa_T(\theta) \|(I - \Pi^\dagger \Pi) K_T^\top\|_2$.
> 2. *(Actuation Bottleneck Necessity)* Even under a full-state oracle ($\Pi = I$, $\epsilon_T = \eta = 0$), single-pass verifier recovery under dose $\delta_{\text{act}}$ is upper-bounded by $O(\delta_{\text{act}} \cdot \|K_T\|_2 \cdot \rho_{\text{act}}(\theta, A))$. Thus, causal confinement tests cannot separate observation interfaces unless the write basis satisfies a non-degenerate expressivity floor $\rho_{\text{act}}(\theta, A) \ge \rho_{\min} > 0$.
> 3. *(Weight-Drift Maintenance Cost)* Under a weight perturbation $\Delta \theta = J_D \delta z + r(\delta z)$ with frozen Prelude/Coda, the shift in sufficiency and closure of a fixed $k=0$ interface scales with the trajectory perturbation $\|K_T J_D \delta z\|_2$, so localized rank-$r$ updates aligned with the invariant tangent bundle preserve $k=0$ observers (`delta_eta <= 0`), whereas generic unaligned updates of drift $\|\Delta \theta\|_F$ accumulate sufficiency drift at rate $O(\kappa_T(\theta) \|\Delta \theta\|_F)$ requiring $\Omega(d)$ fresh calibration samples per refit round to avoid variance blow-up.

**Epistemic status:** Parts (1)–(3) synthesize our exact finite synthetic witnesses (Tier 1) and native developmental observations across `RecurrentCircuitNet` and the two 7M Sudoku TRMs (Tiers 3–4), but remain **unproven mathematical conjectures** for general nonlinear transformers.

### 8.2 Proposed Next Experiment: `DQC-LOOP-02`

To resolve the Run D actuation bottleneck honestly revealed in Section 4 (`full_state_oracle = -0.33 pp` under 16 global discrete actions):
1. **Replace global discrete 16-action write libraries with token-factored / per-cell localized continuous low-rank write actuators** (matched across all observation arms at exact `1%` state norm), ensuring the full-state oracle first clears a pre-registered actuation-expressivity gate (`>= +15 pp` recovery on FIT) before any observer contrast is scored on fresh DEV roots.
2. **Test primal + dual hybrid observers** (`d/2` primal `pca_carry` slots for closure + `d/2` dual `bpd_carry` slots for future sufficiency) against pure `pca_carry`, pure `bpd_carry`, and `coda_history` at strictly matched total scalar width $d=8$.
3. **Keep confirmation cohorts sealed** until a new registered pilot passes the `+10 pp` mechanism gate and achieves `>= 59` independent matched-sham calibration roots for EvalMath 95/95 tolerance calibration.

---

## 9. Reproducibility & Verification Commands

All automated checks (`test_dqc_loop01.py`, `7/7` tests) verify synthetic witnesses, native adapter parity, board-disjoint splits, matched state/weight delivery fail-closed guards, receipt sealing invariants, and SVG well-formedness:

```powershell
$env:PYTHONPATH = "<worktree>;<theta02-worktree>"
python research/bpd_foundations/dqc_loop01/gym.py --out research/bpd_foundations/dqc_loop01/results/synthetic_replay.json
python research/bpd_foundations/dqc_loop01/witnesses_extended.py --out research/bpd_foundations/dqc_loop01/results/extended_witnesses.json
python -m research.bpd_foundations.dqc_loop01.native_adapters --out research/bpd_foundations/dqc_loop01/results/phase2_native_adapters.json --theta02-root "<theta02-worktree>"
python -m research.bpd_foundations.dqc_loop01.dqc_atlas_and_confinement --out-dir research/bpd_foundations/dqc_loop01/results --ckpt-cache-dir "<scratch>/dev_ckpts" --device cpu --n-fit 12 --n-dev 12 --epochs 95 --disturbance 0.04 --dose 0.01
python -m research.bpd_foundations.dqc_loop01.trm_observability_atlas --out research/bpd_foundations/dqc_loop01/results/trm_7m_observability_atlas.json --theta02-root "<theta02-worktree>" --n-fit 20 --n-query 16 --clues 30
python -m research.bpd_foundations.dqc_loop01.dqc_weight_geometry_and_frc --ckpt-dir "<scratch>/dev_ckpts" --out-dir research/bpd_foundations/dqc_loop01/results --disturbance 0.04 --dose 0.01 --max-roots 6 --theta-roots 3
python -m research.bpd_foundations.dqc_loop01.generate_plots --results-dir research/bpd_foundations/dqc_loop01/results --plots-dir research/bpd_foundations/dqc_loop01/plots
python -m unittest -v research.bpd_foundations.dqc_loop01.test_dqc_loop01
```
