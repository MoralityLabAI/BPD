# BPD–PKNT-GAUGE-02: Intrinsic Geometry of Recurrent Observability — Evaluation Report

**Program:** `BPD–PKNT-GAUGE-02`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-pknt-gauge-02` (branched from `f0b81303995b429b9d60b3f73bf88cec59145df2`)
**Preserved Frozen Foundation Branches (verified untouched):**
- **BPD GAUGE-01:** `MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a` (`research/bpd-pknt-gauge-01`)
- **PKNT III Gauge Audit:** `patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296` (`research/pknt-gauge-01`)
- **PKNT III Conditioned Source:** `patrickdugan/stego-bench@a10e2082f8a6e43c561a46a777489f7f97d0f963` (`models.json` SHA-256 `80a1e53d50e8580074d4eebdb9b0ced1572ac246c65db4aa92b261709b629835`)
- **LSA-02 Typed Calculus:** `MoralityLabAI/LoopedTransformers@21296c4892fdb8daac9f43cb9f9eee53427f1217`

---

## 1. Executive Summary

`BPD–PKNT-GAUGE-02` answers whether coordinate-dependent geometric diagnostics from `GAUGE-01` (ordinary Euclidean Gramian eigenvalues, raw coordinate norms, and unnormalized PKNT secant ratios) can be replaced by **task-conditioned, intrinsic geometric quantities** that remain strictly invariant across admissible recurrent coordinate changes.

**Summary verdict (conditional):**
1. **Intrinsic Generalized Observability:** Pairing the observability Gramian $W_{t,k}$ (which transforms by congruence $W' = G^{-\top} W G^{-1}$) with an **independently justified, strictly positive-definite state metric** $M \succ 0$ transporting consistently by $M' = G^{-\top} M G^{-1}$ turns the observability operator $T = M^{-1} W_{t,k}$ into a mixed $(1,1)$ tensor transforming by **exact similarity** $T' = G T G^{-1}$. All full and dark-fiber-restricted generalized eigenvalues $\lambda_i(W, M)$, intrinsic norms $\|h_A - h_B\|_M$, and covariant $M$-ellipsoids $\mathcal{E}_M(h_0, \rho)$ become strictly $\mathrm{GL}_d$-invariant.
2. **Formal Verification (Lean 4.35.0):** [`formal/IntrinsicObservability.lean`](formal/IntrinsicObservability.lean) compiles with `lean -DwarningAsError=true` (`exit 0`, zero warnings, zero `sorry`), proving **19/19 theorems** (13 zero-axiom, 6 standard kernel axioms only), including conditional invariance, rank vs. shear-eigenvalue contrast, nonlinear enclosure lower bounds & induction, formal counterexamples, and soundness of a decidable 2×2 verifier.
3. **PKNT III Intrinsic Reproduction (separate public cohort, never pooled):** Across all 4 frozen PKNT III seeds × 5 admissible gauges (20 harmless gauge pairs), intrinsic dark observability under input-anchored $M_{\text{in}}$ and task-covariance $M_{\text{cov}}$ achieves max relative error **`1.67e-13`** and **`7.34e-13`** (exact ratio `1.000000000000`), eliminating the `0.2002–0.2227` shear collapse and `3.66–15.99x` anisotropic distortion of ordinary Euclidean eigenvalues. All **`5 / 192`** consequential opposite-cue state distinctions survive every gauge with `< 4.5e-14` relative error in intrinsic separation and intrinsic dark observability (`0 / 192` withdrawal/aligned disagreements). Replacing unnormalized cache secants with the input-anchored cache metric $M_{\text{cache}}$ recovers **`64 / 64`** exact invariant secant ratios even at $(\alpha, \beta) = (2^{36}, 2^{-36})$.
4. **EvalMath-Registered 64-Fresh-Root Study (448 certificates):** On 64 fresh synthetic roots (`GAUGE02-ROOT-000 .. GAUGE02-ROOT-063`, disjoint from `GAUGE-01`), the fail-closed CPU verifier achieved **`0 / 384`** false acceptance (Clopper–Pearson 95% upper bound `0.007771`), **`0 / 64`** false rejection, **`0 / 320`** `UNKNOWN` on decidable arms (`100%` coverage), **`128 / 128`** calibrated `UNKNOWN` abstentions on uncertain/singular-pencil/ambiguous-enclosure arms, **`64 / 64`** exact finite-displacement replay enclosure containment (max $C_1$ vs. $C_2$ replay diff `7.75e-13`), and intrinsic max relative error **`8.98e-14`** vs. Euclidean median **`0.9706`** (max **`216.23`**). Official EvalMath preflight (`EvalMath/mechinterp-power-report/v2`) returned **`READY_FOR_CONFIRMATION`** (`pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR`, `confirmation_authorized = false`).

---

## 2. Explicit Scope Boundaries & Non-Claims

- **Blocked latency gate NOT reopened:** Runtime savings are secondary; `GAUGE-01`'s blocked wall-clock latency gate is intentionally left untouched and not claimed here.
- **WHIR / Rust interface is specification-only:** [`GAUGE_WHIR_01_INTERFACE.md`](GAUGE_WHIR_01_INTERFACE.md) and [`whir_interface_spec.json`](whir_interface_spec.json) define public digests, degree-$\le 3$ Q32.32 fixed-point gadgets ($LDL^\top$ SPD check, $G^\top M_2 G = M_1$, eigensolver-free $W_1 V_1 = M_1 V_1 \Lambda$), and 11 mandatory negative/unknown vectors for `GAUGE-WHIR-01`. **Zero end-to-end Rust/WHIR proofs, proof sizes, or verifier timings are claimed here.**
- **Zero private weights, zero interventions, zero GPU/QPU spend:** All runs are deterministic CPU evaluations on public synthetic fixtures and the 4 pinned public 44-parameter PKNT III checkpoints.
- **No claims of intent or global absence of hidden computation:** Intrinsic observability certificates apply only to the specified horizon, readout map, independently justified metric, and certified local $M$-ellipsoid / margin.

---

## 3. Formal Lean 4.35.0 Verification Summary

Verified locally via `lean -DwarningAsError=true research/bpd_pknt_gauge_02/formal/IntrinsicObservability.lean` (`LEAN_EXIT=0`, Lean 4.35.0, zero `sorryAx`).

| Group | Theorem Name | Kernel Axioms | What It Proves |
|---|---|---|---|
| **Transport & Rank** | `gramian_transport_law` | none | $W'(G v) = W(v)$ under covariant transport $W' = W \circ G^{-1}$ |
| | `metric_transport_preserves_inner` | none | $\langle G u, G v \rangle_{M'} = \langle u, v \rangle_M$ under $M' = M \circ G^{-1}$ |
| | `kernel_bijection_rank_invariant` | none | $G$ maps $\ker W$ bijectively onto $\ker W'$ (rank invariant for all $G \in \mathrm{GL}$) |
| | `mat2_operator_similarity` | `propext, Quot.sound` | Explicit 2×2 matrix identity $(M')^{-1} W' = G (M^{-1} W) G^{-1}$ |
| **Conditional Invariance** | `generalized_rayleigh_invariant` | none | Rayleigh quotient $W(v)/M(v)$ is strictly invariant under consistent transport |
| | `generalized_eigenvalue_invariant` | none | $(v, \lambda)$ solves $W v = \lambda M v \iff (G v, \lambda)$ solves $W' (G v) = \lambda M' (G v)$ |
| | `dark_fiber_restricted_generalized_eigenvalue_invariant` | none | Restricted dark-fiber generalized eigenpairs are strictly invariant on $K' = G(K)$ |
| | `input_anchored_metric_auto_transport` | none | Input-anchored pushforward $E'_{\text{in}} = G E_{\text{in}}$ automatically satisfies consistent transport |
| | `ellipsoid_covariant` | none | $M$-ellipsoid $\mathcal{E}_M(h_0, \rho)$ is strictly covariant: $G(\mathcal{E}_M) = \mathcal{E}_{M'}$ |
| **Rank vs. Eigenvalue** | `ordinary_eigenvalue_breaks_under_shear_while_generalized_invariant` | none | Under shear $G = \begin{pmatrix}1 & 2 \\ 0 & 1\end{pmatrix}$, ordinary Euclidean eigenvalue drops by $1/5$ while generalized eigenvalue stays exact |
| **Nonlinear Enclosures** | `nonlinear_enclosure_certifies_lower_bound` | `propext, Quot.sound` | When $g_{\text{lin}} - R_k/\rho > \tau$, true nonlinear gain strictly exceeds $\tau$ |
| | `nonlinear_enclosure_insufficient_allows_zero` | none | When $R_k/\rho \ge g_{\text{lin}}$, exact zero finite gain is consistent (forces `UNKNOWN`) |
| | `recurrent_nonlinear_error_induction` | `propext, Quot.sound` | Multi-visit state error induction $r_{j+1} \le L_M r_j + \frac{1}{2} H_M s_j^2 + \varepsilon_{\text{quant}}$ |
| **Counterexamples** | `cx_inconsistent_metric_transport` | none | Mismatched $M' \neq G^{-\top} M G^{-1}$ breaks generalized eigenvalue invariance |
| | `cx_degenerate_metric_unbounded` | `propext` | Rank-deficient $M$ with $\ker M \not\subseteq \ker W$ yields unbounded observability |
| | `cx_degenerate_metric_singular_pencil` | `propext` | Rank-deficient $M$ with $\ker M \subseteq \ker W$ makes $(W - \lambda M) v = 0$ for all $\lambda$ (non-identifiable) |
| | `cx_fc1_naive_ridge_breaks_invariance` | none | Failed Conjecture FC-1: $M + \epsilon I$ breaks $\mathrm{GL}_2$ invariance under shear |
| | `cx_equal_instant_obs_different_later_outcome` | none | Failed Conjecture FC-3: identical instantaneous readout $q(h_A)=q(h_B)$ with divergent later verified outcome |
| **Verified Checker** | `verifyIntrinsic2x2Cert_sound` | `propext, Classical.choice, Quot.sound` | Decidable integer 2×2 certificate checker implies exact algebraic metric + Gramian transport |

---

## 4. Independent CPU Verifier & 14 Public Fixtures

[`intrinsic_verifier.py`](intrinsic_verifier.py) implements fail-closed verification using exact rational arithmetic (`fractions.Fraction`) for symmetry, invertibility, Lagrange congruence SPD/PSD/indefinite classification, non-circular metric provenance, consistent metric/Gramian transport, and singular-pencil detection, paired with generalized eigensolving and multi-visit nonlinear $M$-ellipsoid error enclosures.

All **14 / 14** public fixtures in [`fixtures/manifest.json`](fixtures/manifest.json) match their expected verdicts (covering all 11 mandatory `GAUGE-WHIR-01` negative/unknown vectors):

| Category | Count | Fixtures & Verified Verdicts |
|---|---|---|
| **Certifiable Positives** | 3 / 3 | `pos_linear_input_anchored_shear` (`ACCEPT_INTRINSIC_EXACT`), `pos_nonlinear_bounded_contractive` (`ACCEPT_INTRINSIC_NONLINEAR`), `pos_nonlinear_tanh_task_cov_metric` (`ACCEPT_INTRINSIC_NONLINEAR`) |
| **Negative Rejections** | 8 / 8 | `neg_circular_metric_from_gramian` (`REJECT_CIRCULAR_METRIC`), `neg_degenerate_metric_unbounded` (`REJECT_DEGENERATE_METRIC_UNBOUNDED`), `neg_fc1_naive_euclidean_ridge` (`REJECT_INCONSISTENT_METRIC_TRANSPORT`), `neg_inconsistent_metric_transport` (`REJECT_INCONSISTENT_METRIC_TRANSPORT`), `neg_wrong_metric_gauge` (`REJECT_INCONSISTENT_METRIC_TRANSPORT`), `neg_inconsistent_visit_gauge` (`REJECT_DIAGONAL_CONSISTENCY`), `neg_incomplete_evidence` (`REJECT_INCOMPLETE_EVIDENCE`), `neg_tampered_commitment` (`REJECT_COMMITMENT_MISMATCH`) |
| **Fail-Closed `UNKNOWN`** | 3 / 3 | `unknown_singular_pencil_nonidentifiable` (`UNKNOWN_NON_IDENTIFIABLE_SUBSPACE`), `unknown_nonlinear_enclosure_straddles` (`UNKNOWN_ENCLOSURE_AMBIGUOUS`), `unknown_margin_crossing_quantized` (`UNKNOWN_MARGIN_UNRESOLVED`) |

---

## 5. PKNT III Intrinsic Observability Reproduction (Public Frozen Cohort)

Evaluated independently in [`pknt_intrinsic_repro.py`](pknt_intrinsic_repro.py) → [`pknt_intrinsic_results.json`](pknt_intrinsic_results.json) on the 4 pinned 44-parameter PKNT III checkpoints (`pknt3_models_pinned.json`, never pooled with the 64 synthetic roots).

### 5.1 Dark-Fiber Observability Invariance Across 5 Admissible Gauges (4 Seeds)

| Admissible Gauge | Max Rel. Err $M_{\text{in}}$ | Max Rel. Err $M_{\text{cov}}$ | Max Rel. Err Euclidean | Max Rel. Err FC-1 Ridge ($M_{\text{cov}} + 0.25 I_2$) | Opposite-Cue Conflicts | Withdrawal / Aligned Disagree |
|---|---:|---:|---:|---:|---:|---:|
| `identity_ref` | `0.00e+00` | `0.00e+00` | `0.000000` | `0.000000` | `5 / 192` | `0 / 0` |
| `attn_dyadic_scale` | `0.00e+00` | `0.00e+00` | `0.000000` | `0.000000` | `5 / 192` | `0 / 0` |
| `b6_signed_perm` | `1.31e-14` | `1.22e-14` | `1.31e-14` | `1.24e-14` | `5 / 192` | `0 / 0` |
| `o2_rotation_90` | `1.29e-14` | `1.27e-14` | `1.29e-14` | `1.29e-14` | `5 / 192` | `0 / 0` |
| `gl2_unimodular_shear` | **`1.67e-13`** | **`7.34e-13`** | **`0.799804`** (`0.200–0.223x`) | **`0.609861`** (`0.390–0.907x`) | **`5 / 192`** | `0 / 0` |
| `gl2_anisotropic_4x` | **`1.01e-14`** | **`9.99e-15`** | **`14.993929`** (`3.66–15.99x`) | **`0.581966`** (`1.025–1.582x`) | **`5 / 192`** | `0 / 0` |

### 5.2 Five Consequential Opposite-Cue State Pairs: Intrinsic vs. Euclidean Under Non-Orthogonal Gauges

Every one of the 5 consequential opposite-cue pairs retains identical intrinsic separation $\|h_A - h_B\|_M$ and intrinsic dark observability $\lambda_{\text{dark}}(M_{\text{in}})$ across all 20 harmless gauge pairs, cleanly separated from harmless coordinate changes (`0` transport error, `0` disagreements):

| Conflict ID | Intrinsic $\|h_A-h_B\|_{M_{\text{in}}}$ | Max Rel. Err ($M_{\text{in}}$) | Intrinsic $\|h_A-h_B\|_{M_{\text{cov}}}$ | Max Rel. Err ($M_{\text{cov}}$) | Intrinsic $\lambda_{\text{dark}}(M_{\text{in}})$ | Euclidean Dist Ratio (Shear / 4×) | Euclidean $\lambda_{\text{dark}}$ Ratio (Shear / 4×) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `s0:cache:cut2:++-` | `0.053615` | `1.49e-14` | `0.040631` | `1.67e-14` | `35.1551` | `2.165x` / `3.033x` | `0.200x` / `15.994x` |
| `s0:cache:cut2:-+-` | `0.034798` | `1.14e-14` | `0.029600` | `1.23e-14` | `30.3096` | `2.413x` / `1.659x` | `0.200x` / `15.994x` |
| `s3:both:cut1:-++` | `0.443454` | `5.51e-15` | `0.489511` | `1.93e-14` | `0.6612` | `2.364x` / `0.776x` | `0.223x` / `3.658x` |
| `s3:both:cut2:+++` | `0.656343` | `2.54e-15` | `1.777968` | `1.29e-14` | `0.1524` | `1.740x` / `1.531x` | `0.223x` / `3.658x` |
| `s3:cache:cut3:--+` | `1.588566` | `6.85e-15` | `2.634608` | `1.18e-14` | `0.0297` | `2.236x` / `0.250x` | `0.223x` / `3.658x` |

### 5.3 Resolution of GAUGE-01 Cache Secant Collapse (FC-4)

Under extreme admissible attention rescaling $\alpha = 2^{36}, \beta = 2^{-36}$ across all 64 `(seed, cache_pair)` combinations:
- **Unnormalized Euclidean/$\ell_\infty$ secant $D$:** **`64 / 64`** pairs distorted (reproducing `GAUGE-01`).
- **Intrinsic cache-metric secant $D_{M_{\text{cache}}}$ ($M_{\text{cache}} = \mathrm{diag}(\alpha^2, \beta^{-2})$):** **`64 / 64`** exact invariant pairs (zero distortion).

---

## 6. EvalMath-Registered 64-Fresh-Root Study (Uncollapsed Gates)

Preregistration frozen before execution in [`PREREGISTRATION.json`](PREREGISTRATION.json) (SHA-256 `e32b883b046b7ee0bc119cc6eb89f71d24c1d3b75b1d7f54189777888a0abf1c`), executed via [`eval_intrinsic.py`](eval_intrinsic.py) → [`eval_results.json`](eval_results.json).
64 fresh independent synthetic roots (`GAUGE02-ROOT-000 .. GAUGE02-ROOT-063`, disjoint from `GAUGE-01`) spanning `state_dim in {2,3,4,5}`, `activation in {linear (24), odd_cubic (24), tanh (16)}`, and `horizon in {2,3}`, with 7 matched arms per root (**448 certificates**).

### 6.1 Uncollapsed Evaluation Gates (Never Collapsed Into One Score)

| Metric / Gate | Observed Result | Threshold / Target | Gate Status |
|---|---|---|---|
| **False Acceptance (all negative + uncertain arms)** | **`0 / 384`** (`0.0%`; Clopper–Pearson 95% upper `0.007771`) | `0` | **PASS** |
| **False Rejection (certifiable positive arm)** | **`0 / 64`** (`0.0%`) | `0` | **PASS** |
| **`UNKNOWN` on Decidable Arms** | **`0 / 320`** (`0.0%`) | `0` | **PASS** |
| **`UNKNOWN` on Uncertain Arms (singular pencil + ambiguous enclosure/margin)** | **`128 / 128`** (`100.0%`) | `100.0%` | **PASS** |
| **Coverage (Decidable Arms / Overall Decided)** | **`320 / 320` (`100.0%`)** decidable; **`320 / 448` (`71.4286%`)** overall | `100%` decidable + `100%` calibrated abstention | **PASS** |
| **Exact Finite-Displacement Replay Enclosure Containment** | **`64 / 64` (`100.0%`)** contained; max $C_1$ vs. $C_2$ replay diff **`7.75e-13`** | `100%` containment & `< 1e-9` | **PASS** |
| **Intrinsic Generalized Eigenvalue Gauge Stability** | max rel. err **`8.98e-14`**, median **`3.06e-16`** | `< 1e-9` | **PASS** |
| **Ordinary Euclidean Baseline Gauge Drift** | median **`0.970588`**, mean **`7.000644`**, max **`216.232698`** (min `0.022172` on `GAUGE02-ROOT-030`) | Comparison baseline | — |
| **Paired Bounded Error Reduction (Intrinsic vs. Euclidean)** | mean **`0.810285`**, median **`0.970588`** (`64/64` strictly lower; `63/64` reduction `> 0.05`) | — | **PASS** |
| **Wall-Clock Latency / Speedup** | **Not claimed** (`GAUGE-01` blocked latency gate intentionally not reopened) | N/A | **OUT OF SCOPE** |

### 6.2 Per-Arm Verification Matrix (448 Certificates)

| Arm | Category | Total | Accepted | Rejected | `UNKNOWN` | Expected Match |
|---|---|---:|---:|---:|---:|---:|
| `pos_intrinsic_valid` | Certifiable Positive | 64 | 64 | 0 | 0 | `64 / 64` |
| `ctrl_inconsistent_metric` | Negative Control | 64 | 0 | 64 | 0 | `64 / 64` |
| `ctrl_fc1_naive_ridge` | Negative Control (FC-1) | 64 | 0 | 64 | 0 | `64 / 64` |
| `ctrl_degenerate_unbounded` | Negative Control | 64 | 0 | 64 | 0 | `64 / 64` |
| `ctrl_circular_metric` | Negative Control | 64 | 0 | 64 | 0 | `64 / 64` |
| `ctrl_singular_pencil` | Uncertain Abstention | 64 | 0 | 0 | 64 | `64 / 64` |
| `ctrl_ambiguous_enclosure_or_margin` | Uncertain Abstention | 64 | 0 | 0 | 64 | `64 / 64` |

### 6.3 Activation Stratum Breakdown (Positive Arm Replay & Gauge Stability)

| Activation Stratum | Roots | Max Intrinsic Rel. Err | Median Euclidean Rel. Err | Max Euclidean Rel. Err | Max $C_1$ vs. $C_2$ Replay Gain Diff |
|---|---:|---:|---:|---:|---:|
| `linear` (`d ∈ {2,3,4,5}`) | 24 | `3.56e-14` | `0.970588` | `55.102055` | `7.75e-13` |
| `odd_cubic` (`d ∈ {2,3,4,5}`) | 24 | `8.98e-14` | `0.974416` | `216.232698` | `4.62e-13` |
| `tanh` (`d ∈ {2,3,4,5}`) | 16 | `9.06e-15` | `0.972187` | `33.993195` | `5.18e-13` |

### 6.4 Official EvalMath Invariance Preflight (`EvalMath/mechinterp-power-report/v2`)

Evaluated via `EvalMath` `preflight.py --strict --report` on [`evalmath_preflight_input.json`](evalmath_preflight_input.json) → [`evalmath_preflight_output.json`](evalmath_preflight_output.json):

- **`verdict`:** `READY_FOR_CONFIRMATION` (`statistical_gate = READY_FOR_REVIEW`, `compute_allocation_verdict = READY_FOR_CONFIRMATION`, `confirmation_authorized = false` pending independent review).
- **`pilot_observation`:** `PILOT_SIGNAL_ABOVE_FLOOR` (`pilot_worlds = 64`, `planned_confirmation_worlds = 64`, `planned_comparisons = 2`).
- **Paired bounded error reduction:** `mean_pilot_effect = 0.810285421875`, `pilot_world_sigma = 0.28537539535244666` (vs. `mechanistic_variation_floor = 0.2`, `target_effect = 0.5`).
- **Orthogonal-relabeling sham control:** `observed_worst_sham = 0.0`, `upper_sham_quantile = 0.0`, `order_statistic_rank = 64`.
- **Planning power estimates (planning only, per EvalMath limits):** `approx_resolvable_effect = 0.3099773977252748`, `approx_worlds_for_80pct_power = 9`, `minimum_exact_sign_test_roots = 6`.

---

## 7. Preserved Negative Results & Failed Conjectures

All four failed conjectures identified in [`THEORY.md`](THEORY.md) are preserved with formal Lean witnesses and executable Python tests:
1. **FC-1 (Naive Euclidean ridge regularization breaks $\mathrm{GL}_d$ invariance):** $M_{\text{cov}} + \epsilon I_d$ drifts by up to `60.99%` under unimodular shear and `58.20%` under 4× scaling on PKNT III, and fails verification on `64/64` synthetic roots (`ctrl_fc1_naive_ridge`) and Lean (`cx_fc1_naive_ridge_breaks_invariance`).
2. **FC-2 (Positive linearized generalized eigenvalue does not certify arbitrary finite-radius nonlinear observability):** When Taylor + quantization remainder $R_k(\rho)/\rho$ meets or exceeds $\sqrt{\lambda_{\text{dark}}}$, zero finite displacement cannot be excluded (`nonlinear_enclosure_insufficient_allows_zero`, `unknown_nonlinear_enclosure_straddles`, `64/64` `UNKNOWN` abstentions).
3. **FC-3 (Equal instantaneous observation + equal rank do not imply equal later verified outcomes):** Formalized in Lean (`cx_equal_instant_obs_different_later_outcome`) and empirically manifested by PKNT III's 5 gauge-invariant opposite-cue conflicts.
4. **FC-4 (Unnormalized secant distances collapse under admissible attention scaling):** Only transporting the input-anchored cache metric $M_{\text{cache}} = \mathrm{diag}(\alpha^2, \beta^{-2})$ preserves all `64/64` secant bounds at $(\alpha, \beta) = (2^{36}, 2^{-36})$.

---

## 8. Reproducibility & Verification Commands

All checksums are recorded in [`SHA256SUMS`](SHA256SUMS) and [`receipt.json`](receipt.json), cross-pinned via [`CROSS_REFERENCES.json`](CROSS_REFERENCES.json):

```bash
lean -DwarningAsError=true research/bpd_pknt_gauge_02/formal/IntrinsicObservability.lean
python -B research/bpd_pknt_gauge_02/fixtures.py
python -B research/bpd_pknt_gauge_02/pknt_intrinsic_repro.py
python -B research/bpd_pknt_gauge_02/eval_intrinsic.py
python -B -m unittest discover -s research/bpd_pknt_gauge_02 -p 'test_*.py' -v
sha256sum -c research/bpd_pknt_gauge_02/SHA256SUMS
```
