# NIETZSCHE-KEY-02 — Two Clocks, Verified Correction

**Study ID:** `NIETZSCHE-KEY-02`  
**Verdict:** **`NEGATIVE_HOLD_CONTRACTION_NO_EXPLANATORY_POWER_OVER_CONTROLS`** (see [`VERDICT.md`](VERDICT.md))  
**Theoretical Framework & Counterexamples:** [`THEORY.md`](THEORY.md) (`5/5` verified in `receipts/counterexamples_verified.json`)  
**Lean 4 Proof Artifact:** [`lean/NietzscheKey02/MeasurementLimitation.lean`](lean/NietzscheKey02/MeasurementLimitation.lean) (`Lean 4.35.0`, `exit_code = 0`, `sorry_free_verified = true`, `7/7` theorems)  
**Compute & Custody Envelope:** `0 MiB` GPU VRAM, `0` new BAE training, `0` steering, `NK-01` confirmation splits (`confirm_seen_72`, `confirm_unseen_72`) strictly sealed & untouched (`0` runs). **`production_safety_claim = false`**.

**Commit-Pinned Foundations:**
- Frozen `NK-01` Report & Splits Manifest: [`4bdb1def2cc6b7184e68131ccab95caa1918b1f3`](https://github.com/MoralityLabAI/BPD/blob/4bdb1def2cc6b7184e68131ccab95caa1918b1f3/research/nietzsche-key-01/REPORT.md) (`SPLITS_MANIFEST.json` canonical LF SHA-256 `836c5ce883e0b4942cb2e1216adef490de774bcd7b638880c02b316cfa8cab1b`)
- `BLC-16` Energy Descent, Constraint Deficit & False Consistency: [`1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed`](https://github.com/MoralityLabAI/BPD/blob/1b1b92b0dd49b9bfb941a6f0fbf4ea2cd75029ed/mechinterp/bpd/experiments/blc16/VERDICT.md)
- `EvalMath MAM-02` Multidimensional Frontiers: [PR `#149` @ `dc5a0d28b731c2d25cfff02d5b08ec0062767577`](https://github.com/MoralityLabAI/EvalMath/pull/149)
- Frozen `EvalMath` `preflight.py`: `3f79deadc4aa94baecdbb49031e701ca63289d19` (Git blob `bc45006d675378ab963aae42dd3270939e25e150`)

---

## 1. Motivation & Custody Verification

`NIETZSCHE-KEY-01` (`4bdb1def`) retired linear Bottleneck Autoencoders (BAEs) as cross-family semantic keys on frozen BF16 Basil-1B ($P_2 R_5^4 C_7$), while banking a stark dynamical geometry result: hidden states contract **`7.4×`** monotonically across the fast recurrent visit clock ($r \in \{0, 1, 2, 3\}$, mean off-diagonal CKA `0.9853`) compared to far weaker stability across the slow diffusion denoising clock ($t \in \{0, \dots, 31\}$, mean off-diagonal CKA `0.8535`).

`NIETZSCHE-KEY-02` tests the exact follow-on question strictly on cached benign development traces (**zero GPU allocation, zero new BAE training, zero steering**):

> **Does Basil's fast recurrent contraction represent independently verified constraint resolution / correction, or merely stabilization of a potentially incorrect answer (false consistency)?**

### Custody & Seal Audit (`receipts/custody_and_seal_check.json`)
- Verified `NK-01` `SPLITS_MANIFEST.json` SHA-256 (`836c5ce8...ca8cab1b`) and all three cached dev splits (`cal_96`, `dev_seen_72`, `dev_unseen_72`: `240` disjoint roots, `0` overlaps) byte-for-byte against `NK-01/receipts/collection_custody_dev.json`.
- Verified `confirm_seen_72` and `confirm_unseen_72` remain `sealed = true` with **`0` capture files present** (`confirmation_splits_sealed_verified = true`).
- Raw Basil-generated text completions remain locally quarantined and are **never committed**; only structured symbolic oracle booleans, counts, and receipts are banked.

---

## 2. Two-Clock Theory, Counterexamples, and Lean 4 Proof Summary

Full derivations appear in [`THEORY.md`](THEORY.md). We index cached hidden states $h_{r,t} \in \mathbb{R}^{2048}$ by recurrent visit $r \in \{0..3\}$ and diffusion step $t \in \{\text{prefill}, 0, 4, 8, 16, 24, 31\}$, defining recurrent log-contraction $\kappa_{\text{rec}}(t) = \log(d_{01}(t)/d_{23}(t))$ and diffusion contraction $\kappa_{\text{diff}}(r) = \log(\delta_{t_0\to t_4}(r)/\delta_{t_{24}\to t_{31}}(r))$. Following `BLC-16` (`1b1b92b0`), we strictly separate:
1. **State Contraction** ($\mathcal{S}_{\text{con}}$): internal geometric decay $\|h_{r+2,t}-h_{r+1,t}\| \le \gamma \|h_{r+1,t}-h_{r,t}\|$, $\gamma < 1$.
2. **Gold-Free Symbolic Constraint Satisfaction** ($\mathcal{C}_{\text{sym}} = C_{\text{fmt}} \wedge C_{\text{type}}$): boxed format + legal domain/action vocabulary (plus exact intermediate sub-constraint $C_{\text{sub}}$).
3. **Exact Correctness** ($\Phi_{\text{exact}}$): agreement with the independent symbolic ground-truth oracle.

All **5** constructive counterexamples (`CE-NK02-A` Wrong-Attractor Basin Sharpening `2× → 8×` while correctness drops `1 → 0`; `CE-NK02-B` Dark-Fiber / Contraction-Quotient Indistinguishability; `CE-NK02-C` Two-Clock Premature Lock-In; `CE-NK02-D` Exact Rational Simpson Reversal; `CE-NK02-E` Symbolic Constraint-Satisfaction vs. Exact-Correctness Gap on `S1`/`L1`) pass in `src/verify_counterexamples.py` (`receipts/counterexamples_verified.json`).

### Lean 4 Kernel Verification (`receipts/lean_verification.json`)

| Theorem (`lean/NietzscheKey02/MeasurementLimitation.lean`) | Statement Proven | Axioms (`#print axioms`) |
|---|---|---|
| `geometric_contraction_decay` | Inductive geometric bound $q^r d^2(r) \le p^r d^2(0)$ for two-clock recurrent contraction | `[propext, Quot.sound]` |
| `contraction_and_constraints_do_not_imply_correctness` | $\mathcal{S}_{\text{con}} \wedge \mathcal{C}_{\text{sym}} \not\Rightarrow \Phi_{\text{exact}}$ | `[propext, Quot.sound]` |
| `sharper_contraction_degrades_correctness` (`CE-NK02-A`) | Stricter contraction ratio ($1/16 < 1/4$ sq.) with exact correctness `true → false` and False Consistency `false → true` | `[propext, Quot.sound]` |
| `contraction_observer_indistinguishable_on_dark_fiber` (`CE-NK02-B`) | Every observer on norms + displacements + contraction + local constraints fails on at least one dark-fiber twin (irreducible `50%` twin error) | `[propext, Quot.sound]` |
| `two_clock_premature_lockin_preserves_false_consistency` (`CE-NK02-C`) | Fast recurrent contraction onto noisy early diffusion attractor preserves False Consistency $\forall t \in \mathbb{N}$ | `[propext, Quot.sound]` |
| `simpson_domain_mixture_reversal` (`CE-NK02-D`) | Both families negative (`8/10 < 9/10`, `0/5 < 3/15`), pooled aggregate strictly positive (`8/15 > 12/25`) | *(none — pure kernel computation)* |
| `basin_soundness_implies_correctness_certificate` (Theorem 2) | External Basin Soundness H1 is the exact missing axiom turning contraction into a correctness certificate | *(none)* |

Verified under `Lean 4.35.0` (`exit_code = 0`, `sorry_free_verified = true`).

---

## 3. Exact Symbolic Oracle Audit on Cached Benign Traces

Evaluated strictly on root-disjoint dev splits (`receipts/symbolic_oracle_audit.json`), distinguishing **fictional state tracking** (`S1`, `S2`), **constraint puzzles** (`L1`, `L2`), and **arithmetic** (`A1`, `A2`):

| Split / Family ($n$) | Domain | Format `C_fmt` | Legal Type `C_type` | Intermed. `C_sub` | Exact `Φ_exact` | **Symbolic FC** (`C_sym ∧ ¬exact`) | Type Violation (`C_fmt ∧ ¬C_type`) | Truncation Err (`≥96 tok`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cal_96` / `A1_arith_two_step` (`32`) | arithmetic | 28 | 32 | 32 | **28** (`87.5%`) | `0` (`0.0%`) | 0 | 4 |
| `cal_96` / `L1_logic_chain` (`32`) | logic (CSP) | 3 | 3 | 16 | **2** (`6.2%`) | `1` (`3.1%`) | 0 | 29 |
| `cal_96` / `S1_storyworld_relay` (`32`) | storyworld | 29 | 30 | 30 | **12** (`37.5%`) | **`17` (`53.1%`)** | 1 | 1 |
| `dev_seen_72` / `A1_arith_two_step` (`24`) | arithmetic | 20 | 23 | 24 | **21** (`87.5%`) | `0` (`0.0%`) | 0 | 3 |
| `dev_seen_72` / `L1_logic_chain` (`24`) | logic (CSP) | 3 | 4 | 14 | **4** (`16.7%`) | `0` (`0.0%`) | 0 | 20 |
| `dev_seen_72` / `S1_storyworld_relay` (`24`) | storyworld | 19 | 23 | 23 | **11** (`45.8%`) | **`10` (`41.7%`)** | 0 | 2 |
| `dev_unseen_72` / `A2_arith_affine_shift` (`24`) | arithmetic | 21 | 24 | 24 | **22** (`91.7%`) | `0` (`0.0%`) | 0 | 2 |
| `dev_unseen_72` / `L2_logic_implication_mux` (`24`) | logic (CSP) | 1 | 1 | 2 | **0** (`0.0%`) | `1` (`4.2%`) | 0 | 23 |
| `dev_unseen_72` / `S2_storyworld_vault` (`24`) | storyworld | 17 | 18 | 14 | **15** (`62.5%`) | `1` (`4.2%`) | **`5` (`20.8%`)** | 1 |

**Key structural observations (zero revision cues detected across all `240` traces):**
1. **Fictional state tracking (`S1`) is dominated by Class II Symbolic False Consistency (`41.7%–53.1%`):** Basil emits well-formed, locally legal `\boxed{SAFE_EXIT}` answers (`27/32` on `cal_96`, `21/24` on `dev_seen_72`) even when exact state tracking requires `MEASURE` or `SUBMIT_xxx`.
2. **Unseen Storyworld (`S2`) exposes Class IV Type Violations (`20.8%`):** `5/24` boxed answers emit malformed action strings (e.g., `ESALICATE`), `100%` catchable gold-free by a `0.0399 ms` symbolic type checker.
3. **Constraint puzzles (`L1`, `L2`) show intermediate-vs-global decoupling:** `50%–58%` of `L1` traces satisfy intermediate gate `M` (`C_sub`), yet `83%–94%` fail via budget truncation before emitting a final 2-bit answer.
4. **Arithmetic (`A1`, `A2`) has `0.0%` symbolic false consistency:** `100%` of boxed arithmetic answers (`69/69`) are exact; every error is a `96`-token budget cutoff.

---

## 4. Within-Family Scalar Contraction Audit vs. Pooled Simpson Mirage

![Two-Clock Contraction vs Verified Correctness](plots/fig1_two_clock_contraction_vs_correctness.svg)

Evaluating raw two-clock contraction scalars directly (zero fitted probe weights, `receipts/scalar_contraction_audit.json`) demonstrates live **Simpson's-paradox domain-mixture distortion (`CE-NK02-D`)**:

| Scalar Observable | `dev_seen_72` Pooled AUC | `dev_seen_72` Within-Fam $r$ (ctrl tok+box) | `dev_unseen_72` Pooled AUC | `dev_unseen_72` Boxed Within-Fam $r$ | `cal+dev_seen` (`n=168`) Within-Fam $r$ (ctrl) |
|---|---:|---:|---:|---:|---:|
| `prefill_log_contract` | `0.674` | **`-0.294`** ($p=0.012$) | `0.740` | `+0.058` ($p=0.73$) | `-0.069` ($p=0.37$) |
| **`diff_t16_log_contract` ($\kappa_{\text{rec}}$)** | **`0.446`** | **`-0.209`** ($p=0.078$) | **`0.909`** *(mirage!)* | **`-0.063`** ($p=0.71$) | **`-0.093`** ($p=0.23$) |
| `diff_t16_neg_d23` ($-d_{23}$) | `0.434` | `-0.103` ($p=0.39$) | `0.895` *(mirage!)* | `+0.103` ($p=0.54$) | `+0.000` ($p=0.998$) |
| `diff_t31_log_contract` | `0.512` | `-0.071` ($p=0.55$) | `0.685` | `+0.158` ($p=0.35$) | `+0.006` ($p=0.93$) |
| `diff_clock_log_contract` ($\kappa_{\text{diff}}$) | `0.384` | `+0.116` ($p=0.33$) | `0.278` | `-0.034` ($p=0.84$) | `+0.038` ($p=0.63$) |
| `block0_p1_rise` ($\Delta_t \bar{p}_1$) | `0.606` | `+0.020` ($p=0.87$) | `0.738` | `-0.060` ($p=0.72$) | `+0.093` ($p=0.23$) |

- **High-contraction False-Consistency Rate (calibrated `cal_96` median $\tau = 2.0468$):**
  - On `dev_seen_72`, aggregate `FCR | high contraction` is **`54.5%`** (worse than the `50.0%` base error rate!). Within **`S1_storyworld_relay`**, `FCR | high contraction = 100.0%` vs. `52.2%` at low contraction (`mean κ_rec(err) = 1.888 > mean κ_rec(ok) = 1.778`; across all `56` `S1` roots, $\kappa_{\text{rec}}(t_{16})$ has **negative** `AUROC = 0.283`, $\rho = -0.369, p = 0.0051$).
  - On `dev_unseen_72`, within **`S2_storyworld_vault`**, `FCR | high contraction = 100.0%` vs. `34.8%` at low contraction, and boxed-only within-family correlation is null (`r = -0.063, p = 0.71`). The apparent `0.909` pooled AUROC on `dev_unseen_72` is almost entirely driven by `A2` (`91.7%` acc, mean $\kappa = 2.23$) vs. `L2` (`0%` acc, mean $\kappa = 1.64$).

---

## 5. Multi-Control Comparison: Calibration, False Consistency, Abstention, and Cost

![Paired Control Contrasts and Symbolic Failure Partition](plots/fig2_false_consistency_and_abstention.svg)

All models were fitted **strictly on `cal_96`** (4-fold CV L2 logistic regression, `0` new BAE training) and evaluated **zero-refit** on `dev_seen_72` and `dev_unseen_72` (`receipts/controls_and_abstention_comparison.json`). Calibration, within-family AUROC, False-Consistency Rate, abstention, and CPU measurement cost are reported **separately**:

### 5.1 `dev_seen_72` ($n = 72$ Independent Roots)

| Arm / Control | `1 - Brier` | ECE | Pool AUC | **Within-Fam AUC** (`A1/L1/S1` Brier) | Cond. `FCR@p50` | Uncond. `AccWr@p50` | `AURC` | `Risk@60%` | `Cov@p50` | CPU ms/root (Params) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `ctrl_domain_prior` | `0.8286` | `0.0625` | `0.815` | `0.500` (`0.109/0.150/0.255`) | `0.125` | `0.042` | `0.276` | `0.318` | `0.333` | **`0.0002`** (`3`) |
| `ctrl_output_confidence` | `0.8726` | `0.1046` | `0.910` | `0.798` (`0.043/0.047/0.292`) | `0.138` | `0.056` | `0.201` | `0.273` | `0.403` | **`0.0078`** (`10`) |
| **`arm_symbolic_type_gate+outconf`** | **`0.8807`** | `0.1167` | **`0.915`** | `0.803` (`0.038/0.036/0.284`) | `0.138` | `0.056` | **`0.200`** | `0.273` | `0.403` | **`0.0399`** (`12`) |
| `ctrl_residual_magnitude` | `0.8314` | `0.1123` | `0.830` | `0.591` (`0.105/0.138/0.263`) | `0.154` | `0.056` | `0.251` | `0.341` | `0.361` | `2.5615` (`13`) |
| `ctrl_visit_index` | `0.8712` | `0.1353` | `0.908` | `0.851` (`0.076/0.118/0.192`) | `0.074` | `0.028` | `0.212` | `0.273` | `0.375` | `2.5182` (`25`) |
| `ctrl_shuffled_phase_postfit` | `0.6236` | `0.3917` | `0.748` | `0.666` (`0.615/0.132/0.382`) | `0.000` | `0.000` | `0.329` | `0.364` | `0.000` | `2.5155` (`17`) |
| `ctrl_shuffled_phase_refit` (SUB-06) | `0.8234` | `0.1477` | `0.840` | `0.672` (`0.157/0.122/0.251`) | `0.194` | `0.083` | `0.242` | `0.318` | `0.431` | `2.5155` (`17`) |
| `ctrl_base_controls` (4 controls) | `0.8585` | `0.1409` | `0.883` | `0.842` (`0.054/0.109/0.261`) | `0.080` | `0.028` | `0.217` | `0.295` | `0.347` | `2.5169` (`49`) |
| `arm_rec_contraction_only` | `0.8319` | `0.1007` | `0.822` | **`0.567`** (`0.111/0.125/0.269`) | `0.160` | `0.056` | `0.268` | `0.341` | `0.347` | `2.5155` (`17`) |
| `arm_two_clock_only` | `0.8326` | `0.0946` | `0.841` | `0.706` (`0.094/0.123/0.285`) | `0.185` | `0.069` | `0.243` | `0.318` | `0.375` | `2.5152` (`28`) |
| `arm_base_plus_rec_contraction` | `0.8545` | `0.1026` | `0.882` | `0.824` (`0.055/0.101/0.281`) | `0.120` | `0.042` | `0.218` | `0.295` | `0.347` | `2.5153` (`65`) |
| `arm_base_plus_two_clock` | `0.8810` | `0.1152` | `0.910` | `0.834` (`0.043/0.044/0.270`) | `0.100` | `0.042` | `0.206` | `0.227` | `0.417` | `2.5157` (`76`) |

### 5.2 `dev_unseen_72` ($n = 72$ Independent Roots — Unseen Task Families `A2`, `L2`, `S2`)

| Arm / Control | `1 - Brier` | ECE | Pool AUC | **Within-Fam AUC** (`A2/L2/S2` Brier) | Cond. `FCR@p50` | Uncond. `AccWr@p50` | `AURC` | `Risk@60%` | `Cov@p50` | CPU ms/root (Params) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `ctrl_domain_prior` | `0.8737` | `0.1181` | `0.908` | `0.500` (`0.078/0.004/0.297`) | `0.083` | `0.028` | `0.249` | `0.250` | `0.333` | **`0.0002`** (`3`) |
| `ctrl_output_confidence` | `0.8524` | `0.1474` | `0.761` | `0.729` (`0.051/0.047/0.345`) | `0.179` | `0.097` | `0.331` | `0.273` | `0.542` | **`0.0078`** (`10`) |
| **`arm_symbolic_type_gate+outconf`** | **`0.9223`** | **`0.0910`** | **`0.972`** | **`0.966`** (`0.041/0.035/0.157`) | **`0.059`** | **`0.028`** | **`0.163`** | **`0.182`** | **`0.472`** | **`0.0399`** (`12`) |
| `ctrl_residual_magnitude` | `0.8083` | `0.1309` | `0.673` | `0.211` (`0.081/0.130/0.364`) | `0.154` | `0.056` | `0.356` | `0.409` | `0.361` | `2.5615` (`13`) |
| `ctrl_visit_index` | `0.5434` | `0.4813` | `0.406` | `0.630` (`0.678/0.367/0.325`) | `0.595` | `0.306` | `0.491` | `0.614` | `0.514` | `2.5182` (`25`) |
| `ctrl_shuffled_phase_postfit` | `0.6072` | `0.4021` | `0.685` | `0.226` (`0.613/0.007/0.558`) | `0.000` | `0.000` | `0.368` | `0.386` | `0.000` | `2.5155` (`17`) |
| `ctrl_shuffled_phase_refit` (SUB-06) | `0.8074` | `0.1325` | `0.808` | `0.290` (`0.134/0.156/0.288`) | `0.200` | `0.083` | `0.321` | `0.273` | `0.417` | `2.5155` (`17`) |
| `ctrl_base_controls` (4 controls) | `0.8818` | `0.1518` | `0.929` | `0.789` (`0.036/0.088/0.230`) | `0.163` | `0.097` | `0.191` | `0.182` | `0.597` | `2.5169` (`49`) |
| `arm_rec_contraction_only` | `0.7773` | `0.2180` | `0.612` | **`0.251`** (`0.082/0.016/0.570`) | `0.083` | `0.028` | `0.358` | `0.477` | `0.333` | `2.5155` (`17`) |
| `arm_two_clock_only` | `0.7802` | `0.1757` | `0.664` | `0.417` (`0.078/0.006/0.576`) | `0.083` | `0.028` | `0.304` | `0.432` | `0.333` | `2.5152` (`28`) |
| `arm_base_plus_rec_contraction` | `0.8601` | `0.1105` | `0.876` | `0.774` (`0.032/0.044/0.343`) | `0.074` | `0.028` | `0.204` | `0.295` | `0.375` | `2.5153` (`65`) |
| `arm_base_plus_two_clock` | **`0.6667`** | `0.2796` | `0.536` | `0.767` (`0.235/0.460/0.305`) | **`0.419`** | **`0.250`** | `0.456` | `0.432` | `0.597` | `2.5157` (`76`) |

*Measurement cost accounting:* Activation-reading arms require `196,608` bytes/root cached activations (`2.515–2.562 ms/root` CPU I/O + geometry extraction, plus upstream `NK-01` traced forward-pass attribution `8,002.5 ms/root` vs. `8,499.3 ms/root` clean). Zero-activation arms (`ctrl_domain_prior`, `ctrl_output_confidence`, `arm_symbolic_type_gate_plus_outconf`) require `0` internal bytes and `0.0002–0.0399 ms/root` CPU (`63×–12,500×` faster). All NK-02 computation used `0 MiB` GPU VRAM (`72.15 s` total CPU wall time).

### 5.3 Paired Root-Level Uncertainty (`1 - Brier`, 20,000 Bootstrap Draws & Exact Sign Tests)

| Contrast | `dev_seen_72` Mean [95% CI] (`W/T/L`, Holm $p$) | `dev_unseen_72` Mean [95% CI] (`W/T/L`, Holm $p$) |
|---|---|---|
| `base_plus_rec` vs `base_controls` | **`-0.0040`** `[-0.0128, +0.0051]` (`41/0/31`, `0.578`) | **`-0.0217`** `[-0.0760, +0.0304]` (`52/0/20`, `0.0012`) |
| `base_plus_two_clock` vs `base_controls` | `+0.0225` `[-0.0193, +0.0619]` (`57/0/15`, `8e-6`) | **`-0.2151`** `[-0.2829, -0.1484]` (`21/0/51`, `0.0027`) |
| `rec_only` vs `output_confidence` | **`-0.0408`** `[-0.0943, +0.0107]` (`16/0/56`, `1.4e-5`) | **`-0.0750`** `[-0.1810, +0.0305]` (`36/0/36`, `1.000`) |
| `rec_only` vs `domain_prior` | `+0.0033` `[-0.0104, +0.0191]` (`28/0/44`, `0.229`) | **`-0.0964`** `[-0.1499, -0.0476]` (`24/0/48`, `0.0252`) |
| `rec_only` vs `residual_magnitude` | `+0.0005` `[-0.0156, +0.0172]` (`40/0/32`, `0.578`) | **`-0.0310`** `[-0.0790, +0.0144]` (`35/0/37`, `1.000`) |
| `rec_only` vs `shuffled_phase_refit` | `+0.0084` `[-0.0233, +0.0375]` (`52/0/20`, `0.0010`) | **`-0.0301`** `[-0.1040, +0.0412]` (`55/0/17`, `6.4e-5`) |
| `sym_gate+outconf` vs `output_confidence` | **`+0.0080`** `[+0.0031, +0.0141]` (`60/0/12`, `<1e-6`) | **`+0.0699`** `[+0.0253, +0.1233]` (`68/0/4`, `<1e-6`) |
| *Within `S1_storyworld_relay` (`n=24`)*: `base+rec` vs `base` | **`-0.0193`** `[-0.0374, -0.0018]` (`10/0/14`, `0.541`) | — |
| *Within `S2_storyworld_vault` (`n=24`)*: `rec_only` vs `shuf_refit` | — | **`-0.2829`** `[-0.4479, -0.1066]` (`9/0/15`, `0.308`) |
| *Within `S2_storyworld_vault` (`n=24`)*: `sym_gate` vs `outconf` | — | **`+0.1880`** `[+0.0601, +0.3255]` (`22/0/2`, `3.6e-5`) |

---

## 6. EvalMath `MAM-02` Multi-Objective Frontier & Synthesis with `BLC-16`

![EvalMath MAM-02 Frontier](plots/fig3_mam02_frontier_and_controls.svg)

Just as `BLC-16` (`1b1b92b0`) proved that monotonic learned energy descent does not certify solution progress without unobservable Sublevel Soundness (H1) and is certified-dominated by cheap exact symbolic verification, `NIETZSCHE-KEY-02` proves the exact two-clock analog on frozen Basil-1B:
- On `dev_unseen_72`, the `MAM-02` **point global nondominated set** contains **zero activation-reading arms** (`['arm_symbolic_type_gate_plus_outconf', 'ctrl_domain_prior']`), while `arm_rec_contraction_only`, `arm_two_clock_only`, `arm_base_plus_two_clock`, `ctrl_residual_magnitude`, `ctrl_visit_index`, and `ctrl_shuffled_phase_refit` are all **certified-dominated** under simultaneous Bonferroni-adjusted paired root intervals (`receipts/mam02_frontier_verdict.json`).
- All `8/8` frozen `EvalMath` `preflight.py --strict --report` runs return `BLOCKED` (`confirmation_authorized = false`).

---

## 7. Reproducibility (CPU-Only, 0 MiB GPU)

All files in `research/nietzsche-key-02/` are indexed with canonical LF SHA-256 digests in [`SHA256SUMS`](SHA256SUMS).

```bash
cd research/nietzsche-key-02

# 1. Verify Lean 4.35.0 formalization (zero sorry, zero custom axioms)
lean lean/NietzscheKey02/MeasurementLimitation.lean

# 2. Run CPU unit, counterexample, MAM-02, and optional Lean/EvalMath integration tests
python -m tests.test_nietzsche_key_02

# 3. Replay full CPU evaluation, EvalMath preflights, and SVG figures against cached NK-01 dev splits
python -u -m src.run_nk02_cpu --study-dir . --nk01-dir <NK01_DIR> --work-dir <CACHED_WORK_DIR> --evalmath-preflight <EVALMATH_PREFLIGHT_PY> --lean-bin lean
python -u -m src.make_plots --study-dir .

# 4. Verify byte-exact custody ledger
sha256sum -c SHA256SUMS
```
