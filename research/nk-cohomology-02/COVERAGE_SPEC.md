# COHOM-COV-SPEC/v1 — Principled Coverage Specification for Interpretable Recurrent Computation

**Study:** `NK-COHOMOLOGY-02` (Empirically calibrated from `NK-COHOMOLOGY-01` commit [`7bd48bdc`](https://github.com/MoralityLabAI/BPD/blob/7bd48bdcb2b7ac72e173397463c00539a191b477/research/nk-cohomology-01/PREDICTIONS.md))  
**Scope:** Frozen read-only local observers over recurrent / looped-depth neural architectures  
**Claims boundary:** Principled **applicability, abstention, and diagnostic coverage specification** — **NOT** a universal interpretability claim, **NOT** a standalone behavioral error predictor (`EvalMath`: `0/32` READY), and **NOT** a production safety claim (`production_safety_claim = false`).

---

## 1. Motivation: Why Coverage Beats Universal Interpretability

Across four distinct frozen looped architectures (`Nanbeige 4.3-3B` `P_0 R_22^2 C_0 + InterLoopRMSNorm`, `Dory 1.0-4B` `nGPT I-R-O`, `Huginn-0125` `Raven P-R^4-C`, and `Basil-1B` BF16 `P_2 R_5^4 C_7`; `8` authorized development cohorts; `0.0 MiB` GPU VRAM; `0/6` sealed reserves touched), `NK-COHOMOLOGY-02` establishes a sharp empirical split:

1. **Exact algebraic & topological invariants transfer 100% to real nonlinear neural activations:**
   - Single-chain $H^1 = 0$ and naive state-difference coboundary collapse (`<= 1.28e-14`, `8/8` cohorts).
   - Gauge-shift invariance of Hodge harmonic obstruction under `9x` synthetic observer-calibration drift (`<= 3.60e-15`, `8/8` cohorts) and `21.59x` native inter-loop norm resets (`Nanbeige`).
   - Discrete Bianchi boundary identity `|d2(omega)| <= 4.44e-16` and lower bound `min rho_Bianchi >= 1.000` (`6/6` quad cohorts).
   - Exact zero sentinel drift (`0.0`) on the supported subcomplex `X_supp` versus `+6.06` to `+14.28` artificial harmonic-norm explosions under forced-total sentinel imputation (`8/8` cohorts).
2. **Universal predictive transfer fails outside the coverage domain:**
   - On out-of-distribution shifts (`Basil-1B dev_unseen_72`, `Dory 1.0-4B dev_unseen_16`), unguarded cohomological classifiers collapse (`1 - Brier = 0.501–0.586`, unconditional false-consistency rate `FCR = 48.6%–50.0%`) and are strictly dominated on `MAM-02` by `0.02 ms` output confidence.
   - Real neural representations violate the synthetic flat-2-cell assumption (`latent_2cell_flatness_walls_mean = 0.30–0.93`, `sigma_min(Phi_visit) = 0.00099–0.596`), causing persistent errors to carry high wall curvature (`Nanbeige` behavioral `PERSIST_ERROR = 1.129 > RESOLVE = 0.888`) and low-rank linear observers (`k in {8, 16}` out of `d = 2048–5280`) to leave nonlinear dark fibers unobserved (`87.5%–100%` residual mirage rate).
   - **Crucially, Gate `G1` (`beta_1(X_supp) >= 1`) catches `100%` of both catastrophic OOD collapses (`72/72` on `Basil dev_unseen_72` and `16/16` on `Dory dev_unseen_16`) fail-closed before emission!**

Therefore, cohomological diagnostics on looped models must be governed by an explicit, non-compensatory **5-Gate Coverage Specification (`COHOM-COV-SPEC/v1`: Gates `G0` + `G1–G4`)**.

---

## 2. The Non-Compensatory 5-Gate Specification (`COHOM-COV-SPEC/v1`)

Every gate is mandatory. Passing four gates does **not** compensate for failing one. Any gate failure transitions the root (or cohort) to an explicit, non-silent diagnostic state.

| Gate | Theoretical Anchor (`NK-COHOMOLOGY-01`) | Formal Operational Condition | Failure Mode & Fail-Closed Status | Empirical Calibration (`NK-COHOMOLOGY-02`) |
| :--- | :--- | :--- | :--- | :--- |
| **`G0` Metric-Stability Precondition** | Theorem `T4` (Loewner perturbation stability) & `EvalMath` (`bc45006d`) | Calibration-fit bootstrap 95th-percentile Loewner drift `a_1^{p95}(W_1) < 1.0`, `n_cal >= 48` independent roots, and `n_eval >= 59` for `95%/95%` sham quantile calibration | `PRECONDITION_UNDERCALIBRATED` (cohort-level block; do not certify finite-sample precision matrix or confirmation power) | **`Nanbeige` (`n_fit=144`) PASSES `a_1^{p95} = 0.24–0.39 < 1.0`**; `Dory` (`n_fit=12`, `1.23–1.53`) and `Huginn` (`n_fit=12`, `2.46–2.87`) **FAIL `G0`** |
| **`G1` Supported Cyclic Subcomplex** | Theorems `T1`, `T5` & Predictions `P1`, `P5` | Restrict graph `X` strictly to calibrated Mahalanobis `tau_95`-supported vertices `X_supp(q)`; require `beta_1(X_supp(q)) >= 1` (`|E_supp| - |V_supp| + c_supp >= 1`). **Forbid** sentinel/mean imputation across abstaining vertices | `ABSTAIN_NO_SUPPORTED_EDGES` (`|E_supp| = 0`) or `UNDECIDABLE_ACYCLIC` (`beta_1(X_supp) = 0`); zero sentinel drift (`0.0`) | **Caught `100%` of OOD collapses**: `Basil dev_unseen` (`71 UNDECIDABLE_ACYCLIC + 1 ABSTAIN = 72/72`), `Dory N4` (`16/16 ABSTAIN`); prevented `+6.06` to `+14.28` sentinel explosions |
| **`G2` Gauge-Invariant Harmonic Obstruction** | Theorem `T2` (Weighted Hodge Decomposition) & Prediction `P2` | Construct genuine intertwining 1-cochain `omega_int(e) = pi_w(Phi_hat_e(h_u)) - T_e pi_u(h_u)` (NEVER naive `pi_w(h_w) - T_e pi_u(h_u)`). Project onto `ker(d_0^{*,W_1})` to obtain `||omega_harm(q)||_{W_1}` and harmonic fraction `eta_obs(q)` | `OBSTRUCTED_ON_XSUPP` (`||omega_harm|| > tau_harm_cal`) or `GAUGE_DRIFT_DOMINATED` (raw norm inflated while harmonic projection stays invariant) | `<= 3.60e-15` invariance under `9x` shift (`8/8`); `+0.239` CI+ AUROC gain on `Basil unseen` (`7.4x` contraction) and `+0.227` on `Nanbeige P4xC4` (`21.6x` reset) |
| **`G3` External Semantic Anchor Conditioning** | Theorem `T3` (Anchored Gluing) & Prediction `P4` | Pin at least one connected component vertex to an independent external symbolic verifier (`A != empty`), verify `sigma_min(L_anc) > 0`, and bound anchored gluing residual `rho_anc(q) <= tau_anc_cal` | `UNANCHORED_MIRAGE_RISK` (`A = empty` or `sigma_min(L_anc) = 0`) or `ANCHOR_RESIDUAL_EXCEEDED` | `sigma_min(L_anc) in [0.184, 0.285]` across all 4 models; anchoring improved `Basil dev_seen` `1 - Brier` by **`+0.0441` (`[+0.0128, +0.0744]`, `50/72` wins, `p = 0.0013`)** |
| **`G4` Dark-Fiber & Non-Flatness Residual Audit** | Theorem `T3` (`ker(pi_v) <= ker(tau_v)`), `P3` & `P4` | Measure out-of-sample linear dark-fiber leakage `gamma_dark(q)` on `ker(pi_r)` AND report latent 2-cell non-flatness `||Phi_2 Phi_1 - Phi_4 Phi_3||_F / ||Phi||_F`, `sigma_min(Phi_visit)`, and unobserved orthogonal dimension `d - k` | `DARK_FIBER_LEAKAGE_DETECTED` (`gamma_dark > tau_dark_cal`) or `NONLINEAR_DARK_FIBER_UNBOUNDED` (`d - k >> 0` or wall non-flatness `> 0.25`) | Real models exhibit `latent_2cell_flatness_walls = 0.30–0.93`, `sigma_min = 0.00099–0.596`, and `87.5%–100%` residual mirage rate even when linear `G1–G4` pass |

---

## 3. Empirical Operating Regimes Across the Four Frozen Architectures

| Model & Graph | Split (`n_fit -> n_eval`) | `G0` Loewner `a_1^{p95} < 1` | `G1` Pass (`beta_1 >= 1`) | `G1–G4` Pass | Best Cohomological Behavior | Honest Limit / Failure Caught |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`Nanbeige 4.3-3B`** (`P_4 x C_4` macro, `21.6x` reset) | `144 -> 48` (`dev_unseen`) | **PASS (`0.39`)** | `100.0%` (`48/48`) | `20.8%` (`10/48`) | `arm_cohom_plus_outconf` hits `AUROC = 0.966`, `+0.0061` `1 - Brier` (`37/48` wins, `p = 0.00022`), ON `MAM-02` frontier | Effect `+0.0061 < 0.02` floor (`EvalMath` BLOCKED); behavioral `PERSIST_ERROR` wall curvature (`1.13`) > `RESOLVE` (`0.89`) |
| **`Nanbeige 4.3-3B`** (`P_2 x C_4` exits, `7.5x` reset) | `144 -> 48` (`dev_unseen`) | **PASS (`0.24`)** | `97.9%` (`47/48`) | `16.7%` (`8/48`) | `arm_cohom_plus_outconf` ON `MAM-02` frontier (`1 - Brier = 0.9458` vs `0.9410`, `35/48` wins, `p = 0.0021`) | 2 exits miss the `21.6x` inter-loop reset (`P1` prism AUROC drops `-0.284` vs `P_4 x C_4`!) |
| **`Huginn-0125`** (`P_4 x C_4`, `1.0001x` norm) | `12 -> 16` (`dev_seen` / `dev_unseen`) | **FAIL (`2.46 / 2.87`)** | `100.0%` (`16/16`) | `100.0%` (`16/16`*) | `arm_cohom_anchored_obs` hits `AUROC = 0.828 / 0.688` & **`0.0%` FCR** where output confidence collapses (`AUROC = 0.328 / 0.250`, `31–50%` FCR); ON `MAM-02` frontier | `n_fit = 12` fails `G0` (`a_1^{p95} > 2.4`); `EvalMath` returns `ADD_FRESH_ROOTS` / `CALIBRATE_SHAMS` |
| **`Dory 1.0-4B`** (`P_4 x C_4`, `1.07–1.10x` norm) | `12 -> 16` (`dev_seen`) | **FAIL (`1.53`)** | `100.0%` (`16/16`) | `56.3%` (`9/16`) | `+0.0268` `1 - Brier` over output confidence (`EvalMath`: `ADD_FRESH_ROOTS`) | `sigma_min(Phi_visit) = 0.0027`, `100%` quad-any-error inside `G1–G4` |
| **`Dory 1.0-4B`** (`P_4 x C_4`, `N4` OOD) | `12 -> 16` (`dev_unseen`) | **FAIL (`1.23`)** | **`0.0%` (`0/16`)** | **`0.0%`** | **`G1` catches `16/16` (`100%`) OOD collapse fail-closed** | Unguarded classifier collapses (`1 - Brier = 0.501`, dominated on `MAM-02`) |
| **`Basil-1B` BF16** (`P_4 x P_2` two-clock ladder) | `96 -> 72` (`dev_seen`) | N/A (ladder) | `95.8%` (`69/72`) | `8.3%` (`6/72`) | Anchoring beats unanchored by **`+0.0441`** (`[+0.0128, +0.0744]`, `50/72` wins, `p = 0.0013`); `arm_cohom_plus_outconf` `AUROC = 0.746` vs `0.704` | Still below `0.02` gain over output confidence (`+0.0054`); `G1–G4` certified subset (`n=6`) still has `66.7%` error |
| **`Basil-1B` BF16** (`P_4 x P_2`, OOD shift) | `96 -> 72` (`dev_unseen`) | N/A (ladder) | **`0.0%` (`0/72`)** | **`0.0%`** | **`G1` catches `72/72` (`100%`) OOD collapse fail-closed** (`71 UNDECIDABLE_ACYCLIC + 1 ABSTAIN`); raw `P1` (`+0.259` CI+) & `P2` (`+0.239` CI+) confirm gauge separation | Unguarded classifier collapses (`1 - Brier = 0.525–0.586`, `FCR = 48.6%`, dominated on `MAM-02`) |

*\*On `Huginn`, `100%` `G1–G4` pass reflects `n_fit = 12` under-calibration caught directly by `G0` (`a_1^{p95} = 2.46–2.87 > 1.0`).*

---

## 4. Mandatory Deployment & Audit Rules

1. **Never deploy unguarded cohomological observers outside `G1`:** If `beta_1(X_supp(q)) == 0`, return `UNDECIDABLE_ACYCLIC` or `ABSTAIN_NO_SUPPORTED_EDGES` and fall back to verified external checks or cheap calibrated controls (`ctrl_output_confidence`, `0.02 ms/root`).
2. **Never use naive state-difference 1-cochains (`pi_w(h_w) - T_e pi_u(h_u)`):** They are exact coboundaries (`||omega_harm|| <= 1.28e-14`) and destroy all cohomological signal. Always compute the intertwining 1-cochain `omega_int(e) = pi_w(Phi_hat_e(h_u)) - T_e pi_u(h_u)` across **multi-stage** architectures that span inter-loop scale resets (`P_4 x C_4` rather than `P_2 x C_4` on `Nanbeige`).
3. **Never substitute passing `G1–G4` for external behavioral verification:** Passing `G0–G4` certifies **local-to-global observer consistency on the supported linear subspace**, NOT absence of nonlinear dark-fiber errors (`mirage_rate = 87.5%–100%` on rank-1 linear observers).
4. **Never open sealed confirmation splits while `EvalMath preflight.py --strict` returns `BLOCKED` (`0/32` READY):** Any future confirmation study requires `n_fit >= 48`, `n_eval >= 59`, higher-rank or nonlinearly audited semantic observers to shrink `G4` dark fibers, and a preregistered `EvalMath` `READY_FOR_REVIEW` receipt.
