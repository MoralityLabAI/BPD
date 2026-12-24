# BPD–PKNT-GAUGE-03: Learned-Model Metric Qualification — Evaluation Report

**Program:** `BPD–PKNT-GAUGE-03`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-pknt-gauge-03` (branched from `0c948208545f6224abb8d35f57463b6675ba2a61`)
**Preserved Upstream Anchors (verified untouched):**
- **GAUGE-02:** `MoralityLabAI/BPD@0c948208545f6224abb8d35f57463b6675ba2a61` (`research/bpd_pknt_gauge_02`)
- **GAUGE-WHIR-01:** `MoralityLabAI/BPD@b3a2e8bacec7ade36e205012206180fdef679534` (`research/gauge_whir_01`)
- **Frozen GAUGE-01 Foundation:** `MoralityLabAI/BPD@a4ceeb5dd5639e7f2fd751b6f4f05304cfa6b88a` (`research/bpd-pknt-gauge-01`) & `patrickdugan/stego-bench@2bf021f1b6f73db906fa05934c144d2a2e394296` (`research/pknt-gauge-01`)
- **Cohort C Read-Only Mature Looped Receipt Source:** `MoralityLabAI/BPD@1967a17436faded68522d0dfe4719bdf9fc09db7` (`research/bpd-mature-prereg-01`)

---

## 1. Executive Summary & Honest Qualification Verdict

`BPD–PKNT-GAUGE-03` tests whether GAUGE-02's intrinsic geometry can be **independently justified on genuinely learned recurrent states** (fitted exclusively on a frozen, readout-blind calibration set), whether it **predicts independently verified state-tracking correctness** rather than merely reproducing coordinate invariance, and **exact conditions where certification breaks down**.

**Headline outcome (mixed — strong coordinate-free invariance & selective GRU abstention, paired with four rigorously quantified breakdown limits):**
1. **What Succeeds:**
   - **Exact coordinate invariance on genuinely learned states:** Replacing $M = \Sigma^{-1}$ with inversion-free contravariant output-space observability $\mathcal{O}\Sigma\mathcal{O}^\top$, the $\mathrm{GL}_d$-covariant **Schur-complement dark-fiber covariance** $\Sigma_{t \mid C_t}$, and **reachability-whitened generalized support truncation** keeps generalized dark observability AND its 95% finite-sample bootstrap CI invariant to **`5.40e-11` (`TanhRNN`) / `6.26e-12` (`GRU`)** across all 16 independent trained models under random non-orthogonal $\mathrm{GL}_8$ gauges (and **`9.61e-13`** on Cohort A PKNT III), while ordinary Euclidean dark eigenvalues drift up to **`103.20×`**, ad hoc Euclidean ridge drifts up to **`36.77×`** (rejected), and FC-5 Moore–Penrose pseudoinverse fails by **`99.92%`**.
   - **Natural rank deficiency & visit-indexed effective dimension:** All **`16 / 16`** trained $d=8$ RNN/GRU models exhibit exact numerical rank `4 < 8` at visit 1 (`cond_full = inf`), expanding to full rank `8` at visits 2–6 while remaining concentrated on a `~3.1–4.8D` effective excited manifold.
   - **Predictive validity on well-trained GRUs (`n = 8` independent seeds):** Intrinsic certified decision-margin lower bound achieves mean AUROC **`0.841` (`T=4`), `0.760` (`T=6`), `0.726` (`T=8`)** for exact symbolic state-tracking correctness (vs. Euclidean distance AUROC `0.205–0.417`). Under shifted horizon **`T=8`**, calibrated abstention (`34.4%` `UNKNOWN`) catches **`65.5%`** of errors and raises certified selective accuracy from `0.867` → **`0.933`**; at severe shift **`T=10`**, abstention automatically rises to **`86.1%` `UNKNOWN`**, catching **`93.1%`** of errors and reducing false acceptances to **`1.95%`** (`3/8` seeds at `0/64` FA). Crucially, on cross-seed shifted counterfactual prediction, canonical Euclidean separation (`rho = +0.826`) collapses and flips sign (`rho = -0.276`) under admissible $\mathrm{GL}_8$ gauges, while intrinsic separation (`rho = +0.455`) stays exact.
2. **Where & Why Certification Stops Being Informative (Four Quantified Failure / Breakdown Regimes):**
   - **Failure 1 — Multi-step Taylor enclosure blow-up on unconstrained learned weights (`>99%` `UNKNOWN`):** Across 3 delayed steps at $\rho = 0.05$, local Lipschitz/curvature remainder $R_k(\rho)/\rho$ overwhelms linearized intrinsic gain by **`267×` (`TanhRNN`) / `558×` (`GRU`)** (median `319×`), forcing **`99.0%–99.9%` `UNKNOWN`** on multi-step spectral certification (0 false certifications, but near-zero multi-step coverage without tighter IBP/CROWN bounds or Lipschitz regularization).
   - **Failure 2 — Confidently-wrong undertrained models (`TanhRNN` seeds) & EvalMath Root-64 `PILOT_EFFECT_BELOW_FLOOR`:** Under-converged `TanhRNN` checkpoints (`T=6` accuracy `0.674`, `T=10` accuracy `0.520`) place high-margin wrong predictions inside the in-distribution calibration manifold (`T=6` FA `16.6%`, `T=10` certified selective acc `0.484` < `0.520` overall). Across all 16 seeds aggregated on 64 fresh roots at shifted horizons (`T=8, 10`), mean selective error reduction is **`+0.0606`** (`43/64` positive roots), falling below the preregistered `0.10` floor → official EvalMath preflight honestly returns **`PILOT_EFFECT_BELOW_FLOOR` (`BLOCKED` / `REDESIGN_INTERVENTION`)**. **Key scientific lesson:** readout-blind state geometry certifies *local stability*, NOT *semantic correctness* of an undertrained model.
   - **Failure 3 — Independent-seed sham calibration count (`EvalMath` `CALIBRATE_SHAMS`):** With `n = 16` independent model seeds (refusing to pool repeated certificate arms as independent trials), `mean_pilot_effect = 1.000` (`observed_worst_sham = 0.0`), yet official EvalMath preflight honestly blocks with **`CALIBRATE_SHAMS`** because a distribution-free 95%/95% sham order-statistic requires $n \ge 59$ independent model worlds.
   - **Failure 4 — Scalar-only mature looped-model receipts (Cohort C `nanbeige-4.2-3b-npu`):** Tangent linearity collapses ($\Delta(0.05)/(5\Delta(0.01)) \approx 0.206\text{--}0.228$), ordinary Euclidean cosine heuristics falsely mark **`11/11`** collapsed `L=3, 4` roots as "converged" (`cos = 0.927`, `exact = 0.0`), and missing covariance tensors force **`11/11`** (`100%`) calibrated **`UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR`**.

---

## 2. Explicit Scope Boundaries, Cohort Separation & Non-Claims

- **Strict cohort separation (NEVER pooled):** Cohort A (`n = 4` frozen PKNT III seeds), Cohort B (`n = 16` trained RNN/GRU seeds / `n = 64` fresh roots), and Cohort C (`n = 11` depth roots / `n = 3` sensitivity roots on committed Nanbeige receipts) are analyzed and reported strictly separately.
- **No arm-pooling:** All statistical bounds and EvalMath preflights are indexed strictly by independent model seed or independent fresh root.
- **Zero private data, zero model steering, zero weight edits to existing checkpoints, zero GPU/QPU spend:** All training and audits ran deterministically on CPU; `GAUGE-WHIR-02` (`GAUGE_WHIR_02_INTERFACE.md`) is a statement-interface specification **only** (zero end-to-end Rust/WHIR-02 proving, proof-size, or timing claims).

---

## 3. Formal Lean 4.35.0 Extensions (`formal/LearnedMetricObservability.lean`)

Compiled cleanly with `lean -DwarningAsError=true` (`LEAN_EXIT=0`, **15 / 15** proved theorems, zero `sorryAx`, standard kernel axioms only):

| Theorem | Axioms | Formal Guarantee |
|---|---|---|
| `contravariant_output_gramian_exact_invariant` | none | $\mathcal{O}' \Sigma' (\mathcal{O}')^\top = \mathcal{O} \Sigma \mathcal{O}^\top$ entry-for-entry for arbitrary rank-deficient $\Sigma$ |
| `supported_subspace_factor_transport` | `propext` | Supported factor $\Sigma = E \Lambda E^\top$ transports as $E' = G E$ with exact readout preservation |
| `covariant_regularization_preserves_invariance` | none | Linear/convex blend $a \Sigma + b \mathcal{C}$ of contravariant tensors preserves exact $\mathrm{GL}$-invariance |
| `mat2_contravariant_quadForm_invariant` | `propext, Classical.choice, Quot.sound` | Explicit 2×2 matrix proof of $(r G^{-1})(G \Sigma G^\top)(r G^{-1})^\top = r \Sigma r^\top$ |
| `schur_conditional_cov_annihilates_C_2x2` | `propext, Classical.choice, Quot.sound` | Cleared-denominator Schur conditional covariance satisfies $\widetilde{\Sigma}_{|C} C = 0$ ($\mathrm{im} \subseteq \ker C$) |
| `schur_conditional_cov_covariant_2x2` | `propext, Classical.choice, Quot.sound` | Exact $\mathrm{GL}_2$ covariance: $\widetilde{\Sigma}'_{|C'} = G \widetilde{\Sigma}_{|C} G^\top$ even when $\det(\Sigma) = 0$ |
| `schur_dark_observability_invariant_2x2` | `propext, Classical.choice, Quot.sound` | Entry-for-entry $\mathrm{GL}_2$ invariance of Schur delayed dark-fiber observability |
| `cx_fc5_moore_penrose_not_gl_covariant` | none | **FC-5:** All 4 Penrose axioms verified for rank-1 shear, yet $(G \Sigma G^\top)^+ \neq G^{-\top} \Sigma^+ G^{-1}$ |
| `cx_ad_hoc_euclidean_ridge_breaks_contravariant_transport` | `propext, Quot.sound` | **FC-1 (contravariant):** $G(\Sigma + \epsilon I)G^\top \neq G\Sigma G^\top + \epsilon I$ for all $\epsilon \neq 0$ |
| `cx_fc6_unsupported_direction_arbitrary_hidden_gain` | `propext, Quot.sound` | **FC-6:** $\mathcal{O}\Sigma\mathcal{O}^\top = 0$ still admits arbitrary gain $K$ on $v \notin \mathrm{im}(\Sigma)$ |
| `calibration_plus_nonlinear_ci_sound` | `propext, Quot.sound` | $\hat{g} - \delta_{\text{cal}} - \delta_{\text{nl}} > \tau \implies g_{\text{nl}} > \tau$ |
| `calibration_plus_nonlinear_ci_insufficient_allows_zero` | `propext, Quot.sound` | When $\delta_{\text{cal}} + \delta_{\text{nl}} \ge \hat{g}$, exact zero gain is admissible (forces `UNKNOWN`) |
| `decision_margin_ci_sound` / `_crossing_allows_flip` | `propext, Quot.sound` | Margin clearance guarantees no sign flip; crossing admits sign flip (`UNKNOWN_MARGIN_UNRESOLVED`) |
| `verifyGauge03Cert2x2_sound` | `propext, Classical.choice, Quot.sound` | Decidable 2×2 GAUGE-03 checker implies Schur dark invariance + bounded leakage + lower bound |

---

## 4. Cohort A: Frozen Public PKNT III Fixtures (Read-Only, `n = 4` Seeds)

Source: [`cohort_a_pknt3_results.json`](cohort_a_pknt3_results.json) (pinned `pknt3_models_pinned.json`, SHA-256 `80a1e53d...`, zero weight edits).

### 4.1 Readout-Blind Calibration Diagnostics & Four-Strategy Gauge Audit
- **Visit conditioning & effective dimension (`visit_1 .. visit_3`):** Seed 0 (`cond_full = 8.54 -> 16.09`, `d_eff_pr = 1.23 -> 1.12`), Seed 1 (`cond_full = 647.62 -> 25.03`, `d_eff_pr = 1.003 -> 1.080`; 95% bootstrap spectral err `0.20–0.46` due to small `N_cal = 16`).
- **Four-strategy max relative error across all 4 seeds (canonical vs. non-orthogonal gauges):**

| Gauge | Supported Subspace (Covariant Gen.) | Covariant Reg. (`0.95 Σ + 0.05 C`) | Ordinary Euclidean | Ad Hoc Euclidean Ridge (`Σ + 0.25 I`, REJECTED) |
|---|---:|---:|---:|---:|
| `gl2_unimodular_shear` | **`9.61e-13`** | **`1.65e-13`** | **`0.7998`** (`0.20x`) | **`2.0857`** (REJECTED) |
| `gl2_anisotropic_4x` | **`4.88e-15`** | **`0.00e+00`** | **`14.9939`** (`15.99x`) | **`3.6929`** (REJECTED) |

- **Empirical discovery of FC-7 (Euclidean eigenvalue support truncation trap):** An initial Euclidean relative cutoff $\sigma_i(\hat{\Sigma}) > 10^{-4}\sigma_1$ dropped Seed 1's second mode under shear (`rel_err = 1.000`). Switching to **reachability-whitened generalized support truncation** (`learned_metric_core.py`, polar-decomposition invariant) eliminated the discontinuity completely (`rel_err = 9.61e-13`).
- **Honest nonlinear enclosure boundary at $\rho = 0.02$:** Seed 2 clears bootstrap CI + nonlinear enclosure (`CERTIFIED_OBSERVABLE`, $R/\rho = 0.535 < \sqrt{0.943}$), while Seeds 0, 1, 3 return **`UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS`** (Seeds 1 & 3 hit sharp softmax+tanh curvature $R/\rho = 20.9$ and $12.9$; strict full-space Weyl bound at $N_{\text{cal}} = 16$ returns `UNKNOWN` on `4/4` seeds).
- **Predictive audit on exact `5 / 192` opposite-cue conflicts:** Intrinsic dark score achieves exact gauge-invariant pooled AUROC **`0.8321`** across all 3 gauges (`Seed 0: 0.9348`, `Seed 3: 0.5926`), while ad hoc ridge drifts (`0.8128 -> 0.8107 -> 0.8246`). In a single uniform coordinate basis, ordinary Euclidean dark score scores `0.9027` (`0.9037` shear, `0.9102` 4×) because Seed 3's 3 conflicts align with a high-variance direction downweighted by covariance whitening — while distorting absolute magnitudes up to `14.99×` across gauges.

---

## 5. Cohort B: Trained Small RNN & GRU Models (`n = 16` Independent Seeds, `n = 64` Fresh Roots)

Source: [`cohort_b_eval_results.json`](cohort_b_eval_results.json), sealed disjoint splits in [`SEALED_SPLITS_MANIFEST.json`](SEALED_SPLITS_MANIFEST.json) (`512` train, `128` readout-blind cal, `64` fresh eval roots × 4 horizons + `64` dark-fiber counterfactual pairs; `0` sequence overlap).

### 5.1 Readout-Blind Visit-Indexed Calibration Spectrum & Excited Dimension (`d = 8`)

| Visit | TanhRNN (`n=8`) Rank / Deficient | TanhRNN `d_eff_pr` / `d_eff_gl` | TanhRNN `cond_full` / `cond_supp` | TanhRNN Cal Err q95 | GRU (`n=8`) Rank / Deficient | GRU `d_eff_pr` / `d_eff_gl` | GRU `cond_full` / `cond_supp` | GRU Cal Err q95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Visit 1** | **4.0 (`8/8` def.)** | `2.24` / `2.03` | `∞` / `76.1` | `0.236` | **4.0 (`8/8` def.)** | `2.28` / `2.03` | `∞` / `22.2` | `0.241` |
| **Visit 2** | 8.0 (`0/8`) | `3.33` / `2.82` | `105.7` / `152.2` | `0.221` | 8.0 (`0/8`) | `3.33` / `3.46` | `199.2` / `108.5` | `0.207` |
| **Visit 3** | 8.0 (`0/8`) | `3.45` / `3.49` | `48.0` / `81.1` | `0.197` | 8.0 (`0/8`) | `3.92` / `3.80` | `57.0` / `39.5` | `0.213` |
| **Visit 4** | 8.0 (`0/8`) | `3.73` / `3.64` | `38.1` / `41.9` | `0.293` | 8.0 (`0/8`) | `4.62` / `4.58` | `36.6` / `24.5` | `0.246` |
| **Visit 5** | 8.0 (`0/8`) | `3.09` / `2.88` | `141.9` / `168.3` | `0.562` | 8.0 (`0/8`) | `4.57` / `4.84` | `27.4` / `15.7` | `0.306` |
| **Visit 6** | 8.0 (`0/8`) | `3.18` / `2.79` | `220.1` / `1177.6` | `0.674` | 8.0 (`0/8`) | `4.41` / `4.41` | `29.0` / `15.8` | `0.326` |

### 5.2 Gauge Stability & Four-Strategy Spectral Comparison Across 16 Independent Model Seeds

| Architecture (`n` seeds) | Intrinsic Max Rel. Err | Intrinsic 95% CI Lower Max Rel. Err | Covariant Reg. Max Rel. Err | Euclidean Median / Max Rel. Err | Ad Hoc Ridge Median / Max Rel. Err | FC-5 Moore–Penrose Median Rel. Err | Median 3-Step $R_k/\rho / g_{\text{lin}}$ | Supported / CovReg / Strict / Ridge (`CERT` / `UNK` / `REJ`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **TanhRNN (`n=8`)** | **`5.40e-11`** | **`6.29e-11`** | **`3.59e-11`** | `5.85` / `51.31` | `11.16` / `30.66` | `0.9987` | **`267.0×`** | `1.4%`/`0.4%`/`0.0%` CERT; `98.6–100%` UNK; `100%` REJ (ridge) |
| **GRU (`n=8`)** | **`6.26e-12`** | **`2.22e-12`** | **`2.24e-12`** | `2.61` / `103.20` | `7.53` / `36.77` | `0.9995` | **`558.2×`** | `0.6%`/`0.6%`/`0.2%` CERT; `99.4–99.8%` UNK; `100%` REJ (ridge) |
| **All (`n=16`)** | **`5.40e-11`** | **`6.29e-11`** | **`3.59e-11`** | `5.14` / `103.20` | `10.09` / `36.77` | `0.9992` | **`319.4×`** | `0.98%`/`0.49%`/`0.10%` CERT; `99.0–99.9%` UNK; `100%` REJ |

*(Orthogonal sham repeatability max relative error: `1.48e-13`.)*

### 5.3 Uncollapsed Horizon Outcomes & Predictive Validity for Exact State-Tracking Correctness

Reported strictly as seed-level means across independent seeds (separate outcomes: coverage, conservative `UNKNOWN`, false acceptance, correct abstention, certified selective accuracy, and predictive AUROC):

| Cohort / Horizon | Exact Acc | Coverage | Conservative `UNKNOWN` | False Accept Rate (Zero-FA Seeds) | Correct Abstention on Errors | Certified Selective Acc | AUROC Intrinsic Margin-Lo | AUROC Intrinsic `-Maha` (Can = Gauged) | AUROC Euclidean `-Dist` (Can → Gauged) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **GRU (`n=8`) `T=4`** | `0.9844` | `0.9824` | `0.0176` | `0.0137` (`5/8`) | `0.2500` | `0.9859` | **`0.8410`** | `0.5673` = `0.5673` | `0.2048` → `0.3108` |
| **GRU (`n=8`) `T=6`** | `0.9395` | `0.9336` | `0.0664` | `0.0410` (`2/8`) | `0.2810` | **`0.9543`** | **`0.7604`** | `0.4750` = `0.4750` | `0.3975` → `0.3316` |
| **GRU (`n=8`) `T=8` (shift)** | `0.8672` | `0.6563` | `0.3438` | `0.0410` (`2/8`) | **`0.6550`** | **`0.9331`** | **`0.7264`** | `0.5002` = `0.5002` | `0.3572` → `0.3849` |
| **GRU (`n=8`) `T=10` (shift)** | `0.8066` | `0.1387` | **`0.8613`** | **`0.0195`** (`3/8`) | **`0.9313`** | **`0.8340`** | `0.5758` | **`0.6207`** = `0.6207` | `0.4170` → `0.5476` |
| **TanhRNN (`n=8`) `T=4`** | `0.7480` | `0.7637` | `0.2363` | `0.1465` (`0/8`) | `0.4207` | `0.8142` | `0.7501` | `0.2548` = `0.2548` | `0.3249` → `0.3572` |
| **TanhRNN (`n=8`) `T=6`** | `0.6738` | `0.5938` | `0.4063` | `0.1660` (`0/8`) | `0.4409` | `0.7008` | `0.6459` | `0.3955` = `0.3955` | `0.4488` → `0.3763` |
| **TanhRNN (`n=8`) `T=8` (shift)** | `0.5723` | `0.4434` | `0.5566` | `0.1719` (`0/8`) | `0.5858` | `0.6216` | `0.5512` | `0.4876` = `0.4876` | `0.4825` → `0.4631` |
| **TanhRNN (`n=8`) `T=10` (shift)** | `0.5195` | `0.2969` | `0.7031` | `0.1289` (`1/8`) | `0.7272` | **`0.4844`** *(fails)* | `0.5272` | `0.4780` = `0.4780` | `0.5127` → `0.4722` |

### 5.4 Cross-Seed Predictive Stability Under Non-Orthogonal $\mathrm{GL}_8$ Gauges
- **GRU (`n=8`) shifted dark-fiber counterfactual accuracy vs. separation:** Euclidean separation Spearman drops from `rho = +0.826 (p = 0.011)` canonical → **`rho = -0.276 (p = 0.509)`** under per-seed $\mathrm{GL}_8$ gauges (complete sign flip!); Euclidean dark observability drops from `rho = -0.810` → `0.000`. Intrinsic separation (`rho = +0.455`) and intrinsic dark observability (`rho = -0.595`) remain **exact invariant**.
- **All 16 seeds:** Euclidean dark separation drops from `rho = +0.960` canonical → `rho = +0.499` gauged; intrinsic dark separation remains exact (`rho = +0.446`, `p = 0.083`).

### 5.5 Official EvalMath Preflight Verdicts (Both Preserved Honestly Without Pooling)
- **Preflight 1 — Independent Model Seeds (`n = 16`, [`evalmath_seed16_preflight_output.json`](evalmath_seed16_preflight_output.json)):**
  - `mean_pilot_effect = 1.000`, `observed_worst_sham = 0.0`, `pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR`, **`verdict = CALIBRATE_SHAMS`**, **`statistical_gate = BLOCKED`**, `reasons = ["sham_quantile_uncalibrated"]` (honestly reflecting that `n = 16 < 59` independent seeds cannot calibrate a 95%/95% nonparametric sham quantile without inflating units).
- **Preflight 2 — Fresh Eval Roots at Shifted Horizons (`n = 64`, [`evalmath_root64_preflight_output.json`](evalmath_root64_preflight_output.json)):**
  - `mean_pilot_effect = 0.0606` (selective error reduction across `64` roots, positive on `43/64`, `median = 0.0503`), `pilot_world_sigma = 0.1102`, **`verdict = PILOT_EFFECT_BELOW_FLOOR`**, **`statistical_gate = BLOCKED`**, `compute_allocation_verdict = REDESIGN_INTERVENTION` (driven directly by weak `TanhRNN` seeds being confidently wrong in-distribution).

---

## 6. Cohort C: Read-Only Descriptive Replication on Mature Looped-Model Receipts

Source: [`cohort_c_mature_receipt_results.json`](cohort_c_mature_receipt_results.json), pinning SHA-256-verified Nanbeige receipts from `MoralityLabAI/BPD@1967a17436faded68522d0dfe4719bdf9fc09db7` (`retraining_or_new_inference = false`, NEVER mixed with Cohorts A or B).

| Loop Depth (`nanbeige-4.2-3b-npu`, `n=11` roots) | Root Mean `exact_bal` | Root Mean `schema_bal` | Root Mean Exit $\ell_2$ Norm | Root Mean Adjacent Cosine | Ordinary Eucl. Norm False-Pos Roots | Ordinary Eucl. Cosine (`>0.7`) False-Pos Roots |
|---|---:|---:|---:|---:|---:|---:|
| **`L=1`** | `0.000` | `0.000` | `27.76` | — | **`11 / 11`** | `0 / 11` |
| **`L=2`** *(working)* | **`0.591`** | **`1.000`** | `199.18` | `0.070` | `0 / 11` | `0 / 11` |
| **`L=3`** *(collapsed)* | `0.000` | `0.000` | `203.38` | **`0.784`** | `0 / 11` | **`11 / 11`** |
| **`L=4`** *(collapsed)* | `0.000` | `0.000` | `215.54` | **`0.927`** | `0 / 11` | **`11 / 11`** |

- **Nonlinear saturation / tangent breakdown (`n = 3` independent sensitivity roots, 8 items):** Median linearity ratio $\Delta(0.05) / (5 \Delta(0.01)) = \mathbf{0.2059}$ (`L=1`) and **`0.2277`** (`L=4`, vs. `1.0` linear) at cumulative gain **`338.36`**; **`3 / 3`** independent roots simultaneously show apparent Euclidean contraction (`g_k < 1`) at collapsed `L=3, 4`.
- **Phase-1b BF16 A0 descriptive anchor (`n = 64` roots, explicitly separated from quantized NPU proxy):** `root_mean_exact_match = 0.8616`, `median = 0.8571`; lacks calibration covariance tensor.
- **Fail-closed GAUGE-03 verdict on Cohort C:** **`0 / 11`** false acceptances (Clopper–Pearson 95% upper `0.2384`), **`11 / 11` (`100%`) calibrated `UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR`**, `0%` coverage — specifying the exact calibration covariance + Jacobian sketch prerequisites for mature-model certification.

---

## 7. GAUGE-WHIR-02 Statement-Interface Specification & Verification Vectors

[`GAUGE_WHIR_02_INTERFACE.md`](GAUGE_WHIR_02_INTERFACE.md) + [`gauge_whir_02_statement_spec.json`](gauge_whir_02_statement_spec.json) extend `GAUGE-WHIR-01` (`b3a2e8ba`) with hash-bound readout-blind calibration splits, inversion-free contravariant visit-metric transport, Schur dark-fiber gadgets, covariant regularization blends, and tri-state uncertainty gates (**specification only; zero Rust/WHIR-02 proving claims**). All **`17 / 17`** reference vectors (`2` positives + all `15` mandatory negative/unknown vectors) pass in [`whir_02_vectors_results.json`](whir_02_vectors_results.json).

---

## 8. Reproducibility

```bash
lean -DwarningAsError=true research/bpd_pknt_gauge_03/formal/LearnedMetricObservability.lean
python -B research/bpd_pknt_gauge_03/split_generator.py
python -B research/bpd_pknt_gauge_03/whir_02_vectors.py
python -B research/bpd_pknt_gauge_03/cohort_a_pknt3.py
python -B research/bpd_pknt_gauge_03/cohort_c_mature_receipt.py
python -B research/bpd_pknt_gauge_03/cohort_b_eval.py
python -B -m unittest discover -s research/bpd_pknt_gauge_03 -p 'test_*.py' -v
sha256sum -c research/bpd_pknt_gauge_03/SHA256SUMS
```
