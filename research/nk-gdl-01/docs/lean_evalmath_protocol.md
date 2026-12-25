# NK-GDL-01: Lean 4 Formalization, Preregistered EvalMath Protocol, and MAM-02 Frontier Verification

## 1. Executive Summary & Stopping Verdict

- **Study:** NK-GDL-01 (*Nietzsche's Key: Geometry of Recurrent Semantic Transitions*)
- **Compute Policy:** Strictly CPU-only (`0 MiB` GPU VRAM, zero new training, zero steering, zero paid compute; total CPU wall time `56.011 s`).
- **Overall Dev Stopping Verdict:** **`HOLD_DEV_BLOCKED`** (`confirmation_authorized = false`, `confirmation_splits_opened = false`).
- **Non-Compensatory G0–G4 Gate Outcomes:**
  - **G0 (Custody, Seal & Split Disjointness):** `PASS` (`240` unique authorized roots across `cal_96` / `dev_seen_72` / `dev_unseen_72`; `0` confirmation capture files found; all sealed reserves strictly `SEALED_UNTOUCHED`).
  - **G1 (Layer 1 — Coordinate Geometry):** `PASS` (`12` Lean 4.35.0 theorems compiled with `-DwarningAsError=true`, exit `0`, zero `sorry`, standard axioms only; `4/4` numerical counterexamples passed; calibrated rank-16 whitened subspace captures `96.35%–99.33%` of `cal_96` visit-state variance with condition number `8.10–9.77`).
  - **G2 (Layer 2 — Dynamical Structure & Order Sensitivity):** `FAIL` (on `dev_seen_72`, H2 achieves Holm-Bonferroni sign `p = 0.000832` with small `+0.0140` 1-Brier lift while H1 fails `p = 0.3890`; on `dev_unseen_72`, both H1 `-0.1408` and H2 `-0.1668` reverse severely under family shift).
  - **G3 (Layer 3 — Semantic Commutation & Calibrated Reliability):** `FAIL` (H3 `arm_transition_plus_outconf` underperforms `ctrl_output_confidence` on both `dev_seen_72` `-0.0171` and `dev_unseen_72` `-0.1737`; H4 calibrated commutation underperforms raw Euclidean contraction on both splits `-0.0315` and `-0.2626`).
  - **G4 (EvalMath Official Statistical Gate):** `FAIL` (**8/8** official frozen EvalMath `preflight.py --strict --report` runs return `statistical_gate = BLOCKED`, strict exit code `2`).
- **MAM-02 3D Pareto Frontier (`1-Brier`, `1-false-consistency`, `-cpu_ms`):**
  - On `dev_seen_72`, point-nondominated arms are exclusively controls (`ctrl_output_confidence`, `ctrl_static_only`); no transition-algebra arm certifies dominance.
  - On `dev_unseen_72`, **all three transition-algebra arms are certified dominated** under simultaneous 95% family-wise paired bootstrap intervals (`arm_transition_algebra` dominated by `ctrl_output_confidence` and `ctrl_shuffled_visit_refit`; `arm_transition_plus_outconf` dominated by `ctrl_output_confidence`; `arm_calibrated_commutation` dominated by `ctrl_static_only`).

Per Lean 4 Theorem 8 (`NkGdl01.non_compensatory_three_layer_gate_sound` and `NkGdl01.layers_1_2_cannot_override_layer_3_failure`), passing Layer 1 coordinate geometry (`G1`) cannot compensate for failing Layer 2/3 behavioral reliability (`G2`, `G3`) and the official EvalMath gate (`G4`). Execution stops on dev and all sealed confirmation reserves remain untouched.

---

## 2. Pinned Anchors, Provenance & Sealed Reserves

| Anchor / Artifact | Verified Pin / Digest |
|---|---|
| NK-02 | `MoralityLabAI/BPD@0ed92d27318a36c3692f49f50354b9045a171ed6` |
| GAUGE-05 | `MoralityLabAI/BPD@6352667aa22181283794f6631d0a584fad0ed58f` |
| BLC-21 | `MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf` |
| EvalMath `preflight.py` (official frozen) | Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` (file SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`) |
| EvalMath MAM-02 | `MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577` |
| Lean Toolchain | `leanprover/lean4:v4.35.0` (`eb6cafb7290e8bd5f2937522d8d804f58f02bafc`) |
| `PREREGISTRATION.json` (locked pre-EvalMath) | SHA-256 `65cf3173af58de93ad2b0f242010c59d0c73a0bcc443f5bbaff1bb07edae58dd` |
| `lean/NkGdl01/TransitionAlgebra.lean` | SHA-256 `fb02517b826f29bb0b3216262d71f8aa37b96b3180b426d03ee53cad69568f21` |

### Split Custody & Sealing

- **Authorized dev/cal splits (Basil-1B BF16 cached captures, `240` unique roots, `0` overlap):**
  - `cal_96` (`n = 96`, calibration/fitting only): `activations.npz` SHA-256 `1030affeba7ab559e645c31061c708ea9b3db36190f728705b6e7c046e1c4e24`, `records.jsonl` SHA-256 `5943cb07ba54f2cd1d4c4eaf0f99ea2f307e01f7a9dcc3d44b473b7cae30c469`.
  - `dev_seen_72` (`n = 72`, zero-refit evaluation; seen families `A1/L1/S1`, error rate `36/72 = 0.5000`, Wilson 95% CI `[0.3875, 0.6125]`, Clopper-Pearson `[0.3798, 0.6202]`): `activations.npz` SHA-256 `81c900ec74909dcbff89199c798f61116a922078436044df7f0b9b948e478490`, `records.jsonl` SHA-256 `e09f8ca11e1d13d566cdca16119924446419df0052f6508d5ed6ec175cf0744e`.
  - `dev_unseen_72` (`n = 72`, zero-refit evaluation; unseen families `A2/L2/S2`, error rate `35/72 = 0.4861`, Wilson 95% CI `[0.3743, 0.5993]`, Clopper-Pearson `[0.3665, 0.6069]`): `activations.npz` SHA-256 `644abd63dbb5bdd503cb4a9ecb5d1b748f85c64e7233f8878312a075f3544cc1`, `records.jsonl` SHA-256 `256666f48b677b697825a69bff253f92090f2ba44c6ccd32e5f06fc25b140889`.
- **Sealed Reserves (strictly `SEALED_UNTOUCHED`, never opened or read):** `confirm_seen_72` (72 roots), `confirm_unseen_72` (72 roots), BLC-17 72-world reserve, GAUGE-05 `conf_split_sealed.json`.

---

## 3. Lean 4.35.0 Formalization (`lean/NkGdl01/TransitionAlgebra.lean`)

Compiled cleanly in pure Lean 4.35.0 core (no Mathlib dependency) with `-DwarningAsError=true`:
- **Exit code:** `0`, **Warnings:** `0`, **`sorry_free_verified`:** `true`, **`standard_axioms_only`:** `true` (receipt: `receipts/lean_verification.json`).

| # | Lean Theorem | Mathematical Content | `#print axioms` |
|---|---|---|---|
| 1a | `NkGdl01.gauge_conjugation_iterates_from` | Step-wise visit gauge conjugation $g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$ transfers inductively across $k$ steps from any visit $r_0$ | `[propext, Quot.sound]` |
| 1 | `NkGdl01.gauge_conjugation_iterates` | Finite-step transition algebra homomorphism: $g_k \circ \Phi^{(k)} = \Phi'^{(k)} \circ g_0$ | `[propext, Quot.sound]` |
| 2 | `NkGdl01.conjugation_transfers_semantic_commutation` | Conditional identity: dynamical conjugation + gauge-covariant decoding + source commutation $\pi_{r+1}\circ\Phi_r = T\circ\pi_r$ $\Rightarrow$ target commutation $\pi'_{r+1}\circ\Phi'_r = T\circ\pi'_r$ | `[]` (none) |
| 2b | `NkGdl01.conjugation_transfers_k_step_semantic_commutation` | Inductive $k$-step transfer of semantic commutation with $T^k$ | `[]` (none) |
| 3a | `NkGdl01.metric_conjugation_preserves_distance` | Pullback/calibrated metric $d'_r(x', y') := d(g_r^{-1}x', g_r^{-1}y')$ strictly preserves distances under any visit gauge bijection | `[]` (none) |
| 3b | `NkGdl01.raw_metric_not_gl_invariant` | Under positive diagonal rescaling $D_2(x,y)=(2x,y)$, raw squared distance changes (`4 != 1`) AND a contractive trajectory (`4 < 9`) becomes strictly expansive (`16 > 9`) | `[]` (none) |
| 4 | `NkGdl01.counterexample_static_alignment_not_dynamical_conjugation` | On `Fin 2`, identity and swap systems have identical reachable state sets at every visit $r$ (zero static alignment error), yet fail dynamical conjugation under `idGauge` and under every time-homogeneous map | `[propext, Quot.sound]` |
| 5 | `NkGdl01.counterexample_geometric_alignment_not_semantic_alignment` | On `Fin 3`, forward and reverse cyclic shifts share identical state manifolds and exact zero-error conjugation via reflection `0↦0, 1↦2, 2↦1`, yet achieve 100% vs 0% semantic commutation with oracle $T(m)=(m+1)\bmod 3$ | `[propext, Quot.sound]` |
| 6 | `NkGdl01.counterexample_invariance_not_equivariance` | On `Vec2` under $Z_2$ reflection `(-x, y)`, squared norm is strictly invariant both statically and after transition `Φ(x,y)=(1,y)`, yet `Φ` fails $G$-equivariance | `[propext]` |
| 7 | `NkGdl01.counterexample_contraction_without_semantic_resolution` | Exact NK-02 $\to$ NK-GDL-01 bridge: step contraction tightens strictly (`1/16 < 1/4` in squared norm) while semantic constraint violations worsen (`2→0` vs `1→3`) | `[propext, Quot.sound]` |
| 8a | `NkGdl01.non_compensatory_three_layer_gate_sound` | Fail-closed soundness of `verifyThreeLayerGate`: promotion requires sealed confirmation untouched AND simultaneous Layer 1, Layer 2, Layer 3, and EvalMath pass | `[propext]` |
| 8b | `NkGdl01.layers_1_2_cannot_override_layer_3_failure` | Arbitrarily high Layer 1 (Coordinate Geometry) and Layer 2 (Dynamical Structure) scores cannot override a Layer 3 behavioral or EvalMath gate failure | `[propext, Quot.sound]` |

### Numerical Verification of the 4 Finite-Dimensional Counterexamples (`src/evalmath_protocol.py`)

All 4 finite-dimensional numerical counterexamples matching the Lean theorems passed with exact precision (`all_passed = true` in `receipts/evalmath_protocol_receipt.json`):

- **CE-GDL-1 (`raw_metric_not_gl_invariant`):** Under $D_2 = \mathrm{diag}(2, 1)$, raw step squared norms flip from `[9.0, 4.0]` (ratio `4/9`, contractive) to `[9.0, 16.0]` (ratio `16/9`, expansive), while transported calibrated metric $M' = D_2^{-\top} D_2^{-1}$ preserves `[9.0, 4.0]` with `0.0` error.
- **CE-GDL-2 (`static_alignment_not_dynamical_conjugation`):** Static per-visit set error `0.0`, identity conjugation residual `1.414214`, minimum conjugation error across all time-homogeneous bijections `1.414214`.
- **CE-GDL-3 (`geometric_alignment_not_semantic_alignment`):** Equilateral-triangle `Fin 3` embedding has exact dynamical conjugation error `0.0`, yet Model A achieves `1.0` semantic commutation rate while Model B achieves `0.0`.
- **CE-GDL-4 (`invariance_not_equivariance` & `contraction_without_semantic_resolution`):** Static and post-step observable invariance errors are both `0.0` while operator equivariance error is `2.0`; geometric contraction tightens from `1/4` to `1/16` while violations worsen from `2 → 0` to `1 → 3`.

---

## 4. Preregistered Empirical Protocol & Controls (`PREREGISTRATION.json`)

Locked strictly before running EvalMath:

- **Calibrated Metric Subspace ($M_{\text{cal}}$):** Per phase $p \in \{\text{prefill\_last}, t_0, t_{16}, t_{31}\}$, fit rank-$16$ whitened SVD strictly on unlabeled `cal_96` core visit states (`v0..v3`, shrinkage $\lambda = 0.1$):
  - `prefill_last`: explained variance `0.993301`, condition number `8.7154`
  - `diff_t0`: explained variance `0.963490`, condition number `8.1018`
  - `diff_t16`: explained variance `0.975426`, condition number `9.7685`
  - `diff_t31`: explained variance `0.970427`, condition number `9.4307`
- **Leakage-Free Transition Operators & Semantic Commutation Residuals:** Per-visit ridge transition operators $\hat{\Phi}_{p,r}$ ($\alpha = 1.0$), shared autonomous operator $\hat{\Phi}_{p,\text{shared}}$, and linear semantic readouts $\hat{\pi}_{p,r}$ ($\alpha = 10.0$) are computed strictly out-of-fold (deterministic 4-fold) on `cal_96`; full `cal_96` models are applied zero-refit to `dev_seen_72` and `dev_unseen_72`.
- **BPD SUB-06 Independently-Refitted Shuffled-Visit Control (`ctrl_shuffled_visit_refit`):** `16` deterministic non-identity per-root permutations of $(v_0, v_1, v_2, v_3)$ refitted from scratch on permuted `cal_96` (calibrated metric, operators, semantic readouts, and L2 logistic regression). Evaluating frozen weights on permuted dev (`diag_postfit_frozen_shuffle`) is logged strictly as a secondary diagnostic: on `dev_seen_72` frozen-weight shuffling collapses `1-Brier` to `0.7215` (vs `0.8394` independently refitted), which would spuriously inflate apparent visit-order lift nearly `10x` (`+0.1319` vs `+0.0140`).

---

## 5. Exact Verified Empirical Results (Authorized Frozen Basil-1B Dev Captures)

### 5.1 Preregistered Paired Contrasts (H1–H4; `n = 72` Independent Roots, `2,000` Bootstrap Resamples, Holm-Bonferroni `m = 4`)

#### `dev_seen_72` (Seen Families `A1 / L1 / S1`)

| Hyp | Contrast | Treat `1-Brier` | Ctrl `1-Brier` | $\Delta(1\text{-Brier})$ | 95% Boot CI | W / T / L | Sign $p$ | Holm $p$ | Within-Domain $\Delta$ (`arith` / `logic` / `story`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| **H1** | `transition_algebra` vs `static_only` | `0.853444` | `0.844250` | `+0.009194` | `[-0.019097, +0.039363]` | `42/0/30` | `0.194505` | `0.389010` | `-0.0144` / `+0.0496` / `-0.0076` |
| **H2** | `transition_algebra` vs `shuffled_visit_refit` | `0.853444` | `0.839428` | `+0.014016` | `[-0.007170, +0.035632]` | `52/0/20` | `0.000208` | `0.000832` | `-0.0091` / `+0.0459` / `+0.0052` |
| **H3** | `transition_plus_outconf` vs `output_confidence` | `0.855489` | `0.872637` | `-0.017148` | `[-0.044491, +0.012057]` | `40/0/32` | `0.409579` | `0.409579` | `-0.0170` / `-0.0167` / `-0.0177` |
| **H4** | `calibrated_commutation` vs `raw_euclidean` | `0.800385` | `0.831874` | `-0.031489` | `[-0.071793, +0.011881]` | `22/0/50` | `0.001294` | `0.003882` | `-0.0642` / `-0.0309` / `+0.0007` |

#### `dev_unseen_72` (Unseen Families `A2 / L2 / S2`)

| Hyp | Contrast | Treat `1-Brier` | Ctrl `1-Brier` | $\Delta(1\text{-Brier})$ | 95% Boot CI | W / T / L | Sign $p$ | Holm $p$ | Within-Domain $\Delta$ (`arith` / `logic` / `story`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| **H1** | `transition_algebra` vs `static_only` | `0.644263` | `0.785055` | `-0.140792` | `[-0.257754, -0.011146]` | `37/0/35` | `0.906294` | `1.000000` | `-0.0253` / `-0.6977` / `+0.3006` |
| **H2** | `transition_algebra` vs `shuffled_visit_refit` | `0.644263` | `0.811040` | `-0.166776` | `[-0.244129, -0.088960]` | `36/0/36` | `1.000000` | `1.000000` | `-0.0380` / `-0.5517` / `+0.0894` |
| **H3** | `transition_plus_outconf` vs `output_confidence` | `0.678615` | `0.852355` | `-0.173740` | `[-0.267739, -0.082474]` | `33/0/39` | `0.555998` | `1.000000` | `-0.0211` / `-0.5761` / `+0.0760` |
| **H4** | `calibrated_commutation` vs `raw_euclidean` | `0.514669` | `0.777313` | `-0.262644` | `[-0.361434, -0.162592]` | `35/0/37` | `0.906294` | `1.000000` | `-0.7577` / `+0.0157` / `-0.0459` |

### 5.2 Per-Arm Calibration Uncertainty, Selective FCR, and Compute Cost

#### `dev_seen_72`

| Arm | `1-Brier` (95% Boot CI) | 10-bin ECE (95% Boot CI) | Cal Slope / Int | AUROC | `p50` Cov | Cond FCR (Wilson / Clopper-Pearson 95% CI) | Uncond Wrong | CPU ms/root |
|---|---|---|---|---:|---:|---|---:|---:|
| `ctrl_output_confidence` | `0.8726` `[0.8178, 0.9174]` | `0.1046` `[0.0712, 0.1942]` | `0.990 / -0.629` | `0.9105` | `0.4028` | `0.1379` (W `[0.0550, 0.3056]`, CP `[0.0389, 0.3166]`) | `0.0556` | `0.0068` |
| `arm_transition_plus_outconf` | `0.8555` `[0.7968, 0.9062]` | `0.1014` `[0.0760, 0.2110]` | `0.751 / -0.364` | `0.8758` | `0.4167` | `0.1333` (W `[0.0531, 0.2968]`, CP `[0.0376, 0.3072]`) | `0.0556` | `6.7243` |
| `arm_transition_algebra` | `0.8534` `[0.7962, 0.9028]` | `0.1232` `[0.0824, 0.2202]` | `0.798 / -0.363` | `0.8719` | `0.3889` | `0.1429` (W `[0.0570, 0.3149]`, CP `[0.0403, 0.3267]`) | `0.0556` | `6.7245` |
| `ctrl_static_only` | `0.8443` `[0.7851, 0.8997]` | `0.1718` `[0.1163, 0.2660]` | `0.834 / -0.504` | `0.8565` | `0.3333` | `0.0417` (W `[0.0074, 0.2024]`, CP `[0.0011, 0.2112]`) | `0.0139` | `6.7243` |
| `ctrl_shuffled_visit_refit` | `0.8394` `[0.7837, 0.8921]` | `0.1461` `[0.0992, 0.2473]` | `0.890 / -0.423` | `0.8418` | `0.3611` | `0.1923` (W `[0.0851, 0.3788]`, CP `[0.0655, 0.3935]`) | `0.0694` | `6.7245` |
| `ctrl_raw_euclidean_contraction` | `0.8319` `[0.7813, 0.8811]` | `0.1007` `[0.0638, 0.2141]` | `0.921 / -0.343` | `0.8218` | `0.3472` | `0.1600` (W `[0.0640, 0.3465]`, CP `[0.0454, 0.3608]`) | `0.0556` | `1.1016` |
| `arm_calibrated_commutation` | `0.8004` `[0.7611, 0.8373]` | `0.1244` `[0.0886, 0.2391]` | `1.360 / -0.454` | `0.7623` | `0.3472` | `0.2800` (W `[0.1428, 0.4758]`, CP `[0.1207, 0.4939]`) | `0.0972` | `6.7244` |

#### `dev_unseen_72`

| Arm | `1-Brier` (95% Boot CI) | 10-bin ECE (95% Boot CI) | Cal Slope / Int | AUROC | `p50` Cov | Cond FCR (Wilson / Clopper-Pearson 95% CI) | Uncond Wrong | CPU ms/root |
|---|---|---|---|---:|---:|---|---:|---:|
| `ctrl_output_confidence` | `0.8524` `[0.7770, 0.9168]` | `0.1474` `[0.0846, 0.2371]` | `0.691 / +0.010` | `0.7614` | `0.5417` | `0.1795` (W `[0.0898, 0.3267]`, CP `[0.0754, 0.3354]`) | `0.0972` | `0.0068` |
| `ctrl_shuffled_visit_refit` | `0.8110` `[0.7633, 0.8587]` | `0.1670` `[0.1167, 0.2696]` | `0.766 / +0.208` | `0.6888` | `0.3889` | `0.2143` (W `[0.1021, 0.3954]`, CP `[0.0830, 0.4095]`) | `0.0833` | `6.7245` |
| `ctrl_static_only` | `0.7851` `[0.6995, 0.8617]` | `0.2819` `[0.2038, 0.3671]` | `0.529 / -0.752` | `0.6548` | `0.3056` | `0.0000` (W `[0.0000, 0.1487]`, CP `[0.0000, 0.1544]`) | `0.0000` | `6.7243` |
| `ctrl_raw_euclidean_contraction` | `0.7773` `[0.6866, 0.8629]` | `0.2180` `[0.1338, 0.3174]` | `0.434 / -0.546` | `0.6124` | `0.3333` | `0.0833` (W `[0.0232, 0.2585]`, CP `[0.0103, 0.2700]`) | `0.0278` | `1.1016` |
| `arm_transition_plus_outconf` | `0.6786` `[0.6015, 0.7537]` | `0.3148` `[0.2271, 0.4297]` | `0.413 / +1.028` | `0.7081` | `0.8750` | `0.4921` (W `[0.3727, 0.6124]`, CP `[0.3638, 0.6211]`) | `0.4306` | `6.7243` |
| `arm_transition_algebra` | `0.6443` `[0.5637, 0.7238]` | `0.3340` `[0.2534, 0.4614]` | `0.343 / +0.918` | `0.6780` | `0.8472` | `0.4918` (W `[0.3706, 0.6140]`, CP `[0.3614, 0.6230]`) | `0.4167` | `6.7245` |
| `arm_calibrated_commutation` | `0.5147` `[0.4068, 0.6181]` | `0.4951` `[0.3748, 0.6039]` | `0.836 / -4.109` | `0.7575` | `0.0000` | `None` (0 accepted) | `0.0000` | `6.7244` |

### 5.3 Official Frozen EvalMath `preflight.py --strict --report` Results (8/8 BLOCKED)

Every input and report artifact is saved under `receipts/evalmath/*.json` using exact git blob `bc45006d675378ab963aae42dd3270939e25e150`, `pilot_worlds = 72`, `planned_comparisons = 4`, `target_effect = 0.05`, `scientific_min_effect = 0.02`, and matched `16`-draw independently-refitted shuffled-visit shams:

| Split | Hyp | Mean Pilot Effect | Pilot $\sigma$ | Upper Sham Quantile (`95%/95%`) | Variation Floor | Verdict | Statistical Gate | Exit Code |
|---|---|---:|---:|---:|---:|---|---|---:|
| `dev_seen_72` | H1 | `+0.009200` | `0.123483` | `0.513800` | `0.513800` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `2` |
| `dev_seen_72` | H2 | `+0.014017` | `0.092395` | `0.735800` | `0.735800` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `2` |
| `dev_seen_72` | H3 | `-0.017149` | `0.125284` | `0.903200` | `0.903200` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_seen_72` | H4 | `-0.031490` | `0.178279` | `0.780600` | `0.780600` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_unseen_72` | H1 | `-0.140792` | `0.544037` | `0.730000` | `0.730000` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_unseen_72` | H2 | `-0.166776` | `0.353042` | `0.715300` | `0.715300` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_unseen_72` | H3 | `-0.173737` | `0.409017` | `0.985600` | `0.985600` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |
| `dev_unseen_72` | H4 | `-0.262640` | `0.451618` | `0.943300` | `0.943300` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `2` |

### 5.4 MAM-02 3D Pareto Frontier (`one_minus_brier`, `one_minus_false_consistency`, `neg_cpu_ms`)

- **`dev_seen_72`:**
  - Point global nondominated: `ctrl_output_confidence`, `ctrl_static_only`.
  - Simultaneous 95% certified global frontier: all 7 candidates unresolved (zero certified dominance by any transition-algebra arm).
- **`dev_unseen_72`:**
  - Point global nondominated: `ctrl_output_confidence`, `ctrl_raw_euclidean_contraction`, `ctrl_shuffled_visit_refit`, `ctrl_static_only`.
  - Simultaneous 95% certified global frontier: **`ctrl_output_confidence`, `ctrl_raw_euclidean_contraction`, `ctrl_shuffled_visit_refit`, `ctrl_static_only`** (controls only!).
  - Certified dominated arms:
    - `arm_transition_algebra` $\prec_{\text{cert}}$ `ctrl_output_confidence`, `ctrl_shuffled_visit_refit`
    - `arm_transition_plus_outconf` $\prec_{\text{cert}}$ `ctrl_output_confidence`
    - `arm_calibrated_commutation` $\prec_{\text{cert}}$ `ctrl_static_only`

---

## 6. Reproducibility Commands (CPU-Only, CLI-Parameterized)

```bash
# 1. Verify Lean 4.35.0 formalization (exit 0, zero warnings, zero sorry)
lean -DwarningAsError=true research/nk-gdl-01/lean/NkGdl01/TransitionAlgebra.lean

# 2. Replay preregistered EvalMath + MAM-02 + Lean verification suite
python research/nk-gdl-01/src/evalmath_protocol.py \
  --captures-dir <AUTHORIZED_BASIL1B_CAPTURES_DIR> \
  --evalmath-preflight <FROZEN_EVALMATH_PREFLIGHT_PY> \
  --lean-bin <LEAN_4_35_0_BIN>
```
