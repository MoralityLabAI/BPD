# NK-COHOMOLOGY-02 Verdict

- **Experiment ID:** `NK-COHOMOLOGY-02-EMPIRICAL-P1-P5-AND-COVERAGE-SPEC`
- **Overall Verdict:** `HOLD_DEV_BLOCKED_COVERAGE_SPEC_VALIDATED`
- **Confirmation Authorized:** `false` (`0/32` `EvalMath preflight.py --strict --report` READY; `32/32` `BLOCKED`)
- **Confirmation Splits Opened:** `false` (`6/6` sealed reserves untouched)
- **Production Safety Claim:** `false`
- **Synthetic Wholesale Transfer Claimed:** `false`
- **Compute Envelope:** `0.0 MiB` discrete GPU VRAM, `0` new training, `0` paid compute (CPU-only read-only audit on authorized cached NPU/BF16 dev traces)
- **Pinned Anchors:**
  - `NK-COHOMOLOGY-01` `PREDICTIONS.md`: [`7bd48bdcb2b7ac72e173397463c00539a191b477`](https://github.com/MoralityLabAI/BPD/blob/7bd48bdcb2b7ac72e173397463c00539a191b477/research/nk-cohomology-01/PREDICTIONS.md)
  - `NK-GDL-02` `VERDICT.md`: [`0dc455be74a8a232a8225463a12544913caee9eb`](https://github.com/MoralityLabAI/BPD/blob/0dc455be74a8a232a8225463a12544913caee9eb/research/nk-gdl-02/VERDICT.md)
  - `EvalMath preflight.py` exact LF Git blob SHA-1: `bc45006d675378ab963aae42dd3270939e25e150`

---

## Non-Compensatory Prediction Scorecard (`P1–P5`)

| Prediction | Algebraic / Structural Component | Empirical Behavioral / Predictive Component | Verdict |
| :--- | :--- | :--- | :--- |
| **`P1` (Topological Necessity of Cycles $\beta_1 \ge 1$)** | **PASS (`8/8` cohorts):** Single-chain `max ||omega_harm|| <= 1.22e-15`; naive cochain `max ||omega_harm|| <= 1.28e-14`; genuine intertwining 1-cochain strictly non-zero on all cyclic prisms/ladders | **PARTIAL (`2/8` CI+ gains):** Significant positive `Delta AUROC` (prism harm − single-chain raw) on **`Nanbeige P_4 x C_4` (`+0.278`, `95% CI [+0.021, +0.511]`)** and **`Basil dev_unseen` (`+0.259`, `[+0.142, +0.377]`)**; null/negative on `Dory`, `Huginn`, `Nanbeige P_2 x C_4` (`-0.324` to `0.000`) | **PARTIAL — STRUCTURAL PASS, ARCHITECTURE-DEPENDENT GAIN** |
| **`P2` (Hodge Gauge-Drift Separation)** | **PASS (`8/8` cohorts):** Under `9x` observer-calibration shift, `eta_obs` collapses from `0.13–0.38` to `1.8e-7–2.5e-4` while `||omega_harm||_{W_1}` changes by **`<= 3.60e-15`** | **MECHANISTICALLY CONDITIONAL:** Positive `Delta AUROC` (`harm − raw`) appears **specifically on models with large native inter-visit scale drift**: `Basil dev_unseen` (`7.38x` contraction: **`+0.239`, `[+0.114, +0.373]`**) and `Nanbeige P_4 x C_4` (`21.59x` inter-loop reset: **`+0.227`**); near-zero on constant-norm loops (`Dory` `1.07–1.10x`, `Huginn` `1.0001x`) | **PARTIAL — EXACT INVARIANCE + SCALE-DRIFT SPECIFIC GAIN** |
| **`P3` (Bianchi Boundary Identity & Wall Curvature Localization)** | **PASS (`6/6` quad cohorts):** `max |d_2(omega)| <= 4.44e-16` and `min rho_Bianchi >= 1.000` on every transition slice | **PARTIAL (`3/6` holonomy) / FALSIFIED ON BEHAVIORAL `Nanbeige`:** Holonomy `RESOLVE > STABLE_OK` holds on `3/6` (`Nanbeige P_4 x C_4`, `Huginn seen/unseen`), but on `Nanbeige`'s symbolic behavioral `p1 -> p2` splits, **`BEHAV_PERSIST_ERROR` (`1.129`) > `BEHAV_RESOLVE` (`0.888`)** due to real non-flat latent 2-cells (`0.30–0.93`) | **PARTIAL — EXACT BIANCHI, FALSIFIED CLEAN SYNTHETIC SEPARATION** |
| **`P4` (Anchored Observability & Head-to-Head Controls)** | **PASS (`8/8` cohorts):** Anchored gluing well-conditioned (`sigma_min(L_anc) = 0.184–0.285`); anchoring improves `Basil dev_seen` by **`+0.0441`** (`[+0.0128, +0.0744]`, `p = 0.0013`) | **`EvalMath` BLOCKED (`0/32` READY):** Zero contrasts clear the frozen `EvalMath` gate. Positive frontier niches exist (`Nanbeige P_4 x C_4` `cohom+outconf`: `AUROC 0.966`, `+0.0061` `1 - Brier`, `37/48` wins, `p = 0.00022`; `Huginn`: `AUROC 0.828/0.688`, `0.0%` FCR where `outconf` fails), but unguarded OOD arms collapse (`Basil unseen`, `Dory unseen`) and linear dark-fiber clearance leaves `87.5%–100%` residual mirage rate | **HOLD / BLOCKED — NOT A STANDALONE UNIVERSAL PREDICTOR** |
| **`P5` (Partial-Support `X_supp` vs. Forced-Total Imputation)** | **PASS (`8/8` cohorts):** `0.0` sentinel drift on `X_supp` across all 8 cohorts vs. **`+6.06` to `+14.28`** forced-total harmonic-norm explosions (`0 -> 10` sentinel) | **STRONG EMPIRICAL VALIDATION:** Gate `G1` (`beta_1(X_supp) >= 1`) catches **`100%` of catastrophic OOD collapses fail-closed**: `Basil dev_unseen` (`72/72`: `71 UNDECIDABLE_ACYCLIC + 1 ABSTAIN`) and `Dory N4` (`16/16 ABSTAIN`) | **PASS — CORE OF `COHOM-COV-SPEC/v1`** |

---

## Decision & Next Action

1. **Keep all `6/6` confirmation reserves sealed** (`confirm_seen_72`, `confirm_unseen_72`, `blc17_72_world_reserve`, `gauge05_conf_split_sealed`, `nk03_confirm_24`, `nb_ebr_pt_01_sealed_confirm_64`).
2. **Adopt [`COVERAGE_SPEC.md`](COVERAGE_SPEC.md) (`COHOM-COV-SPEC/v1`)** as BPD's principled 5-gate (`G0` + `G1–G4`) applicability and abstention contract for local recurrent observers — replacing universal interpretability claims with auditable coverage boundaries.
3. **Retire rank-1 linear standalone cohomological probes** as primary error classifiers on these roots; if pursued further, target **(a)** `n_fit >= 48` / `n_eval >= 59` fresh independent roots on `Huginn`-like miscalibrated-confidence regimes where `EvalMath` specifically returned `ADD_FRESH_ROOTS`, and **(b)** higher-rank / nonlinear dark-fiber audits to shrink the `G4` `COMMON_ERROR_MIRAGE` gap.
