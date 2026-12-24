# GAUGE-WHIR-02 Statement-Interface Specification (Learned-Model Metric & Uncertainty Extension)

**Issued by:** `BPD–PKNT-GAUGE-03` (`research/bpd-pknt-gauge-03`)
**Direct Predecessor:** `GAUGE-WHIR-01` (`MoralityLabAI/BPD@b3a2e8bacec7ade36e205012206180fdef679534`, `gauge-whir-01/statement-contract/v1`)
**Theory Predecessor:** `BPD–PKNT-GAUGE-02` (`MoralityLabAI/BPD@0c948208545f6224abb8d35f57463b6675ba2a61`, `GAUGE_WHIR_01_INTERFACE.md`)
**Status:** Formal public-statement, witness, and arithmetization specification **ONLY**. This document makes **zero** end-to-end Rust/WHIR-02 proving, proof-size, or verifier-latency claims.
**Zero-Knowledge Status:** Preserves `GAUGE-WHIR-01`'s transparent (`zero_knowledge: false`) contract unless an independent hiding WHIR backend is separately qualified.

---

## 1. What GAUGE-WHIR-02 Adds Over GAUGE-WHIR-01

`GAUGE-WHIR-01` (`b3a2e8ba`) proved `p3-whir` + `p3-blake3` + `p3-goldilocks` + Haböck LogUp + 5 multilinear sumchecks over Goldilocks ($\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$, 100-bit `JohnsonBound` security) for exact and approximate tied-parameter gauge equivalence.
`GAUGE-WHIR-02` extends `gauge-whir-01/statement-contract/v1` to **`gauge-whir-02/statement-contract/v1`** so a transparent WHIR verifier can check **learned-model intrinsic observability certificates** with:
1. **Hash-bound readout-blind calibration split provenance** (`calibration_split_blake3`, `calibration_n_independent_roots`, zero label/readout hashes in the calibration envelope),
2. **Visit-indexed contravariant state-metric bundles** ($\Sigma_t$ for $t = 0..T-1$, supporting exact supported-subspace factorization $\Sigma_t = E_t \Lambda_t E_t^\top$, full-rank SPD, and covariant regularization $(1-\alpha)\Sigma_t + \alpha \mathcal{C}_t$, while making ad hoc Euclidean ridge $\Sigma_t + \epsilon I$ and Moore–Penrose $\Sigma_t^+$ unsatisfiable),
3. **Inversion-free contravariant output-space and Schur-complement dark-fiber gadgets** ($S_{t,k} = \mathcal{O}_{t,k} \Sigma_t \mathcal{O}_{t,k}^\top$ and $S_{t,k}^{\text{dark}} = \mathcal{O}_{t,k}^{\text{delayed}} \Sigma_{t \mid C_t} (\mathcal{O}_{t,k}^{\text{delayed}})^\top$), eliminating $d \times d$ covariance inversion inside the arithmetic circuit,
4. **Explicit finite-sample calibration CI + nonlinear enclosure + unsupported-subspace leakage bounds** producing a strict tri-state verdict (`ACCEPTED_*`, `UNKNOWN_*`, `REJECTED_*`) that refuses to coerce `UNKNOWN` into acceptance.

---

## 2. Extended Public Statement (`GaugeWhir02PublicStatement`)

Every field is serialized in canonical UTF-8 JSON (no BOM, sorted keys) and absorbed into `GAUGE-WHIR-01`'s BLAKE3 `DomainSeparator` under domain tag `"BPD-PKNT-GAUGE-03/GAUGE-WHIR-02/V1"` BEFORE any polynomial commitment or Fiat–Shamir challenge:

```json
{
  "schema_version": "gauge-whir-02/statement-contract/v1",
  "extends_contract": "gauge-whir-01/statement-contract/v1",
  "zero_knowledge": false,
  "fixture_id": "string",
  "mode": "exact_supported_subspace | strict_calibrated_full | covariant_regularized",
  "circuit_family": "recurrent_tanh_rnn_v1 | recurrent_gru_v1 | pknt3_attention_v1 | mature_looped_receipt_v1",
  "state_subgroup": "gl | orthogonal | signed_perm",
  "horizon_T": 6,
  "cut_visit": 3,
  "circuit_1_blake3": "64-hex BLAKE3 digest",
  "circuit_2_blake3": "64-hex BLAKE3 digest",
  "calibration_provenance": {
    "calibration_split_blake3": "64-hex BLAKE3 digest of readout-blind input split ONLY",
    "eval_split_blake3": "64-hex BLAKE3 digest (must differ from calibration_split_blake3)",
    "calibration_n_independent_roots": 128,
    "readout_blind_attested": true,
    "metric_source_enum": "TASK_COVARIANCE_CONTRAVARIANT | REACHABILITY_CONTRAVARIANT | COVARIANT_BLEND_SIGMA_CTRL | INPUT_ANCHORED"
  },
  "visit_metric_bundle_blake3": {
    "sigma_1_blake3": "64-hex BLAKE3 digest of visit-indexed Sigma_1[t]",
    "sigma_2_blake3": "64-hex BLAKE3 digest of visit-indexed Sigma_2[t]",
    "regularization_alpha_q": "rational string in [0, 1); 0 for unregularized"
  },
  "uncertainty_envelope": {
    "cal_ci_radius_q": "rational string >= 0 (Weyl / bootstrap finite-sample spectral radius)",
    "nonlinear_rem_over_rho_q": "rational string >= 0 (multi-visit R_k(rho)/rho)",
    "unsupported_leakage_q": "rational string >= 0 (energy outside im(Sigma_t))",
    "leakage_tol_q": "rational string >= 0",
    "obs_threshold_q": "rational string >= 0",
    "decision_margin_q": "rational string >= 0",
    "readout_err_total_q": "rational string >= 0"
  },
  "fixed_point_scale_denom": "u64 exact common denominator (Goldilocks anti-wraparound <= 2^24)",
  "metadata_blake3": "64-hex BLAKE3 digest"
}
```

---

## 3. Degree-$\le 3$ Arithmetization Gadgets (Plug-In to `p3-whir` + LogUp)

All new gadgets preserve `GAUGE-WHIR-01`'s exact Goldilocks R1CS + Haböck LogUp + multilinear sumcheck architecture:

1. **Contravariant Visit-Metric Transport (Zero Inversion!):**
   - For each visit $t$: auxiliary matrix $Z_t = G_t \Sigma_{1,t}$, then check $Z_t G_t^\top = \Sigma_{2,t}$ (all degree-2 R1CS constraints).
   - **Prohibition of ad hoc Euclidean ridge:** If `regularization_alpha_q > 0`, prover MUST commit to an independently justified contravariant reachability tensor $\mathcal{C}_{1,t}, \mathcal{C}_{2,t}$ satisfying $G_t \mathcal{C}_{1,t} G_t^\top = \mathcal{C}_{2,t}$ AND $\Sigma_{i,t}^{\text{reg}} = (1-\alpha)\Sigma_{i,t} + \alpha \mathcal{C}_{i,t}$. Any attempt to pass $\Sigma_{2,t} = G_t \Sigma_{1,t} G_t^\top + \epsilon I_d$ fails $Z_t G_t^\top = \Sigma_{2,t}$ immediately!
2. **Exact Supported-Subspace PSD Factorization Witness ($\Sigma_{1,t} = E_t \Lambda_t E_t^\top$):**
   - Prover supplies factor $E_t \in \mathbb{F}_p^{d \times r}$ ($r = \text{supported rank}$) and strictly positive diagonal $\Lambda_t = \mathrm{diag}(\lambda_1, \dots, \lambda_r)$ with LogUp range proofs $\lambda_j \in [\lambda_{\min}, 2^{32})$ ($\lambda_{\min} > 0$).
   - Auxiliary $U_t = E_t \Lambda_t$, then $U_t E_t^\top = \Sigma_{1,t}$ proves $\Sigma_{1,t} \succeq 0$ of exact supported rank $r$ WITHOUT requiring full rank $r = d$ and WITHOUT using the non-covariant Moore–Penrose pseudoinverse!
3. **Schur-Complement Dark-Fiber Covariance Gadget:**
   - Given visible readout Jacobian $C_t \in \mathbb{F}_p^{d_y \times d}$ ($d_y = 1$ for scalar visible bit):
     - Witness $V_t = C_t \Sigma_{1,t} C_t^\top$ ($d_y \times d_y$) and inverse $V_t^{-1}$ with $V_t V_t^{-1} = I_{d_y}$ (for $d_y = 1$, a **single scalar reciprocal**!).
     - Witness $K_t = \Sigma_{1,t} C_t^\top V_t^{-1}$, then $\Sigma_{1,t \mid C_t} = \Sigma_{1,t} - K_t C_t \Sigma_{1,t}$.
     - Enforce exact dark-fiber annihilation $C_t \Sigma_{1,t \mid C_t} = 0$ and output-space dark Gramian $S_{1,t,k}^{\text{dark}} = \mathcal{O}_{1,t,k}^{\text{del}} \Sigma_{1,t \mid C_t} (\mathcal{O}_{1,t,k}^{\text{del}})^\top = S_{2,t,k}^{\text{dark}}$.
4. **Combined Uncertainty & Tri-State Fail-Closed Gate:**
   - LogUp range checks verify:
     - `unsupported_leakage_q <= leakage_tol_q` (else **`UNKNOWN_UNSUPPORTED_SUBSPACE`**),
     - `sqrt_lam_lo_q - nonlinear_rem_over_rho_q > obs_threshold_q` (else **`UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS`**),
     - `decision_margin_q - readout_err_total_q > 0` (else **`UNKNOWN_MARGIN_UNRESOLVED`**).
   - Missing calibration metric tensor (e.g., scalar-only mature receipts) MUST return **`UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR`** before proving begins.

---

## 4. Three-Layer Trust Boundary (Preserved From GAUGE-WHIR-01)

- **Layer 1 (Cryptographic Commitment & Sumcheck — `GAUGE-WHIR-02` Rust engine, future work):** Binds witnesses, verifies degree-2/3 R1CS + LogUp range checks over Goldilocks via `p3-whir`. Does NOT prove real-valued training provenance or calibration split sealing outside the public digest.
- **Layer 2 (Semantic & Anti-Wraparound Checks — Reference CPU Verifier):** Enforces Goldilocks overflow bounds, disjoint `calibration_split_blake3 != eval_split_blake3`, non-circular `metric_source_enum`, and tri-state `UNKNOWN` preservation.
- **Layer 3 (Empirical Statistical Validity — `BPD–PKNT-GAUGE-03`):** Quantifies root/seed-level calibration coverage, predictive validity for exact state tracking, and exact shifted-horizon breakdown boundaries.

See [`gauge_whir_02_statement_spec.json`](gauge_whir_02_statement_spec.json) for the machine-readable schema and all 15 mandatory negative/unknown test vectors.
