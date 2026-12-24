# Narrow WHIR Measurement & Split-Disjointness Contract (BPD-GAUGE-05 Addendum)

**Issued by:** `BPD-GAUGE-05` (`research/bpd-gauge-05`)
**Preserved Predecessors (all untouched):**
- `GAUGE-WHIR-03` (`MoralityLabAI/BPD@6bcbaba8ce96c5852445cabaa4843ff35c3aefe4`, `review/gauge-whir-03`, two-phase `p3-whir` + LogUp Rust engine, `gauge-whir-03/provenance/v1`, `zero_knowledge = false`)
- `BPD-GAUGE-04` (`MoralityLabAI/BPD@4706a6e57e8bef353cf41fb02ef2292728d91039`, `research/bpd-gauge-04`, `gauge-whir-03/measurement-contract/v1`)
- `EvalMath MAM-01` (`MoralityLabAI/EvalMath@98008b65123f2632f3979849d2bc36db05352c18`, `docs/multivariate_assurance_maxima.md`)

**Scope & Non-Claim:** Narrow measurement-contract specification and independent CPU reference verifier **ONLY**. Preserves `GAUGE-WHIR-03` untouched and makes **zero** new Rust/WHIR proving, proof-size, or cryptographic verifier-latency claims. `zero_knowledge: false`.

---

## 1. Narrow Justification: What GAUGE-05 Justifies Exporting to WHIR (and What It Does Not)

Consistent with `GAUGE-WHIR-03`'s `FourPillarAssessment` and `MAM-01`'s non-compensatory assurance floors, this contract exports **strictly** the verifiable structural & custody claims backed by GAUGE-05, while explicitly keeping empirical reliability external and non-coercible:

| Verifiable Clause | What the Contract Establishes | Closed Gap / Proven Mechanism |
|---|---|---|
| **1. Independently Evidenced Split Disjointness** | Proves **example-level** disjointness (`0` prompt overlap) across `{gauge04_archive, gauge05_cal, gauge05_dev, gauge05_conf}` (`408` unique items), NOT merely `file_hash(cal) != file_hash(eval)`. | **Closes `GAUGE-WHIR-03` §5.1:** canonical sorted BLAKE3 item-digest partition witness (`h_0 < h_1 < ... < h_{M-1}`) + per-partition set-root digests (`Lean: strictlySorted_cross_partition_disjoint`). |
| **2. Calibration Parity & Native-Schedule Binding** | Binds `rope_inv_freq_max_abs_err < 1e-6`, `batched_vs_unpadded_top1_match_rate == 1.0`, `native_layers = 22`, `native_loops = 2`, `steering_or_weight_edits = false`, and `exact_same_checkpoint_bf16_q4_parity_available = false`. | Prevents silent collector corruption (such as `transformers>=5` meta-init uninitialized RoPE `inv_freq`) from being masked by algebraic invariance. |
| **3. Explicit `UNKNOWN` & `HOLD` Non-Coercion** | Binds every item-level `UNKNOWN_*` case (trajectory out of support, cross-loop disagreement, margin below cal floor, enclosure ceiling exceeded) AND every checkpoint-level `HOLD` reliability verdict (`MAM-01`). | **Proved in Lean (`verifyNarrowWhirContract_sound`, `geom_invariance_cannot_override_reliability_failure`):** Layer-1 $\mathrm{GL}_{3072}$ invariance can NEVER coerce `UNKNOWN` or `HOLD` into `ACCEPT_PROMOTED`. |
| **4. Uncollapsed Risk & Interval Binding** | Requires both unconditional false-accept rate (`k/n` + CP95) AND conditional selective risk given acceptance (`k/m` + CP95) whenever reporting selective acceptance at coverage `m/n`. | **Proved in Lean (`conditional_risk_strictly_exceeds_unconditional_fa`):** prevents low-coverage unconditional `k/n` from disguising wide conditional risk `k/m`. |

**Explicitly NOT Certified by WHIR:** Semantic correctness, out-of-distribution generalization, or empirical reliability lift over output confidence (`behavioral_relevance_status = "EXTERNAL_EMPIRICAL_ASSUMPTION_NOT_CERTIFIED_BY_PROOF"`).

---

## 2. Verification Vectors & Schema

See [`whir_narrow_reliability_contract.json`](whir_narrow_reliability_contract.json) and [`whir_narrow_vectors.py`](whir_narrow_vectors.py) (16 mandatory positive, `UNKNOWN`, `HOLD`, and fail-closed `REJECT` vectors).
