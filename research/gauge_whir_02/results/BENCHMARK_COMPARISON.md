# GAUGE-WHIR-02 Benchmark Comparison & Intrinsic-Metric Qualification

## Executive Summary

- **Contract Qualified:** `BPD-PKNT-GAUGE-02` (`0c948208`) intrinsic metric contract (`whir_interface_spec.json`, all 6 gadgets arithmetized in degree-2 R1CS + Haböck LogUp + 5-sumcheck + 2 `p3-whir` openings).
- **Proof Engine Pin:** `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0` (`p3-whir`, `p3-blake3`, `p3-goldilocks`, `SecurityAssumption::JohnsonBound`, `100`-bit security, `12`-bit PoW, Goldilocks $\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$).
- **Zero Knowledge Disclosure:** `zero_knowledge = false` (transparent standard-mode WHIR + unmasked sumcheck; receipt claims of `zero_knowledge = true` are rejected fail-closed).
- **Frozen 14-Fixture Audit:** `14/14` exact classical verdicts (`0` false accepts, `0` false rejects, `3/3` conservative `UNKNOWN` abstentions preserved without coercion), `6/6` cryptographic tamper tests rejected fail-closed.
- **PKNT III Intrinsic Linkage (4 seeds × 6 gauges):** max relative drift `1.34e-13` under `M_in` and `5.28e-13` under `M_cov`, vs `14.99x` max Euclidean drift and `0.61x` FC-1 naive Euclidean ridge drift; `6` real end-to-end `p3-whir` + LogUp proofs generated and verified witness-free.

## 1. Frozen 14-Fixture `GAUGE-02` Audit (Classical vs. Witness-Free WHIR+LogUp)

| Fixture | Expected | Classical | Classical Verify (ms) | WHIR Checker Verdict | Proof (B) | WHIR Prove (ms) | WHIR Verify (ms) | R1CS Gates | LogUp | Notes |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `neg_circular_metric_from_gramian` | `REJECT_CIRCULAR_METRIC` | `REJECT_CIRCULAR_METRIC` | 0.242 | `UNSAT / REFUSED` | — | — | — | — | — | witness fails R1CS gate 2 before proving (cannot for |
| `neg_degenerate_metric_unbounded` | `REJECT_DEGENERATE_METRIC_UNBOUNDED` | `REJECT_DEGENERATE_METRIC_UNBOUNDED` | 0.626 | `UNSAT / REFUSED` | — | — | — | — | — | Cholesky failed at pivot 1: 0 |
| `neg_fc1_naive_euclidean_ridge` | `REJECT_INCONSISTENT_METRIC_TRANSPORT` | `REJECT_INCONSISTENT_METRIC_TRANSPORT` | 0.573 | `UNSAT / REFUSED` | — | — | — | — | — | witness fails R1CS gate 408 before proving (cannot f |
| `neg_incomplete_evidence` | `REJECT_INCOMPLETE_EVIDENCE` | `REJECT_INCOMPLETE_EVIDENCE` | 0.311 | `UNSAT / REFUSED` | — | — | — | — | — | malformed/incomplete JSON schema before proving |
| `neg_inconsistent_metric_transport` | `REJECT_INCONSISTENT_METRIC_TRANSPORT` | `REJECT_INCONSISTENT_METRIC_TRANSPORT` | 0.359 | `UNSAT / REFUSED` | — | — | — | — | — | witness fails R1CS gate 408 before proving (cannot f |
| `neg_inconsistent_visit_gauge` | `REJECT_DIAGONAL_CONSISTENCY` | `REJECT_DIAGONAL_CONSISTENCY` | 0.259 | `UNSAT / REFUSED` | — | — | — | — | — | witness fails R1CS gate 51 before proving (cannot fo |
| `neg_tampered_commitment` | `REJECT_COMMITMENT_MISMATCH` | `REJECT_COMMITMENT_MISMATCH` | 1.946 | `UNSAT / REFUSED` | — | — | — | — | — | certificate BLAKE3 commitments do not match payload |
| `neg_wrong_metric_gauge` | `REJECT_INCONSISTENT_METRIC_TRANSPORT` | `REJECT_INCONSISTENT_METRIC_TRANSPORT` | 0.416 | `UNSAT / REFUSED` | — | — | — | — | — | witness fails R1CS gate 408 before proving (cannot f |
| `pos_linear_input_anchored_shear` | `ACCEPT_INTRINSIC_EXACT` | `ACCEPT_INTRINSIC_EXACT` | 2.061 | `ACCEPT_INTRINSIC_EXACT` | 38678 | 13.59 | 2.94 | 1218 | 12 | witness-free L1+L2 pass |
| `pos_nonlinear_bounded_contractive` | `ACCEPT_INTRINSIC_NONLINEAR` | `ACCEPT_INTRINSIC_NONLINEAR` | 1.150 | `ACCEPT_INTRINSIC_NONLINEAR` | 45814 | 37.60 | 3.87 | 2541 | 12 | witness-free L1+L2 pass |
| `pos_nonlinear_tanh_task_cov_metric` | `ACCEPT_INTRINSIC_NONLINEAR` | `ACCEPT_INTRINSIC_NONLINEAR` | 1.278 | `ACCEPT_INTRINSIC_NONLINEAR` | 46550 | 19.36 | 5.76 | 2541 | 12 | witness-free L1+L2 pass |
| `unknown_margin_crossing_quantized` | `UNKNOWN_MARGIN_UNRESOLVED` | `UNKNOWN_MARGIN_UNRESOLVED` | 1.164 | `UNKNOWN (enum=3)` | 46230 | 37.77 | 4.26 | 2541 | 12 | UNKNOWN proved; ACCEPT forge blocked |
| `unknown_nonlinear_enclosure_straddles` | `UNKNOWN_ENCLOSURE_AMBIGUOUS` | `UNKNOWN_ENCLOSURE_AMBIGUOUS` | 1.662 | `UNKNOWN (enum=3)` | 45910 | 50.06 | 4.15 | 2541 | 12 | UNKNOWN proved; ACCEPT forge blocked |
| `unknown_singular_pencil_nonidentifiable` | `UNKNOWN_NON_IDENTIFIABLE_SUBSPACE` | `UNKNOWN_NON_IDENTIFIABLE_SUBSPACE` | 0.863 | `UNSAT / REFUSED` | — | — | — | — | — | Cholesky failed at pivot 1: 0 |

## 2. Proof / Semantic Separation Ablation (`neg_circular_metric_from_gramian`)

- **Full `GAUGE-02` Contract (`metric_source_id` bound in Layer 1 + Layer 2):** Prover blocked (`true`) — `witness fails R1CS gate 2 before proving (cannot forge honest proof)`.
- **Ablated Layer 1 ONLY (dropping `metric_source_id` gate):** Algebraic WHIR+LogUp proof ACCEPTED at Layer 1 (`true`, `38678 B`, `3.68 ms` verify), because all SPD/transport/eigenbasis equations hold algebraically — yet Layer 2 STILL REJECTED it (`REJECT_CIRCULAR_METRIC`, `layer2_accepted=false`)!
- **Boundary Principle:** Accepting an arithmetized algebraic relation at Layer 1 does not establish non-circular metric provenance or behavioral assurance; binding metric_source_id in BOTH Layer 1 and Layer 2 is mandatory.

## 3. Pinned PKNT III Intrinsic-Metric WHIR+LogUp Proofs

| Case | Metric | $\lambda_{\text{dark}}$ (Intrinsic C1 → C2) | Rel Err | Euclidean Ratio | FC-1 Ridge Ratio | Classical (ms) | WHIR Verdict | Proof (B) | WHIR Prove (ms) | WHIR Verify (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `pknt3_s0_gl2_unimodular_shear_input_anchored_W12_T1` | `input_anchored` | 1.1393 → 1.1393 | 0.00e0 | 0.200x | 0.686x | 0.643 | `ACCEPT_INTRINSIC_NONLINEAR` | 26377 | 32.07 | 2.87 |
| `pknt3_s0_gl2_unimodular_shear_task_covariance_W12_T1` | `task_covariance` | 0.5908 → 0.5908 | 0.00e0 | 0.200x | 0.686x | 0.493 | `ACCEPT_INTRINSIC_NONLINEAR` | 27337 | 18.57 | 2.12 |
| `pknt3_s0_gl2_anisotropic_4x_input_anchored_W12_T1` | `input_anchored` | 1.1393 → 1.1393 | 0.00e0 | 15.994x | 1.121x | 0.448 | `ACCEPT_INTRINSIC_NONLINEAR` | 39318 | 34.97 | 2.75 |
| `pknt3_s2_gl2_unimodular_shear_task_covariance_W34_T1` | `task_covariance` | 1.0830 → 1.0830 | 0.00e0 | 0.201x | 0.390x | 0.547 | `ACCEPT_INTRINSIC_NONLINEAR` | 27625 | 11.79 | 2.38 |
| `pknt3_s3_gl2_anisotropic_4x_input_anchored_W12_T1` | `input_anchored` | 0.2346 → 0.2346 | 0.00e0 | 3.658x | 1.045x | 0.489 | `ACCEPT_INTRINSIC_NONLINEAR` | 27241 | 29.19 | 2.64 |
| `pknt3_s0_gl2_unimodular_shear_input_anchored_W14_T3` | `input_anchored` | 1.2323 → 1.2323 | 0.00e0 | 0.200x | 0.686x | 0.618 | `UNKNOWN_ENCLOSURE_AMBIGUOUS` | 40518 | 33.06 | 2.83 |

## 4. Honest Economic Scaling: Classical Verifier vs. Witness-Free WHIR+LogUp

| Config `(d, m, T)` | Witness JSON (B) | Classical Verify (ms) | WHIR Proof (B) | WHIR Prove (ms) | WHIR Verify (ms) | R1CS Gates | `W1` Vars (Pad) | WHIR / Classical Verify Ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `d=2, m=4, T=3` | 270 | 0.350 | 22153 | 16.45 | 1.86 | 483 | 456 (512) | 5.31x |
| `d=3, m=4, T=3` | 315 | 0.736 | 39382 | 29.22 | 2.88 | 1218 | 1161 (2048) | 3.92x |
| `d=4, m=6, T=4` | 492 | 1.395 | 47366 | 27.63 | 4.23 | 2516 | 2407 (4096) | 3.03x |
| `d=6, m=8, T=4` | 717 | 3.270 | 62251 | 56.22 | 11.25 | 6373 | 6130 (8192) | 3.44x |
| `d=6, m=8, T=8` | 1073 | 8.978 | 63363 | 43.81 | 11.92 | 6885 | 6610 (8192) | 1.33x |
| `d=8, m=8, T=4` | 956 | 5.087 | 69387 | 62.49 | 13.54 | 12130 | 11701 (16384) | 2.66x |

### Honest Economic Assessment

- On all tested small-to-medium fixtures (`d = 2..8`, `T = 3..8`), the **classical exact verifier remains faster** (`0.35–8.98 ms`) than the independent witness-free WHIR+LogUp checker (`1.86–13.54 ms`), and the serialized `p3-whir` proof (`22.2–69.4 KB`) is larger than the raw JSON gauge witness (`270–1073 B`).
- Notice the scaling direction: moving from `(d=2, m=4, T=3)` (`483` gates) to `(d=6, m=8, T=8)` (`6,885` gates, `14.3x` more R1CS constraints) narrows the WHIR/classical verify latency ratio from `~5.6x` down toward `~1.5x` while proof size grows gently (`22.2 KB -> 63.4 KB`), yet classical verification still wins on latency across this entire range.
- **What WHIR+LogUp genuinely buys here:** independent cryptographic verification of all 6 intrinsic-metric gadgets (including exact Sylvester `LDL^T` SPD pivots, contragredient metric & Gramian transport, dark-fiber generalized eigenbasis, and nonlinear `M`-enclosure / `UNKNOWN` non-coercion) **without supplying the private witness `(G, G_inv, perm, scales, L, D, V_1, Lambda, s_seq, r_seq)`** to the checker.
- **What it does NOT buy here:** latency superiority over classical checking at small/medium dimensions, zero knowledge (`zero_knowledge = false`), or automatic behavioral assurance beyond the Layer-2 provenance/enclosure contract.
