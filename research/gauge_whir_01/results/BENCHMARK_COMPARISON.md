# GAUGE-WHIR-01: Measured Scaling Comparison Table & Audit Summary

- **Proof Backend:** `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0 (p3-whir + p3-blake3 + p3-goldilocks)`
- **Security:** `100`-bit provable `JohnsonBound` (`pow_bits = 12`, `starting_log_inv_rate = 2`, Goldilocks $\mathbb{F}_p \hookrightarrow \mathbb{F}_{p^2}$, BLAKE3 Merkle & Fiat–Shamir)
- **Zero Knowledge:** `false` (transparent standard-mode WHIR + unmasked sumchecks)
- **Hardware:** CPU-only (zero GPU/QPU spend)

## 1. Scaling Comparison: Exhaustive Orbit vs. Factored Classical Witness vs. WHIR + LogUp

| Config | $|B_m|$ | Exhaustive Orbit (us) | Classical Explicit Verify (us) | Classical Factored Verify (us) | Witness JSON (B) | R1CS Gates | LogUp Lookups | WHIR+LogUp Prove (ms) | WHIR+LogUp Verify (ms) | WHIR+LogUp Proof (B) | Prover / Verifier Working Mem (KiB) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `d2_m2_T1` | 8 | 210 (|Iso|=1, |Aut|=1) | 60 | 45 | 310 | 60 | 2 | 8.87 | 0.57 | 8196 | 35.5 / 14.3 | `AcceptExact` |
| `d2_m2_T4` | 8 | 254 (|Iso|=1, |Aut|=1) | 121 | 105 | 760 | 216 | 8 | 7.06 | 1.09 | 13708 | 107.5 / 35.4 | `AcceptExact` |
| `d2_m3_T2` | 48 | 1393 (|Iso|=1, |Aut|=1) | 84 | 76 | 478 | 128 | 6 | 17.55 | 0.87 | 10828 | 59.5 / 23.1 | `AcceptExact` |
| `d2_m3_T4` | 48 | 1276 (|Iso|=1, |Aut|=1) | 121 | 116 | 796 | 250 | 12 | 10.68 | 0.91 | 13932 | 107.5 / 37.7 | `AcceptExact` |
| `d2_m4_T1` | 384 | 15127 (|Iso|=1, |Aut|=1) | 80 | 68 | 327 | 74 | 4 | 9.81 | 0.76 | 10860 | 59.5 / 19.7 | `AcceptExact` |
| `d2_m4_T2` | 384 | 15006 (|Iso|=1, |Aut|=1) | 102 | 83 | 494 | 144 | 8 | 15.84 | 0.85 | 10828 | 67.5 / 26.1 | `AcceptExact` |
| `d2_m4_T4` | 384 | 15507 (|Iso|=1, |Aut|=1) | 159 | 142 | 828 | 284 | 16 | 13.56 | 1.03 | 13772 | 123.5 / 43.7 | `AcceptExact` |
| `d2_m4_T8` | 384 | 15215 (|Iso|=1, |Aut|=1) | 237 | 227 | 1496 | 564 | 32 | 3.88 | 1.51 | 23673 | 235.5 / 82.9 | `AcceptExact` |
| `d2_m4_T16` | 384 | 14172 (|Iso|=1, |Aut|=1) | 481 | 475 | 2832 | 1124 | 64 | 27.51 | 2.25 | 30929 | 471.0 / 149.5 | `AcceptExact` |
| `d2_m6_T4` | 46080 | infeasible | 233 | 183 | 896 | 352 | 24 | 6.68 | 1.67 | 23129 | 203.5 / 61.1 | `AcceptExact` |
| `d2_m8_T4` | 10321920 | infeasible | 224 | 230 | 964 | 420 | 32 | 9.18 | 1.61 | 23545 | 203.5 / 65.7 | `AcceptExact` |
| `d4_m4_T4` | 384 | 40177 (|Iso|=1, |Aut|=1) | 411 | 423 | 1348 | 886 | 16 | 23.08 | 1.94 | 28665 | 395.5 / 115.9 | `AcceptExact` |
| `d4_m8_T8` | 10321920 | infeasible | 1101 | 1071 | 2704 | 2118 | 64 | 24.93 | 3.79 | 43582 | 919.0 / 271.9 | `AcceptExact` |

## 2. Frozen Fixture Suite & Fail-Closed Negative Audit

- **Total frozen fixtures:** 17
- **Classical verifier:** False Accepts = `0`, False Rejects = `0`, Conservative `UNKNOWN` = `1`
- **WHIR+LogUp independent checker:** False Accepts = `0`, False Rejects = `0`, Conservative `UNKNOWN` = `1`
- **Cryptographic receipt tamper tests rejected fail-closed:** `6/6`

| Fixture ID | Category | Expected Classical | Actual Classical | Expected WHIR | Actual WHIR | WHIR Proof (B) | WHIR Verify (ms) |
|---|---|---|---|---|---|---:|---:|
| `pos_exact_odd_b3_gl2_T2` | `positive_exact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | 10796 | 1.01 |
| `pos_exact_odd_b4_orth_T4` | `positive_exact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | 13804 | 1.21 |
| `pos_exact_relu_pos_monomial_T3` | `positive_exact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | 23641 | 2.57 |
| `pos_exact_partial_tie_ABAB_T4` | `positive_exact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | 13804 | 2.22 |
| `pos_exact_pknt3_seed0_full_gauge` | `positive_exact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | `AcceptExact` | 23769 | 1.69 |
| `pos_approx_contractive_safe_T4` | `positive_approx` | `AcceptApproxMarginSafe` | `AcceptApproxMarginSafe` | `AcceptApproxMarginSafe` | `AcceptApproxMarginSafe` | 13676 | 1.14 |
| `unknown_approx_margin_crossing_T4` | `unknown_conservative` | `UnknownMarginUnresolved` | `UnknownMarginUnresolved` | `UnknownMarginUnresolved` | `UnknownMarginUnresolved` | 13580 | 1.16 |
| `neg_duplicate_permutation` | `negative_incompatible_perm` | `Reject` | `Reject` | `Reject` | `Reject` | — | — |
| `neg_illegal_relu_negative_sign` | `negative_illegal_symmetry` | `Reject` | `Reject` | `Reject` | `Reject` | — | — |
| `neg_singular_state_gauge` | `negative_illegal_symmetry` | `Reject` | `Reject` | `Reject` | `Reject` | — | — |
| `neg_shear_violates_orthogonal_contract` | `negative_illegal_symmetry` | `Reject` | `Reject` | `Reject` | `Reject` | — | — |
| `neg_inconsistent_tied_visit` | `negative_inconsistent_visit` | `Reject` | `Reject` | `Reject` | `Reject` | — | — |
| `neg_abelian_sign_cocycle` | `negative_inconsistent_visit` | `Reject` | `Reject` | `AcceptExact` | `AcceptExact` | 10828 | 1.01 |
| `neg_nonabelian_scott_cycle` | `negative_inconsistent_visit` | `Reject` | `Reject` | `AcceptExact` | `AcceptExact` | 10668 | 0.89 |
| `neg_structurally_close_beh_different_understated_L` | `negative_structurally_close_beh_diff` | `Reject` | `Reject` | `Reject` | `Reject` | 13708 | 1.22 |
| `neg_behaviorally_equal_not_isomorphic` | `negative_beh_equal_not_iso` | `Reject` | `Reject` | `Reject` | `Reject` | — | — |
| `neg_incompatible_tensor_shape` | `negative_incompatible_perm` | `Reject` | `Reject` | `Reject` | `Reject` | — | — |

> **Proof-Engine Boundary Note (`neg_abelian_sign_cocycle`, `neg_nonabelian_scott_cycle`):** In these two intentional boundary fixtures, the core circuit witness (`C1 == C2`, `g = id`) satisfies all arithmetized Layer-1 R1CS + LogUp equations (`AcceptExact` in WHIR+LogUp), while the attached quotient-lift cocycle / Scott factor-graph obstruction fails at Layer 2 (`Reject` in the classical semantic verifier). This demonstrates concretely that WHIR+LogUp certifies **only** what is explicitly arithmetized in the constraint system, never un-arithmetized side-car claims.

## 3. Phase 4: PKNT III Linkage — Observed Behavioral Distortion vs. Certified Bounds

- **Frozen PKNT III Seed 0 (`stego-bench@a10e2082`) under exact $B_6 \times (\mathbb{Q}^\times)^2 \times \mathrm{GL}_2$ shear gauge:** max score difference across all 16 inputs = `3.331e-15`, opposite-cue dark-fiber conflicts preserved = `true`.

| Regime | Horizon $T$ | Certified $L$ | Step Defect $\varepsilon_{\text{step}}$ | Observed Max Distortion | Certified Readout Bound | Margin $\gamma$ | Sign Flip Observed | Verdict |
|---|---:|---|---|---:|---:|---:|---|---|
| `contractive_L<1` | 1 | `547/2048` | `1/256` | 0.003906 | 0.009766 | 1.000000 | `false` | `AcceptApproxMarginSafe` |
| `contractive_L<1` | 2 | `577/2048` | `1/256` | 0.004920 | 0.012517 | 1.000000 | `false` | `AcceptApproxMarginSafe` |
| `contractive_L<1` | 4 | `283/1024` | `1/256` | 0.005249 | 0.013417 | 1.000000 | `false` | `AcceptApproxMarginSafe` |
| `contractive_L<1` | 8 | `1141/4096` | `1/256` | 0.005184 | 0.013536 | 0.931841 | `false` | `AcceptApproxMarginSafe` |
| `neutral_L~1` | 1 | `7203/8192` | `1/32` | 0.031250 | 0.078125 | 0.717834 | `false` | `AcceptApproxMarginSafe` |
| `neutral_L~1` | 2 | `7233/8192` | `1/32` | 0.058667 | 0.147104 | 0.180259 | `false` | `AcceptApproxMarginSafe` |
| `neutral_L~1` | 4 | `3611/4096` | `1/32` | 0.103821 | 0.261248 | 0.230998 | `false` | `UnknownMarginUnresolved` |
| `neutral_L~1` | 8 | `14453/16384` | `1/32` | 0.163647 | 0.419799 | 0.325922 | `false` | `UnknownMarginUnresolved` |
| `expansive_L>1` | 1 | `3619/2048` | `1/32` | 0.031250 | 0.078125 | 0.253662 | `false` | `AcceptApproxMarginSafe` |
| `expansive_L>1` | 2 | `3649/2048` | `1/32` | 0.086231 | 0.217323 | 0.333791 | `false` | `AcceptApproxMarginSafe` |
| `expansive_L>1` | 4 | `1819/1024` | `1/32` | 0.353163 | 0.901339 | 1.000000 | `false` | `AcceptApproxMarginSafe` |
| `expansive_L>1` | 8 | `7285/4096` | `1/32` | 3.636499 | 9.947023 | 1.000000 | `false` | `UnknownMarginUnresolved` |

### Structural-Check-Passes / Behavioral-Assurance-Fails Counterexamples

- **SC-1 — PKNT III opposite-cue dark fiber survives exact passing gauge:** `structural_check_passed = true`, `behavioral_assurance_failed = true`
- **SC-2 — Non-isometric GL_2 shear & attention scaling break metric/patching guarantees:** `structural_check_passed = true`, `behavioral_assurance_failed = true`
- **SC-3 — Small per-step defect amplifies under expansive L=2 recurrence to flip visit-3 sign:** `structural_check_passed = true`, `behavioral_assurance_failed = true`
- **SC-4 — Shared-wrongness equivalence: 100% passing exact gauge between two task-wrong circuits:** `structural_check_passed = true`, `behavioral_assurance_failed = true`
