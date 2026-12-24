# GAUGE-WHIR-03 — Certified Metric Provenance Report

- **Branch:** `review/gauge-whir-03` (branched from `GAUGE-WHIR-02` @ `3be3bbc5ee1e906b72f0551e54d50981fc2249fb`; earlier branches untouched)
- **Coordinated Upstream Evidence:** `BPD-PKNT-GAUGE-03` (`b23802b61144d69238e97f5c7019f02a74598290`: 16 frozen `d = 8` GRU/TanhRNN checkpoints + readout-blind `RevReg2Track` sealed splits + 17 mandatory statement-contract vectors)
- **Crate & Formalization:** `research/gauge_whir_03/` (safe Rust `#![forbid(unsafe_code)]`, CPU-only, `$0` paid compute) + `formal/GaugeWhir03.lean` (Lean 4.35.0, `lean -DwarningAsError=true`, **12 theorems**, zero `sorry`, constructive/standard axioms only)
- **Cryptographic Backends:**
  - **Regime 3 (WHIR+LogUp):** `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0` (`p3-whir`, 100-bit `SecurityAssumption::JohnsonBound`, PoW = 10 bits, Goldilocks $p = 2^{64} - 2^{32} + 1$, $\mathbb{F}_{p^2}$, BLAKE3-256, **`zero_knowledge = false`**)
  - **Regime 2 (Signed Receipts):** RFC 8032 Ed25519 (`ed25519-dalek` 2.2.0 — attester authentication only; zero mathematical proof)

---

## 1. Executive Answer to the Central Question

> **Central Question:** *Can we certify that an intrinsic measurement was derived from an independently justified calibration procedure, rather than merely certify algebra performed on a supplied metric?*

**Yes — up to an explicit, machine-checked epistemic boundary.** Using a two-phase arithmetization (**Phase A** one-time calibration provenance proof + **Phase B** amortized downstream query proof linked by `qualified_metric_blake3`), a witness-free verifier can mathematically certify that:
1. A metric $\Sigma_1$ was derived as the exact centered sample covariance $\operatorname{Cov}(H_{\mathrm{cal}})$ of committed, readout-blind calibration states (`calibration_split_blake3 != eval_split_blake3`, `readout_blind_attested = true`) from a pinned checkpoint (`checkpoint_blake3`), visit index, and allowed estimator (`estimator_id ∈ {1,2,3,4}`);
2. Rank-deficient (`rank = 4 < 8` on 16/16 Cohort B models at Visit 1) and ill-conditioned (`cond_full = 3,081.6` on `rnn_s00` Visit 3) covariances are qualified via zero-inversion quotient-space PSD factorization $\Sigma_1 \approx E \Lambda E^T$ and cleared-denominator Schur dark-fiber covariance, with `UNKNOWN` strictly preserved whenever finite-sample CI, nonlinear remainder, unsupported leakage, margin, or strict full-space conditioning prevents a defensible conclusion; and
3. Any attempt to coerce an `UNKNOWN` outcome to `ACCEPT`, splice receipts across visits/models, use prohibited estimators (circular readout/Gramian, ad hoc Euclidean ridge, Moore–Penrose pseudoinverse), leak the eval split, or claim `zero_knowledge = true` is rejected fail-closed.

**What the proof CANNOT and DOES NOT certify:** **Behavioral relevance remains an external empirical assumption.** On `GAUGE-03`'s frozen undertrained `TanhRNN` checkpoints (`rnn_s00`), Phase A + Phase B proofs verify mathematically with 100-bit soundness on valid readout-blind calibration geometry, yet empirical evaluation in `cohort_b_eval_results.json` shows `TanhRNN` is confidently wrong in-distribution (`T=6` mean false-acceptance rate `16.6%`; `T=10` selective accuracy `0.484 < 0.520` overall, compared to well-trained `GRU` `T=8` accuracy `0.867 → 0.933` selective with `34.4%` `UNKNOWN`).

---

## 2. Four-Axis Epistemic Separation

Every verifier output (`FourPillarAssessment` in `src/provenance.rs`, formally separated in `GaugeWhir03.four_axis_epistemic_separation`) reports four independent axes:

1. **Proof Validity (`proof_valid: Option<bool>`):** Whether the 100-bit `p3-whir` + Haböck LogUp + 5-sumcheck transcript verifies the R1CS constraints witness-free (`None` for Replay and Ed25519).
2. **Numerical Validity (`numerically_valid: bool`):** Anti-wraparound bounds in Goldilocks ($|S| < 2^{55} < p/2$, proven in `goldilocks_phase_a_cov_no_wraparound`), tight quantization residuals (`Q12`/`Q16`), conservative rounding (gains/margins floored, uncertainties ceiled), and zero-inversion rank-deficient arithmetic.
3. **Metric Provenance (`provenance_bound: bool`):** Cryptographic binding of checkpoint digest, disjoint readout-blind calibration split, visit index, `N_cal`, allowed estimator ID, and Phase A sample-covariance derivation from committed `calibration_states_q12`.
4. **Behavioral Relevance (`EXTERNAL_EMPIRICAL_ASSUMPTION_NOT_CERTIFIED_BY_PROOF`):** Always marked external.

### Circular-Metric Layer-1 vs. Layer-2 Ablation (`learned_qualification_report.json`)
- **Layer-1 Provenance Gate Enabled (default):** Attempting to prove a `CIRCULAR_READOUT_OR_GRAMIAN_DERIVED` metric fails closed before proving (`witness fails R1CS gate 3 before proving`).
- **Layer-1 Provenance Gate Disabled (ablation):** The exact same circular metric passes Layer-1 algebra (`proof_valid = Some(true)`), while the Layer-2 provenance policy STILL rejects fail-closed (`REJECT_CIRCULAR_METRIC`, `provenance_bound = false`) — proving empirically that algebraic proof validity and metric provenance are distinct axes.

---

## 3. Implementation Agreement, Statement Vectors & Malformed Receipt Rejection

### 3.1 Pure-Rust vs. Python Implementation Agreement (`implementation_agreement.json`)
Replaying all **16 frozen Cohort B checkpoints** (`gru_s00..s07`, `rnn_s00..s07`) × **6 visits** (**96 model-visit cells**) against frozen `fixtures/sealed_splits_data.json` (`128` readout-blind calibration roots: `N_cal = 128` for Visits 1–4, `N_cal = 64` for Visits 5–6; zero sequence overlap with train/eval):
- **Exact Cell Agreement:** **`96 / 96`** cells matched `fixtures/cohort_b_eval_results.json` on `n_cal_roots`, `numerical_rank`, `supported_rank`, `effective_dim_pr`, `cond_full`, and `cond_supp`.
- **Natural Visit-1 Rank Deficiency:** Confirmed `numerical_rank = supported_rank = 4 < 8` (`cond_full = inf`) on **`16 / 16`** models at Visit 1.
- **Maximum Numerical Drift (Rust pure-f64 Jacobi vs. NumPy/PyTorch):** `max |Δ d_eff_pr| = 4.950e-5`, `max rel Δ cond_supp = 7.663e-5`.

### 3.2 17/17 `GAUGE-03` Statement-Contract Vectors (`vectors_and_tamper_audit.json`)
- **Verdict Agreement:** **`17 / 17`** exact matches against `fixtures/whir_02_vectors_results.json` (`2` positive, `10` mandatory reject, `5` mandatory `UNKNOWN`).
- **WHIR Phase B End-to-End Backing:** `5 / 5` proved & witness-free verified (`pos_supported_subspace_rank1_shear` `38.6 KB`, `pos_covariant_blend_full_rank` `39.6 KB`, plus `3` algebraic `UNKNOWN` vectors `~40.0 KB`).
- **`UNKNOWN → ACCEPT` Forgery Blocking:** **`3 / 3`** forgery attempts on `unknown_shifted_horizon_unsupported_subspace`, `unknown_calibration_or_enclosure_ambiguous`, and `unknown_margin_unresolved` were cryptographically blocked (`Err` at R1CS gate).

### 3.3 10/10 Malformed & Tampered Receipt Rejection Audit (`vectors_and_tamper_audit.json`)

| Case | Regime | Adversarial Mutation | Verdict | Fail-Closed |
|---|---|---|---|---|
| `tamper_01` | WHIR Phase A | Flip 1 bit in Phase A proof bytes | `REJECT_CRYPTO_PROOF_INVALID` (Merkle multiproof fail) | PASS |
| `tamper_02` | WHIR Phase B | Flip 1 bit in Phase B proof bytes | `REJECT_CRYPTO_PROOF_INVALID` (Merkle multiproof fail) | PASS |
| `tamper_03` | WHIR Phase B | Truncate 17 bytes (update length header) | `REJECT_CRYPTO_PROOF_INVALID` (EOF deserialize fail) | PASS |
| `tamper_04` | WHIR Phase A | Append 1 trailing byte `0xAA` | `REJECT_CRYPTO_PROOF_INVALID` (trailing bytes rejected) | PASS |
| `tamper_05` | WHIR Phase A | Flip `zero_knowledge = true` | `REJECT_CRYPTO_PROOF_INVALID` | PASS |
| `tamper_06` | WHIR Phase B | Cross-receipt splicing onto Visit-1 metric | `REJECT_COMMITMENT_MISMATCH` | PASS |
| `tamper_07` | WHIR Phase A | Set `eval_split_blake3 == cal_split_blake3` | `REJECT_CRYPTO_PROOF_INVALID` + policy fail | PASS |
| `tamper_08` | Ed25519 | Valid signature over `readout_blind_attested = false` | `REJECT_READOUT_LEAKED_CALIBRATION` | PASS |
| `tamper_09` | Ed25519 | Valid signature over `AD_HOC_EUCLIDEAN_RIDGE` | `REJECT_AD_HOC_EUCLIDEAN_RIDGE` | PASS |
| `tamper_10` | Ed25519 | Inflate `lam_out_top_q16` by `+1.0` on signed query | `REJECT_SIGNATURE_INVALID` | PASS |

---

## 4. Learned-Model Qualification, Rank-Deficient Quotient Space & `UNKNOWN` Preservation

All **8 learned-model scenarios** achieved **100% exact 3-regime agreement** (Independent Replay == Ed25519 == Two-Phase WHIR+LogUp), with **4/4 `UNKNOWN` scenarios cryptographically blocking `ACCEPT` forgery** (`learned_qualification_report.json`):

| Scenario | Model / Visit | Rank / `cond_full` / `cond_supp` | Mode / Estimator | 3-Regime Verdict | `ACCEPT` Forge Blocked | Phase A (KB / prove / verify) | Phase B (KB / prove / verify) |
|---|---|---|---|---|---:|---|---|
| `gru_s00_v1_rank4_quotient_accept` | `gru_s00` V1 | `4/8` / `inf` / `36.61` | `ExactSupportedSubspace` / TaskCov | `ACCEPT_CERTIFIED_INTRINSIC` | N/A | `73.8 KB` / `48.7 ms` / `13.8 ms` | `59.4 KB` / `52.5 ms` / `20.6 ms` |
| `gru_s00_v1_rank4_strict_unknown` | `gru_s00` V1 | `4/8` / `inf` / `36.61` | `StrictCalibratedFull` / TaskCov | `UNKNOWN_ILL_CONDITIONED_OR_RANK_DEFICIENT` | **YES** | (reused) | `58.3 KB` / `32.5 ms` / `9.4 ms` |
| `gru_s00_v1_rank4_null_leakage_unknown` | `gru_s00` V1 | `4/8` / `inf` / `36.61` | `ExactSupportedSubspace` / TaskCov (`ker` probe) | `UNKNOWN_UNSUPPORTED_SUBSPACE` | **YES** | (reused) | `60.0 KB` / `51.5 ms` / `13.8 ms` |
| `gru_s00_v3_fullrank_accept` | `gru_s00` V3 | `8/8` / `18.59` / `11.33` | `ExactSupportedSubspace` / TaskCov | `ACCEPT_CERTIFIED_INTRINSIC` | N/A | `74.9 KB` / `51.4 ms` / `14.5 ms` | `58.2 KB` / `42.8 ms` / `16.1 ms` |
| `gru_s00_v3_multistep_enclosure_unknown` | `gru_s00` V3 | `8/8` / `18.59` / `11.33` | `ExactSupportedSubspace` (`T=3, ρ=0.05`, Weyl) | `UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS` | **YES** | (reused) | `58.9 KB` / `88.3 ms` / `13.7 ms` |
| `gru_s00_v3_covariant_blend_alpha005` | `gru_s00` V3 | `8/8` / `18.59` / `11.33` | `CovariantRegularized` / `COVARIANT_BLEND` (`α=0.05`) | `ACCEPT_CERTIFIED_INTRINSIC` | N/A | `73.5 KB` / `53.2 ms` / `30.6 ms` | `59.4 KB` / `49.7 ms` / `11.2 ms` |
| `rnn_s00_v1_rank4_quotient_behavioral_separation` | `rnn_s00` V1 | `4/8` / `inf` / `24.67` | `ExactSupportedSubspace` / TaskCov (Axis-4 witness) | `ACCEPT_CERTIFIED_INTRINSIC` | N/A | `74.4 KB` / `94.3 ms` / `25.1 ms` | `59.3 KB` / `24.0 ms` / `9.5 ms` |
| `rnn_s00_v3_illcond_behavioral_separation` | `rnn_s00` V3 | `8/8` / `3081.6` / `165.96` | `StrictCalibratedFull` / Weyl CI | `UNKNOWN_CALIBRATION_OR_ENCLOSURE_AMBIGUOUS` | **YES** | `74.0 KB` / `78.8 ms` / `31.5 ms` | `58.3 KB` / `25.8 ms` / `13.0 ms` |

---

## 5. Three-Regime Head-to-Head & Amortization Benchmark (`Q ∈ {1, 4, 8, 16, 32, 64}`)

Measured across all 64 distinct fresh evaluation roots (`sealed_splits_data.json`, horizon `T=6`, `N_cal = 128`) on CPU (`amortization_benchmark.json`, `BENCHMARK_AND_ECONOMIC_DECISION.md`):

### 5.1 `gru_s00` Visit 3 (Full Rank `8/8`, `15,022` Phase A gates, `6,959` Phase B gates)
- **One-Time Calibration:** Replay `16.51 ms` | Ed25519 metric receipt `3.25 KB` | WHIR Phase A `74.92 KB`, `51.35 ms` prove, **`14.46 ms` verify**
- **Per-Query Cost:** Replay `1.344 ms/q` | Ed25519 `1.51 KB/q`, `0.23 ms/q` verify | WHIR Phase B `58.79 KB/q`, `40.28 ms/q` prove, `14.43 ms/q` verify

| Queries `Q` | R1 Replay Total (ms) | R1 ms/q | R2 Ed25519 Verify (ms) | R2 KB/q | R3 WHIR Prove (ms) | R3 WHIR Verify Total (ms) | R3 WHIR Verify ms/q | R3 WHIR KB/q | WHIR/Replay Verify Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 17.34 | 17.335 | 0.312 | 4.76 | 87.9 | 32.70 | 32.70 | 134.17 | 1.89x |
| 4 | 20.74 | 5.186 | 0.925 | 2.32 | 218.5 | 73.57 | 18.39 | 77.69 | 3.55x |
| 8 | 25.33 | 3.166 | 1.707 | 1.91 | 373.3 | 162.14 | 20.27 | 68.12 | 6.40x |
| 16 | 36.06 | 2.254 | 3.310 | 1.71 | 693.3 | 293.19 | 18.32 | 63.35 | 8.13x |
| 32 | 52.81 | 1.650 | 6.810 | 1.61 | 1276.3 | 521.84 | 16.31 | 61.10 | 9.88x |
| 64 | 102.53 | 1.602 | 15.093 | 1.56 | 2629.0 | 938.25 | 14.66 | 59.96 | 9.15x |

### 5.2 `gru_s00` Visit 1 (Rank-Deficient `4/8`, `13,982` Phase A gates, `6,899` Phase B gates)
- **One-Time Calibration:** Replay `19.59 ms` | Ed25519 metric receipt `3.16 KB` | WHIR Phase A `73.79 KB`, `48.73 ms` prove, **`13.75 ms` verify**
- **Per-Query Cost:** Replay `1.686 ms/q` | Ed25519 `1.51 KB/q`, `0.20 ms/q` verify | WHIR Phase B `58.73 KB/q`, `41.91 ms/q` prove, `12.48 ms/q` verify

| Queries `Q` | R1 Replay Total (ms) | R1 ms/q | R2 Ed25519 Verify (ms) | R2 KB/q | R3 WHIR Prove (ms) | R3 WHIR Verify Total (ms) | R3 WHIR Verify ms/q | R3 WHIR KB/q | WHIR/Replay Verify Ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 20.76 | 20.758 | 0.575 | 4.67 | 91.2 | 25.05 | 25.05 | 132.23 | **1.21x** |
| 4 | 24.48 | 6.121 | 0.999 | 2.30 | 215.5 | 63.03 | 15.76 | 77.15 | 2.57x |
| 8 | 29.65 | 3.706 | 1.768 | 1.90 | 364.9 | 124.62 | 15.58 | 67.74 | 4.20x |
| 16 | 38.85 | 2.428 | 3.173 | 1.71 | 637.0 | 208.46 | 13.03 | 63.19 | 5.37x |
| 32 | 89.11 | 2.785 | 6.244 | 1.61 | 1496.3 | 428.26 | 13.38 | 61.03 | 4.81x |
| 64 | 127.49 | 1.992 | 13.055 | 1.56 | 2731.1 | 812.53 | 12.70 | 59.88 | 6.37x |

---

## 6. Lean 4.35.0 Machine-Checked Formalization (`formal/GaugeWhir03.lean`)

Verified with `lean -DwarningAsError=true` (zero warnings, zero `sorry`, standard constructive axioms only: `propext`, `Quot.sound`, or none):
1. `centered_sample_covariance_contravariant` — Cleared-denominator centered sample covariance commutes with arbitrary linear gauges $G$.
2. `quotient_rank_deficient_output_invariance` — Rank-deficient supported-subspace output variance $o^T (\lambda e e^T) o$ is strictly invariant under $G$ without matrix inversion.
3. `fc5_moore_penrose_fails_under_shear` — Concrete counterexample proving Moore–Penrose pseudoinverse violates contravariant transport under shear (FC-5).
4. `schur_dark_fiber_annihilates_visible` — Cleared-denominator Schur dark-fiber covariance $v \Sigma_{|c} = (c^T \Sigma c)\Sigma - (\Sigma c)(\Sigma c)^T$ strictly satisfies $S_{\mathrm{dark}} c = 0$ without inverting $\Sigma$.
5. `four_term_uncertainty_composition_sound` — Soundness of combining `calCi + regBias + nlRem + quantErr`.
6. `conservative_rounding_preserves_soundness` — Flooring gains/margins and ceiling uncertainties strictly preserves exact clearance.
7. `isqrt_r1cs_slack_sound` — R1CS slack constraint `sq^2 + slack = lamLo` (`slack >= 0`) soundly lower-bounds $\sqrt{\lambda_{\mathrm{lo}}}$.
8. `amortized_phase_ab_composition_sound` — Phase A qualified metric + digest-bound Phase B query compose soundly across $Q \ge 1$ queries.
9. `cross_receipt_splicing_rejected` — Mismatched `metricDigest` strictly rejects.
10. `tristate_unknown_non_coercion` — Failing any uncertainty, leakage, margin, tensor, visible-variance, or strict conditioning condition strictly produces `UNKNOWN`, never `ACCEPT`.
11. `four_axis_epistemic_separation` — Constructive witnesses separating proof validity, numerical validity, provenance validity, and behavioral correctness.
12. `goldilocks_phase_a_cov_no_wraparound` — Exact integer bound proving `N_cal <= 128`, `|H_q12| <= 2^16` cannot wrap modulo Goldilocks $p = 2^{64} - 2^{32} + 1$.

---

## 7. Honest Economic Decision: Does WHIR Add Value Over Classical Replay and Signed Receipts?

1. **For small public checkpoints (`d = 8`, `N_cal = 128`), ordinary independent replay WINS on latency, bandwidth, and operational simplicity.**
   - Look closely at the measured amortization curve: **Phase A WHIR verification (`13.75–14.46 ms`) ALREADY beats calibration replay (`16.51–19.59 ms`) at `Q = 1`**, bringing single-query total verify to `1.21x–1.89x` of replay.
   - However, because each individual `d = 8` query replay takes only **`1.34–1.69 ms`**, whereas each standalone Phase B WHIR opening has a fixed **`12.5–14.4 ms`** polylogarithmic floor (`~58.8 KB/query`), emitting one WHIR proof per small query makes the WHIR/Replay verify ratio *worsen* from `1.21x` (`Q=1`) to `6.37x–9.15x` (`Q=64`), even though bandwidth per query drops by more than half (`134 KB/q → 59.9 KB/q`) as Phase A amortizes by `1/Q`.
2. **Ed25519 signed receipts are the cheapest option (`0.20–0.24 ms/query` verify, `1.56 KB/query`) whenever an auditor already trusts the calibration attester** — but they provide **zero** mathematical verification of sample covariance, quotient rank, Schur dark-fiber algebra, or gauge invariance.
3. **Recommendation — When to use each regime in BPD measurement pipelines:**
   - **Use Regime 1 (Independent Replay)** as the default for small/open models (`d <= 64`, `N_cal <= 1024`) where the verifier already has the checkpoint and sealed splits.
   - **Use Regime 2 (Ed25519 Signed Receipts)** for internal CI/provenance ledgers where the signer is trusted and tamper-evidence (not trustless math verification) is the goal.
   - **Use Regime 3 (Two-Phase WHIR+LogUp) ONLY when** (a) actual mature-model calibration replay cost dominates (not yet demonstrated here — small `d = 8` proof timings cannot establish the economic crossover; the next economic test must use actual mature-model calibration costs once `GAUGE-04` returns), (b) downstream queries are **batched** ($B \ge 16$ queries per Phase B proof) to amortize WHIR's `~13 ms` fixed opening overhead, or (c) the auditor requires witness-free verification without receiving $(G, G^{-1}, E, \Lambda)$ or trusting an attester key — keeping explicit that `p3-whir` is **transparent and non-ZK (`zero_knowledge = false`)** until wrapped in a ZK polynomial commitment scheme.

### 7.1 Explicit Caveats & Stopping Point Before `GAUGE-04`
- **Unequal split hashes $\neq$ disjoint examples:** In receipts and Phase A WHIR, `calibration_split_blake3 != eval_split_blake3` certifies only distinct serialized artifacts, not disjoint underlying examples. Example-level disjointness (`cal_vs_eval_overlap = 0`) is currently verified during local split replay (`load_and_verify_sealed_splits`), not inside the WHIR circuit; trustless disjointness requires its own set-disjointness evidence.
- **Derivation $\neq$ behavioral reliability:** Certifying how a metric was derived from calibration states remains fundamentally distinct from certifying behavioral reliability.
- **WHIR engineering paused here:** Keep the provenance contract banked at `GAUGE-WHIR-03` until `GAUGE-04` supplies actual mature-model calibration costs for a grounded crossover test.
