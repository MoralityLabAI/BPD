# GAUGE-WHIR-03 — Certified Metric Provenance Contract

- **Schema Version:** `gauge-whir-03/provenance/v1`
- **Predecessor Commits:**
  - `GAUGE-WHIR-01` (banked): `b3a2e8bacec7ade36e205012206180fdef679534` (`review/gauge-whir-01`)
  - `GAUGE-WHIR-02` (intrinsic metric proofs): `3be3bbc5ee1e906b72f0551e54d50981fc2249fb` (`review/gauge-whir-02`)
  - `BPD-PKNT-GAUGE-03` (learned Cohort B models & sealed splits): `b23802b61144d69238e97f5c7019f02a74598290` (`research/bpd-pknt-gauge-03`)
- **Cryptographic Backend:** `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0` (`p3-whir`, 100-bit `SecurityAssumption::JohnsonBound`, PoW = 10 bits, Goldilocks $p = 2^{64} - 2^{32} + 1$, quadratic extension $\mathbb{F}_{p^2}$, BLAKE3-256 Merkle/Fiat–Shamir, **`zero_knowledge = false`**)
- **Signed-Receipt Backend:** RFC 8032 Ed25519 (`ed25519-dalek` 2.2) — attester identity authentication only; zero mathematical proof.

---

## 1. Four-Axis Epistemic Formalization

Every verification report (`FourPillarAssessment`) separates four strictly distinct epistemic axes so a verifier never conflates proof validity with empirical or behavioral truth:

| Axis | Field | What It Certifies | What It Explicitly Does **NOT** Certify |
|---|---|---|---|
| **1. Proof Validity** | `proof_valid: Option<bool>` | For Regime 3 (WHIR), whether the 100-bit `p3-whir` + Haböck LogUp + 5-sumcheck transcript verifies the arithmetized R1CS relation witness-free (`None` for Replay and Ed25519). | Does **not** prove the statement is non-circular, does **not** provide zero knowledge (`zero_knowledge = false`), and does **not** certify external behavior. |
| **2. Numerical Validity** | `numerically_valid: bool` | Cleared-denominator anti-wraparound in Goldilocks ($|S| < 2^{55} < p/2$), tight fixed-point quantization tolerances (`Q12`/`Q16`), conservative rounding (gains/margins floored, uncertainties ceiled), and zero-inversion quotient/Schur arithmetic on rank-deficient covariances. | Does **not** prevent ill-posed external inputs or guarantee large-radius global linearity. |
| **3. Metric Provenance** | `provenance_bound: bool` | Cryptographic binding of `checkpoint_blake3`, `calibration_split_blake3 != eval_split_blake3`, `readout_blind_attested = true`, `visit_index`, `N_cal`, allowed estimator ID (`{1,2,3,4}`), and in Phase A WHIR, exact sample-covariance derivation $\Sigma_1 = \operatorname{Cov}(H_{\mathrm{cal}})$ from Haböck-LogUp-committed `calibration_states_q12`. | Does **not** verify how the checkpoint was originally trained, does **not** prove calibration/eval example disjointness from unequal split hashes alone (see §5), and does **not** establish that the sealed calibration split matches future shifted deployment distributions. |
| **4. Behavioral Relevance** | `behavioral_relevance_status = "EXTERNAL_EMPIRICAL_ASSUMPTION_NOT_CERTIFIED_BY_PROOF"` | Explicitly flagged on every artifact and report as an **external empirical assumption** outside the scope of algebra, signatures, and SNARK/WHIR proofs. | A mathematically certified, readout-blind-calibrated local geometric claim can hold on an undertrained model that is confidently wrong in-distribution (as demonstrated on `GAUGE-03`'s Cohort B `TanhRNN` checkpoints). |

---

## 2. Two-Phase Amortized Statement Architecture

To avoid re-proving calibration sample covariance on every downstream query, `GAUGE-WHIR-03` splits the narrowly defined statement into two cryptographically linked phases:

### Phase A — One-Time Calibration Metric Qualification (`PhaseACalibrationWhirReceipt`)
- **Public Inputs:** `QualifiedMetricArtifact` (binding `checkpoint_blake3`, `calibration_split_blake3`, `eval_split_blake3`, `visit_index`, `n_cal_roots`, `estimator`, `supported_rank`, `cond_full_q16`, `cond_supp_q16`, $\Sigma_1, \Sigma_2, \Sigma_{\mathrm{supp},1}, \Sigma_{\mathrm{supp},2}$, tight tolerances, and `calibration_states_q12_blake3`), plus the committed `calibration_states_q12` table (`N_cal × d`, read-only public table for Haböck LogUp).
- **Private Witness (Never Supplied to Verifier):** Gauge pair $(G, G^{-1}) \in \mathrm{GL}_d$ and quotient-space supported PSD factor $(E \in \mathbb{R}^{d \times r}, \Lambda \in \mathbb{R}_{>0}^r)$ with $r \le d$.
- **Arithmetized Relation (Degree-2 R1CS + Haböck LogUp + Bit-Ranges):**
  1. **Provenance Policy Gate (Layer 1):** $\text{estimator\_id} \in \{1, 2, 3, 4\}$ via $(e-1)(e-2)(e-3)(e-4) = 0$; rejects circular (`103`), Euclidean ridge (`101`), Moore–Penrose (`102`), and eval-leaked (`104`) metrics inside the circuit (and independently at Layer 2).
  2. **Sample-to-Covariance Binding (Haböck LogUp):** Every calibration state row $H_w[i]$ is bound to the public committed table `calibration_states_q12` via tuple LogUp; cleared-denominator centered deviations $D[i] = N_{\mathrm{cal}} H_w[i] - \sum_j H_w[j]$ satisfy exact sample covariance $\sum_i D[i,a] D[i,b] + K/2 = \Sigma_{1,\mathrm{q16}}[a,b] \cdot K + r_{ab}$ with $r_{ab} \in [0, K)$ and $K = N_{\mathrm{cal}}^2 (N_{\mathrm{cal}}-1) \cdot 256$.
  3. **Gauge Invertibility & Contravariant Transport:** $G G^{-1} = I_d$ (exact Q24) and $| \operatorname{round}(G \Sigma_1 / 2^{12}) G^T - 2^{12}\Sigma_2 | \le \varepsilon_{\mathrm{tr}}$.
  4. **Quotient-Space Supported-Subspace PSD Factor (Zero Inversion):** $\Lambda_1 \ge \Lambda_2 \ge \dots \ge \Lambda_r \ge 1$ (`r <= d`, handling natural Visit-1 rank deficiency `r = 4 < 8` with zero inversion!) and $| \operatorname{round}(E \Lambda / 2^{12}) E^T - 2^8 \Sigma_1 | \le \varepsilon_{\mathrm{supp}}$.
- **Output Commitment:** `qualified_metric_blake3 = BLAKE3("GAUGE-WHIR-03/QUALIFIED-METRIC/V1", canonical_json(metric))`.

### Phase B — Amortized Downstream Query Proof (`PhaseBQueryWhirReceipt`)
- **Public Inputs:** Already-qualified `QualifiedMetricArtifact` (referenced by `qualified_metric_blake3`) and `AmortizedQueryStatement` containing $(C_{\mathrm{vis},1}, C_{\mathrm{vis},2}, O_{\mathrm{del},1}, O_{\mathrm{del},2})$, `mode`, `QueryUncertaintyEnvelope`, and `claimed_verdict_enum ∈ {1=ACCEPT, 2=UNKNOWN}`.
- **Verifier Does NOT Touch:** `calibration_states_q12`, raw checkpoint weights, calibration rollout engine, or private witness $(G, G^{-1}, \Sigma_{\mathrm{dark}}, v_{\mathrm{out}})$.
- **Arithmetized Relation:**
  1. **Metadata LogUp Binding:** Binds `(mode, estimator, supported_rank, state_dim)`.
  2. **Contravariant Metric & Covariant Operator Transport:** $G G^{-1} = I_d$, $G \Sigma_1 G^T \approx \Sigma_2$, $C_2 G \approx C_1$, and $O_2 G \approx O_1$.
  3. **Cleared-Denominator Schur Dark-Fiber Covariance (Zero Inversion of $\Sigma$):** $v = C_1 \Sigma_{\mathrm{supp},1} C_1^T > 0$ via $v \cdot v_{\mathrm{inv}} + r = 2^{32}$, and $|v \Sigma_{\mathrm{dark},1} - (v \Sigma_{\mathrm{supp},1} - (\Sigma_{\mathrm{supp},1} C_1^T)(\Sigma_{\mathrm{supp},1} C_1^T)^T)| \le \varepsilon_{\mathrm{schur}}$.
  4. **Output-Space Top Eigenpair:** $\|v_{\mathrm{out}}\|_2^2 \approx 1$ and $S_{\mathrm{out},1} v_{\mathrm{out}} \approx \lambda_{\mathrm{top}} v_{\mathrm{out}}$ where $S_{\mathrm{out},1} = O_1 \Sigma_{\mathrm{dark},1} O_1^T$.
  5. **Tri-State Uncertainty & Non-Coercion Gate (`G7`):** Enforces `verdict ∈ {1, 2}` and `is_acc = 2 - verdict`. When `is_acc = 1`, cryptographically requires ALL of:
     - $\lambda_{\mathrm{lo}} = \lambda_{\mathrm{top}} - (\delta_{\mathrm{cal\_ci}} + \delta_{\mathrm{reg\_bias}}) \ge 0$,
     - $\lfloor \sqrt{\lambda_{\mathrm{lo}}} \rfloor^2 + s = \lambda_{\mathrm{lo}}$ ($s \ge 0$) and $\lfloor \sqrt{\lambda_{\mathrm{lo}}} \rfloor > R_k / \rho + \tau_{\mathrm{obs}}$,
     - $\text{unsupported\_leakage} \le \text{leakage\_tol}$,
     - $\text{decision\_margin} > \text{readout\_err\_total}$,
     - In `StrictCalibratedFull` mode: `supported_rank == state_dim` AND `cond_full <= cond_strict_max`.
     If **any** condition fails, proving `ACCEPT` (`verdict = 1`) is arithmetically unsatisfiable; only honest `UNKNOWN` (`verdict = 2`) can be proved!

---

## 3. Three Verification Regimes Compared Head-to-Head

| Regime | Trust Assumption | Verifier Inputs Required | Math Verified by Verifier |
|---|---|---|---|
| **Regime 1: Ordinary Independent Replay** | Trust own execution environment only | Full checkpoint weights + sealed calibration split + eval sequence | Full calibration rollouts, covariance, Schur dark fiber, gauge transport, tri-state gate |
| **Regime 2: Ed25519 Signed Receipts** | **Trust the attester's signing key completely** | Public verifying key + signed JSON receipts | Signature & BLAKE3 binding + policy/threshold fields ONLY (**zero** covariance or gauge algebra!) |
| **Regime 3: Two-Phase WHIR+LogUp** | 100-bit `JohnsonBound` WHIR + BLAKE3 collision resistance (no trusted setup, **non-ZK**) | Phase A: committed `cal_states_q12` + receipt; Phase B: `qualified_metric_blake3` + receipt (no witness `(G, E, Lambda)`) | Full Phase A sample-covariance derivation + quotient factor + transport; Phase B Schur dark fiber + output eigenpair + `UNKNOWN` non-coercion |

---

## 4. Prohibited Estimators & Fail-Closed Rejections

| Condition | Mandatory Verdict |
|---|---|
| Circular readout / Gramian-derived metric | `REJECT_CIRCULAR_METRIC` |
| Ad hoc Euclidean ridge $\Sigma + \varepsilon I$ (FC-1) | `REJECT_AD_HOC_EUCLIDEAN_RIDGE` |
| Moore–Penrose pseudoinverse on rank-deficient $\Sigma$ (FC-5) | `REJECT_MOORE_PENROSE_PSEUDOINVERSE` |
| `calibration_split_blake3 == eval_split_blake3` or `readout_blind_attested = false` | `REJECT_READOUT_LEAKED_CALIBRATION` |
| Cross-receipt splicing (`query.qualified_metric_blake3 != metric.blake3()`) | `REJECT_COMMITMENT_MISMATCH` |
| `zero_knowledge = true` claim on non-ZK `p3-whir` receipt | `REJECT_CRYPTO_PROOF_INVALID` |
| Bit-flipped, truncated, trailing-byte, or tolerance-inflated proof | `REJECT_CRYPTO_PROOF_INVALID` |
| Ed25519 signature mismatch or payload tampering | `REJECT_SIGNATURE_INVALID` |
| Missing metric tensor / unsupported leakage / ambiguous CI / unresolved margin / rank-deficient strict mode | `UNKNOWN_*` (NEVER coerced to `ACCEPT`) |

---

## 5. Known Contract Boundaries & `GAUGE-04` Handoff Criteria

1. **Artifact Inequality vs. Example Disjointness (Open Gap):** Checking `calibration_split_blake3 != eval_split_blake3` in receipts and Phase A WHIR establishes only that the two serialized split artifacts are distinct, **not** that their underlying examples are disjoint (two files with overlapping rows still have unequal hashes). In `GAUGE-WHIR-03`, example-level disjointness (`cal_vs_eval_overlap == 0`) is verified out-of-circuit during local split loading (`load_and_verify_sealed_splits` in `src/learned.rs`) and recorded in `SEALED_SPLITS_MANIFEST.json`, not yet proved in-circuit. Closing this gap for trustless verifiers requires separate disjointness evidence (e.g., canonical item-digest set-disjointness proof or partition-tree commitment).
2. **Metric Derivation vs. Behavioral Reliability:** Proving how a metric was derived (Phase A) and composed with an uncertainty envelope (Phase B) remains fundamentally distinct from proving behavioral reliability on the underlying task.
3. **Economic Crossover Deferred to Mature-Model Calibration (`GAUGE-04`):** Small-model (`d = 8`, `N_cal = 128`) timings establish per-gate overheads only and cannot establish where WHIR crosses over classical replay. The next economic evaluation must measure actual mature-model calibration costs once `GAUGE-04` returns.
