# BPD–PKNT-GAUGE-01: Certified Recurrent-Circuit Equivalence and Observability — Qualification Report

**Program:** `BPD–PKNT-GAUGE-01`
**Review Branch:** `MoralityLabAI/BPD` → `research/bpd-pknt-gauge-01` (branched from `f0b81303995b429b9d60b3f73bf88cec59145df2`)
**Companion PKNT Branch:** `patrickdugan/stego-bench` → `research/pknt-gauge-01` (branched from `a10e2082f8a6e43c561a46a777489f7f97d0f963`; cross-pinned commit in `receipt.json`)
**LSA-02 Anchor:** `MoralityLabAI/LoopedTransformers@21296c4892fdb8daac9f43cb9f9eee53427f1217` (`docs/lsa_typed_architecture_calculus_v0.md`)
**Group-Theoretic Reference:** Arunachalam, Dutt, and Schatzki, *Graph Isomorphism in Parameterized Quantum Polynomial Time*, `arXiv:2612.37693v1` (2026)
**Compute Spend:** `0 GPU` (100% deterministic CPU qualification, first pass). No production commitments or private model weights.

---

## 1. Executive Summary

We constructed and verified an **independent, search-free, fail-closed audit primitive** for recurrent neural circuits linking BPD observable quotients (`CAUSAL_QUOTIENT_ARG03.md`), PianoKeyNeckTie III (`antiStego/PianoKeyNeckTie/conditioned/`), LSA-02 typed recurrence schedules, and the `ListIso` / diagonal-consistency framework of `arXiv:2612.37693v1`.

| Deliverable | Location | Verification Result |
|---|---|---|
| Mathematical Foundation | [`THEORY.md`](THEORY.md) | Formalizes $\mathcal{G}_{\text{adm}}(A)$, `ListIso` diagonal intersection, Abelian ($\mathbb{F}_2^m$) & Nonabelian (Scott's lemma) consistency, 4 equivalence classes + 6 counterexamples, canonicalization complexity (not co-NP-hard), and WHIR/LogUp/BLAKE3 trust layers. |
| Lean 4.35.0 Proofs (BPD) | [`formal/GaugeEquivalence.lean`](formal/GaugeEquivalence.lean) | **22 theorems compiled with `lean -DwarningAsError=true`**, `0` `sorry`, standard kernel axioms only (`#print axioms` audited). |
| Lean 4.35.0 Proofs (PKNT) | `stego-bench:antiStego/PianoKeyNeckTie/gauge/GaugeObservability.lean` | **9 theorems compiled with `lean -DwarningAsError=true`**, `0` `sorry`, standard kernel axioms only. |
| Independent CPU Verifier & 16 Public Fixtures | [`circuits.py`](circuits.py), [`verifier.py`](verifier.py), [`fixtures.py`](fixtures.py), [`fixtures/`](fixtures/) | **16/16 fixtures match expected verdicts** (`7/7` unit tests pass in `test_verifier.py`). Strictly separates commitment integrity from semantic validity; fail-closed by default. |
| PKNT III Gauge-Invariance & BPD Audit | `stego-bench:antiStego/PianoKeyNeckTie/gauge/gauge_audit.py` | **4/4 frozen PKNT III seeds × 4 admissible gauges** preserve scores to **0 ticks ($2^{-72}$)**, exact **5/192** opposite-cue conflicts, 6-bit rounding `[5,4,4,2,2,1,0,0]`, and **60/60** affine witnesses; explicitly demonstrates **3 negative results** (unnormalized secant ratio collapse, un-transported BPD patch corruption + shear Gramian eigenvalue shift, and 108/768 sign flips under visit-inconsistent gauge). |
| WHIR / LogUp / BLAKE3 Interface | [`proof_interface.py`](proof_interface.py), [`proof_interface_results.json`](proof_interface_results.json) | Real BLAKE3 Merkle trees + real Goldilocks $\mathbb{F}_p$ LogUp checks + WHIR 100-bit security verifier model across all 16 fixtures and synthetic width scaling $d \in \{2,4,8,16,32\}$ (`3/3` unit tests pass). |
| EvalMath 64-Root Qualification | [`PREREGISTRATION.json`](PREREGISTRATION.json), [`eval_benchmark.py`](eval_benchmark.py), [`eval_results.json`](eval_results.json), [`evalmath_preflight_output.json`](evalmath_preflight_output.json) | **FAR = `0/320` (95% CP upper `0.009318`)**, **FRR = `0/128`**, **Unknown = `0/384` decidable / `64/64` ambiguous**, **Replay cross-audit = `128/128`**. Preserves **BLOCKED** wall-clock latency EvalMath preflight (`observed_worst_sham = 0.9879` on contended host CPU). |
| Reproducibility Receipt | [`receipt.json`](receipt.json), [`SHA256SUMS`](SHA256SUMS), [`make_receipt.py`](make_receipt.py) | SHA-256 locked manifest covering every source, Lean proof, fixture, preregistration, and result JSON; zero local host paths. |

---

## 2. Lean 4.35.0 Formal Verification Summary (`formal/GaugeEquivalence.lean`)

Compiled cleanly via `lean -DwarningAsError=true formal/GaugeEquivalence.lean` (exit code `0`, zero warnings, zero `sorryAx`):

- **Algebraic & Conditional Exact Equivalence:** `listIso_iff_local_inter_diagonal`, `exact_gauge_state_transport`, `exact_gauge_behavioral_equiv`, `exactQuotient_iff_factor`, `gauge_preserves_exact_quotient`, `gauge_preserves_dark_fiber_obstruction`, `gauge_preserves_predictable`.
- **Recurrent Composition Numerical Error Bounds (exact scaled `Nat`/`Int`):**
  - `recurrent_error_geometric_sum`: $e_t D^t \le L^t e_0 + D \varepsilon \sum_{j=0}^{t-1} L^j D^{t-1-j}$ for all $t \in \mathbb{N}$.
  - `contractive_geomSum_identity` & `contractive_uniform_ceiling`: when $L < D$ and $e_0 = 0$, $e_t (D - L) \le D \varepsilon$ uniformly for **all** $t \in \mathbb{N}$.
  - `neutral_geomSum_mul` & `neutral_linear_growth`: when $L = D > 0$, $e_t \le e_0 + t \varepsilon$.
  - `expansive_exact_witness`: for $L = 2D, \varepsilon = 1$, $e_t = 2^t - 1$ exactly.
  - `margin_sign_preservation`: $|s_1 - s_2| < \gamma \le |s_1| \implies (0 < s_1 \iff 0 < s_2)$.
- **Formal Non-Implication Counterexamples (CX-1 through CX-6):**
  - `cx1_behavioral_equiv_not_structural_iso` — behavioral equivalence $\not\implies$ structural isomorphism.
  - `cx2_small_step_error_flips_sign` — $\varepsilon = 1, L = 2, t = 3$ gives $e_3 = 7 > 5$, flipping output sign.
  - `cx3_uncut_agreement_diverges_under_cue` — identical readout and self-step yet opposite signs under common external cue.
  - `cx4_local_visit_iso_not_tied_iso` — local per-visit sign-flip isomorphism $\not\implies$ tied diagonal isomorphism ($\mathbb{F}_2$ obstruction).
  - `cx5_nonabelian_cycle_obstruction` — ADS26 Lemma 5.15 nonabelian factor-graph cycle inconsistency.
  - `cx6_shear_preserves_readout_breaks_linf` — unimodular shear preserves readout yet alters $\ell_\infty$ norm.
- **Verified Decidable Checker:** `verifyToyCert_sound`, `verifyToyCert_rejects_inconsistent_visit`, `verifyToyCert_rejects_illegal_sign`.

---

## 3. Public Counterexample Fixtures (`fixtures/manifest.json`)

All **16/16** public fixtures match their declared ground-truth verdicts (`test_verifier.py`: 7/7 tests OK):

| Fixture | Layer 1 (BLAKE3 Commit) | Layer 2 (LogUp Perm) | Layer 3 (Verifier Verdict) | Purpose |
|---|:-:|:-:|---|---|
| `pos_exact_tied_b4_gl2` | PASS | PASS | `ACCEPT_EXACT` | Exact 3-visit tied odd-cubic circuit under $B_4 \times \mathrm{GL}_2$ shear |
| `pos_pknt3_seed0_exact_gauge` | PASS | PASS | `ACCEPT_EXACT` | Pinned frozen PKNT III Seed 0 (44 params) under $B_6 \times (2, 1/4) \times \mathrm{GL}_2$ shear |
| `pos_approx_contractive_safe` | PASS | PASS | `ACCEPT_APPROX` | Contractive ($L < 1$) perturbation clearing decision margin |
| `neg_invalid_permutation_dup` | PASS | **FAIL** | `REJECT_INVALID_SYMMETRY` | Duplicate permutation index `[0, 1, 1, 3]` |
| `neg_illegal_relu_sign_flip` | PASS | PASS | `REJECT_INVALID_SYMMETRY` | Negative sign `-1` on ReLU hidden unit |
| `neg_singular_state_gauge` | PASS | PASS | `REJECT_INVALID_SYMMETRY` | Singular $2 \times 2$ state matrix ($\det G = 0$) |
| `neg_inconsistent_visit_assignment` | PASS | PASS | `REJECT_DIAGONAL_CONSISTENCY` | Visit 1 disagrees with Visits 0, 2 on tied block (`ListIso` diagonal failure) |
| `neg_abelian_sign_cocycle` | PASS | PASS | `REJECT_DIAGONAL_CONSISTENCY` | ADS26 §5.4 $\mathbb{F}_2^4$ sign-flip holonomy mismatch |
| `neg_nonabelian_scott_cycle` | PASS | PASS | `REJECT_DIAGONAL_CONSISTENCY` | ADS26 Lemma 5.15 $S_5$ factor-graph cycle mismatch |
| `neg_structurally_similar_behaviorally_different` | PASS | PASS | `REJECT_RECONSTRUCTION_MISMATCH` | Expansive ($L > 2$) small bias shift flipping replay output signs |
| `neg_behaviorally_equal_not_isomorphic` | PASS | PASS | `REJECT_RECONSTRUCTION_MISMATCH` | CX-1: cancelled neuron pair (0 replay diff on all inputs, not in $B_4$ orbit) |
| `neg_lipschitz_understated` | PASS | PASS | `REJECT_LIPSCHITZ_UNDERSTATED` | Prover claims $L = 0.01$ below verifier-certified $L$ |
| `neg_incomplete_evidence` | PASS | PASS | `REJECT_INCOMPLETE_EVIDENCE` | Missing `state_gauge_inverses` (default fail-closed reject) |
| `neg_tampered_commitment_valid_math` | **FAIL** | PASS | `REJECT_COMMITMENT_MISMATCH` | Valid mathematical witness with tampered BLAKE3 digest |
| `neg_valid_commitment_invalid_semantics` | PASS | PASS | `REJECT_DIAGONAL_CONSISTENCY` | CX-6: valid BLAKE3 commitment over semantically invalid witness |
| `unknown_margin_crossing_approx` | PASS | PASS | `UNKNOWN_MARGIN_UNRESOLVED` | Within parameter & readout tol, yet propagated bound $\ge$ margin $1/64$ |

---

## 4. BPD ↔ PianoKeyNeckTie III Cross-Repo Results (Pinned Public Models)

Full quantitative replay in `stego-bench` branch `research/pknt-gauge-01` (`antiStego/PianoKeyNeckTie/gauge/evidence.json`) across all **4 frozen PKNT III checkpoints** (`models.json`, seeds 0–3, 3 arms, 16 inputs, 3 cuts, exact $2^{-72}$ outward interval arithmetic):

1. **Exact Positive Invariance across all 4 admissible gauge families** (`b6_signed_perm`, `attn_dyadic_scale`, `o2_rotation_90`, `gl2_unimodular_shear`):
   - Maximum center score discrepancy across all 4 seeds × 3 arms × 16 cases × 5 visits + withdrawal suffixes: **`0` ticks ($2^{-72}$)**!
   - Withdrawal / aligned-cue conflicts: **`0/192`**; opposite-cue conflicts: exact **`5/192`** on the identical 5 keys (`s0:cache:cut2:++-`, `s0:cache:cut2:-+-`, `s3:both:cut1:-++`, `s3:both:cut2:+++`, `s3:cache:cut3:--+`).
   - 6-bit prefix-rounding failure curve: exact **`[5, 4, 4, 2, 2, 1, 0, 0]`**.
   - `score_runs` and `geometry.affine` status agreement: **`60/60`** and **`60/60`**; Seed 3 Cache `+-` two-line strip preserved identically under covariant normal transport $n' = G^{-\top}(7, 2)^\top$.
   - Independent audit cleanly separates **16/16 harmless coordinate changes** (`0` behavioral conflicts, certified gauge) from the **5 functionally significant opposite-cue state differences** (surviving all 4 gauges).
2. **Three Preserved Negative Results on PKNT III:**
   - **Negative Result A (Unnormalized Secant Prior Collapse under Attention Rescaling):** Exact score-preserving attention scaling $(\alpha, \beta) = (2^k, 2^{-k})$ changes **0 scores** and **0 queries**, yet alters unnormalized cache gap $D$ on **64/64** pairs and drives the unnormalized secant budget ratio $2 E_- D / (g_+(D + 2r))$ (with fixed $r = 2^{-22}$) below `1.0` on **`38/64` pairs at $2^{22}$** (min `0.1256`), **`59/64` at $2^{26}$** (min `0.0088`), and **`64/64` at $2^{36}$** (min `0.000008`). Secant gain bounds are therefore valid **only** relative to a covariantly transported norm/radius contract.
   - **Negative Result B (Non-Isometric Shear Breaks Un-transported BPD Patches & Gramian Eigenvalues):** Under `gl2_unimodular_shear` ($G = \begin{pmatrix}1 & 2 \\ 0 & 1\end{pmatrix}$), copying an un-transported readout-neutral BPD shift $\Delta h \perp r$ induces **`0.2502`–`0.2528` readout leakage** and corrupts successor scores across all 4 seeds, whereas the gauge-transported shift $G \Delta h$ achieves **`0.0` readout leakage** and **`0` ticks** next-score discrepancy. Meanwhile, the BPD linearized dark-to-visible observability Gramian $G_{t,k}$ retains exact **rank `1`** invariance on all 4 seeds, while its **eigenvalues shift by factor `0.2002`–`0.2227`** under shear (vs exact `1.0000` under orthogonal `o2_rotation_90`).
   - **Negative Result C (Inconsistent Visit-Specific Gauge Corrupts Recurrent Behavior):** Applying $I_2$ on visits 0–1 and shear-conjugated weights on visits 2–3 (breaking tied diagonal consistency) causes **`108 / 768` post-visit binary sign flips** and **`144.05` max absolute score error**.

---

## 5. Proof-System Interface Evaluation: WHIR / LogUp / BLAKE3 (`proof_interface_results.json`)

Evaluated over Goldilocks $\mathbb{F}_p$ ($p = 2^{64} - 2^{32} + 1$, extension $\mathbb{F}_{p^2}$, 100-bit conjectured security, rate $\rho_0 = 1/4$, folding $k = 4$, BLAKE3 Merkle commitments). **Public fixtures only; no production commitments or private weights.**

### 5.1 Scaling Projection on Public Synthetic Tied Circuits ($T = 4$, $m = 2d$)

| State Dim $d$ | Hidden $m$ | Witness Field Elems | Arithmetic Constraints | LogUp Lookups | Padded Log-Vars | WHIR Proof (KB) | Verifier BLAKE3 Hashes | Measured CPU BLAKE3 Work (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 72 | 125 | 36 | 9 | 20.03 | 450 | 0.525 |
| 4 | 8 | 224 | 385 | 112 | 10 | 26.34 | 450 | 0.552 |
| 8 | 16 | 768 | 1,313 | 384 | 12 | 41.31 | 890 | 1.083 |
| 16 | 32 | 2,816 | 4,801 | 1,408 | 14 | 50.94 | 990 | 1.188 |
| 32 | 64 | 10,752 | 18,305 | 5,376 | 16 | 65.72 | 1,433 | 1.827 |

For the pinned **PKNT III Seed 0** fixture (`pos_pknt3_seed0_exact_gauge`): `64` witness field elements (`512` raw bytes), `154` arithmetic constraints, `40` LogUp lookups, `20.03 KB` estimated WHIR proof, `450` verifier BLAKE3 hashes (`0.536 ms` measured CPU BLAKE3 work vs `2.158 ms` direct exact rational Python verification).

### 5.2 Numerical Error vs 90-Digit `mpmath` Oracle Across Horizons $T \in \{1, 2, 4, 8\}$

| Horizon $T$ | IEEE-754 `float64` Max Abs Err | Goldilocks Q32.32 Field Max Abs Err | Q16.16 LUT-Level Max Abs Err |
|---:|---:|---:|---:|
| 1 | $2.91 \times 10^{-17}$ | $1.70 \times 10^{-10}$ | $7.79 \times 10^{-6}$ |
| 2 | $2.91 \times 10^{-17}$ | $2.17 \times 10^{-10}$ | $9.75 \times 10^{-6}$ |
| 4 | $7.65 \times 10^{-17}$ | $2.68 \times 10^{-10}$ | $1.15 \times 10^{-5}$ |
| 8 | $1.42 \times 10^{-16}$ | $3.00 \times 10^{-10}$ | $1.22 \times 10^{-5}$ |

**Commitment vs Semantic Separation Confirmed:** On `neg_valid_commitment_invalid_semantics`, Layer 1 BLAKE3 commitment passes (`True`) and Layer 2 per-visit LogUp permutation passes (`True`), yet Layer 3 diagonal consistency rejects (`False`). On `neg_tampered_commitment_valid_math`, Layer 1 fails (`False`) while Layer 2 passes (`True`).

---

## 6. EvalMath 64-Independent-Root Qualification Gates (`eval_results.json`)

Preregistration [`PREREGISTRATION.json`](PREREGISTRATION.json) was frozen before execution (`64` independent synthetic roots × `7` matched arms = `448` certificates; `16`-input exact rational replay oracle per root). **Metrics are reported uncollapsed:**

### 6.1 Uncollapsed Audit & Soundness Gates (All Deterministic Gates PASS)

| Metric | Observed Result | Denominator | Gate Status |
|---|---:|---:|---|
| **False Acceptance (FAR)** | **`0`** (`0.00%`, 95% Clopper–Pearson upper `0.009318`) | 320 (256 neg + 64 ambig) | **PASS** |
| **False Rejection (FRR)** | **`0`** (`0.00%`) | 128 certifiable positives | **PASS** |
| **Unknown Outcomes (decidable arms)** | **`0`** (`0.00%`) | 384 decidable cases | **PASS** |
| **Unknown Outcomes (margin-ambiguous control)** | **`64`** (`100.00%` conservative abstention) | 64 ambiguous controls | **PASS** |
| **Coverage (decidable arms)** | **`384`** (`100.00%`) | 384 | **PASS** |
| **Coverage (overall across all 7 arms)** | **`384`** (`85.71%`; remainder = 64 required abstentions) | 448 | **RECORDED** |
| **Exact Replay Cross-Audit (accepted certs)** | **`128 / 128`** decision match (`64 / 64` exact = `0` score diff) | 128 accepted | **PASS** |

### 6.2 Exact Replay vs Certificate Verifier Latency & Preserved Negative EvalMath Wall-Clock Preflight

| Arm / Statistic | Certificate Verifier Latency (ms) | Exact 16-Input Replay Latency (ms) |
|---|---:|---:|
| All arms — Median | **17.93** | **152.96** |
| All arms — Mean | 55.80 | 309.31 |
| All arms — p95 | 137.35 | 1,032.35 |
| `pos_exact_gauge` paired root speedup | Median **`5.31×`**, Mean **`13.92×`**, Min **`0.034×`**, Max **`463.95×`** | — |

**Preserved Negative / Blocked EvalMath Preflight (`evalmath_preflight_output.json`):**
Running the official `EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --strict --report` on the 64-root wall-clock normalized latency savings (`mean_pilot_effect = +0.7153`, `sigma = 0.3620`) returned **`statistical_gate: BLOCKED` / `verdict: TARGET_BELOW_EFFECT_FLOOR` (`exit code 2`)**. Why: on the shared multi-agent Windows host (~18 concurrent Python jobs), a single OS preemption spike (`2581 ms` vs repeat run) pushed the nonparametric 95/95 sample-maximum sham floor (`order_statistic_rank = 64`) to `observed_worst_sham = 0.9879`, exceeding both the `0.50` target and the `0.7153` mean savings. **We preserve this blocked wall-clock preflight verbatim**: certifying wall-clock latency under EvalMath's strict 95/95 sample-maximum sham floor requires isolated CPU benchmarking or deterministic operation-count/process-time telemetry rather than shared-host wall-clock timers.

---

## 7. Complexity Assessment and Non-Claims

- **Canonicalization complexity is NOT co-NP-hard:** Exact certificate verification is in deterministic $\mathsf{P}$; generic distinct-signature canonicalization is $O(m \log m)$; worst-case exact structural isomorphism / canonicalization is Graph/String Isomorphism equivalent ($\mathsf{NP} \cap \mathsf{coAM}$, quasipolynomial $2^{O((\log n)^c)}$, bounded-degree classical $n^{O(\log d)}$ and quantum FPT $\mathrm{poly}(n) d^{O(\log d)}$ per ADS26 — not co-NP-hard unless $\mathsf{PH}$ collapses). Hardness enters only in *approximate QAP weight alignment* ($\mathsf{NP}$-hard), *arbitrary external `ListIso`* ($\mathsf{NP}$-complete), and *behavioral circuit equivalence* ($\mathsf{coNP}$-complete).
- **Non-claims:** This qualification establishes a defensible structural and finite-observability audit primitive over declared public circuits. It does **not** establish model intent, absence of covert/steganographic channels, global neural correctness, or deployment equivalence of uninspected private weights.

---

## 8. Replay Commands

```bash
lean -DwarningAsError=true research/bpd_pknt_gauge_01/formal/GaugeEquivalence.lean
python research/bpd_pknt_gauge_01/fixtures.py
python research/bpd_pknt_gauge_01/proof_interface.py
python research/bpd_pknt_gauge_01/eval_benchmark.py
python -m unittest discover -s research/bpd_pknt_gauge_01 -p 'test_*.py' -v
(cd research/bpd_pknt_gauge_01 && sha256sum -c SHA256SUMS)
```
