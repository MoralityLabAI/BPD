# GAUGE-WHIR-04 — Mature-Model Certification Economics Report

- **Branch:** `review/gauge-whir-04` (branched from `GAUGE-WHIR-03` @ `6bcbaba8ce96c5852445cabaa4843ff35c3aefe4`; all earlier `review/gauge-whir-01..03`, `research/bpd-gauge-04`, and active `GAUGE-05` tracks preserved untouched)
- **Frozen Mature-Model Anchor:** `BPD-GAUGE-04` @ `4706a6e57e8bef353cf41fb02ef2292728d91039` (`7/7` vendored receipts SHA-256 verified, `0` mismatches; **zero new model runs, zero steering, zero paid compute**)
- **Implementation & Formal Proofs:** `research/gauge_whir_04/` (CPU-only safe Rust `#![forbid(unsafe_code)]`) + `formal/GaugeWhir04.lean` (Lean 4.35.0, `lean -DwarningAsError=true`, **10 theorems**, zero `sorry`, constructive/standard axioms only)
- **Cryptographic Backends:**
  - **WHIR+LogUp:** `Client-Side-Proving/Plonky3@458ef546a251ab4d9d73c453d24a414334786ca0` (`p3-whir`, 100-bit `SecurityAssumption::JohnsonBound`, `pow_bits = 12`, Goldilocks $p = 2^{64} - 2^{32} + 1$, BLAKE3-256, **`zero_knowledge = false`**)
  - **Signed Receipts:** RFC 8032 Ed25519 (`ed25519-dalek` 2.2.0 — attester identity only, zero algebra proof)

---

## 1. Executive Economic Verdict

> **Verdict:** **`BANK_GAUGE_WHIR_04_AND_STOP_PROOF_SYSTEM_EXPANSION`**  
> **Crossover Demonstrated on Real Mature-Model Measurements (`Nanbeige-4.2-3B-NPU` & `Nanbeige-4.3-3B-BF16`):** **`NO` (`false`)**

Extracting measured wall-clock costs from the frozen `BPD-GAUGE-04` (`4706a6e5`) Nanbeige receipts exposes the central economic reality of mature-model certification:

1. **97.1%–98.9% of mature-model cost is activation acquisition, which post-acquisition WHIR proofs do NOT prove.**
   - On `nanbeige-4.2-3b-npu` (`Q4_1` XDNA2 NPU, `N_cal=96, N_eval=96`), model load + activation acquisition takes **`169.88 s`** (`15.27 s` load + `88.04 s` cal + `66.57 s` eval).
   - On `nanbeige43-3b-bf16` (`BF16` CPU, `N_cal=64, N_eval=64`), model load + activation acquisition takes **`357.49 s`** (`33.12 s` load + `148.98 s` cal + `175.39 s` eval).
   - Because `GAUGE-WHIR-03/04` proves algebra over *already-extracted* projected activations (`W3_G1..G6`) — NOT the 3B-parameter transformer forward pass (`~10^{12}` FLOPs/root) — comparing WHIR verification (`22.9–33.4 ms`) against full 3B replay (`170–357 s`) conflates **assurance scope** (`MAM-01` Axis 3; formally proved in Lean Theorem 7, `same_scope_post_acq_replay_dominance`).
2. **Under matched post-acquisition assurance scope, classical artifact replay (`R1B`) dominates batched WHIR (`R3B`) on EVERY measured mature-model point.**
   - **`nanbeige-4.2-3b-npu` (`N_cal=96, Q=96`):** Classical post-acquisition projected replay + D2 disjointness takes **`0.712 ms`** and **`34.3 KB`** vs. batched WHIR **`22.86 ms`** (`32.1x` slower, `416.1 ms` total prove) and **`130.9 KB`** (`3.82x` larger).
   - **`nanbeige43-3b-bf16` (`N_cal=64, Q=64`):** Classical replay + D2 takes **`0.464 ms`** and **`22.9 KB`** vs. batched WHIR **`33.38 ms`** (`72.0x` slower) and **`115.1 KB`** (`5.03x` larger).
3. **Batching Phase B works dramatically — yet still cannot create a same-scope latency crossover.**
   - Packing all `B = 96` eval queries into a **single** `p3-whir` proof cuts Phase B verification by **`6.3x`** (`0.135 ms/q`) and proof size by **`12.0x`** (`0.76 KB/q`, `72.9 KB` total) relative to unbatched `B = 1` (`9.09 KB/q`), while cryptographically blocking a 1-of-64 `UNKNOWN → ACCEPT` forgery inside the batch.
   - Even projecting out to `N_cal = 65,536, Q = 4,096` (`MODEL_PROJECTION`, NOT measured), batched WHIR remains **`3.3x` slower** than classical post-acquisition replay (`860 ms` vs. `258 ms`); only bandwidth vs. shipping 44-visit `Z_cal` crosses over around `N_cal >= 16,384` (`0.42x`), and only if Phase A commits to `Z_cal` without transmitting it.
4. **Actionable Engineering Decision:** **Bank `GAUGE-WHIR-04` and stop proof-system expansion.** Retain the permanent, high-value non-SNARK deliverables — the **provenance contract**, **D2 independent example-disjointness certificates** (`0.687 ms`, `6.27 KB` for `96+96`), **MAM-01 three-axis accounting**, and **classical replay / Ed25519 receipts** — while keeping the active **`GAUGE-05`** reliability experiment completely separate (its future findings can update the qualification contract without rewriting `GAUGE-04` evidence).

---

## 2. Measured Frozen Nanbeige Cost Decomposition (`MEASURED_NANBEIGE`)

Extracted verbatim from `fixtures/gauge_04/cohort_1_nanbeige42_npu_results.json` and `cohort_2_nanbeige43_bf16_results.json` (`4706a6e5`, zero new model runs):

| Stage | Cohort 1: `nanbeige-4.2-3b-npu` (`Q4_1` XDNA2 NPU, `N_cal=96, N_eval=96`, `d=3072`, `44` visits) | Cohort 2: `nanbeige43-3b-bf16` (`BF16` CPU, `N_cal=64, N_eval=64`, `d=3072`, `44` visits) | Source Tag | Certified by Post-Acq WHIR? |
|---|---:|---:|---|---|
| Model load (one-time) | `15.27 s` | `33.12 s` | `MEASURED_NANBEIGE` | **NO** |
| Calibration activation acquisition (`44` visits) | `88.04 s` (`917.1 ms/root`) | `148.98 s` (`2,327.8 ms/root`) | `MEASURED_NANBEIGE` | **NO** |
| Eval activation acquisition | `66.57 s` (`693.5 ms/root`) | `175.39 s` (`2,740.4 ms/root`) | `MEASURED_NANBEIGE` | **NO** |
| Perturbation audit (`n=8` cal roots × 3 $\varepsilon$) | `35.96 s` (`4,495 ms/root`) | N/A | `MEASURED_NANBEIGE` | **NO** |
| Full `GAUGE-04` diagnostic observer (`13` SVDs + `200` boot + `3` `GL_3072` transforms) | `5.090 s` (`53.02 ms/eval`) | `4.101 s` (`64.08 ms/eval`) | `MEASURED_NANBEIGE` | Optional diagnostics |
| Raw `H_cal_44` (`fp32`) vs. projected `Z_cal` (`fp32`) footprint | `49.5 MB` vs. `16.5 KB` | `33.0 MB` vs. `11.0 KB` | Exact size | Projected `Z_cal` / `y01` only |
| Narrow projected metric fitting (`W3_G1..G4`, pure Rust) | `0.0128 ms` | `0.0142 ms` | `MEASURED_CLASSICAL_RUST` | **YES** (Phase A) |
| Narrow batched query gate (`W3_G5..G6`, pure Rust) | `0.0127 ms` (`Q=96`) | `0.0645 ms` (`Q=64`) | `MEASURED_CLASSICAL_RUST` | **YES** (Batched Phase B) |
| Independent D2 example disjointness (`SortedUnion`) | `0.687 ms` (`6.27 KB`) | `0.385 ms` (`4.20 KB`) | `MEASURED_GAUGE04_SPLITS` | **YES** (D2 / D3) |

---

## 3. Independent Example/Root-Disjointness Evidence & Adversarial Audit

Unequal dataset hashes (`cal_split_blake3 != eval_split_blake3`) establish distinct artifacts, **not** disjoint underlying examples. See [`DISJOINTNESS_SPEC.md`](DISJOINTNESS_SPEC.md) and `results/disjointness_audit.json`:

### 3.1 Validation Cost Benchmarks (D1 vs. D2 vs. D3)

| Split / Scale | Source Tag | D1 Classical Set (ms / raw KB) | D2 Sorted-Union Cert (ms / binary KB) | D2 + Ed25519 (ms) | D3 WHIR Disjoint (gates / prove ms / verify ms / KB) |
|---|---|---:|---:|---:|---:|
| `gauge04_cohort1_96_plus_96` (`96+96`) | `MEASURED_GAUGE04_SPLITS` | `0.449` / `35.1` | **`0.687` / `6.27`** | `1.401` | `12,226` / `166.9` / `18.80` / `81.7` |
| `gauge04_cohort2_64_plus_64` (`64+64`) | `MEASURED_GAUGE04_SPLITS` | `0.332` / `23.2` | **`0.385` / `4.20`** | `0.288` | `8,130` / `91.2` / `12.63` / `64.0` |
| `synthetic_scale_256_plus_256` (`256+256`) | `MEASURED_SYNTHETIC_SCALE` | `1.135` / `44.2` | `1.213` / `16.58` | `1.437` | `32,706` / `191.3` / `110.20` / `101.8` |
| `synthetic_scale_1024_plus_1024` (`1024+1024`) | `MEASURED_SYNTHETIC_SCALE` | `10.818` / `180.2` | `19.371` / `66.08` | `18.406` | not run (CPU budget) |

### 3.2 `4/4` Adversarial Disjointness Cases + `19/19` Statement-Contract Vectors
- **`adv_01_unequal_hashes_1_shared_prompt`:** Copying 1 calibration prompt into the eval split under a renamed `root_id` yields **unequal file hashes** (`naive_hash_inequality_only_would_accept = true`), yet **D1, D2, and D3 ALL reject fail-closed (`REJECT_EXAMPLE_OVERLAP_DETECTED`)**.
- **`adv_02_internal_duplicate_within_cal`:** Duplicate calibration prompt rejected by D1, D2, and D3.
- **`adv_03_tampered_sorted_union_partition_bit`:** Flipping 1 `partition_bit` in D2 rejected (`REJECT_COMMITMENT_MISMATCH`).
- **`adv_04_tampered_whir_disjoint_proof_bitflip`:** Flipping 1 bit in D3 WHIR proof rejected (`REJECT_CRYPTO_PROOF_INVALID`).
- **Contract Vectors (`batched_whir_and_vectors.json`):** **`19/19` matched** — `18/18` frozen `GAUGE-04` `whir_03_vectors_results.json` exact + 19th mandatory `neg_hashes_only_missing_disjointness_cert` → `REJECT_MISSING_DISJOINTNESS_EVIDENCE`.

---

## 4. Batched WHIR+LogUp Scaling (`MEASURED_WHIR_BENCHMARK`)

### 4.1 Projected Phase A Scaling (`W3_G1..G4`: Provenance + Disjointness Binding + `N_cal` Sample Moments + Cleared Schur + `6×6` $LDL^\top$)
- `N_cal = 64` (C2 profile): `2,610` gates, `48.1 KB`, `58.4 ms` prove / `7.77 ms` verify (vs. `0.0142 ms` classical fit).
- `N_cal = 96` (C1 profile): `2,808` gates, `51.7 KB`, `275.3 ms` prove / `9.23 ms` verify (vs. `0.0128 ms` classical fit).
- `N_cal = 256`: `3,786` gates, `74.7 KB`.
- `N_cal = 1024`: `8,412` gates, `98.9 KB`, `242.9 ms` prove / `32.12 ms` verify.

### 4.2 Batched Phase B Scaling (`B = 1..96` Queries in ONE Proof, Realistic `80.2% UNKNOWN` Mix)

| Batch `B` | Gates | WHIR Prove (ms) | WHIR Verify (ms) | WHIR ms/q | WHIR KB | WHIR KB/q | Speedup vs. `B=1` | Size Red. vs. `B=1` | R1B Classical (ms) | R2 Ed25519 (ms / KB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 96 | 68.8 | 0.84 | 0.843 | 9.1 | 9.09 | 1.0x | 1.0x | 0.0127 | 0.089 / 1.78 |
| 4 | 384 | 25.4 | 1.45 | 0.363 | 21.6 | 5.40 | 2.3x | 1.7x | 0.0148 | 0.141 / 2.48 |
| 8 | 768 | 19.6 | 3.20 | 0.400 | 26.8 | 3.34 | 2.1x | 2.7x | 0.0447 | 0.154 / 3.42 |
| 16 | 1536 | 30.9 | 3.44 | 0.215 | 38.0 | 2.37 | 3.9x | 3.8x | 0.0142 | 0.241 / 5.29 |
| 32 | 3072 | 52.0 | 9.46 | 0.296 | 46.5 | 1.45 | 2.9x | 6.3x | 0.0163 | 0.168 / 9.02 |
| 64 | 6144 | 144.0 | 14.14 | 0.221 | 61.8 | 0.97 | 3.8x | 9.4x | 0.0645 | 0.371 / 16.50 |
| **96** | **9216** | **140.8** | **12.95** | **0.135** | **72.9** | **0.76** | **6.3x** | **12.0x** | **0.0127** | **0.633 / 23.97** |

- **Single-Query Batch Non-Coercion Verified:** Flipping just **1 of 64** `UNKNOWN` queries inside the `B = 64` batch to `ACCEPT` caused proving to reject fail-closed (`batch_1_of_64_unknown_forge_blocked = true`).

---

## 5. Crossover Surface (Measured vs. Projected Strictly Separated)

See full table in [`results/CROSSOVER_AND_ECONOMIC_VERDICT.md`](results/CROSSOVER_AND_ECONOMIC_VERDICT.md) and `results/crossover_surface_and_mam01.json`:

| Point | Source Tag | `N_cal` / `Q` | R1A Full 3B Replay (**Stronger Scope**) | R1B Post-Acq Replay (**Same Scope**) | R2 Ed25519+D2 (**Weaker Math**) | R3B Batched WHIR+D2 (**Same Scope**) | R3B / R1B Ratio (ms / KB) | Same-Scope Latency Crossover? |
|---|---|---|---:|---:|---:|---:|---:|---|
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `1` | `104.00 s` | `0.712 ms` / `22.9 KB` | `0.776 ms` / `8.0 KB` | `10.76 ms` / `67.1 KB` | `15.1x` / `2.93x` | **NO** |
| `nanbeige-4.2-3b-npu` | `MEASURED_NANBEIGE_PLUS_WHIR` | `96` / `96` | `169.88 s` | `0.712 ms` / `34.3 KB` | `1.320 ms` / `30.2 KB` | `22.86 ms` / `130.9 KB` | `32.1x` / `3.82x` | **NO** |
| `nanbeige43-3b-bf16` | `MEASURED_NANBEIGE_PLUS_WHIR` | `64` / `1` | `184.84 s` | `0.412 ms` / `15.3 KB` | `0.474 ms` / `6.0 KB` | `20.08 ms` / `62.3 KB` | `48.7x` / `4.07x` | **NO** |
| `nanbeige43-3b-bf16` | `MEASURED_NANBEIGE_PLUS_WHIR` | `64` / `64` | `357.49 s` | `0.464 ms` / `22.9 KB` | `0.756 ms` / `20.7 KB` | `33.38 ms` / `115.1 KB` | `72.0x` / `5.03x` | **NO** |
| `N=1024, Q=1024` | **`MODEL_PROJECTION`** | `1024` / `1024` | `1,664.5 s` | `7.60 ms` / `365.0 KB` | `14.29 ms` / `329.8 KB` | `171.0 ms` / `946.5 KB` | `22.5x` / `2.59x` | **NO** |
| `N=16384, Q=1024` | **`MODEL_PROJECTION`** | `16384` / `1024` | `15,750.9 s` | `64.61 ms` / `3,500 KB` | `69.25 ms` / `824.8 KB` | `246.4 ms` / `1,472.9 KB` | `3.8x` / **`0.42x`** | **NO** (BW only) |
| `N=65536, Q=4096` | **`MODEL_PROJECTION`** | `65536` / `4096` | `62,957.6 s` | `258.4 ms` / `14,000 KB` | `276.4 ms` / `3,275 KB` | `860.4 ms` / `5,504 KB` | `3.3x` / **`0.39x`** | **NO** (BW only) |

---

## 6. MAM-01 Three-Axis Separation & Explicit Reliability Boundaries

Applying `MAM-01` (**statement accuracy**, **resource cost**, and **assurance scope** are strictly independent axes; empirical reliability failures and `UNKNOWN` states remain explicit):

| Regime | Axis 1: Statement Accuracy | Axis 2: Resource Cost (C1 `Q=96` / C2 `Q=64`) | Axis 3: Assurance Scope | Empirical Behavioral Reliability (`GAUGE-04`, External!) |
|---|---|---|---|---|
| **R1A Full Model Replay** | Exact `f64`, $\mathrm{GL}_{3072}$ drift $\le 3.2\times 10^{-12}$, `80.2%`/`75.0%` empirical `UNKNOWN`, `100%` formal `UNKNOWN` at $\varepsilon \ge 10^{-2}$ | `169.88 s` (NPU) / `357.49 s` (CPU BF16) | **STRONGEST:** checks 3B forward passes + metric fitting + D1/D2 disjointness + query gate | **C1 (`nanbeige-4.2-3b-npu`):** `NO LIFT` (`intr_combined` AUROC `0.6946` vs. output `0.7278`, $\Delta\text{AUROC} = -0.0331$, EvalMath `BLOCKED`). **C2 (`nanbeige43-3b-bf16`):** mixed (`ΔAURC CI95 [+0.0069, +0.1201]` at 50–60% cov, `intr_late_agree` `0.7731`), **Brier/ECE `BLOCKED` by permuted-loop sham on BOTH cohorts.** |
| **R1B Post-Acq Projected Replay + D2** | Exact integer/f64 `W3_G1..G6`; `19/19` vectors; `0` coerced `UNKNOWN`s | **`0.712 ms` / `34.3 KB`** (C1) \| **`0.464 ms` / `22.9 KB`** (C2), CPU-only | **EXACT SAME SCOPE AS WHIR:** checks post-acquisition moments, Schur, `6×6` $LDL^\top$, D2 disjointness & query gate; trusts collector for 3B forward pass | External (not certified by artifact replay) |
| **R2 Ed25519 Signed + D2** | Verifies signer identity + D2 sorted-union disjointness; **ZERO** covariance/Schur/$LDL^\top$ algebra | `1.320 ms` / `30.2 KB` (C1) \| `0.756 ms` / `20.7 KB` (C2) | **WEAKEST MATH SCOPE:** trusts attester key for both 3B forward passes AND metric math | External (not certified by signature) |
| **R3B Batched WHIR+LogUp + D2** | 100-bit `JohnsonBound` succinct proof (`zero_knowledge = false`); blocks 1-of-64 `UNKNOWN` forge | `22.86 ms` / `130.9 KB` (C1) \| `33.38 ms` / `115.1 KB` (C2); `141–275 ms` prove | **SAME POST-ACQ SCOPE AS R1B** (witness-free for `L,D`, non-ZK); still trusts collector for 3B forward pass! | External (not certified by WHIR proof; `GAUGE-05` preserved as separate track) |

---

## 7. Lean 4.35.0 Formalization (`formal/GaugeWhir04.lean`)

Verified with `lean -DwarningAsError=true` (`0` warnings, `0` `sorry`, constructive/standard axioms only: `propext`, `Quot.sound`, or none):
1. `sorted_strict_union_implies_disjoint` — Strictly ascending tagged union `u : List (Nat × Bool)` strictly implies zero calibration/evaluation overlap (`∀ x, (x, false) ∈ u → (x, true) ∉ u`).
2. `sorted_strict_union_no_internal_duplicates` — Strictly ascending tagged union also rules out duplicate examples within each split.
3. `unequal_splits_insufficient_for_disjointness` — Constructive witness showing `A ≠ B` can still satisfy `∃ x, x ∈ A ∧ x ∈ B`.
4. `batched_phase_b_soundness` — Batched verification certifies all four uncertainty gates on every `ACCEPT` query in the batch.
5. `batched_single_forged_unknown_rejected` — Even ONE forged `UNKNOWN → ACCEPT` query invalidates the entire batch.
6. `lagrange_2d_schur_nonneg` — Cleared-denominator Lagrange identity proving $V_{00}V_{11} - V_{01}^2 \ge 0$.
7. `goldilocks_u60_disjointness_no_wraparound` — Proves $2^{60} < p/2$ and $p - 1 \ge 2^{60}$ in Goldilocks.
8. `same_scope_post_acq_replay_dominance` — Proves that whenever `tReplayPostAcq < tWhirVerify`, classical post-acquisition replay dominates WHIR regardless of how large activation acquisition `tAcq` is.
9. `batching_strictly_reduces_fixed_overhead` — Proves batching `B ≥ 2` strictly reduces fixed per-opening overhead.
10. `mam01_three_axis_independence` — Constructive witnesses separating MAM-01's axes.

---

## 8. Preservation of `GAUGE-05` Track, Standardization Handoff & Banking Decision

- **Proof-system expansion stops here (`BANK_GAUGE_WHIR_04_AND_STOP_PROOF_SYSTEM_EXPANSION`).** Revisit SNARK/WHIR proof systems only if a future requirement demands *either* (a) proving the neural forward pass itself (verifiable inference) or (b) bandwidth-constrained auditing of `N_cal >= 16,384` post-acquisition calibration sets where raw projected states cannot be shipped.
- **Reusable Product Artifact (ControlTower & EvalMath Standardization):** The durable artifact from `GAUGE-WHIR-01..04` is the **provenance + D2 sorted-union disjointness contract** (paired with classical replay / Ed25519 receipts and MAM-01 three-axis accounting), not the WHIR proof engine. When standardizing this contract for **ControlTower** and **EvalMath** receipts, keep explicit that **hash witnesses establish exact normalized-example separation, not semantic independence** (near-duplicate paraphrases or shared templates require separate generation-level/semantic audits).
- **`GAUGE-05` preserved untouched as a separate reliability track:** Its future empirical results can update the measurement qualification contract without rewriting `GAUGE-04` (`4706a6e5`) or `GAUGE-WHIR-04` evidence.
