# BPD-CYBORG-03 Protocol: Unlabeled Per-Visit 24D I/O Interface Calibration of the Frozen 4-State FSM on Disjoint Fresh Tied Roots

**Status:** Frozen pre-readout preregistration (committed prior to training any `[401..464]` root or running any readout).
**Parent lineage:** Stacked strictly on `BPD-CYBORG-02` (`#430`, commit `95f0a13f99472a93e67cb017aed77359bc36e8f6`) and `BPD-CYBORG-01` (`#428`, commit `d02a4a3d86b925e88168e59e073092e4202b703d`). Neither parent directory nor `research/lean_mechinterp/lvmi02/` is modified. Kept strictly separate from untied 8D studies (`#427` / `#429`).

---

## 1. Scientific Motivation & Falsifiable Hypothesis

`BPD-CYBORG-02` (`#430`) tested output-only calibration (`96` ints) on `n = 64` fresh tied roots (`seeds = [301..364]`): it achieved a `100.00%` (`64/64`) sweep at Visit 2 (`+15.23 pp` over shared) but **failed at Visit 3 (`57.71%` vs `60.11%` shared, `18/64` exact zeros)** and tied a gauge-invariant state-shift wrong-rule control (`Q4`). Post-hoc mechanistic diagnosis identified two independent Visit-3 bottlenecks:
1. **`H_2 ≠ H_3` readout-frame shift:** Fitting Visit-2 output prototypes (`P_v2`) optimizes `H_2 → Visit 3` compatibility (`64/64`) at the expense of direct readout-head compatibility (`46/64`), while unchained Visit-3 fitting (`v3_sep`) is corrupted by Visit-3 input errors.
2. **Visit-3 2D input-slice shrinkage (`H_2[3][0:2]`):** `LVMI-02`'s `v1_causal_iit` pins `H_1[3][0:2]` (`100.0%` separable) but not `H_2[3][0:2]`; across seeds, the tied block shrinks `H_2[3][0:2]` and routes state across the remaining `22` persistent dimensions (`Tokens 0, 1` and `Token 3[2:8]`).

**Primary Hypothesis (`BPD-CYBORG-03`):** Keeping the **48 transition rules** and **8 Visit-1 2D input centroids** from `#428` 100% frozen, and keeping every target model and its native readout head 100% frozen, a tiny per-root **unlabeled 24D I/O interface calibration** (`192` integers total: `P_v2` [`4 × 24`] reused as both Visit-2 output prototypes and Visit-3 24D input centroids, plus chained `P_v3` [`4 × 24`] Visit-3 output prototypes) fitted strictly on `N_cal = 16` disjoint `TRANSPORT_FIT_OPS` prefixes (`0` `DEV_OPS`, `0` oracle labels, `0` readout-head queries) will:
- preserve full-24D (`0%` complement leakage) complete continuation signatures and resets at **both** Visit 2 and Visit 3 (`>= 90%` `rev_sim`, `>= 95%` `rst_sim`),
- rescue Visit-3 failures and eliminate exact-zero collapses on a **new, completely disjoint cohort of `n = 64` fresh tied roots (`seeds = [401..464]`)**,
- decisively defeat **non-isomorphic wrong-rule controls** given identical unlabeled calibration, and
- retain `>= 1.25×` amortized CPU end-to-end speedup at `N = 1,000` trajectories **including both calibration and the 24D nearest-centroid Visit-3 input encoder**.

---

## 2. Cohorts, Disjointness & Evidence Boundary

- **Primary fresh development cohort (`n = 64` independent tied roots):** `seeds = [401..464]`, trained independently using `LVMI-02`'s exact tied 3-visit `v1_causal_iit` recipe (`steps = 2400`, `lr = 0.015`, cosine schedule, float64 STE, independent per-root RNG and gradient clipping, verified for `0`-mismatch exact integer parity against `lvmi02/model.py`). Strictly disjoint from `transport_fit` `[10..17]`, `#428` `[101..112]`, and `#430` `[301..364]`. Full ITT (`0` roots dropped).
- **Evidence boundary:** `fresh_development_evidence_only`, `heldout_sealed = false`, `confirmation_authorized = false`. No sealed confirmation cohort is created or touched.
- **Separate exposed sanity diagnostic (`[101..112]`):** Evaluated in a strictly separate JSON (`exposed_cyborg01_diagnostic.json`) solely to assert bit-exact reproduction of `#428`'s published baselines and inspect rescue behavior on `#428`'s 3 zero roots (`102, 106, 110`) and `112`. Excluded from all primary gates and EvalMath inputs.

---

## 3. Unlabeled Per-Visit 24D I/O Interface Calibration (`cal_24d_io`)

### 3.1 Strictly Disjoint Unlabeled Prefix Banks (`TRANSPORT_FIT_OPS` only)
- `CAL_PREFIXES_8`: `8` prefixes (`s0 ∈ {0..3}`, `op1 = "REF0"`, `op2 ∈ {"REF0", "REF1"}`, `op3 = "REF0"`).
- `CAL_PREFIXES_16` (**primary**): `16` prefixes (`s0 ∈ {0..3}`, `op1 = "REF0"`, `op2 ∈ {"REF0", "REF1", "REF2", "REF3"}`, `op3 = "REF0"`).
- `CAL_PREFIXES_32`: `32` prefixes (`s0 ∈ {0..3}`, `nu ∈ {0, 1}`, `op1 = "REF0"`, `op2 ∈ {"REF0", "REF1", "REF2", "REF3"}`, `op3 = "REF0"`).
- Every prefix uses **only `TRANSPORT_FIT_OPS`** at Visits 1, 2, and 3 (`0` overlap with `DEV_OPS` or `PRIMARY_PREFIXES_32`).

### 3.2 Chained Unlabeled Calibration Procedure (Zero Labels, Zero Head Queries)
For each `(s0, nu, op1, op2)` in `CAL_PREFIXES_N` with `op3 = "REF0"`:
1. Compute native `H_1 = visit1_state(mdl, (s0, nu, op1))`, `H_2 = step_visit(mdl, H_1, op2, 1)`, `H_3 = step_visit(mdl, H_2, "REF0", 2)` (`3 × N_cal` native block calls; native readout head is never invoked).
2. Encode Visit-1 state using the frozen `#428` 8-int centroids: `q_1 = argmin_q ||H_1[3][0:2] - c_v1[q]||_2^2`.
3. Chain strictly through the frozen `#428` 48-entry transition table: `q_2 = T[q_1, op2]`, `q_3 = T[q_2, "REF0"]`.
4. Compute integer round-half-away-from-zero means of `flatten_persistent(H_2)` by `q_2` (`P_v2[4][24]`, `96` ints) and `flatten_persistent(H_3)` by `q_3` (`P_v3[4][24]`, `96` ints).

### 3.3 Full-24D Replacement Deployment (`0%` Complement Leakage)
- **Visit 2 replacement (`full_bundle_24d`):** Encode `H_1[3][0:2]` via frozen `c_v1` → `q_2 = T[q_1, op2]` → replace all 24 persistent coordinates of `H_2` with `P_v2[q_2]` (Token 2 zeroed; native Visit-2 block not executed).
- **Visit 3 replacement (`full_bundle_24d`):** Encode native `flatten_persistent(H_2)` via **24D nearest-centroid lookup against `P_v2`** (`q_2_hat = argmin_q ||H_2_24d - P_v2[q]||_2^2`) → `q_3 = T[q_2_hat, op3]` → replace all 24 persistent coordinates of `H_3` with `P_v3[q_3]` (native Visit-3 block not executed; native readout head reads `H_3`).
- **Secondary multi-visit arm (`fsm_both_v2_v3_n16`):** Replaces **both** Visit 2 and Visit 3 simultaneously (Visit 1 native → V2 FSM emits `P_v2[q_2]` → V3 FSM encodes `P_v2[q_2]` and emits `P_v3[q_3]` → frozen native readout head).

---

## 4. Comparators & Non-Isomorphic Controls

1. **`intact`**: Native untouched 3-visit exact-integer transformer.
2. **`fsm_shared_proto`**: `#428` zero-calibration baseline (2D frozen centroids + shared 24D prototypes).
3. **`fsm_cyborg02_v2_cal_n16`**: `#430` Visit-2 output-only baseline (2D frozen centroids + `P_v2` at both visits).
4. **`fsm_cal_24d_io_n{8,16,32}`**: Candidate unlabeled 24D I/O interface calibration (`n16` primary).
5. **`fsm_both_v2_v3_n16`**: Secondary simultaneous Visit-2 + Visit-3 replacement.
6. **Non-isomorphic wrong-rule controls (receiving identical `N_cal = 16` unlabeled 24D I/O calibration!):**
   - `fsm_wrong_rules_swap_ops_cal_n16`: Swaps op columns `ID ↔ ADD2`, `INC ↔ DEC`, `REF0 ↔ REF1`, `REF2 ↔ REF3` in `T` (breaks the `(q, op)` transition algebra on `100%` of reversible and calibration ops while preserving balanced 4-state buckets).
   - `fsm_wrong_rules_row_shift_cal_n16`: Non-homomorphic per-op row shift `T_wrong[q][op] = T[(q + op_idx) % 4][op]`.
   - Unit tests assert neither wrong-rule table is relabel-isomorphic to `T` (fixing `#430`'s gauge-invariant `(T+1)%4` control flaw).
7. **Post-calibration & matched-dose controls:** 4 state derangements of calibrated prototypes (`max_permuted_proto`), 4 exact integer `L2²`-matched coordinate derangement shams (`max_matched_sham`, `all_sham_doses_exactly_matched = true`), exact-`L2²` random write (`matched_random_write`), `identity`, and `zero`.
8. **Counterfactual state-override takeover (`48` opposite + `16` same-state LVMI-02 pairs)** at both Visit 2 and Visit 3.

---

## 5. Frozen Qualification Gates (`R1–R6`)

- **R1 (Superiority over both `#428` shared and `#430` V2-output-only):**
  - Visit 2: `cal_24d_io_n16 - shared >= +10.0 pp` (Holm `p < 0.05`).
  - Visit 3: `cal_24d_io_n16 - shared >= +20.0 pp` AND `cal_24d_io_n16 - cyborg02_v2_cal_n16 >= +20.0 pp` (both Holm `p < 0.05`).
  - Holm family (6 primary one-sided sign tests): `P1` V2 `cal_24d_io > shared`, `P2` V3 `cal_24d_io > shared`, `P3` V3 `cal_24d_io > cyborg02_v2_cal`, `P4` V2 `cal_24d_io > max_wrong_rules_cal`, `P5` V3 `cal_24d_io > max_wrong_rules_cal`, `P6` V3 `cal_24d_io > max_matched_sham`.
- **R2 (Full-24D preservation, reset safety, and counterfactual takeover at BOTH visits):**
  - `rev_sim >= 90.0%`, `rst_sim >= 95.0%`, `reset_clean_to_wrong <= 5.0%` at **both** Visit 2 and Visit 3.
  - Counterfactual opposite-state `rev_sim >= 90.0%` and `same_state_c2w <= 5.0%` at **both** Visit 2 and Visit 3.
- **R3 (Visit-3 failure rescue & zero-collapse elimination):**
  - Rescues `>= 75.0%` of fresh roots where `fsm_shared_proto < 90%` at Visit 3 to `>= 90%`.
  - Exact-`0%` roots under `fsm_cal_24d_io_n16` at Visit 3 `<= 2/64` (`<= 3.125%`).
- **R4 (Non-isomorphic algorithmic necessity & matched-dose shams at BOTH visits):**
  - Beats `max(wrong_rules_swap_ops_cal_n16, wrong_rules_row_shift_cal_n16)`, `max_permuted_proto`, and `max_matched_sham` by `>= +50.0 pp` at **both** Visit 2 and Visit 3, with Holm `p < 0.001` vs `max_wrong_rules_cal` at both visits.
- **R5 (End-to-end cost INCLUDING calibration and 24D nearest-centroid Visit-3 encoder):**
  - CPU exact-integer amortized E2E speedup (including `48`-block `N_cal = 16` calibration and 24D Visit-3 input encoder) `>= 1.25×` at `N = 1,000` trajectories at **both** Visit 2 and Visit 3 (plus `N ∈ {32, 100, 1000, 10000}`, exact break-even horizon, and RTX 5080 batched `B = 4096` benchmark).
- **R6 (Pinned `EvalMath@64108859 --report --strict` integrity):**
  - Exact SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`, preserve raw exit code (`2`, `heldout_sealed = false`, `confirmation_authorized = false`). Report whether `sham_quantile_uncalibrated` clears (`n = 64 >= 59`) and which contrasts reach `SEAL_FRESH_CONFIRMATION`.
