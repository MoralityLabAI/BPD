# BPD-CYBORG-SCALE-01 Protocol: Depth, Width & Non-Abelian FSM Scale-Up Stress Test

**Status:** Frozen pre-readout preregistration (committed strictly prior to training any fit root `[1901..1928, 2901..2908]` or scored development root `[1001..1032, 1101..1132, 1201..1232, 2001..2032]`).
**Parent lineage:** Stacked strictly on `BPD-CYBORG-03` (`#431`, commit `027cdb3c6185498ea0b33b4b11b318d3e3804eec`). Zero modifications to `research/bpd-cyborg-01/`, `research/bpd-cyborg-02/`, `research/bpd-cyborg-03/`, `research/lean_mechinterp/lvmi02/`, or any other directory.
**Evidence boundary:** `fresh_development_evidence_only`, `heldout_sealed = false`, `confirmation_authorized = false`. No sealed cohort is created or touched.

---

## 1. Scientific Objective: Disentangle Depth, Width, and Non-Abelian Algebra

`BPD-CYBORG-03` (`#431`) qualified unlabeled per-visit 24D I/O interface calibration on `depth = 3`, `d_model = 8` (`24D` persistent bundle) tied `Z_4` transformers (`R1–R5` ALL PASS). This stress test asks whether the exact same unlabeled chained persistent-bundle calibration generalizes across **three orthogonal scaling axes**:

1. **Depth scaling (`A1_depth5_d8`):** `Z_4`, `depth = 5` visits (`V1` native → **4 chained replaced visits `V2, V3, V4, V5`**), `d_model = 8`, `d_ff = 24` (`24D` persistent bundle).
2. **Width scaling (`A2_depth3_d16`):** `Z_4`, `depth = 3` visits (`V2, V3` replaced), `d_model = 16`, `d_ff = 48` (**`48D` persistent bundle**, 2× width).
3. **Joint depth + width scaling (`A3_depth5_d16`):** `Z_4`, `depth = 5` visits (`V2, V3, V4, V5` replaced), `d_model = 16`, `d_ff = 48` (**`48D` persistent bundle**).
4. **Non-abelian finite-group algebra (`B_S3_depth3_d16`):** Minimal non-abelian group **`S_3`** (`6` states `{e, r, r^2, s, sr, sr^2}`, `s r s = r^{-1}`, `r s ≠ s r`), `depth = 3` visits, `d_model = 16`, `d_ff = 64` (**`48D` persistent bundle**), `14` ops with orthogonal Token-0/1/2/3 slots (`Token 0 [0:2]` hexagon state, `Token 1 [2]` nuisance, `Token 2 [3:12]` `(L, R, RST)` + 6-way element one-hot, `Token 3 [12]` query).

---

## 2. Disjoint Cohorts & Pre-Freeze Smoke Disclosure

All seeds are strictly disjoint from `LVMI-02` `transport_fit` (`[10..17]`), `#428` exposed (`[101..112]`), `#430` (`[301..364]`), `#431` (`[401..464]`), and the concurrent sealed confirmation cohort (`[501..756]`).

| Regime | Fit Roots (`n = 8`, shared `c_v1` & `P_shared`) | Scored Fresh Dev Roots (`n = 32`, full ITT) | Persistent Bundle | Calibrated Ints (`(D-1) × K × d_b`) | Primary `N_cal` (Sens.) |
|---|---|---|---|---:|---|
| `A1_depth5_d8` | `[1901..1908]` | `[1001..1032]` | `24D` | `384` | `16` (`8, 16, 32`) |
| `A2_depth3_d16` | `[1911..1918]` | `[1101..1132]` | `48D` | `384` | `16` (`8, 16, 32`) |
| `A3_depth5_d16` | `[1921..1928]` | `[1201..1232]` | `48D` | `768` | `16` (`8, 16, 32`) |
| `B_S3_depth3_d16` | `[2901..2908]` | `[2001..2032]` | `48D` | `576` | `24` (`12, 24, 36`) |

**Discarded pre-freeze smoke seeds (`991, 992, 993, 995, 996`):** Used strictly prior to freezing to verify architecture convergence, orthogonal token slot placement for `S_3`, absence of `swap_ops` gauge symmetry (`Z_4` chained ops set to `"fixed"` `REF0`, matching `#431`), and exact-integer parity (`0` mismatches). Disclosed findings that set preregistered hyperparameters:
- `A1_depth5_d8` / `A3_depth5_d16`: `steps = 3600`, `lr = 0.015`, `aux_weight = 1.0`, `iit_weight = 2.0` (`smoke 991` fixed `REF0`: `intact=31/32`, `calV2=32/32`, `calVD=32/32`, `all=32/32`, `w_swap=0/32`, `w_shift=0/32`; `smoke 993`: `intact=31/32`, `calV2=32/32`, `calVD=32/32`, `all=32/32`).
- `A2_depth3_d16`: `steps = 2400`, `lr = 0.015`, `aux_weight = 1.0`, `iit_weight = 2.0` (`smoke 992` fixed `REF0`: `intact=32/32`, `calV2=32/32`, `calVD=32/32`, `all=32/32`, `w_swap=0/32`, `w_shift=0/32`).
- `B_S3_depth3_d16`: Moving `Token 2` to orthogonal coords `[3:12]` (`d_model=16, d_ff=64`) eliminated attention-mean collision with `Token 0 [0:2]`/`Token 1 [2]`, and `aux_weight = 4.0` anchored all 6 hexagon vertices (`60°` spacing vs `90°` in `Z_4`). `steps = 4800`, `lr = 0.015`, `aux_weight = 4.0`, `iit_weight = 2.0` (`smoke 995` at `3600, aux=4`: `intact=48/48`, `v1=48/48`, `V2=48/48`, `VD=47/48`, `all=48/48`, `nc=12/12`, `wrong={right_action:0, abelian_z6:0, swap_ops:0}`).

All `160` models (`32` fit + `128` fresh dev) are trained with independent per-root initialization, independent per-root RNG streams, independent per-root gradient clipping (`2.0`), float64 STE (`scale = 64`), and verified for `0`-mismatch exact-integer parity against arbitrary-precision Python (`scale_tasks.py`) and `max_sum_abs < 2^53`.

---

## 3. Unlabeled Chained I/O Interface Calibration & Frozen Shared Artifacts

**Explicit disclosure of shared vs per-root parameters:**
- **Frozen canonical transition table `T`:** Exact algebraic group action table (`Z_4` or `S_3`).
- **Shared Visit-1 2D centroids `c_v1` (`K × 2` ints) & shared baseline `P_shared` (`K × d_bundle` ints):** Fitted strictly on each regime's **`n = 8` disjoint fit roots** using **unlabeled `TRANSPORT_FIT_OPS` prefixes only** (`0` `DEV_OPS`, `0` oracle labels, `0` readout-head queries). `c_v1` uses deterministic Lloyd k-means initialized at the `v1_causal_iit` geometric target anchor coords `state_xy(q)`.
- **Per-root unlabeled chained calibration (`CalibratedBundleFSM`):** Runs `D × N_cal` native block calls (`0` `DEV_OPS`, `0` oracle labels, `0` readout-head queries) on strictly disjoint `TRANSPORT_FIT_OPS` prefixes with exact uniform bucket balance (`N_cal / K` per state at every visit `V2..VD`):
  - `q_1 = argmin_q ||H_1[3][0:2] - c_v1[q]||_2^2`.
  - For `v = 2..D`: `q_v = T[q_{v-1}, op_v]`; `P_v[q]` = round-half-away-from-zero integer mean of `flatten_persistent(H_v)` across prefix bucket `q`.
  - Deployment at `v = 2` encodes `H_1[3][0:2]` via frozen `c_v1` → emits `P_2[q_2]`. Deployment at `v >= 3` encodes `flatten_persistent(H_{v-1})` via **`d_bundle`-D nearest-centroid lookup against `P_{v-1}`** → emits `P_v[q_v]`. All writes are `full_bundle` (`0%` complement leakage; Token 2 zeroed).
  - **`Z_4` chained calibration ops:** `op_1 = op_3 = ... = op_D = "REF0"` (`op_chain_default = "fixed"`, avoiding an accidental `swap_ops` gauge symmetry discovered on `cycle` mode where even reflection swaps canceled to `q_w = (q_t + 2) mod 4`).
  - **`S_3` chained calibration ops:** `op_1 = "R_S"`, `op_2 ∈ {"L_SR", "L_SR2", "R_R", "R_R2"}` (`N_cal = 24`), `op_3` cycled in `S3_FIT_REV` (verified heavily mixed: `uniq_pairs = 13–24` for all three wrong-rule tables).

---

## 4. Non-Isomorphic Controls & Algebraic Proofs

Every wrong-rule table is mathematically proven (exhaustive search, `tests/test_scale01.py`) **neither output-relabel isomorphic nor joint-state-relabel isomorphic** to `T` (both on all ops and on reversible ops only), and receives the **identical** unlabeled `N_cal` calibration with exact uniform bucket balance:
- **Regime A (`Z_4`):** `swap_ops` (`ID↔ADD2, INC↔DEC, REF0↔REF1, REF2↔REF3`) and `row_shift` (`T[(q + op) % 4][op]`).
- **Regime B (`S_3`):**
  - `right_action`: reverses multiplication order (`a·g ↔ g·a`, same group `S_3` and element orders!).
  - `abelian_z6`: cyclic **abelian** group `Z_6` of the exact same order `6`.
  - `swap_ops`: swaps `R↔S`, `ID↔R2`, and calibration ops pairwise.
- Plus `4` state derangements (`max_permuted_proto`), `4` exact integer `L2²`-matched coordinate derangements in `Z^{d_bundle}` moving `H[3][0:2]` off itself (`all_sham_doses_exactly_matched = true`), exact-`L2²` random signed permutation (`matched_random_write`), `identity`, and `zero`.
- **S_3 non-commuting test:** Checks `pred(a, b) = a·b·s0`, `pred(b, a) = b·a·s0`, and `pred(a, b) ≠ pred(b, a)` for `(a, b) ∈ {(R, S), (R2, S)}` across all `6` starting states × `2` nuisances (`24` ordered pairs).

---

## 5. Frozen Qualification Gates (`S1–S5`, Evaluated Per Sub-Regime)

Negative results are reported honestly without post-readout retuning.

- **S1 (Full-bundle preservation, reset safety & counterfactual takeover at `V2` and `VD`):** `rev_sim >= 90.0%`, `rst_sim >= 95.0%`, `rst_c2w <= 5.0%`, CF opposite-state `rev_sim >= 90.0%`, CF `same_state_c2w <= 5.0%` at both `V2` and `VD`.
- **S2 (Failure rescue & gain over zero-cal shared baseline at `VD`):** `cal_vD - shared_vD >= +15.0 pp` (Holm `p < 0.05`), rescues `>= 75.0%` of `shared_vD < 90%` roots to `>= 90%`, and exact-`0%` roots at `VD` `<= 1` (out of `32`).
- **S3 (Non-isomorphic algorithmic necessity & matched-dose shams at `V2` and `VD`):** Beats `max(all non-isomorphic wrong rules)`, `max_permuted_proto`, and `max_matched_sham` by `>= +50.0 pp` at both `V2` and `VD` (Holm `p < 0.001` vs `max_wrong_rules` at both visits; exact `L2²` match verified).
- **S4 (Simultaneous `all_replaced` depth-chain stability, deleting `D - 1` of `D` visits!):** `all_replaced rev_sim >= 90.0%`, `rst_sim >= 95.0%`, `rst_c2w <= 5.0%`, and beats `all_replaced max_wrong_rules` by `>= +50.0 pp`.
- **S5 (Amortized CPU E2E speedup at `N = 1,000` trajectories INCL. calibration & `d_bundle`-D encoder):**
  - `depth = 3` (single-visit Amdahl ceiling `1.50×`): single-visit `V2, VD >= 1.25×` AND `all_replaced` (`2/3`) `>= 2.00×`.
  - `depth = 5` (single-visit Amdahl ceiling `1.25×`): single-visit `V2, VD >= 1.15×` AND `all_replaced` (`4/5`) `>= 3.00×`.
- **Pinned `EvalMath@64108859 --report --strict`:** Exact SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`; raw exit code `2` preserved (`heldout_sealed = false`, `confirmation_authorized = false`).
