# BPD-CYBORG-03 Results: Unlabeled Per-Visit 24D I/O Interface Calibration of the Frozen 4-State FSM on Disjoint Fresh Tied Roots

**Status:** Fresh development evidence (`n = 64` **disjoint** fresh independent tied 3-visit roots, `seeds = [401..464]`, `heldout_sealed = false`, `confirmation_authorized = false`). Strictly disjoint from `LVMI-02` `transport_fit` (`[10..17]`), exposed `#428` (`[101..112]`), and `BPD-CYBORG-02` (`#430`, `[301..364]`). Kept strictly separate from untied 8D studies (`#427` / `#429`).

**Preregistered Commits (prior to any `[401..464]` training or readout):**
- Preregistration (`PROTOCOL.md`, `REGISTRATION.json`): `b7f6a36e7d5be51fc01bf93651c639d5c3fc42db`
- Frozen implementation & `6/6` hygiene tests (`interface_24d.py`, `run_cyborg03.py`, `run_preflight.py`, `verify_bundle.py`, `tests/test_cyborg03.py`): `16283853528e85e276b54d90c99189d89e85d053`
- Parent commits (unmodified): `#428` `d02a4a3d86b925e88168e59e073092e4202b703d`, `#430` `95f0a13f99472a93e67cb017aed77359bc36e8f6`
- Frozen `#428` tied FSM artifact SHA-256: `b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535`

---

## 1. Executive Verdict & Frozen Preregistered Gate Scorecard

**Overall Preregistered Decision:** **`QUALIFIED_REUSABLE_ALGORITHM_WITH_MODEL_SPECIFIC_24D_IO_INTERFACE`** (**`R1–R5` ALL PASS**).

Keeping all **48 transition rules** and **8 Visit-1 2D centroids** frozen and fitting **192 per-root interface integers** (`P_v2` [`4 × 24`] reused as Visit-2 output prototypes and Visit-3 24D input centroids + chained `P_v3` [`4 × 24`] Visit-3 output prototypes) from `N_cal = 16` unlabeled `TRANSPORT_FIT_OPS` prefixes (`0` `DEV_OPS`, `0` oracle labels, `0` readout-head queries) qualifies full-24D replacement (`0%` complement leakage) at **both Visit 2 and Visit 3**, rescues `95.24%` of Visit-3 failures, crushes both non-isomorphic wrong-rule controls (`+91.75 pp` V2, `+96.78 pp` V3), and achieves `1.43×–1.44×` amortized CPU E2E speedup at `N = 1,000` (`2.66×` when replacing both Visit 2 and Visit 3 simultaneously!).

| Gate | Preregistered Requirement | Observed (`n = 64` Disjoint Fresh Roots `[401..464]`, Full ITT) | Status |
|---|---|---|---|
| **R1** | V2 `24d_io - shared >= +10 pp`; V3 `24d_io - shared >= +20 pp` AND `24d_io - cyborg02 >= +20 pp` (all Holm `p < 0.05`) | V2 vs shared: **`+17.43 pp`** (`p = 2.33e-10`); V3 vs shared: **`+30.47 pp`** (`p = 5.70e-11`); V3 vs `#430`: **`+44.38 pp`** (`p = 5.70e-11`) | **PASS** |
| **R2** | Full-24D `rev_sim >= 90%`, `rst_sim >= 95%`, `rst_c2w <= 5%`, CF opp `rev_sim >= 90%`, CF `same_c2w <= 5%` at **both** V2 & V3 | V2: **`99.02% / 100.00% / 0.00%`**, CF **`99.22% / 0.11%`**; V3: **`96.78% / 100.00% / 0.00%`**, CF **`98.44% / 0.33%`** | **PASS** |
| **R3** | Rescues `>= 75%` of V3 `shared < 90%` failures to `>= 90%` AND V3 exact-`0%` roots `<= 2/64` | Rescued **`40 / 42` (`95.24%`)** (`30/42` to `100%`); V3 exact-`0%` roots = **`1 / 64`** (unconverged `seed 402`, `intact = 34.4%`; `0/64` at `N_cal = 32`) | **PASS** |
| **R4** | Beats `max(wrong_rules_swap_ops, wrong_rules_row_shift)`, `max_permuted_proto`, and `max_matched_sham` by `>= +50 pp` at V2 & V3 (Holm `p < 0.001` vs wrong rules) | V2: **`+91.75 pp`** wrong (`p = 3.25e-19`), `+98.93 pp` perm, `+94.58 pp` sham; V3: **`+96.78 pp`** wrong (`p = 5.42e-19`), `+96.73 pp` perm, `+96.58 pp` sham | **PASS** |
| **R5** | Amortized CPU E2E speedup **incl. 48-block calibration & 24D V3 encoder** `>= 1.25×` at `N = 1,000` at both V2 & V3 | V2: **`1.430×`** (break-even `54` traj); V3: **`1.438×`** (break-even `54` traj); Both V2+V3: **`2.664×`** (break-even `27` traj) | **PASS** |
| **R6** | Pinned `EvalMath@64108859 --report --strict` exit preserved | Raw exit code **`2`** (`heldout_sealed = false`, `confirmation_authorized = false`); `sham_quantile_uncalibrated` cleared on all 7 contrasts (`n = 64 >= 59`); **4/7 core contrasts hit `SEAL_FRESH_CONFIRMATION`** (`7` worlds for 80% power) | **BLOCKED (Unsealed Only on Core Contrasts)** |

---

## 2. Disjoint Fresh Tied Cohort (`n = 64`, `seeds = [401..464]`): Primary Results

All 64 disjoint fresh tied 3-visit `v1_causal_iit` models were trained independently on an RTX 5080 under a `vramorama` lease (`201.50s`) and verified for **0-mismatch exact integer parity** against arbitrary-precision Python inference (`lvmi02/model.py`). Zero roots were dropped (full `n = 64` ITT, including unconverged `seed 402` at `intact = 34.4%`), and zero empty calibration buckets occurred (`empty_bucket_fallbacks_n16 = 0`).

### 2.1 Visit 2 Full 24D Replacement (`full_bundle_24d`, 0% Complement Leakage)

| Arm | `rev_sim` Mean [95% Boot CI] | `rst_sim` | `rst_c2w` | `same_c2w` | Roots `100%` | Roots `>=90%` | Roots `0%` | Mean `ΔL2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` (native model) | `98.14%` `[95.56, 99.80]` | `99.71%` | `0.00%` | `0.00%` | `57/64` | `62/64` | `0/64` | `158.91` |
| `fsm_shared_proto` (`#428` baseline) | `81.59%` `[76.07, 86.72]` | `80.47%` | `11.72%` | `9.29%` | `32/64` | `32/64` | `0/64` | `155.40` |
| `fsm_cyborg02_v2_cal_n16` (`#430`) | `99.02%` `[97.07, 100.00]` | `100.00%` | `0.00%` | `0.31%` | `63/64` | `63/64` | `0/64` | `160.06` |
| **`fsm_cal_24d_io_n16` (primary)** | **`99.02%`** `[97.07, 100.00]` | **`100.00%`** | **`0.00%`** | **`0.31%`** | **`63/64`** | **`63/64`** | **`0/64`** | `160.06` |
| `fsm_cal_24d_io_n8` (sensitivity) | `99.02%` `[97.07, 100.00]` | `100.00%` | `0.00%` | `0.36%` | `63/64` | `63/64` | `0/64` | `161.64` |
| `fsm_cal_24d_io_n32` (sensitivity) | `98.63%` `[96.29, 100.00]` | `100.00%` | `0.00%` | `0.35%` | `62/64` | `62/64` | `0/64` | `157.87` |
| `fsm_wrong_rules_swap_ops_cal_n16` | **`5.18%`** `[2.73, 7.91]` | `100.00%` | `0.00%` | `76.72%` | `0/64` | `0/64` | `51/64` | `126.89` |
| `fsm_wrong_rules_row_shift_cal_n16` | **`2.78%`** `[1.56, 4.15]` | `100.00%` | `0.00%` | `94.55%` | `0/64` | `0/64` | `50/64` | `134.76` |
| `max_wrong_rules_cal` (per-root max) | **`7.28%`** | — | — | — | — | — | — | — |
| `max_permuted_proto` (4 state derang.) | `0.10%` | — | — | — | — | — | — | — |
| `max_matched_sham` (4 exact `L2²` shams) | `4.44%` | — | — | — | — | — | — | exact `L2²` |
| `matched_random_write` (exact `L2²`) | `2.83%` | — | — | — | — | — | — | exact `L2²` |
| `identity` / `zero` | `17.09%` / `7.03%` | `100.00%` / `100.00%` | `0.00%` / `0.00%` | `74.99%` / `74.98%` | `0/64` | `0/64` | `0/64` / `46/64` | `0.00` / `129.09` |

**Visit 2 Paired Contrasts (`n = 64`):**
- `cal_24d_io_n16 - shared`: **`+17.43 pp`** `[+12.50, +22.51]`, `32/0/32`, one-sided sign `p = 2.33e-10`, Holm `p = 2.33e-10` (`31/32` `< 90%` failures rescued to `100%`, `0` degraded).
- `cal_24d_io_n16 - intact`: **`+0.88 pp`** `[+0.15, +2.05]`, `7/0/57`, `p = 7.81e-3`.
- `cal_24d_io_n16 - max_wrong_rules`: **`+91.75 pp`** `[+88.04, +94.92]`, `64/0/0`, raw `p = 5.42e-20`, Holm `p = 3.25e-19`.
- `cal_24d_io_n16 - max_matched_sham`: **`+94.58 pp`** `[+92.14, +96.09]`, `64/0/0`, `p = 5.42e-20` (`all_sham_doses_exactly_matched = true`).

### 2.2 Visit 3 Direct Full 24D Replacement & Simultaneous V2+V3 Replacement (`0%` Complement Leakage)

| Arm | `rev_sim` Mean [95% Boot CI] | `rst_sim` | `rst_c2w` | `same_c2w` | Roots `100%` | Roots `>=90%` | Roots `0%` | Mean `ΔL2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` (native model) | `98.14%` `[95.56, 99.80]` | `99.71%` | `0.00%` | `0.00%` | `57/64` | `62/64` | `0/64` | `176.27` |
| `fsm_shared_proto` (`#428` baseline) | `66.31%` `[59.13, 73.05]` | `100.00%` | `0.00%` | `33.40%` | `11/64` | `22/64` | `0/64` | `161.22` |
| `fsm_cyborg02_v2_cal_n16` (`#430` baseline) | **`52.39%`** `[42.14, 62.55]` | `70.31%` | `22.66%` | `36.09%` | `11/64` | `22/64` | **`23/64`** | `161.19` |
| **`fsm_cal_24d_io_n16` (primary)** | **`96.78%`** `[93.07, 99.17]` | **`100.00%`** | **`0.00%`** | **`2.31%`** | **`48/64`** | **`60/64`** | **`1/64`** | `178.82` |
| `fsm_cal_24d_io_n8` (sensitivity) | `96.09%` `[92.29, 98.58]` | `100.00%` | `0.00%` | `3.06%` | `45/64` | `59/64` | `1/64` | `183.09` |
| `fsm_cal_24d_io_n32` (sensitivity) | **`98.24%`** `[96.14, 99.76]` | `100.00%` | `0.00%` | `1.48%` | **`57/64`** | **`62/64`** | **`0/64`** | `176.86` |
| **`fsm_both_v2_v3_n16` (V2+V3 replaced!)** | **`98.44%`** `[95.31, 100.00]` | **`100.00%`** | **`0.00%`** | **`0.52%`** | **`63/64`** | **`63/64`** | **`1/64`** | `161.46` |
| `fsm_wrong_rules_swap_ops_cal_n16` | **`0.00%`** `[0.00, 0.00]` | `10.94%` | `67.23%` | `76.30%` | `0/64` | `0/64` | `64/64` | `139.08` |
| `fsm_wrong_rules_row_shift_cal_n16` | **`0.00%`** `[0.00, 0.00]` | `0.00%` | `100.00%` | `80.10%` | `0/64` | `0/64` | `64/64` | `157.93` |
| `max_wrong_rules_cal` (per-root max) | **`0.00%`** | — | — | — | — | — | — | — |
| `max_permuted_proto` (4 state derang.) | `0.05%` | — | — | — | — | — | — | — |
| `max_matched_sham` (4 exact `L2²` shams) | `0.20%` | — | — | — | — | — | — | exact `L2²` |
| `matched_random_write` (exact `L2²`) | `0.10%` | — | — | — | — | — | — | exact `L2²` |
| `identity` / `zero` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `75.28%` / `78.86%` | `74.92%` / `75.10%` | `0/64` | `0/64` | `64/64` | `0.00` / `137.73` |

**Visit 3 Paired Contrasts (`n = 64`):**
- `cal_24d_io_n16 - shared`: **`+30.47 pp`** `[+22.90, +38.28]`, `50/4/10`, raw `p = 1.90e-11`, Holm `p = 5.70e-11`.
- `cal_24d_io_n16 - cyborg02`: **`+44.38 pp`** `[+33.54, +55.42]`, `50/4/10`, raw `p = 1.90e-11`, Holm `p = 5.70e-11` (note `#430`'s output-only baseline replicated its exact Visit-3 degradation on this brand-new cohort: `52.39%` with `23/64` exact zeros!).
- `cal_24d_io_n16 - max_wrong_rules`: **`+96.78 pp`** `[+93.07, +99.17]`, `63/0/1`, raw `p = 1.08e-19`, Holm `p = 5.42e-19`.
- `cal_24d_io_n16 - max_matched_sham`: **`+96.58 pp`** `[+92.82, +98.97]`, `63/0/1`, raw `p = 1.08e-19`, Holm `p = 5.42e-19`.
- **Visit-3 Failure Rescue:** Rescued **`40 / 42` (`95.24%`)** of `shared < 90%` roots to `>= 90%` (`30/42` to `100%`).
- **Diagnostics (`n = 64`):** Visit-3 input-encoder accuracy jumped from **`66.31%`** (frozen 2D `H_2[3][0:2]`) to **`97.66%`** (`48/64` exact `100%`) using `P_v2` as 24D nearest-centroid centroids; readout-head `4/4` compatibility jumped from **`41/64`** (`P_v2`, `#430`) to **`63/64`** (`P_v3`, chained unlabeled calibration — every single converged root!).

### 2.3 Full Accounting of All 4 Fresh Roots Below `90%` at Visit 3 (Full ITT Transparency)

| Seed | `intact` | V2 `24d_io` | V3 `24d_io` | `both_v2_v3` | V3 `shared` | Root Cause |
|---:|---:|---:|---:|---:|---:|---|
| `402` | **`34.4%`** | `37.5%` | `0.0%` | `0.0%` | `62.5%` | **Unconverged native model** (`v2_input_encode_acc = 75.0%`, `head 3/4` on `P_v3`); drops to non-zero at `N_cal = 32` (`0/64` zeros). Retained in full ITT. |
| `408` | **`68.8%`** | **`100.0%`** | `65.6%` | **`100.0%`** | `81.2%` | Weak native model; `head 4/4` on `P_v3`, limited strictly by noisy native `H_2` (`v3_24d_input_acc = 65.6%`). |
| `430` | `100.0%` | `100.0%` | `87.5%` | `100.0%` | `100.0%` | `head 4/4`, `4/32` 24D nearest-centroid misses at `N_cal = 16`. |
| `448` | `100.0%` | `100.0%` | `87.5%` | `100.0%` | `100.0%` | `head 4/4`, `4/32` 24D nearest-centroid misses at `N_cal = 16`. |

### 2.4 Counterfactual State-Override Takeover (`48` Opposite + `16` Same-State LVMI-02 Pairs)

| Site & Arm (`n = 64` Disjoint Fresh Roots) | Opposite `rev_sim` [95% CI] | Opposite `rst_sim` | Same-State `c2w` | Max Exact-`L2²` Sham |
|---|---:|---:|---:|---:|
| Visit 2 `fsm_shared_proto` | `81.64%` `[76.17, 86.72]` | `80.47%` | `9.41%` | `4.79%` |
| **Visit 2 `fsm_cal_24d_io_n16`** | **`99.22%`** `[97.66, 100.00]` | **`100.00%`** | **`0.11%`** | `5.66%` |
| Visit 3 `fsm_shared_proto` | `100.00%` `[100.00, 100.00]` | `100.00%` | `0.00%` | `0.00%` |
| Visit 3 `fsm_cyborg02_v2_cal_n16` (`#430`) | `64.06%` `[51.56, 75.00]` | `70.31%` | `21.88%` | `1.46%` |
| **Visit 3 `fsm_cal_24d_io_n16`** | **`98.44%`** `[95.31, 100.00]` | **`100.00%`** | **`0.33%`** | `0.10%` |

---

## 3. Exposed `BPD-CYBORG-01` (`#428`, `[101..112]`) Sanity Reproduction (Strictly Separate)

Bit-exact reproduction of `#428` passed (`V2 shared = 70.8333%`, `V3 shared = 71.09375%`).
- **Visit 2:** `70.83% → 100.00%` (`12/12`, `rst_sim = 100.00%`, `max_wrong_rules = 4.17%`).
- **Visit 3 Direct:** `71.09%` (`3/12` zeros: `102, 106, 110`) → **`93.49%`** (`9/12 >= 90%`, **`0/12` zeros**, `rst_sim = 100.00%`, `head 4/4 = 12/12`, `max_wrong_rules = 0.00%`, counterfactual override **`100.00%`** with `0.00%` same-state corruption). At `N_cal = 32`: **`95.31%`** (`11/12 >= 90%`).
- **Simultaneous V2 + V3 (`fsm_both_v2_v3_n16`):** **`100.00%` (`12/12` roots, `rst_sim = 100.00%`, `rst_c2w = 0.00%`)**!

---

## 4. End-to-End Cost Benchmark INCLUDING 48-Block Calibration & 24D V3 Encoder (`R5` PASS)

### 4.1 CPU Exact-Integer Latency & Amortized Break-Even
- **One-time unlabeled calibration (`3 × N_cal` block calls, `0` head calls):** `N_cal = 8`: `10.11 ms` (`24` calls) | **`N_cal = 16`: `25.81 ms`** (`48` calls) | `N_cal = 32`: `55.42 ms` (`96` calls).
- **Steady-state exact-integer deploy (`192` 3-visit cases/pass):** `intact = 1,506.75 µs/traj` | `v2_fsm_cal_24d_io_n16 = 1,028.16 µs/traj` (`1.465×`) | `v3_fsm_cal_24d_io_n16 = 1,021.90 µs/traj` (`1.474×`, **including 24D nearest-centroid encoder!**) | **`both_v2_v3_fsm_cal_24d_io_n16 = 539.80 µs/traj` (`2.791×`)**.

| Replacement Arm (incl. `25.81 ms` `N_cal=16` cal.) | Break-Even | Amortized `N = 32` | Amortized `N = 100` | Amortized `N = 1,000` (`R5 >= 1.25×`) | Amortized `N = 10,000` |
|---|---:|---:|---:|---:|---:|
| `v2_fsm_cal_24d_io_n16` | **`54` traj** | `0.821×` | `1.171×` | **`1.430×`** (`1,054 ms` vs `1,507 ms`) | **`1.462×`** |
| `v3_fsm_cal_24d_io_n16` (incl. 24D encoder) | **`54` traj** | `0.824×` | `1.177×` | **`1.438×`** (`1,048 ms` vs `1,507 ms`) | **`1.471×`** |
| `both_v2_v3_fsm_cal_24d_io_n16` (2/3 replaced) | **`27` traj** | **`1.119×`** | **`1.888×`** | **`2.664×`** (`566 ms` vs `1,507 ms`) | **`2.778×`** |

### 4.2 RTX 5080 Batched Single-Step Benchmark (`B = 4096`, incl. 24D Encoder & Calibration)
- One-time `N_cal = 16` GPU calibration: **`15.308 ms`**.
- Native tied block: `2.6462 ms/batch` vs 24D-I/O FSM (including 24D nearest-centroid encoder): **`0.9994 ms/batch`** (**`2.648×`** single-step speedup; break-even after **`10` batches** of `4096`).

---

## 5. Pinned `EvalMath@64108859 --report --strict` Receipts (`R6`)

SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602` on `results/fresh_evaluation.json` (`n = 64 >= 59`, clearing `sham_quantile_uncalibrated` on all 7 contrasts). Raw overall exit code: **`2`** (`heldout_sealed = false`, `confirmation_authorized = false`).

| Contrast (`n = 64` Disjoint Fresh Roots) | Mean Effect | Worst Sham Floor | 80%-Power Worlds | Strict Exit | Verdict | Reasons |
|---|---:|---:|---:|---:|---|---|
| **`v2_cal_24d_io_vs_maxsham`** | **`+94.58 pp`** | `12.50 pp` | **`7`** | `2` | **`SEAL_FRESH_CONFIRMATION`** | `heldout_unsealed` |
| **`v2_cal_24d_io_vs_max_wrong_rules`** | **`+91.75 pp`** | `12.50 pp` | **`7`** | `2` | **`SEAL_FRESH_CONFIRMATION`** | `heldout_unsealed` |
| **`v3_cal_24d_io_vs_maxsham`** | **`+96.58 pp`** | `6.25 pp` | **`7`** | `2` | **`SEAL_FRESH_CONFIRMATION`** | `heldout_unsealed` |
| **`v3_cal_24d_io_vs_max_wrong_rules`** | **`+96.78 pp`** | `6.25 pp` | **`7`** | `2` | **`SEAL_FRESH_CONFIRMATION`** | `heldout_unsealed` |
| `v3_cal_24d_io_vs_shared` (target `0.20`) | `+30.47 pp` | `6.25 pp` | `122` | `2` | `ADD_FRESH_ROOTS` | `heldout_unsealed`, `confirmation_underpowered` |
| `v3_cal_24d_io_vs_cyborg02` (target `0.20`) | `+44.38 pp` | `6.25 pp` | `250` | `2` | `ADD_FRESH_ROOTS` | `heldout_unsealed`, `confirmation_underpowered` |
| `v2_cal_24d_io_vs_shared` (target `0.10`) | `+17.43 pp` | `12.50 pp` | `null` | `2` | `TARGET_BELOW_EFFECT_FLOOR` | `heldout_unsealed`, `target_below_mechanistic_variation_floor`, `confirmation_underpowered` |

---

## 6. Next Decision

**The tied-model 4-state FSM with unlabeled per-visit 24D I/O interface calibration is now QUALIFIED on fresh development evidence (`R1–R5` ALL PASS; `4/7` core mechanism contrasts at `SEAL_FRESH_CONFIRMATION`, needing only `heldout_unsealed`).**

Two clean, explicitly authorized next options (neither executed without authorization):
1. **Sealed Confirmation (`BPD-CYBORG-04`):** Freeze a brand-new sealed confirmation cohort (`n >= 64` for core mechanism vs sham & non-isomorphic wrong-rules confirmation where `7` worlds suffice for 80% power, or `n = 128–256` if confirming the paired Visit-3 gain over `#428` shared / `#430` output-only at the same time) before any readout.
2. **Scale-Up Stress Test:** Test whether the same unlabeled per-visit persistent-bundle I/O calibration transfers to a **deeper / wider tied recurrent model** (e.g., `depth = 4–6`, larger `d_model`, or a non-abelian finite state machine such as `D_4` / `S_3`) before touching large pretrained models.
