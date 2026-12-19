# BPD-CYBORG-02 Results: Output-Encoding Calibration of the Frozen 4-State FSM on Fresh Tied Roots

**Status:** Fresh development evidence (`n = 64` fresh independent tied 3-visit roots, `seeds = [301..364]`, `heldout_sealed = false`, `confirmation_authorized = false`). Strictly separate from untied 8D studies (`#427` / `#429`) and from the exposed `BPD-CYBORG-01` (`#428`) `[101..112]` cohort.

**Preregistered Commits (prior to any fresh training or readout):**
- Preregistration (`PROTOCOL.md`, `REGISTRATION.json`): `ce446d5b20e7da1b27314b6a24e1898608a762d6`
- Frozen implementation & hygiene tests (`calibration.py`, `run_cyborg02.py`, `run_preflight.py`, `verify_bundle.py`, `tests/test_cyborg02.py`): `bd21729d2322bfbb350d0090299b86ab0ac6af47`
- Parent `BPD-CYBORG-01` (`#428`) commit: `d02a4a3d86b925e88168e59e073092e4202b703d` (unmodified)
- Frozen `BPD-CYBORG-01` tied FSM artifact SHA-256: `b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535`

---

## 1. Executive Verdict & Frozen Preregistered Gate Scorecard

**Overall Preregistered Decision:** **`NOT_QUALIFIED_SEE_FAILED_GATES`**

Per-root unlabeled output-encoding calibration (`N_cal = 16` strictly disjoint `TRANSPORT_FIT_OPS` prefixes, zero `DEV_OPS`, zero oracle labels, zero native readout-head queries, frozen 48 transition rules & frozen 8-int 2D input centroids) **completely solves Visit 2 (`100.00%` on `64/64` fresh roots)** and **passes amortized end-to-end latency (`Q5`)**, but **decisively fails at Visit 3 (`57.71%` vs `60.11%` shared, `-2.39 pp`, `18/64` exact zeros)** and **ties the preregistered state-shift wrong-rule control (`Q4`)**.

| Gate | Preregistered Requirement | Observed (`n = 64` Fresh Tied Roots) | Status |
|---|---|---|---|
| **Q1** | `cal_n16 - shared >= +10.0 pp` AND Holm `p < 0.05` at **both** V2 and V3 | V2: **`+15.23 pp`** (Holm `p = 2.98e-8`, **PASS**); V3: **`-2.39 pp`** (Holm `p = 1.00`, **FAIL**) | **FAIL** |
| **Q2** | Full-24D `rev_sim >= 90%`, `rst_sim >= 95%`, `rst_c2w <= 5%` at **both** V2 and V3 | V2: **`100.00% / 100.00% / 0.00%`** (**PASS**); V3: **`57.71% / 78.12% / 17.97%`** (**FAIL**) | **FAIL** |
| **Q3** | Rescues `>= 75%` of V3 shared `< 90%` failures to `>= 90%` | Rescued **`3 / 44` (`6.82%`)** (`2/5` exact zeros to `100%`; `17/64` roots degraded) | **FAIL** |
| **Q4** | Beats `wrong_rules_cal_n16`, `max_permuted_proto`, and `max_matched_sham` by `>= +40 pp` at V2 & V3 | vs `max_permuted_proto`: `+100.00 pp` V2 / `+54.98 pp` V3 (**PASS**); vs `max_matched_sham`: `+95.17 pp` V2 / `+56.98 pp` V3 (**PASS**); vs `wrong_rules_cal_n16`: **`+0.00 pp`** V2 & V3 (**FAIL**, gauge-invariant relabeling symmetry; see §3.3) | **FAIL** |
| **Q5** | Amortized CPU E2E speedup **including calibration** `>= 1.25×` at `N = 1,000` at both V2 & V3 | V2: **`1.386×`** (break-even `42` traj); V3: **`1.574×`** (break-even `32` traj) | **PASS** |
| **Q6** | Pinned `EvalMath@64108859 --report --strict` exit code preserved | Raw exit code **`2`** (`heldout_sealed = false`, `confirmation_authorized = false`; `sham_quantile_uncalibrated` cleared via `n = 64 >= 59`) | **BLOCKED (Expected)** |

---

## 2. Fresh Tied Roots (`n = 64`, `seeds = [301..364]`): Primary Results

All 64 fresh tied 3-visit `v1_causal_iit` models were trained independently on an RTX 5080 under a `vramorama` lease using `LVMI-02`'s exact tied recipe (`steps = 2400`, `lr = 0.015`, cosine schedule, float64 STE, per-root independent RNG & gradient clipping) and verified for **0-mismatch exact integer parity** against arbitrary-precision Python inference (`lvmi02/model.py`). Zero roots were dropped (full `n = 64` ITT), and zero empty calibration buckets occurred (`empty_bucket_fallbacks_v2_n16 = 0`).

### 2.1 Visit 2 Full 24D Replacement (`full_bundle_24d`, 0% Complement Leakage)

| Arm | `rev_sim` Mean [95% Boot CI] | `rst_sim` | `rst_c2w` | `same_c2w` | Roots `100%` | Roots `>=90%` | Roots `0%` | Mean `ΔL2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` (native model) | `99.02%` `[98.34, 99.56]` | `99.76%` | `0.00%` | `0.00%` | `52/64` | `63/64` | `0/64` | `164.64` |
| `fsm_shared_proto` (`#428` baseline) | `84.77%` `[79.30, 89.45]` | `84.77%` | `10.10%` | `9.41%` | `37/64` | `37/64` | `0/64` | `158.94` |
| **`fsm_cal_proto_v2_n16` (primary)** | **`100.00%`** `[100.00, 100.00]` | **`100.00%`** | **`0.00%`** | **`0.00%`** | **`64/64`** | **`64/64`** | **`0/64`** | `166.65` |
| `fsm_cal_proto_v2_n8` (sensitivity) | `100.00%` `[100.00, 100.00]` | `100.00%` | `0.00%` | `0.00%` | `64/64` | `64/64` | `0/64` | `168.26` |
| `fsm_cal_proto_v2_n32` (sensitivity) | `100.00%` `[100.00, 100.00]` | `100.00%` | `0.00%` | `0.00%` | `64/64` | `64/64` | `0/64` | `164.00` |
| `fsm_wrong_rules_cal_n16` (see §3.3) | `100.00%` `[100.00, 100.00]` | `100.00%` | `0.00%` | `0.00%` | `64/64` | `64/64` | `0/64` | `166.65` |
| `max_permuted_proto` (4 state derang.) | `0.00%` `[0.00, 0.00]` | — | — | — | — | — | — | — |
| `max_matched_sham` (4 exact `L2²` shams) | `4.83%` `[4.05, 5.66]` | — | — | — | — | — | — | exact `L2²` |
| `matched_random_write` (exact `L2²`) | `2.49%` `[1.81, 3.27]` | — | — | — | — | — | — | exact `L2²` |
| `identity` (no-op) | `18.65%` `[17.38, 19.87]` | `99.80%` | `0.10%` | `75.12%` | `0/64` | `0/64` | `0/64` | `0.00` |
| `zero` (zero-write) | `8.59%` `[5.86, 11.72]` | `100.00%` | `0.00%` | `74.99%` | `0/64` | `0/64` | `42/64` | `132.08` |

**Visit 2 Paired Contrasts (`n = 64`):**
- `cal_n16 - shared`: **`+15.23 pp`** `[+10.55, +20.70]`, `27/0/37` (pos/neg/tie), one-sided sign `p = 7.45e-9`, Holm `p = 2.98e-8`; rescues **`27/27 (100.0%)`** Visit-2 shared failures to `100.0%` with `0` degradations.
- `cal_n16 - intact`: **`+0.98 pp`** `[+0.44, +1.66]`, `12/0/52`, one-sided sign `p = 2.44e-4` (replacing Visit 2 with the exact calibrated FSM eliminates rare native Visit-2 rounding errors on `12/64` roots!).
- `cal_n16 - max_matched_sham`: **`+95.17 pp`** `[+94.34, +95.95]`, `64/0/0`, `p = 5.42e-20` (`all_sham_doses_exactly_matched = true`).
- `cal_n16 - max_permuted_proto`: **`+100.00 pp`** `[+100.00, +100.00]`, `64/0/0`, `p = 5.42e-20`.

### 2.2 Visit 3 Direct Full 24D Replacement (`full_bundle_24d`, 0% Complement Leakage)

| Arm | `rev_sim` Mean [95% Boot CI] | `rst_sim` | `rst_c2w` | `same_c2w` | Roots `100%` | Roots `>=90%` | Roots `0%` | Mean `ΔL2` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `intact` (native model) | `99.02%` `[98.34, 99.56]` | `99.76%` | `0.00%` | `0.00%` | `52/64` | `63/64` | `0/64` | `197.01` |
| `fsm_shared_proto` (`#428` baseline) | `60.11%` `[52.05, 68.26]` | `96.88%` | `1.56%` | `32.93%` | `12/64` | `20/64` | `5/64` | `166.48` |
| **`fsm_cal_proto_v2_n16` (primary)** | **`57.71%`** `[47.80, 67.29]` | **`78.12%`** | **`17.97%`** | **`31.70%`** | `14/64` | `23/64` | **`18/64`** | `168.46` |
| `fsm_cal_proto_v2_n8` (sensitivity) | `45.26%` `[34.42, 56.30]` | `59.38%` | `26.56%` | `35.74%` | `14/64` | `23/64` | `31/64` | `173.61` |
| `fsm_cal_proto_v2_n32` (sensitivity) | `60.89%` `[51.56, 69.78]` | `79.69%` | `17.19%` | `31.36%` | `14/64` | `23/64` | `13/64` | `165.66` |
| `fsm_cal_proto_v3_sep_n16` (secondary) | `52.69%` `[42.33, 62.99]` | `73.44%` | `21.88%` | `34.02%` | `14/64` | `23/64` | `23/64` | `177.46` |
| `fsm_wrong_rules_cal_n16` (see §3.3) | `57.71%` `[47.80, 67.29]` | `78.12%` | `17.97%` | `31.70%` | `14/64` | `23/64` | `18/64` | `168.46` |
| `max_permuted_proto` (4 state derang.) | `2.73%` `[1.17, 4.64]` | — | — | — | — | — | — | — |
| `max_matched_sham` (4 exact `L2²` shams) | `0.73%` `[0.15, 1.51]` | — | — | — | — | — | — | exact `L2²` |
| `matched_random_write` (exact `L2²`) | `0.15%` `[0.00, 0.34]` | — | — | — | — | — | — | exact `L2²` |
| `identity` / `zero` | `0.00%` / `0.00%` | `0.00%` / `0.00%` | `76.54%` / `83.59%` | `75.04%` / `74.96%` | `0/64` | `0/64` | `64/64` | `0.00` / `142.43` |

**Visit 3 Paired Contrasts (`n = 64`):**
- `cal_n16 - shared`: **`-2.39 pp`** `[-8.94, +5.03]`, **`4` improved / `17` degraded / `43` tied**, one-sided `p = 0.9993` (two-sided `p = 0.0072` **against** Visit-2 output calibration!).
- `cal_n32 - shared`: `+0.78 pp` `[-5.76, +8.25]`, `5/14/45`, one-sided `p = 0.990`.
- `cal_n8 - shared`: `-14.84 pp` `[-24.07, -4.88]`, `4/30/30`.
- `v3_sep_n16 - cal_v2_n16`: `-5.03 pp` `[-11.33, +0.78]`, `3/8/53`.
- `cal_n16 - max_matched_sham`: `+56.98 pp` `[+47.22, +66.46]`, `46/0/18`, `p = 1.42e-14`.
- **Visit-3 Failure Rescue:** Of `44` fresh roots where `fsm_shared_proto < 90%`, `fsm_cal_proto_v2_n16` rescued only **`3/44` (`6.82%`)** to `>= 90%` (`2/5` exact zeros rescued to `100%`: seeds `301, 326`; `307` to `93.8%`; `363` to `71.9%`; `354` remained `0%` under `cal_v2` and `75.0%` under `v3_sep`), while **degrading `17/64` roots** (pushing exact zeros from `5/64` up to `18/64`).

### 2.3 Counterfactual State-Override Takeover (`48` Opposite + `16` Same-State LVMI-02 Pairs)

| Site & Arm (`n = 64` Fresh Roots) | Opposite `rev_sim` [95% CI] | Opposite `rst_sim` | Same-State `c2w` | Max Exact-`L2²` Sham |
|---|---:|---:|---:|---:|
| Visit 2 `fsm_shared_proto` | `84.77%` `[79.30, 89.45]` | `84.77%` | `9.31%` | `5.37%` |
| **Visit 2 `fsm_cal_proto_v2_n16`** | **`100.00%`** `[100.00, 100.00]` | **`100.00%`** | **`0.00%`** | `4.79%` |
| Visit 3 `fsm_shared_proto` | `92.19%` `[84.38, 98.44]` | `96.88%` | `2.33%` | `0.00%` |
| **Visit 3 `fsm_cal_proto_v2_n16`** | **`71.88%`** `[60.94, 82.81]` | **`78.12%`** | **`13.28%`** | `0.98%` |

---

## 3. Exposed `BPD-CYBORG-01` (`#428`, `[101..112]`) Sanity Reproduction & Diagnostic (Strictly Separate)

Bit-exact reproduction of `#428`'s published tied baselines passed (`V2 shared = 70.8333%`, `V3 shared = 71.09375%`, `< 1e-12` diff).

- **Visit 2:** `fsm_shared_proto = 70.83%` (`2/12` at 100%) → **`fsm_cal_proto_v2_n16 = 100.00%` (`12/12` at 100%, `10/10` failures rescued, `rst_sim = 100.00%`, `rst_c2w = 0.00%`)**, counterfactual override `70.83% → 100.00%`.
- **Visit 3:** `fsm_shared_proto = 71.09%` (`8/12` at 100%, `3/12` at exact `0%`: seeds `102, 106, 110`; `112` at `53.1%`) → `fsm_cal_proto_v2_n16 = 82.81%` (`+11.72 pp`, `2` improved / `1` degraded / `9` tied, `p = 0.50`).
  - `seed 102`: `0.0% → 96.9%` (`head 3/4 → 4/4`; the remaining 1/32 miss is `v3_input_encode_acc = 31/32 = 96.9%`).
  - `seed 106`: `0.0% → 96.9%` (`head 3/4 → 4/4`; the remaining 1/32 miss is `v3_input_encode_acc = 31/32 = 96.9%`).
  - `seed 110`: `0.0% → 0.0%` (`v3_input_encode_acc = 56.2%`, `head 3/4` unchanged).
  - `seed 112`: **`53.1% → 0.0%` (degraded!)** (`v3_input_encode_acc = 53.1%`, `head` dropped `4/4 → 1/4`).

---

## 4. End-to-End Cost Benchmark INCLUDING One-Time Calibration (`Q5` PASS)

Measured on the fresh tied cohort with exact integer Python deployment (`lvmi02/model.py` semantics, 192 trajectories/pass) and matched GPU batched kernels (`B = 4096`, 50 timed iterations, RTX 5080).

### 4.1 CPU Exact-Integer Latency & Amortized Break-Even (Including Calibration)

- **One-time unlabeled calibration overhead (CPU):** `N_cal = 8`: `5.36 ms` (`16` native block calls); **`N_cal = 16`: `9.29 ms`** (`32` native block calls); `N_cal = 32`: `18.34 ms` (`64` native block calls).
- **Steady-state exact-integer deployment:** `intact = 777.61 µs/traj` | `v2_fsm_shared = 528.99 µs/traj` (`1.47×`) | **`v2_fsm_cal_n16 = 551.62 µs/traj` (`1.41×`)** | `v3_fsm_shared = 565.18 µs/traj` (`1.38×`) | **`v3_fsm_cal_n16 = 484.82 µs/traj` (`1.60×`)**.

| Replacement Arm (incl. `9.29 ms` `N_cal=16` cal.) | Break-Even Horizon | Amortized `N = 32` | Amortized `N = 100` | Amortized `N = 1,000` (`Q5 >= 1.25×`) | Amortized `N = 10,000` |
|---|---:|---:|---:|---:|---:|
| `v2_fsm_cal_n16` | **`42` traj** | `0.924×` (`26.94 ms` vs `24.88 ms`) | `1.206×` (`64.45 ms` vs `77.76 ms`) | **`1.386×`** (`560.9 ms` vs `777.6 ms`) | **`1.407×`** (`5.53 s` vs `7.78 s`) |
| `v3_fsm_cal_n16` | **`32` traj** | `1.003×` (`24.81 ms` vs `24.88 ms`) | `1.346×` (`57.77 ms` vs `77.76 ms`) | **`1.574×`** (`494.1 ms` vs `777.6 ms`) | **`1.601×`** (`4.86 s` vs `7.78 s`) |

### 4.2 GPU Batched Single-Step Benchmark (`B = 4096`, RTX 5080)
- One-time `N_cal = 16` GPU calibration: **`2.169 ms`**.
- Native tied block: `0.4429 ms/batch` vs calibrated FSM: **`0.1678 ms/batch`** (**`2.64×`** steady-state speedup; break-even after **`8` batches** of `4096`).

---

## 5. Pinned `EvalMath` Preflight Receipts (`Q6`)

Executed pinned `MoralityLabAI/EvalMath@641088594873f15eb01d3880449c56867b6d788a` (`SHA-256 = 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`) with `--report --strict` on `results/fresh_evaluation.json` (`n = 64` fresh roots). Because `n = 64 >= 59`, **`sham_quantile_uncalibrated` cleared on all 5 contrasts**. Raw overall exit code: **`2`** (`heldout_sealed = false`, `confirmation_authorized = false`).

| Contrast (`n = 64` Fresh Roots) | Mean Effect | Worst Sham Floor | 80%-Power Worlds | Strict Exit | Verdict | Reasons |
|---|---:|---:|---:|---:|---|---|
| `v2_cal_n16_vs_maxsham` | `+95.17 pp` | `12.50 pp` | `7` | `2` | `SEAL_FRESH_CONFIRMATION` | `heldout_unsealed` |
| `v2_cal_n16_vs_shared` | `+15.23 pp` | `12.50 pp` | `86` | `2` | `ADD_FRESH_ROOTS` | `heldout_unsealed`, `confirmation_underpowered` |
| `v3_cal_n16_vs_maxsham` | `+56.98 pp` | `15.62 pp` | `931` | `2` | `ADD_FRESH_ROOTS` | `heldout_unsealed`, `confirmation_underpowered` |
| `v3_cal_n16_vs_shared` | **`-2.39 pp`** | `15.62 pp` | `488` | `2` | **`NO_POSITIVE_PILOT_SIGNAL`** | `heldout_unsealed`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `v3_cal_n16_vs_wrong_rules_cal` | **`0.00 pp`** | `15.62 pp` | `null` | `2` | **`NO_POSITIVE_PILOT_SIGNAL`** | `heldout_unsealed`, `pilot_effect_not_above_mechanistic_variation_floor`, `zero_variance_pilot_power_uninformative`, `confirmation_underpowered` |

---

## 6. Post-Hoc Mechanistic Diagnosis (Strictly Separated from Preregistered Verdict)

The built-in diagnostics in `ANALYSIS.json` plus read-only post-hoc probes on the saved checkpoints pinpoint **exactly** why Visit-2 output calibration failed at Visit 3 and why `wrong_rules_cal_n16` tied:

### 6.1 Built-In Diagnostics (`ANALYSIS.json`)

| Prototype Source (`n = 64` Fresh Roots) | Mean V2 Input Centroid Acc (`H_1[3][0:2]`) | Mean V3 Input Centroid Acc (`H_2[3][0:2]`) | Roots `head 4/4` on Protos | Roots `V3(ID)` `4/4` on Protos |
|---|---:|---:|---:|---:|
| `shared_proto` (`#428`) | `100.00%` | **`66.99%`** | `59/64` | `41/64` |
| `cal_v2_n16_proto` (fitted on `H_2`) | `100.00%` | **`66.99%`** | **`46/64`** (dropped!) | **`64/64`** (100%!) |
| `cal_v3_sep_n16_proto` (fitted on `H_3` via frozen V3 centroids) | `100.00%` | **`66.99%`** | **`41/64`** (corrupted!) | `54/64` |

Stratifying the `n = 64` fresh roots by Visit-3 2D input-centroid accuracy (`v3_input_encode_acc`):
- **`v3_input_encode_acc == 1.00` (`14/64` roots):** `fsm_shared_proto = 85.71%` (`head 4/4 = 12/14`) → **`fsm_cal_proto_v2_n16 = 100.00%` (`14/14` exact 100%, `head 4/4 = 14/14`, `0/14` zeros!)**.
- **`v3_input_encode_acc < 1.00` (`50/64` roots, mean `57.75%`):** `fsm_shared_proto = 52.94%` (`head 4/4 = 47/50`) → **`fsm_cal_proto_v2_n16 = 45.87%` (`head 4/4 = 32/50`, `18/50` exact zeros!)**. **All `18/18` Visit-3 exact-zero failures occurred inside this drifted subset.**

### 6.2 Two Independent Visit-3 Bottlenecks Confirmed by Read-Only Post-Hoc Decomposition

1. **Visit-2 vs Visit-3 Output-Encoding Shift (`H_2 ≠ H_3` readout frame):** Fitting prototypes to `H_2` (`cal_v2_n16`) makes `H_2` `100%` compatible with the Visit-3 block (`V3(ID) = 64/64`), but on `18/50` drifted roots `H_2` sits outside the frozen readout head's `H_3` decision boundaries (`head 4/4` drops `59/64 → 46/64`, producing `18/64` exact zeros). Meanwhile `cal_v3_sep_n16` degraded further (`41/64` `head 4/4`, `52.69%`) because it bucketed `H_3` using the broken frozen 2D Visit-3 input centroids (`66.99%`), averaging mismatched states together.
   - **Read-only verification:** Chaining `q_1 → q_2 = T[q_1, op_2] → q_3 = T[q_2, op_3]` purely from Visit-1's `100%`-accurate centroids (still zero oracle labels, zero head queries, `N_cal = 16` `TRANSPORT_FIT_OPS`) to fit `H_3` output prototypes restores **`head 4/4 = 64/64` (`12/12` on `#428`)**, **`rst_sim = 100.00%`**, and **`0/64` exact zeros (`0/12` on `#428`)** — raising Visit-3 `rev_sim` to the exact frozen-2D-input ceiling (`66.99%` fresh, `91.93%` exposed `#428`).
2. **Visit-3 2D Input-Slice Shrinkage (`H_2[3][0:2]` is NOT sufficient across tied roots):** `LVMI-02`'s `v1_causal_iit` applies `aux_loss` only to `H_1[3][0:2]` (`radius ≈ 60`, `100.0%` separable across all `64/64` fresh roots), **not** to `H_2[3][0:2]`. Across independent seeds (including original `LVMI-02` `transport_fit` `[10..17]` where mean `v3_input_encode_acc = 51.56%`, exposed `#428` seeds `110, 112`, and `50/64` fresh roots), the tied block frequently shrinks `H_2[3][0:2]` to `radius ≈ 15–25` and routes state into the other `22` persistent dimensions (`Tokens 0, 1` and `Token 3[2:8]`). Re-fitting 2D input centroids on `H_2[3][0:2]` alone therefore still caps Visit 3 at `66.31%` (`n = 64`).
   - **Read-only verification (unlabeled 24D I/O interface calibration):** Keeping the exact same **48 frozen transition rules**, **zero oracle labels**, **zero readout-head queries**, and **`N_cal = 16` `TRANSPORT_FIT_OPS` prefixes**, if Visit 3 encodes its input from **all 24D persistent coordinates of `H_2`** via nearest-centroid match to the already-calibrated `4 × 24` Visit-2 prototypes and emits the chained `4 × 24` Visit-3 output prototypes:
     - **Fresh `[301..364]` (`n = 64`):** Visit-3 `rev_sim` jumps from `57.71%` (`18/64` zeros) to **`95.65%`** (`41/64` at `100%`, `57/64 >= 90%`, **`0/64` exact zeros**, **`rst_sim = 100.00%`**)!
     - **Exposed `#428` `[101..112]` (`n = 12`):** Visit-3 `rev_sim` jumps from `71.09%` (`3/12` zeros) to **`93.49%`** (`8/12` at `100%`, `9/12 >= 90%`, **`0/12` exact zeros**, **`rst_sim = 100.00%`**)!

### 6.3 Why the Preregistered `Q4` Wrong-Rule Control Tied (`0.00 pp`)
`make_wrong_rules_fsm` defined `T_wrong[q][op] = (T[q][op] + 1) % 4`, which is a **global bijective relabeling of the 4 abstract output state indices**. Under unlabeled bucket calibration, bucket `(q' + 1) % 4` collects the identical native vectors as bucket `q'`, making any pure output-index permutation algebraically gauge-invariant (`100.00%` V2 / `57.71%` V3, `0.00 pp` contrast -> `Q4` FAILS as preregistered).
- **Read-only verification (non-isomorphic wrong-rule control):** Swapping `INC`/`DEC` and `REF0`/`REF1` columns in the transition table (changing the equivalence-class partition rather than relabeling output indices) under the exact same `cal_n16` calibration drops fresh scores to **`48.05%` at Visit 2 and `0.00%` (`0/64`) at Visit 3** (`48.96%` / `0.00%` on `#428`).

---

## 7. Next Decision

**Do NOT scale to larger models or seal a confirmation cohort on output-only calibration (`BPD-CYBORG-02` failed `Q1–Q4` and `EvalMath` returned `NO_POSITIVE_PILOT_SIGNAL` at Visit 3).**

The evidence cleanly isolates **one concrete, falsifiable next hypothesis (`BPD-CYBORG-03`)** before any model scale-up:
1. Preregister **unlabeled per-visit 24D I/O interface calibration** (frozen 48 transition rules, `4 × 24` Visit-2 prototypes serving as both V2 output encoding and V3 24D input centroids, plus chained `4 × 24` Visit-3 output prototypes — still `N_cal = 16` `TRANSPORT_FIT_OPS`, zero labels, zero readout-head queries).
2. Replace the gauge-invariant state-shift wrong-rule control with **non-isomorphic wrong-rule transition permutations** (breaking `(q, op)` equivalence classes).
3. Test on a **new disjoint fresh tied cohort** (`n >= 64` so `EvalMath` sham calibration stays qualified) and re-measure full E2E latency including the 24D nearest-centroid input encoder.
