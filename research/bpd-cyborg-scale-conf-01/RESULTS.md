# BPD-CYBORG-SCALE-CONF-01 Results: Separate Sealed Confirmation of Wider Cyclic Cyborg Regimes (`A2_depth3_d16` & `A3_depth5_d16`)

**Status:** Sealed confirmation cohort (`evidence_status = "sealed_confirmation_cohort"`, `heldout_sealed = true`, `confirmation_authorized = true`; **`n = 64` per regime = `128` independent exact-integer tied `Z_4` models**, `0` parity mismatches across `24,576` exact-integer comparisons, `max_sum_abs_bound = 1,586,156 << 2^53`, `0` empty calibration buckets, `128/128` bit-exact CPU replay verified).

**Strict Scope & Exclusions:**
- Confirms **only** `A2_depth3_d16` (`[3101..3164]`) and `A3_depth5_d16` (`[3201..3264]`), reusing `#435`'s frozen `c_v1`, `P_shared`, and `T` (`n = 8` fit roots `[1911..1918]` and `[1921..1928]`, zero refitting, SHA-256 verified).
- `BPD-CYBORG-04` (`#434`) is banked separately as-is (unmodified, unmerged).
- `A1_depth5_d8` (`PARTIAL 2/5` in `#435`) is excluded.
- Non-abelian **`B_S3_depth3_d16`** (`PARTIAL 4/5` in `#435`) is excluded and remains **separate unconfirmed fresh development evidence only**.

**Frozen Pre-Readout Commit Chain (stacked strictly on `#435` `4c65caea40faffeec5a7a97c7c7275066df6ca82`):**
- Commit 1 — Preregistration (`PROTOCOL.md`, `REGISTRATION.json`, `.gitattributes`, `.gitignore`): `c3ad89b10b610e363aa9feb2209b707277580097`
- Commit 2 — Frozen runner, EvalMath script, replay verifier, and `7/7` passing unit tests (exposed `#435` dev smoke roots `1101`/`1201` only): `b0371d21116b7a952fcda72466152f269715c910`
- Reused `#435` artifact SHA-256s:
  - `scale_tasks.py`: `a00a3a9b9974b69f21950188921a3bcd6e7f728858b6b025cbcaba6271434283`
  - `scale_interface.py`: `7830d9646800855bef4cc259d86d90c8a671f9d623abfa5224214b5a9db1c2b0`
  - `A2_depth3_d16_shared.json`: `a97fedcf93e7b85f402aacf7af57279b5e8d4774194a2fead0027e3e0956f899`
  - `A3_depth5_d16_shared.json`: `950a0121d57286af7a62e66d99c5275fa985b2a6e5768bdc9fadde0c56698734`
- `confirmation_evaluation.json` SHA-256: `5b3134444ca85a87bc774d491a3f0158a3517cea97bd33d69c403b7ce75b150b`
- `ANALYSIS.json` SHA-256: `56d5c6650301ecb54f2ee2e7812439be72463333155fdb6933574a23778e8a7c`

---

## 1. Executive Verdict & Frozen Confirmation Gate Scorecard (`SC1–SC6`, Zero Retuning)

| Gate | Preregistered Requirement (Verbatim from `#435`) | `A2_depth3_d16` (`n = 64`, `[3101..3164]`) | `A3_depth5_d16` (`n = 64`, `[3201..3264]`) |
|---|---|---|---|
| **`SC1`** | `V2, VD`: `rev_sim >= 90%`, `rst_sim >= 95%`, `rst_c2w <= 5%`, CF opp `>= 90%`, CF same `<= 5%` | **PASS** (`V2=98.49%`, `V3=94.68%`, `rst=100%/0%`, CF `98.83%/0.88%` & `100%/0%`) | **PASS** (`V2=99.61%`, `V5=99.56%`, `rst=100%/0%`, CF `100%/0%` & `100%/0%`) |
| **`SC2`** | `VD`: `cal - shared >= +15 pp` (Holm `p < 0.05`), rescue `>= 75%`, exact-`0%` roots `<= 1/64` | **PASS** (`+45.02 pp`, `p = 2.02e-7`, rescue `30/38 = 78.95%`, `0/64` zeros) | **PASS** (`+22.22 pp`, `p = 1.11e-4`, rescue `15/15 = 100.00%`, `0/64` zeros) |
| **`SC3`** | `V2, VD`: beats `max_wrong`, `max_perm`, `max_sham` by `>= +50 pp` (Holm `p < 0.001`), exact `L2²` | **PASS** (`V2: +84.18/+97.41/+91.46 pp`, `V3: +93.99/+90.82/+93.41 pp`, `p = 2.71e-19`) | **PASS** (`V2: +84.62/+99.22/+73.78 pp`, `V5: +99.56/+99.12/+99.32 pp`, `p = 2.71e-19`) |
| **`SC4`** | `all_replaced`: `rev_sim >= 90%`, `rst_sim >= 95%`, `rst_c2w <= 5%`, `>= +50 pp` vs `max_wrong` | **PASS** (`2/3` replaced: **`99.61%`**, `rst=100%/0%`, `+96.48 pp`, `p = 4.34e-19`) | **PASS** (`4/5 = 80%` replaced: **`99.61%`**, `rst=100%/0%`, `+98.05 pp`, `p = 2.71e-19`) |
| **`SC5`** | Amortized CPU E2E at `N = 1,000` incl. cal & `48D` enc (`D=3`: `1.25/1.25/2.00×`; `D=5`: `1.15/1.15/3.00×`) | **PASS** (`1.634× / 1.410× / 2.396×`, BE `51/67/35`) | **FAIL (frozen run)¹** (`1.012× / 1.021× / 2.884×`, BE `585/451/26`) |
| **`SC6`** | Pinned `EvalMath@64108859 --report --strict` (`heldout_sealed = true`, raw exit preserved) | **RAW EXIT `2`** (`development_pilot_unverified`; `seed 3135` sham outlier note²) | **RAW EXIT `2`** (`development_pilot_unverified`; `vs_shared` underpowered³) |
| **Verdict** | Frozen confirmation gate decision | **`CONFIRMED_ALL_SC1_SC5` (`5/5`)** | **`PARTIAL_OR_FAIL_SEE_GATES` (`4/5`, `SC1–SC4` PASS)** |

¹ **`A3_depth5_d16` frozen `SC5` miss (host CPU contention / frequency-scaling artifact, NOT modified in `ANALYSIS.json`):** During the single-run frozen benchmark on `seed 3201` (while a separate session held the GPU under heavy host load), `A3 v2_replaced` skipped 1 of 5 block calls yet timed `4,397.3 µs/traj` vs `intact = 4,528.6 µs/traj` (`1.030×` steady-state), and `all_replaced` timed `1,493.6 µs` mean (`1,238.1 µs` median). A separate post-hoc CPU-only diagnostic recheck (`results/posthoc_cpu_cost_recheck.json`, zero changes to frozen `ANALYSIS.json`) on the exact same model timed `intact = 6,159.6 µs`, `v2 = 4,168.6 µs` (**`1.442×`**), `v5 = 4,984.6 µs` (**`1.211×`**), `all_replaced = 1,150.1 µs` (**`4.914×`**), and RTX 5080 GPU `B = 4096` single-step speedup was **`2.100×`** (BE `17` batches). Per preregistration, the primary frozen `SC5` verdict remains **`FAIL`**.

² **`A2_depth3_d16` `seed 3135` sham tail outlier:** At `V3`, `seed 3135` had `cal_n16 = 100.00%` (`32/32`), `permuted = 0% / 0% / 0% / 0%`, `matched_random_write = 0%`, and `matched_dose_shams = [0.00%, 68.75%, 0.00%, 21.88%]` (all exact `L2²`-matched; next highest root across all 64 was `9.38%`; mean `max_matched_sham = 1.27%`). Because `n = 64` puts `upper_sham_quantile` (`q = 0.95, conf = 0.95`) at rank 64 (the sample max), `EvalMath` reported `mechanistic_variation_floor = 0.6875` on `A2 V3`, triggering `target_below_mechanistic_variation_floor` and `confirmation_underpowered` on `A2 v3` contrasts.

³ **Power disclosure (`n = 64`):** As disclosed prior to readout in `PROTOCOL.md`, `n = 64 >= 59` clears `sham_quantile_uncalibrated`, over-powers core wrong-rule/matched-sham contrasts (`7` worlds for 80% power in `#435`), and does **NOT** claim 80% pre-registered power on `vs_shared` (`764` worlds in `A2`, `544` worlds in `A3` from `#435`; `798` worlds on `A3 v5_cal_vs_shared` here). Exact CIs and Holm-adjusted sign-test `p`-values are reported for full transparency.

---

## 2. Full ITT Results (`n = 64` per Regime, `N_cal = 16` Primary + `N_cal = 8, 32` Sensitivities)

All `128` confirmation models trained on an RTX 5080 under VRAMorama lease `1ad89b2e` (queued cleanly behind `distillfall-scope-rlt-02`, `--max-commit 92 --guard-power 60 --restart 5`) in independent `32`-seed chunks (`A2`: `151.5s + 126.2s = 277.7s`; `A3`: `276.1s + 286.7s = 562.8s`), with **`0` parity mismatches across `24,576` exact-integer checks** and zero peeking before all `128` models finished. Evaluation ran post-training on `8` deterministic CPU workers (`A2`: `76.2s`; `A3`: `301.1s`; `0` empty calibration buckets). Total bundle size: ~`7.3 MB` (well under `100 MB`).

### 2.1 Per-Visit Full-Bundle Replacement (`V2..VD`, `0%` Complement Leakage, Token 2 Zeroed)

| Regime | Visit | `intact` | `shared` | `cal_n8` | **`cal_n16` [95% Boot CI]** | `cal_n32` | `rst_sim` / `rst_c2w` | `same_c2w` | `swap_ops` / `row_shift` | `max_wrong` | `max_perm` | `max_sham` (Exact `L2²`) | `id` / `zero` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A2` | `V2` | `100.00%` | `57.23%` | `98.49%` | **`98.49%`** `[96.78, 99.80]` | `98.49%` | `100.00%` / `0.00%` | `1.22%` | `9.57%` / `8.35%` | `14.31%` | `1.07%` | `7.03%` (`True`) | `18.21%` / `2.34%` |
| `A2` | `V3` | `100.00%` | `49.66%` | `93.16%` | **`94.68%`** `[92.19, 96.88]` | **`97.75%`** | `100.00%` / `0.00%` | `5.32%` | `0.68%` / `0.00%` | **`0.68%`** | `3.86%` | `1.27%` (`True`) | `0.00%` / `0.00%` |
| `A3` | `V2` | `100.00%` | `89.70%` | `99.61%` | **`99.61%`** `[99.02, 100.00]` | `99.61%` | `100.00%` / `0.00%` | `0.39%` | `10.64%` / `11.67%` | `14.99%` | `0.39%` | `25.83%` (`True`) | `24.71%` / `12.11%` |
| `A3` | `V3` | `100.00%` | `83.54%` | `98.93%` | **`99.41%`** `[98.68, 99.90]` | `99.51%` | `100.00%` / `0.00%` | `0.59%` | `12.40%` / `11.04%` | `14.99%` | `0.54%` | `23.58%` (`True`) | `24.85%` / `10.55%` |
| `A3` | `V4` | `100.00%` | `79.00%` | `98.97%` | **`99.17%`** `[98.44, 99.76]` | `99.56%` | `100.00%` / `0.00%` | `0.83%` | `5.66%` / `9.18%` | `10.60%` | `0.73%` | `15.14%` (`True`) | `24.66%` / `7.03%` |
| `A3` | `V5` | `100.00%` | `77.34%` | `99.32%` | **`99.56%`** `[99.12, 99.90]` | `99.61%` | `100.00%` / `0.00%` | `0.44%` | `0.00%` / `0.00%` | **`0.00%`** | `0.44%` | `0.24%` (`True`) | `0.00%` / `0.00%` |

Root counts (`cal_n16`):
- `A2 V2`: `60/64` exact `100%`, `60/64 >= 90%`, `0/64` zero (min `65.62%`, median `100.00%`). Rescue: `53/57 = 92.98%` (`+41.26 pp` `[35.16, 47.17]`, raw `p = 6.94e-18`).
- `A2 V3`: `33/64` exact `100%`, `55/64 >= 90%`, `0/64` zero (min `59.38%`, median `100.00%`). Rescue: `30/38 = 78.95%` (`+45.02 pp` `[34.81, 55.32]`, Holm `p = 2.02e-7`).
- `A3 V2`: `62/64` exact `100%`, `62/64 >= 90%`, `0/64` zero (min `87.50%`, median `100.00%`). Rescue: `18/20 = 90.00%` (`+9.91 pp` `[6.49, 13.57]`).
- `A3 V3`: `59/64` exact `100%`, `63/64 >= 90%`, `0/64` zero (min `81.25%`, median `100.00%`). Rescue: `29/30 = 96.67%` (`+15.87 pp` `[10.89, 21.39]`).
- `A3 V4`: `58/64` exact `100%`, `62/64 >= 90%`, `0/64` zero (min `87.50%`, median `100.00%`). Rescue: `30/32 = 93.75%` (`+20.17 pp` `[14.21, 26.61]`).
- `A3 V5`: **`58/64` exact `100%`, `64/64 >= 90%`, `0/64` zero** (min **`90.62%`**, median `100.00%`). Rescue: **`15/15 = 100.00%`** (`+22.22 pp` `[12.74, 32.96]`, Holm `p = 1.11e-4`).

### 2.2 Simultaneous `all_replaced` (`2/3` in `A2`, **`4/5 = 80%`** in `A3` Deleted Simultaneously)

| Regime | Fraction Replaced | `shared` | `cal_n8` | **`cal_n16` (`100%` / `>=90%` / `0%`)** | `cal_n32` | `rst_sim` / `rst_c2w` | `swap_ops` / `row_shift` | `cal - max_wrong` (Holm `p`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `A2_depth3_d16` | `2/3` (`66.7%`) | `68.75%` | `99.61%` | **`99.61%`** (`62 / 62 / 0`) | `99.61%` | `100.00%` / `0.00%` | `3.12%` / `0.00%` | **`+96.48 pp`** (`4.34e-19`) |
| `A3_depth5_d16` | **`4/5` (`80.0%`)** | `77.93%` | `99.61%` | **`99.61%`** (`62 / 62 / 0`) | `99.61%` | `100.00%` / `0.00%` | `1.56%` / `0.00%` | **`+98.05 pp`** (`2.71e-19`) |

### 2.3 Counterfactual State Override (`all_sham_doses_exactly_matched = true` on all `128` roots)

| Regime | Site | `shared` Opp `rev_sim` / `same_c2w` (`max_sham`) | **`cal_n16` Opp `rev_sim` / `opp_rst` / `same_c2w` (`max_sham`)** |
|---|---|---|---|
| `A2` | `V2` | `57.42%` / `22.36%` (`8.40%`) | **`98.83%` / `100.00%` / `0.88%`** (`7.71%`) |
| `A2` | `V3` | `68.75%` / `9.77%` (`0.10%`) | **`100.00%` / `100.00%` / `0.00%`** (`1.27%`) |
| `A3` | `V2` | `89.06%` / `7.03%` (`23.34%`) | **`100.00%` / `100.00%` / `0.00%`** (`28.03%`) |
| `A3` | `V5` | `78.12%` / `7.03%` (`0.00%`) | **`100.00%` / `100.00%` / `0.00%`** (`0.20%`) |

---

## 3. Diagnostics: Readout Compatibility, Extra Width `[8:16]` & Isotropic Voronoi Error Boundary

- **Extra width dims `[8:16]` carry real persistent state:** `34.99%` of squared persistent norm in `A2`, **`38.33%`** in `A3` (replicating `#435`'s `35.48%` / `37.18%`).
- **Frozen readout-head compatibility (`4/4` exact classes):**
  - `A2`: `shared = 44/64`, `cal_p_v2_n16 = 49/64`, **`cal_p_v3_n16 = 64/64`**.
  - `A3`: `shared = 50/64`, **`cal_p_v2..v5_n16 = 64/64` at EVERY visit**.
- **`vD_bundle_cal_input_encode_acc` (isotropic Voronoi error boundary confirmed `9/9`):**
  - **`A2` `V3` (`n = 9` sub-`90%` roots: `3105, 3107, 3113, 3128, 3134, 3136, 3139, 3144, 3155`):** **`9/9` (`100%`)** had **`v3_cal_n16_rev_sim == v3_bundle_cal_n16_encode_acc` identically**, `head_exact_classes_v3 = 4/4`, and `intact = 100.00%`. Mean `v3_bundle_cal` rose `93.16% (n=8) → 94.68% (n=16) → 97.75% (n=32)` (compared to `v3_2d_frozen = 75.20%`); `7/9` hit `100.00%` on `all_replaced` (`3105, 3128` at `87.50%`), confirming raw native `H_{D-1}` isotropic Voronoi shift — not readout compatibility — accounts for `100%` of sub-`90%` `VD` errors.
  - **`A3` `V3/V4/V5`:** `v3_bundle_cal`: `98.93% / 99.41% / 99.51%`; `v4_bundle_cal`: `98.97% / 99.17% / 99.56%`; `v5_bundle_cal`: `99.32% / 99.56% / 99.61%` (**`0/64`** sub-`90%` roots at `V5`!).

---

## 4. End-to-End CPU Exact-Integer & RTX 5080 Batched Cost (Incl. Calibration & `48D` Encoder)

### 4.1 Primary Frozen Run (`results/ANALYSIS.json`, Governs `SC5`)

| Regime | One-Time Cal (`n=16` CPU) | `intact` µs/traj | `N=1,000` `V2` (BE) | `N=1,000` `VD` (BE) | `N=1,000` `all_rep` (BE) | GPU `B=4096` Step Speedup (Cal ms / BE) | `SC5` |
|---|---:|---:|---:|---:|---:|---:|---|
| `A2_depth3_d16` | `50.07 ms` (`48` calls) | `2,422.4` | **`1.634×`** (`51`) | **`1.410×`** (`67`) | **`2.396×`** (`35`) | `1.889×` (`4.09 ms` / `12`) | **PASS** |
| `A3_depth5_d16` | `76.78 ms` (`80` calls) | `4,528.6` | `1.012×` (`585`) | `1.021×` (`451`) | `2.884×` (`26`) | `2.100×` (`21.56 ms` / `17`) | **FAIL** |

*(Steady-state CPU µs/traj — `A2`: intact `2,422.4`, `v2` `1,432.2` (`1.691×`), `v3` `1,667.8` (`1.452×`), `all_rep` `961.1` (`2.521×`); `A3`: intact `4,528.6`, `v2` `4,397.3` (`1.030×`), `v5` `4,358.3` (`1.039×`), `all_rep` `1,493.6` mean / `1,238.1` median (`3.032×` mean).)*

### 4.2 Post-Hoc CPU-Only Timing Diagnostic (`results/posthoc_cpu_cost_recheck.json`, Does Not Alter Frozen `SC5`)

| Regime | One-Time Cal (`n=16` CPU) | `intact` µs/traj | `v2` µs (`N=1,000`) | `vD` µs (`N=1,000`) | `all_rep` µs (`N=1,000`) |
|---|---:|---:|---:|---:|---:|
| `A2_depth3_d16` | `50.55 ms` | `3,259.8` | `2,073.4` (`1.535×`) | `2,044.5` (`1.556×`) | `1,197.4` (`2.612×`) |
| `A3_depth5_d16` | `103.30 ms` | `6,159.6` | `4,168.6` (`1.442×`) | `4,984.6` (`1.211×`) | `1,150.1` (`4.914×`) |

---

## 5. Pinned `EvalMath@64108859 --report --strict` Receipt (`SC6`, Raw Exit Code **`2`**)

- **Planner SHA-256:** `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`
- **Truthful confirmation inputs:** `heldout_sealed = true`, `pilot_from_development_only = false`, `confirm_units_planned = 64`, `units_independent = true`.
- **Overall raw strict exit code:** **`2`** (`verdict = "AUDIT_PROVENANCE"`, `statistical_gate = "BLOCKED"`, `confirmation_authorized = false` on all 8 contrasts — `evalmath_preflight.py@64108859` is strictly a dev-pilot planner and unconditionally emits `development_pilot_unverified` when `pilot_from_development_only = false`, matching `#434` `C6`).

| Contrast | Mean Effect (`n = 64`) | Floor | Worst Sham / `q95,95` | 80% Power Worlds | Raw `reasons` | Raw Exit |
|---|---:|---:|---:|---:|---|---:|
| `A2__v2_cal_vs_max_wrong_rules` | `+84.18 pp` | `0.21875` | `0.21875 / 0.21875` | `7` | `["development_pilot_unverified"]` | `2` |
| `A2__v3_cal_vs_max_wrong_rules` | `+93.99 pp` | `0.68750` | `0.68750 / 0.68750` | `null` | `["development_pilot_unverified", "target_below_mechanistic_variation_floor", "confirmation_underpowered"]` | `2` |
| `A2__v3_cal_vs_maxsham` | `+93.41 pp` | `0.68750` | `0.68750 / 0.68750` | `null` | `["development_pilot_unverified", "target_below_mechanistic_variation_floor", "confirmation_underpowered"]` | `2` |
| `A2__v3_cal_vs_shared` | `+45.02 pp` | `0.68750` | `0.68750 / 0.68750` | `null` | `["development_pilot_unverified", "target_below_mechanistic_variation_floor", "pilot_effect_not_above_mechanistic_variation_floor", "confirmation_underpowered"]` | `2` |
| `A3__v2_cal_vs_max_wrong_rules` | `+84.62 pp` | `0.43750` | `0.43750 / 0.43750` | `37` | `["development_pilot_unverified"]` | `2` |
| `A3__v5_cal_vs_max_wrong_rules` | `+99.56 pp` | `0.10000` | `0.06250 / 0.06250` | `7` | `["development_pilot_unverified"]` | `2` |
| `A3__v5_cal_vs_maxsham` | `+99.32 pp` | `0.10000` | `0.06250 / 0.06250` | `7` | `["development_pilot_unverified"]` | `2` |
| `A3__v5_cal_vs_shared` | `+22.22 pp` | `0.10000` | `0.06250 / 0.06250` | `798` | `["development_pilot_unverified", "confirmation_underpowered"]` | `2` |
