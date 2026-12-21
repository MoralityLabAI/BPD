# BPD-CYBORG-SCALE-01 Results: Depth, Width & Non-Abelian `S_3` Scale-Up Stress Test

**Status:** Fresh development evidence (`n = 32` disjoint fresh roots **per regime** = **`128` scored fresh dev roots + `32` disjoint fit roots = `160` independent exact-integer tied models**, `0` parity mismatches, `0` empty calibration buckets; `heldout_sealed = false`, `confirmation_authorized = false`). Strictly disjoint from `LVMI-02` `[10..17]`, `#428` `[101..112]`, `#430` `[301..364]`, `#431` `[401..464]`, concurrent confirmation `[501..756]`, and discarded smoke seeds `[991..996]`.

**Frozen Pre-Readout Commits (strictly prior to training any fit `[1901..2908]` or dev `[1001..2032]` seed):**
- Parent base: `BPD-CYBORG-03` (`#431`, `027cdb3c6185498ea0b33b4b11b318d3e3804eec`, unmodified).
- Preregistration (`PROTOCOL.md`, `REGISTRATION.json`): `6b33ba87`
- Code & `7/7` hygiene/non-isomorphism/parity tests: `425c624b`

---

## 1. Executive Summary & Frozen Gate Scorecard (`S1–S5`, Zero Post-Readout Retuning)

| Regime | Group / Shape | `d_bundle` (`[8:16]` var) | Intact | `V2` Shared → Cal | `VD` Shared → Cal | **`all_replaced`** (`D-1/D`) | `max_wrong` at `VD` | `S1` | `S2` | `S3` | `S4` | `S5` | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| **`A1_depth5_d8`** | `Z_4`, `D=5, d=8` | `24D` (—) | `94.92%` | `70.31% → 95.02%` | `60.25% → 92.19%` | **`92.97%`** (`4/5`) | `0.00%` | FAIL¹ | FAIL² | **PASS** | FAIL¹ | **PASS** | `PARTIAL (2/5)` |
| **`A2_depth3_d16`** | `Z_4`, `D=3, d=16` | `48D` (`35.5%`) | `99.22%` | `60.45% → 96.39%` | `47.36% → 92.29%` | **`97.66%`** (`2/3`) | `0.00%` | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **`PASS_ALL_S1_S5`** |
| **`A3_depth5_d16`** | `Z_4`, `D=5, d=16` | `48D` (`37.2%`) | `99.32%` | `89.06% → 99.80%` | `82.91% → 98.93%` | **`100.00%`** (`4/5`) | `0.00%` | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **`PASS_ALL_S1_S5`** |
| **`B_S3_depth3_d16`** | **`S_3`**, `D=3, d=16` | `48D` (`36.5%`) | `99.87%` | `50.00% → 100.00%` | `0.46% → 92.71%` | **`100.00%`** (`2/3`) | `3.97%` | **PASS** | FAIL³ | **PASS** | **PASS** | **PASS** | `PARTIAL (4/5)` |

¹ **`A1_depth5_d8` failure boundary (exact `2/32` unconverged native roots):** `seed 1017` (`intact=81.25%`, `v2_enc=75.0%`, `head_v5=3/4`) and `seed 1021` (`intact=12.50%`, `v2_enc=62.5%`, `head_v5=1/4`). Every other root (`30/32`) hit `>= 90%` at `V5` and `100%` `rst_sim`. Thus `S1` missed solely on `v5 rst_sim = 93.75%` (`< 95.0%`), `S4` missed solely on `all_rep rst_sim = 93.75%` (`< 95.0%`), and `S2` missed solely on `n_exact_0pct = 2/32` (`> 1`). **Doubling width (`A3_depth5_d16`) eliminated both unconverged roots (`fit_v1_align: 85.94% → 100.00%`, `head_v5: 30/32 → 32/32`, `all_rep: 92.97% → 100.00%`).**

² `A1` `S2`: `cal - shared = +31.93 pp` (Holm `p = 7.45e-4`), rescue `13/15 = 86.67%` (both pass); only `n_exact_0pct = 2/32 > 1`.

³ **`B_S3_depth3_d16` failure boundary (`v3` raw 48D Euclidean Voronoi shift, NOT head or FSM failure!):** `cal - shared = +92.25 pp` (Holm `p = 1.16e-9`), `0/32` exact zeros, `head_v3 = 6/6` on **`32/32`** roots, `V2 = 100.00%` (`32/32`), and **`all_replaced = 100.00%` (`32/32`, `100.0%` non-commuting order accuracy)**. At `V3`, `21/32` (`65.625% < 75.0%`) cleared `>= 90%` (`30/32 >= 80%`, `min = 68.75%`, `median = 95.83%`), and **`11/11` sub-`90%` roots had `v3_cal_n24 == v3_bundle_enc_n24` to 4 decimal places**.

---

## 2. Headline Mechanistic Findings

1. **Zero error accumulation across 5 chained visits (`A3_depth5_d16`, `48D` bundle, `4/5 = 80%` visits replaced):**
   - `V2`: `89.06% → 99.80%` (`rst=100.00%`, `max_w=18.95%`, `max_sham=26.07%`)
   - `V3`: `80.27% → 98.54%` (`rst=100.00%`, `max_w=16.60%`, `max_sham=23.24%`)
   - `V4`: `78.22% → 99.02%` (`rst=100.00%`, `max_w=8.59%`, `max_sham=13.77%`)
   - `V5`: `82.91% → 98.93%` (`rst=100.00%`, `max_w=0.00%`, `max_sham=0.20%`)
   - **`all_replaced` (`V2–V5` simultaneously deleted!):** **`100.00%` (`32/32`, `rst=100.00%`, `rst_c2w=0.00%`, `max_w=0.00%`)**, exceeding native `intact = 99.32%`.
2. **Width rescues depth, and extra dims `[8:16]` carry real state:** Across all three `d_model = 16` regimes, **`35.48%–37.18%`** of persistent-bundle squared norm lives in coordinates `[8:16]` (`A2: 35.48%`, `A3: 37.18%`, `B_S3: 36.46%`).
3. **Minimal non-abelian `S_3` (`B_S3_depth3_d16`) separates true `S_3` from abelian `Z_6` and reversed-order right-action `g·a`:**
   - **Visit 2 (`32/32` exact):** `cal = 100.00%` (`n=12,24,36` all `100.00%`) vs `shared = 50.00%`, `abelian_z6 = 20.96%`, `right_action = 35.81%`, `swap_ops = 2.86%`, `perm = 0.00%`, `sham = 1.56%`, CF `100.00% / 0.00%`.
   - **Visit 3 (`0/32` zeros, `32/32` `head 6/6`):** `cal = 92.71%` (`+92.25 pp` over `shared = 0.46%`, `31/32` zeros!) vs **`abelian_z6 = 0.00%`** (`32/32` zeros), **`right_action = 3.97%`** (`24/32` zeros), **`swap_ops = 0.00%`** (`32/32` zeros), `perm = 0.26%`, `sham = 0.07%`, CF `100.00% / 0.00%`.
   - **Simultaneous `all_replaced` (`2/3` replaced):** **`100.00%` (`32/32`, `n=12,24,36` all `100.00%`)** vs `shared = 0.52%`, **`abelian_z6 = 0.00%`**, **`right_action = 1.43%`**, **`swap_ops = 0.26%`**.
   - **Explicit Non-Commuting Order-Sensitivity (`R·S ≠ S·R`, `R²·S ≠ S·R²`, `24` ordered pairs/root):**
     | Arm | Both-Exact Rate | Order-Distinct Rate |
     |---|---:|---:|
     | `intact` | `99.87%` | `100.00%` |
     | **`fsm_all_replaced` (`2/3` replaced)** | **`100.00%`** | **`100.00%`** |
     | `fsm_cal_v3` | `86.46%` | `93.49%` |
     | `fsm_shared_v3` | `4.69%` | `36.85%` |
     | `wrong_abelian_z6_all_replaced` / `v3` | **`0.00%` / `4.30%`** | `0.00%` / `70.70%` |
     | `wrong_right_action_all_replaced` / `v3` | **`11.98%` / `15.89%`** | `80.21%` / `55.47%` |
     | `wrong_swap_ops_all_replaced` / `v3` | **`2.86%` / `2.47%`** | `42.71%` / `76.30%` |
4. **Universal residual bottleneck across `A2`, `A3`, and `B_S3`:** Every single sub-`90%` root at `VD` (`5/32` in `A2`, `1/32` in `A3`, `11/32` in `B_S3`) had **`head_exact_classes == K/K` (`100%` of all `96` roots!)** and **`rev_sim == vD_bundle_cal_input_encode_acc` identically**. Increasing `B_S3` `N_cal` from `24 → 36` barely moved `v3` (`92.71% → 92.58%`, e.g. `seed 2023: 68.75% → 64.58%`), identifying **isotropic Euclidean Voronoi boundaries on raw native `H_{D-1}` calibrated on disjoint ops** (not sample size or readout compatibility) as the sole error source. Replacing upstream visits (`all_replaced`) removes raw native `H_{D-1}` and lifts `A3` to `100.00%` and `B_S3` to `100.00%`.

---

## 3. Per-Regime Detailed Controls, Counterfactuals & Cost Benchmarks (`N_cal = 16` for `Z_4`, `24` for `S_3`)

### 3.1 Non-Isomorphic Controls & Exact-`L2²` Shams (`all_sham_doses_exactly_matched = true` at every visit & CF)

| Regime | Visit | `cal` [95% Boot CI] | `rst_sim` / `rst_c2w` | `same_c2w` | `max_wrong` | `max_perm` | `max_sham` | CF Opp `rev_sim` / `same_c2w` | Holm `p` (`cal > max_w`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1` | `V2` | `95.02%` `[87.79, 99.61]` | `100.00%` / `0.00%` | `3.51%` | `16.80%` | `1.17%` | `23.05%` | `96.88%` / `1.42%` | `1.54e-8` |
| `A1` | `V3` | `95.51%` `[89.16, 99.32]` | `100.00%` / `0.00%` | `3.25%` | `21.68%` | `0.78%` | `18.95%` | — | — |
| `A1` | `V4` | `92.68%` `[85.55, 98.05]` | `100.00%` / `0.00%` | `5.25%` | `14.16%` | `2.83%` | `11.13%` | — | — |
| `A1` | `V5` | `92.19%` `[82.71, 98.73]` | `93.75%` / `3.12%` | `4.37%` | `0.00%` | `1.37%` | `0.29%` | `93.75%` / `2.84%` | `4.66e-9` |
| `A2` | `V2` | `96.39%` `[92.29, 99.22]` | `100.00%` / `0.00%` | `3.02%` | `11.72%` | `1.46%` | `7.52%` | `98.44%` / `0.94%` | `1.16e-9` |
| `A2` | `V3` | `92.29%` `[86.62, 96.97]` | `100.00%` / `0.00%` | `7.58%` | `0.00%` | `4.30%` | `0.00%` | `100.00%` / `0.00%` | `1.16e-9` |
| `A3` | `V2` | `99.80%` `[99.41, 100.00]` | `100.00%` / `0.00%` | `0.12%` | `18.95%` | `0.00%` | `26.07%` | `100.00%` / `0.00%` | `1.16e-9` |
| `A3` | `V3` | `98.54%` `[96.29, 100.00]` | `100.00%` / `0.00%` | `1.03%` | `16.60%` | `0.78%` | `23.24%` | — | — |
| `A3` | `V4` | `99.02%` `[97.46, 100.00]` | `100.00%` / `0.00%` | `0.51%` | `8.59%` | `0.78%` | `13.77%` | — | — |
| `A3` | `V5` | `98.93%` `[97.17, 100.00]` | `100.00%` / `0.00%` | `0.66%` | `0.00%` | `0.78%` | `0.20%` | `100.00%` / `0.00%` | `1.16e-9` |
| `B_S3` | `V2` | `100.00%` `[100.00, 100.00]` | `100.00%` / `0.00%` | `0.00%` | `36.72%` | `0.00%` | `1.56%` | `100.00%` / `0.00%` | `1.16e-9` |
| `B_S3` | `V3` | `92.71%` `[89.97, 95.25]` | `100.00%` / `0.00%` | `7.28%` | `3.97%` | `0.26%` | `0.07%` | `100.00%` / `0.00%` | `1.16e-9` |

`N_cal` sensitivities (`rev_sim`):
- `A1` `V5`: `n=8: 85.16%`, `n=16: 92.19%`, `n=32: 94.53%` (`all_rep`: `87.11% / 92.97% / 95.31%`).
- `A2` `V3`: `n=8: 89.36%`, `n=16: 92.29%`, `n=32: 93.75%` (`all_rep`: `97.66% / 97.66% / 97.66%`).
- `A3` `V5`: `n=8: 98.54%`, `n=16: 98.93%`, `n=32: 99.02%` (`all_rep`: `100.00% / 100.00% / 100.00%`).
- `B_S3` `V3`: `n=12: 88.35%`, `n=24: 92.71%`, `n=36: 92.58%` (`all_rep`: `100.00% / 100.00% / 100.00%`).

### 3.2 End-to-End CPU Exact-Integer & RTX 5080 Batched Cost (`S5` ALL PASS)

| Regime | One-Time Cal (CPU) | `intact` µs/traj | `N=1,000` `V2` (BE) | `N=1,000` `VD` (BE) | **`N=1,000` `all_rep` (BE)** | GPU `B=4096` Step Speedup (Cal ms) |
|---|---:|---:|---:|---:|---:|---:|
| `A1_depth5_d8` | `29.26 ms` | `1,780.9` | `1.203×` (`89`) | `1.185×` (`96`) | **`4.013×` (`22`)** | `1.767×` (`7.67 ms`) |
| `A2_depth3_d16` | `46.69 ms` | `3,124.2` | `1.279×` (`65`) | `1.686×` (`36`) | **`3.250×` (`22`)** | `1.905×` (`6.38 ms`) |
| `A3_depth5_d16` | `104.80 ms` | `6,030.6` | `1.168×` (`108`) | `1.337×` (`65`) | **`3.548×` (`24`)** | `1.244×` (`9.68 ms`) |
| `B_S3_depth3_d16` | `115.17 ms` | `3,923.7` | `1.278×` (`119`) | `1.503×` (`81`) | **`2.686×` (`45`)** | `1.129×` (`3.84 ms`) |

*(Note: GPU batched `B=4096` timings were collected on a shared RTX 5080 alongside another session's process and are reported as secondary; `S5` evaluates exact-integer CPU amortized E2E speedup including calibration and `d_bundle`-D nearest-centroid encoding.)*

---

## 4. Pinned `EvalMath@64108859 --report --strict` Receipts

- **Planner SHA-256:** `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`
- **Overall raw strict exit code:** **`2`** (`heldout_sealed = false`, `confirmation_authorized = false`).
- Because each sub-regime has `n = 32 < 59`, all `16` contrasts return `CALIBRATE_SHAMS` (`heldout_unsealed`, `sham_quantile_uncalibrated`). Every single core mechanism contrast (`v2/vD vs max_wrong_rules`, `vD vs max_sham` across all 4 regimes = `12/12`) needs only **`7` worlds for 80% power**; `B_S3 v3_cal_vs_shared` (`+92.25 pp`) needs only **`42` worlds**.

---

## 5. Next Scientific Step

Unlabeled per-visit persistent-bundle I/O calibration scales cleanly across **2× width (`48D`), 5-visit depth (`4/5` replaced at `100.00%`), and non-abelian `S_3` (`100.00%` `all_replaced`, `0.00%` abelian `Z_6`, `1.43%` right-action)**. The single identified bottleneck for scaling further (to larger `K`, larger `d_bundle`, and pretrained models) is the **isotropic Euclidean Voronoi input encoder on raw intermediate activations** calibrated on disjoint ops — motivating a targeted test of **whitened / linear-probe / discriminative input encoders** alongside sealed confirmation on the frozen `Z_4` / `S_3` protocol.
