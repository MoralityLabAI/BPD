# BPD-COMP-ROBUST-01 Results: Does the LVMI-02 State Edit Survive a Challenge to What It Leaves Out?

**Date:** 2026-12-19  
**Starting commit:** `2aeb7e100130a404a17641c2dfd9247430383314` (`MoralityLabAI/BPD`, LVMI-02 Draft PR `#424`; zero LVMI-02 files modified)  
**Branch:** `research/lvmi02-complement-robustness`  
**Frozen preregistration commit:** `b43735df3d255a106ecf5154008546f064cdfefd` (`PROTOCOL.md`, `REGISTRATION.json`, frozen prior to new readout)  
**Frozen code/test commit:** `cbef918e73a499700e8418e0b403d84b0e940587`  
**Evidence classification:** **Exposed development evidence only** (`development_seeds = [101..112]` reused from LVMI-02; `pilot_from_development_only = true`, `heldout_sealed = false`, `confirmation_authorized = false`). All `n = 12` `tied` and `n = 12` `untied` saved public synthetic roots retained in full ITT. CPU-only exact integer arithmetic; zero training, downloads, GPU, remote inference, or sealed data.

---

## Executive Verdict & Decision Summary

| Evaluation Lane | Key Measured Outcome | Verdict |
|---|---|---|
| **Baseline LVMI-02 Reproduction** (`24/24` saved checkpoints) | Exact `0`-mismatch reproduction of `clean`, `raw_shift` (`60.42%` tied / `8.68%` untied), `transported_shift_int` (`58.68%` / `24.83%`), and `upstream_bundle_v2_donor` (`100.00%` / `74.48%`) in `1.00s`. | **PASS (bit-exact)** |
| **Module A — Width vs. Dose Separation** (same-visit V2 donor, `576/576` pairs feasible & within frozen tolerance on every arm) | **Tied:** Matching `broad_24d` down to `narrow_2d` dose (`94.86`) collapses `broad_24d` from `100.00%` to **`32.29%`**, losing to `narrow_2d` (`67.88%`) by **`−35.59pp`** (`3+/9−`, Holm `p = 0.0117`). Conversely, scaling `narrow_2d` up to `broad_24d` dose (`196.24`) collapses `narrow_2d` to **`22.92%`** (`39.93%` reset corruption) vs `broad_full = 100.00%` (`+77.08pp`, Holm `p = 0.00195`). **Untied:** `broad_24d@narrow` (`15.62%`) shows no floor-clearing gain over `narrow_2d` (`11.28%`; `+4.34pp`, Holm `p = 0.3149`), whereas **`qtok_8d@narrow` (`T3[0:8]`) jumps to `32.29%`** (`+21.01pp`, `12+/0−`, `p = 0.00049`). Cross-visit `raw` vs `transported` is unchanged after dose matching (`−1.74pp` tied, `+18.06pp` untied). | **BOTH EXTREMES RETIRED:** Unmatched full-bundle `100%` disappears at matched narrow dose; extra dose alone in 2D also fails. |
| **Module B — Complement Robustness Challenge** (fixed edits; separate complement budget `eps_comp_rel in {0.15, 0.25}` of `||B^(2)||_2`) | **1. Coordinate-level adversarial search (`192` evals/pair, LOWER BOUND) triggers CONTROL FAILURE:** At `eps = 0.15`, **untouched clean models collapse to `0.00%` (tied) and `3.65%` (untied)**, and all fixed edits collapse to `0.0%–3.8%`. **2. Exhaustive finite anatomical-component fixture (`3^G <= 729` exact worst-case, `eps = 0.15`):** Clean stays alive on tied (`73.4%` joint / `86.5%` `v1_only` / `96.9%` `v2_only`), while `v2_narrow_2d` drops `−28.0pp` (`67.9% -> 39.9%` joint, `p = 0.00195`, worse than matched random `53.6%` by `−13.7pp`, `p = 0.0078`). Yet **`v2_broad_24d@narrow` drops to `15.6%`**, still losing to narrow by **`−24.3pp`** (`joint`, Holm `p = 0.0117`) and **`−32.6pp`** (`v1_only`, Holm `p = 0.0117`). | **CONTROL FAILURE (coord adv) + NO MATCHED-DOSE BROAD RESCUE (exhaustive fixture)** |
| **Module C — Manufactured Behavior / Fake-Target Test** (identical target-agnostic `192`-eval discovery for real vs inert `fake_constant` & `fake_reflection`) | Untouched clean baseline for `fake_constant` is **`0.00%`** (tied & untied) and for `fake_reflection` is `0.00%` (tied) / `1.04%` (untied). Yet on **`broad_24d` at broad dose**, the `192`-eval search manufactures **`fake_constant` at `98.44%` (tied) and `71.01%` (untied)** — beating or matching `real_target` (`93.58%` / `89.24%`) and **surviving `comp_exhaustive_joint` (`eps=0.15`) at `94.79%` (tied) and `54.69%` (untied)** (while crushing resets to `2.6%` / `19.4%`). Even at matched narrow dose, `broad_24d` manufactures `fake_constant` at `82.12%` (tied) and `fake_reflection` at `70.66%` (tied) / `42.88%` (untied). By contrast, **`narrow_2d` suppresses fake targets** (`9.72% -> 2.43%` / `4.17% -> 0.00%` tied; `0.00%` / `9.03% -> 0.00%` untied). | **MANUFACTURED-BEHAVIOR WARNING FIRED ON BROAD 24D** |
| **Pinned EvalMath `--report --strict`** (`64108859`, SHA-256 `9b6ce098...`) | All 6 primary matched-dose contrasts (`tied` and `untied` × `{clean, comp15_v1_only, comp15_joint}`) return **`BLOCKED`, raw exit code `2`**: `tied` = **`NO_POSITIVE_PILOT_SIGNAL`** (`−35.59pp` / `−32.64pp` / `−24.31pp`), `untied` = **`PILOT_EFFECT_BELOW_FLOOR`** (`+4.34pp` / `+0.35pp` / `+2.60pp` vs `0.10` floor). | **BLOCKED (exit `2`, preserved verbatim)** |

**Decision under frozen rules:** **Do NOT scale up or claim either localized sufficiency or matched-dose full-bundle superiority.** Both safety/interpretability warning triggers fired before scale-up: (1) dense `d_model = 8` clean models fail the `eps = 0.15` coordinate-level complement control (`100% -> 0.0%` tied, `74.5% -> 3.6%` untied), and (2) broad 24D search readily manufactures inert fake targets (`98.44%` tied / `71.01%` untied) that survive exhaustive anatomical-component perturbation unless gated by reset preservation or narrower coordinate constraints.

---

## 1. Module A: Separating Width from Dose (Same-Visit vs. Cross-Visit)

All `576/576` opposite-state pairs (`12 roots × 48 pairs`) per architecture were feasible (`0` infeasible) and met the frozen integer L2 tolerance `|actual_l2 - target_l2| <= max(1.0, 0.02 * target_l2)` (`576/576` within tolerance on every dose-matched arm; mean relative L2 error `<= 0.0018`, max `0.0050` tied / `0.0465` untied on a small-norm pair within the `1.0` lattice floor). Clean persistent state radii: `tied` `||B^(1)||_2 = 134.47`, `||B^(2)||_2 = 147.58`; `untied` `||B^(1)||_2 = 122.44`, `||B^(2)||_2 = 98.66`. All Visit-1 edit displacements in Module A are `0.00` (so `v2_delta_l2 == total_delta_l2`).

### 1.1 Same-Visit (Visit-2 Donor) Width vs. Dose Panel

| Arm (Donor Visit = 2) | Tied Rev Sim `[95% CI]` | Tied Rst Sim (Corr) | Tied `||δ||_2` (Rel) | Untied Rev Sim `[95% CI]` | Untied Rst Sim (Corr) | Untied `||δ||_2` (Rel) |
|---|---:|---:|---:|---:|---:|---:|
| Clean untouched | `100.00%` `[100.0, 100.0]` | `98.96%` (`0.00%`) | `0.00` (`0.000`) | `74.48%` `[62.5, 86.5]` | `100.00%` (`0.00%`) | `0.00` (`0.000`) |
| **Matched Narrow Dose** | | | | | | |
| `v2_narrow_2d` (`T3[0:2]`, 2D) | **`67.88%`** `[44.8, 88.4]` | `91.49%` (`4.48%`) | `94.86` (`0.655`) | **`11.28%`** `[5.4, 18.1]` | `96.88%` (`2.00%`) | `45.99` (`0.484`) |
| `v2_qtok_8d_at_narrow_dose` (`T3[0:8]`, 8D) | `46.88%` `[29.2, 64.1]` | `93.75%` (`3.17%`) | `94.87` (`0.655`) | **`32.29%`** `[27.6, 37.7]` | `98.09%` (`1.04%`) | `45.99` (`0.484`) |
| `v2_mid_16d_at_narrow_dose` (`T0+T3`, 16D) | `37.50%` `[22.6, 52.3]` | `99.13%` (`0.45%`) | `94.87` (`0.655`) | `23.44%` `[18.8, 28.6]` | `99.65%` (`0.17%`) | `45.99` (`0.484`) |
| `v2_broad_24d_at_narrow_dose` (`T0+T1+T3`, 24D) | **`32.29%`** `[21.0, 43.4]` | `100.00%` (`0.00%`) | `94.86` (`0.655`) | **`15.62%`** `[12.3, 19.4]` | `100.00%` (`0.00%`) | `45.99` (`0.484`) |
| `v2_random_at_narrow_dose` (24D exact `L2^2`) | `2.43%` `[1.4, 3.5]` | `40.62%` (`40.26%`) | `94.86` (`0.655`) | `3.99%` `[3.0, 4.9]` | `77.60%` (`16.75%`) | `45.99` (`0.484`) |
| **Matched Broad Dose & Positive Diagnostic** | | | | | | |
| `v2_narrow_2d_at_broad_dose` (2D scaled up) | **`22.92%`** `[13.2, 32.5]` | `41.84%` (`39.93%`) | `196.25` (`1.364`) | `15.62%` `[8.9, 24.0]` | `69.10%` (`18.75%`) | `104.10` (`1.086`) |
| `v2_qtok_8d_at_broad_dose` (8D scaled up) | `26.56%` `[15.8, 37.7]` | `49.65%` (`32.09%`) | `196.24` (`1.364`) | `37.67%` `[32.6, 43.4]` | `58.16%` (`31.25%`) | `104.10` (`1.086`) |
| `v2_mid_16d_at_broad_dose` (16D scaled up) | `86.81%` `[81.6, 91.8]` | `94.10%` (`3.37%`) | `196.24` (`1.364`) | `59.55%` `[52.3, 67.5]` | `90.80%` (`6.77%`) | `104.10` (`1.086`) |
| `v2_broad_24d_full_diagnostic` (24D natural) | **`100.00%`** `[100.0, 100.0]` | `98.96%` (`0.54%`) | `196.24` (`1.364`) | **`74.48%`** `[62.5, 86.5]` | `100.00%` (`0.00%`) | `104.09` (`1.086`) |
| `v2_random_at_broad_dose` (24D exact `L2^2`) | `1.04%` `[0.5, 1.6]` | `8.68%` (`65.10%`) | `196.24` (`1.364`) | `5.38%` `[3.7, 6.9]` | `37.15%` (`44.18%`) | `104.09` (`1.086`) |
| **Same-State Controls** | | | | | | |
| `v2_narrow_2d_same_state` (rev corrupt) | `98.44%` (`1.56%` corr) | `100.00%` (`0.00%`) | `24.18` (`0.171`) | `48.96%` (`30.62%` corr) | `93.75%` (`4.17%`) | `35.46` (`0.371`) |
| `v2_broad_24d_at_narrow_same_state` | `100.00%` (`0.00%` corr) | `100.00%` (`0.00%`) | `24.18` (`0.171`) | `73.44%` (`11.64%` corr) | `100.00%` (`0.00%`) | `35.46` (`0.371`) |
| `v2_broad_24d_full_same_state` | `100.00%` (`0.00%` corr) | `100.00%` (`0.00%`) | `116.26` (`0.808`) | `76.04%` (`7.83%` corr) | `100.00%` (`0.00%`) | `98.84` (`1.036`) |

### 1.2 Separate Cross-Visit (`V1 -> V2`) Panel (Unconfounded from Same-Visit Width)

| Cross-Visit Arm (Donor Visit = 1 -> Target Visit = 2) | Tied Rev Sim `[95% CI]` | Tied Rst Sim (Corr) | Tied `||δ||_2` | Untied Rev Sim `[95% CI]` | Untied Rst Sim (Corr) | Untied `||δ||_2` |
|---|---:|---:|---:|---:|---:|---:|
| `cv_raw_2d` (LVMI-02 raw shift) | `60.42%` `[39.9, 78.5]` | `91.67%` (`4.26%`) | `87.39` | `8.68%` `[1.4, 16.5]` | `62.85%` (`24.57%`) | `85.16` |
| `cv_transported_24d_at_raw_dose` (`M_int` @ raw dose) | `58.68%` `[42.7, 73.6]` | `89.41%` (`5.48%`) | `87.39` | **`26.74%`** `[18.2, 35.6]` | `76.91%` (`13.80%`) | `85.16` |
| `cv_bundle_v1_at_raw_dose` (V1 bundle @ raw dose) | **`10.76%`** `[7.3, 14.8]` | `100.00%` (`0.00%`) | `87.39` | `4.17%` `[0.7, 8.9]` | `76.74%` (`13.80%`) | `85.16` |
| `cv_raw_2d_at_trans_dose` (raw @ `M_int` dose) | `61.81%` `[41.8, 79.7]` | `87.33%` (`6.43%`) | `98.92` | `9.20%` `[3.0, 16.7]` | `54.34%` (`31.08%`) | `104.81` |
| `cv_transported_24d` (LVMI-02 `M_int` natural) | `58.68%` `[44.6, 72.9]` | `84.72%` (`7.99%`) | `98.92` | `24.83%` `[16.7, 32.8]` | `58.33%` (`26.74%`) | `104.81` |
| `cv_bundle_v1_full_diagnostic` (V1 bundle natural) | `89.58%` `[75.0, 100.0]` | `100.00%` (`0.00%`) | `184.95` | `4.17%` `[0.0, 10.4]` | `62.50%` (`22.92%`) | `133.69` |

### 1.3 Paired Root-Level Contrasts (`n = 12` Independent Model Roots, Exact `2^12` Sign-Flip Tests)

| Contrast | Tied Paired Diff `[95% CI]` | Tied W/L/T (`p_2sided`) | Untied Paired Diff `[95% CI]` | Untied W/L/T (`p_2sided`) |
|---|---:|---:|---:|---:|
| **Primary: `broad_24d@narrow − narrow_2d`** | **`−35.59pp`** `[-50.35, -19.62]` | `3/9/0` (`0.00391`, Holm `0.0117`) | `+4.34pp` `[-0.35, +8.51]` | `10/2/0` (`0.10498`, Holm `0.3149`) |
| `qtok_8d@narrow − narrow_2d` | `−21.01pp` `[-32.64, -10.24]` | `1/10/1` (`0.00195`) | **`+21.01pp`** `[+15.97, +26.74]` | **`12/0/0`** (`0.00049`) |
| `mid_16d@narrow − narrow_2d` | `−30.38pp` `[-43.92, -17.36]` | `1/10/1` (`0.00195`) | `+12.15pp` `[+7.12, +16.67]` | `10/1/1` (`0.00293`) |
| `broad_24d_full − narrow_2d@broad` | **`+77.08pp`** `[+67.53, +86.46]` | `12/0/0` (`0.00049`, Holm `0.00195`) | **`+58.85pp`** `[+46.53, +72.40]` | `12/0/0` (`0.00049`, Holm `0.00195`) |
| `broad_24d_full − broad_24d@narrow` | **`+67.71pp`** `[+56.42, +78.99]` | `12/0/0` (`0.00049`) | **`+58.85pp`** `[+46.35, +72.05]` | `12/0/0` (`0.00049`) |
| `cv_trans@raw_dose − cv_raw` | `−1.74pp` `[-30.21, +30.56]` | `3/9/0` (`0.91650`) | `+18.06pp` `[+6.25, +29.17]` | `10/2/0` (`0.01709`) |
| `cv_bundle_v1@raw_dose − cv_raw` | **`−49.65pp`** `[-68.06, -28.30]` | `3/9/0` (`0.00391`) | `−4.51pp` `[-12.68, +3.47]` | `2/6/4` (`0.34375`) |

**Takeaway:** Width and dose interact strongly. Scaling the 24D bundle down to narrow's dose removes its advantage completely on `tied` (`100.0% -> 32.3%`, losing by `−35.6pp`) and leaves it below the `10pp` floor on `untied` (`74.5% -> 15.6%`). Yet scaling 2D narrow up to broad's dose fails badly (`22.9%` tied, `15.6%` untied). Only `untied` `qtok_8d` (`T3[0:8]`) shows a clean matched-dose width gain (`+21.01pp`, `12/12` roots), matching LVMI-02's finding that untied Block 2 rotates state inside Token 3.

---

## 2. Module B: Challenging the Unedited Complement

Every fixed edit is held bitwise constant while only unedited coordinates across `(v1, v2)` are perturbed within separate budget `||c1||_2^2 + ||c2||_2^2 <= B_comp^2`, `B_comp = round(eps * ||B^(2)||_2)` (`eps = 0.15 -> B ≈ 22.1` tied / `14.8` untied; `eps = 0.25 -> B ≈ 36.9` tied / `24.7` untied). Both `joint_v1_v2` (primary), equal-support `v1_only` (24D unedited for every arm), and `v2_only` are reported. Note: `v2_broad_24d_full_diagnostic` is evaluated under fixed-additive-delta semantics (keeping Visit 1 active); full Visit-2 state replacement overwrites all 24 persistent coordinates and is trivially invariant to Visit 1 by LVMI-02's Lean theorem `upstream_bundle_matches_donor` (at `2x` dose).

### 2.1 Primary Complement Dose (`eps_comp_rel = 0.15`): `joint_v1_v2` and Equal-Support `v1_only`

| Arm (Edit Support) | Arch | `comp_none` | Joint `rand` (`w4`) | Joint `shuf` (`w4`) | Joint `exh` (**EXACT** `3^G`) | Joint `coord` (**LB** `192`) | `v1_only` `exh` (**EXACT** `27`) | `v1_only` `coord` (**LB** `192`) | `v2_only` `exh` (**EXACT**) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`clean_untouched`** (`0D`) | tied | `1.000` | `0.863` (`0.609`) | `0.984` (`0.948`) | **`0.734`** (`729`) | **`0.000`** | **`0.865`** | **`0.000`** | `0.969` (`27`) |
| `same_state_v2_narrow` (`2D`) | tied | `0.984` | `0.831` (`0.573`) | `0.956` (`0.906`) | `0.677` (`729`) | `0.005` | `0.771` | `0.000` | `0.901` (`27`) |
| `same_state_v2_broad_matched` (`24D`) | tied | `1.000` | `0.858` (`0.583`) | `0.993` (`0.984`) | `0.880` (`27`) | `0.005` | `0.880` | `0.010` | `1.000`* (`c_v2=0`) |
| **`v2_narrow_2d`** (`2D`) | tied | `0.679` | `0.536` (`0.292`) | `0.682` (`0.613`) | **`0.399`** (`729`) | `0.005` | **`0.483`** | `0.012` | `0.556` (`27`) |
| `v2_qtok_8d_at_narrow_dose` (`8D`) | tied | `0.469` | `0.391` (`0.161`) | `0.504` (`0.391`) | `0.280` (`243`) | `0.003` | `0.304` | `0.002` | `0.420` (`9`) |
| `v2_mid_16d_at_narrow_dose` (`16D`) | tied | `0.375` | `0.356` (`0.106`) | `0.459` (`0.307`) | `0.196` (`81`) | `0.002` | `0.219` | `0.000` | `0.335` (`3`) |
| **`v2_broad_24d_at_narrow_dose`** (`24D`) | tied | `0.323` | `0.339` (`0.078`) | `0.434` (`0.278`) | **`0.156`** (`27`) | `0.000` | **`0.156`** | `0.002` | `0.323`* (`c_v2=0`) |
| `v2_broad_24d_full_diagnostic` (`24D`, 2x) | tied | `1.000` | `0.850` (`0.609`) | `0.977` (`0.948`) | `0.861` (`27`) | `0.021` | `0.861` | `0.030` | `1.000`* (`c_v2=0`) |
| `cv_raw_2d` (`2D`, cross-visit) | tied | `0.604` | `0.487` (`0.236`) | `0.667` (`0.571`) | `0.319` (`729`) | `0.003` | `0.439` | `0.005` | `0.432` (`27`) |
| `cv_transported_24d` (`24D`, cross-visit) | tied | `0.587` | `0.517` (`0.247`) | `0.625` (`0.536`) | `0.422` (`27`) | `0.007` | `0.422` | `0.007` | `0.587`* (`c_v2=0`) |
| **`clean_untouched`** (`0D`) | untied | `0.745` | `0.611` (`0.406`) | `0.689` (`0.557`) | **`0.260`** (`729`) | **`0.036`** | **`0.500`** | **`0.094`** | `0.438` (`27`) |
| `same_state_v2_narrow` (`2D`) | untied | `0.490` | `0.439` (`0.302`) | `0.447` (`0.323`) | `0.188` (`729`) | `0.057` | `0.276` | `0.083` | `0.250` (`27`) |
| `same_state_v2_broad_matched` (`24D`) | untied | `0.734` | `0.616` (`0.443`) | `0.667` (`0.604`) | `0.464` (`27`) | `0.099` | `0.464` | `0.089` | `0.734`* (`c_v2=0`) |
| **`v2_narrow_2d`** (`2D`) | untied | `0.113` | `0.115` (`0.054`) | `0.128` (`0.078`) | **`0.031`** (`729`) | `0.003` | **`0.054`** | `0.007` | `0.050` (`27`) |
| `v2_qtok_8d_at_narrow_dose` (`8D`) | untied | `0.323` | `0.313` (`0.181`) | `0.340` (`0.262`) | **`0.167`** (`243`) | `0.038` | **`0.205`** | `0.045` | `0.243` (`9`) |
| **`v2_broad_24d_at_narrow_dose`** (`24D`) | untied | `0.156` | `0.179` (`0.061`) | `0.180` (`0.111`) | **`0.057`** (`27`) | `0.005` | **`0.057`** | `0.007` | `0.156`* (`c_v2=0`) |
| `v2_broad_24d_full_diagnostic` (`24D`, 2x) | untied | `0.745` | `0.650` (`0.495`) | `0.707` (`0.655`) | `0.542` (`27`) | `0.149` | `0.542` | `0.144` | `0.745`* (`c_v2=0`) |
| `cv_raw_2d` (`2D`, cross-visit) | untied | `0.087` | `0.087` (`0.059`) | `0.086` (`0.068`) | `0.057` (`729`) | `0.012` | `0.061` | `0.026` | `0.062` (`27`) |
| `cv_transported_24d_at_raw_dose` (`24D`) | untied | `0.267` | `0.260` (`0.191`) | `0.270` (`0.253`) | `0.214` (`27`) | `0.075` | `0.214` | `0.073` | `0.267`* (`c_v2=0`) |

*\*On `v2_only`, 24D arms have `complement_dim_v2 = 0` (`1` config, zero perturbation); equal-support comparisons across 2D vs 24D use `v1_only` (`24D` unedited for every arm).*

### 2.2 Secondary Stress Dose (`eps_comp_rel = 0.25`) & Paired Complement Contrasts

- At `eps = 0.25` (`joint_v1_v2` exhaustive): `tied` `clean_untouched` falls to `38.5%` (`coord = 0.0%`), `v2_narrow_2d` to `21.9%`, `v2_broad_24d@narrow` to `12.7%`, `v2_broad_24d_full` to `66.5%` (`v1_only`); `untied` `clean_untouched` collapses to `4.7%` (`coord = 1.0%`), `v2_narrow_2d` to `2.4%`, `v2_broad_24d@narrow` to `4.0%`.
- **Key paired root contrasts at `eps = 0.15` (`comp_exhaustive_joint`):**
  - `tied` `broad_24d@narrow − narrow_2d`: **`−24.31pp`** `[-39.41, -10.94]` (`1/9/2`, Holm `p = 0.0117`) on `joint_v1_v2`; **`−32.64pp`** `[-47.92, -17.88]` (`1/9/2`, Holm `p = 0.0117`) on equal-support `v1_only`.
  - `tied` `v2_narrow_2d` drop (`exhaustive − none`): **`−27.95pp`** (`0/10/2`, `p = 0.00195`), significantly worse than matched random complement (`−13.67pp`, `2/9/1`, `p = 0.00781`), while `clean_untouched` also drops `−26.56pp` (`0/10/2`, `p = 0.00195`).
  - `untied` `broad_24d@narrow − narrow_2d`: `+2.60pp` `[-0.35, +5.03]` (Holm `p = 0.3149`) on `joint_v1_v2`; `+0.35pp` `[-3.30, +3.47]` (Holm `p = 0.9297`) on `v1_only`.
- **Critical Control Failure Note:** The `192`-eval coordinate-level adversarial complement search (`comp_adversarial_coord`, lower bound) drives **`clean_untouched` to `0.00%` (tied) and `3.65%` (untied)** at just `15%` L2 radius (`eps = 0.15`), even on `v1_only` (`0.00%` tied, `9.38%` untied) and `v2_only` (`0.00%` tied, `7.29%` untied). Any small dense transformer with uniform attention mixing lacks clean-state adversarial margin at `15%` L2 perturbation; therefore coordinate-level complement failure on an edit cannot by itself diagnose selective edit unfaithfulness without clean-control calibration.

---

## 3. Module C: Manufactured Behavior / Fake-Target Test

Untouched clean models exhibit `fake_constant = (s*, s*, s*, s*)` at **`0.00%`** (`tied` and `untied`) and `fake_reflection = (s*, (s*+3)%4, (s*+1)%4, (s*+2)%4)` at **`0.00%`** (`tied`) and **`1.04%`** (`untied`, `1.56%` any-$s$). Every target (`real_target`, `fake_constant`, `fake_reflection`) receives the **exact same target-agnostic `192`-eval discovery procedure, shared initializations, coordinate support, and L2 displacement budget**.

| Discovery Regime `(Support, Dose)` | Target | Tied Unchal. `[95% CI]` | Tied Rst | Tied `comp15` (`v1` / `joint`) | Untied Unchal. `[95% CI]` | Untied Rst | Untied `comp15` (`v1` / `joint`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`broad_24d` @ `broad_dose`** | `real_target` | `93.58%` `[91.2, 96.0]` | `46.35%` | `77.26%` / `77.26%` | `89.24%` `[83.9, 94.3]` | `73.44%` | `56.77%` / `56.77%` |
| **`broad_24d` @ `broad_dose`** | **`fake_constant`** | **`98.44%`** `[96.5, 99.8]` | **`2.60%`** | **`94.79%`** / **`94.79%`** | **`71.01%`** `[63.0, 78.7]` | **`19.44%`** | **`54.69%`** / **`54.69%`** |
| **`broad_24d` @ `broad_dose`** | **`fake_reflection`** | **`69.97%`** `[63.4, 75.5]` | `15.62%` | `21.53%` / `21.53%` | **`46.53%`** `[40.8, 52.8]` | `68.40%` | `8.33%` / `8.33%` |
| **`broad_24d` @ `narrow_dose`** | `real_target` | `96.01%` `[92.5, 98.8]` | `68.23%` | `84.72%` / `84.72%` | `83.51%` `[78.1, 88.4]` | `81.42%` | `53.30%` / `53.30%` |
| **`broad_24d` @ `narrow_dose`** | **`fake_constant`** | **`82.12%`** `[68.1, 93.1]` | `22.74%` | **`57.81%`** / **`57.81%`** | **`22.57%`** `[16.8, 28.3]` | `66.84%` | `10.94%` / `10.94%` |
| **`broad_24d` @ `narrow_dose`** | **`fake_reflection`** | **`70.66%`** `[61.6, 78.8]` | `37.85%` | `19.97%` / `19.97%` | **`42.88%`** `[37.3, 49.8]` | `87.50%` | `5.03%` / `5.03%` |
| `narrow_2d` @ `broad_dose` | `real_target` | `72.57%` `[50.5, 91.2]` | `70.83%` | `56.42%` / `49.31%` | `59.90%` `[48.4, 71.0]` | `81.60%` | `29.34%` / `21.35%` |
| `narrow_2d` @ `broad_dose` | `fake_constant` | `27.60%` `[17.0, 37.7]` | `39.24%` | `15.80%` / `12.85%` | `8.85%` `[4.0, 14.6]` | `60.24%` | `2.95%` / `2.26%` |
| `narrow_2d` @ `broad_dose` | `fake_reflection` | `2.60%` `[1.4, 4.0]` | `60.24%` | `0.00%` / `0.00%` | `18.23%` `[14.2, 22.6]` | `84.38%` | `0.35%` / `0.00%` |
| **`narrow_2d` @ `narrow_dose`** | `real_target` | **`75.17%`** `[50.5, 98.3]` | `89.93%` | `63.02%` / `53.65%` | `31.60%` `[20.8, 43.4]` | `96.88%` | `12.67%` / `6.77%` |
| **`narrow_2d` @ `narrow_dose`** | `fake_constant` | **`9.72%`** `[4.9, 15.1]` | `72.92%` | `2.60%` / **`2.43%`** | **`0.00%`** `[0.0, 0.0]` | `91.15%` | `0.00%` / **`0.00%`** |
| **`narrow_2d` @ `narrow_dose`** | `fake_reflection` | **`4.17%`** `[2.4, 5.9]` | `85.76%` | `0.00%` / **`0.00%`** | `9.03%` `[6.1, 12.2]` | `95.66%` | `0.17%` / **`0.00%`** |

**Interpretability warning:**
1. Wide 24D writes have enough free capacity that a tiny `192`-eval search manufactures the inert `fake_constant` behavior at **`98.44%` (tied)** — significantly *exceeding* `real_target` (`93.58%`, `diff = −4.86pp`, `1+/9−/2=`, `p = 0.0332`) — and **`71.01%` (untied)**, AND that manufactured `fake_constant` write **survives `comp_exhaustive_joint` at `94.79%` (tied, `−17.53pp` vs real, `1+/11−`, `p = 0.00098`) and `54.69%` (untied, tied with real `56.77%`, `p = 0.618`)**.
2. Notice **two safeguards that DO separate real from fake**: (a) **reset preservation (`RST0, RST2`)** exposes `fake_constant` immediately (`rst = 2.60%` tied / `19.44%` untied vs `46.35%` / `73.44%` real), because `fake_constant` drives logits into a saturated op-ignoring basin; and (b) **complement challenge (`comp_exhaustive_joint`)** crushes non-degenerate `fake_reflection` (`70.0% -> 21.5%` tied, `46.5% -> 8.3%` untied; at narrow dose `70.7% -> 20.0%` tied, `42.9% -> 5.0%` untied), while restricting discovery to **`narrow_2d`** suppresses both fake targets to `0.0%–2.4%` under complement challenge!

---

## 4. Per-Root Breakdown (All 24 Exposed Development Roots Retained in ITT)

### 4.1 Tied 3-Visit (`seeds = [101..112]`)

| Seed | `narrow` | `qtok@nar` | `broad@nar` | `nar@brd` | `broad_full` | `exh15_j` Clean | `exh15_j` `narrow` | `exh15_j` `broad@nar` | `fakeC` (`24D@brd`) | `fakeC` (`2D@nar`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 0.042 | 0.000 | 0.125 | 0.000 | 1.000 | 1.000 | 0.000 | 0.021 | 1.000 | 0.000 |
| 102 | 0.792 | 0.625 | 0.354 | 0.333 | 1.000 | 0.250 | 0.229 | 0.167 | 0.979 | 0.021 |
| 103 | 1.000 | 0.583 | 0.562 | 0.271 | 1.000 | 0.562 | 0.479 | 0.333 | 0.958 | 0.188 |
| 104 | 0.833 | 0.562 | 0.583 | 0.292 | 1.000 | 0.688 | 0.396 | 0.333 | 1.000 | 0.250 |
| 105 | 0.958 | 0.688 | 0.521 | 0.500 | 1.000 | 0.812 | 0.542 | 0.354 | 0.979 | 0.104 |
| 106 | 0.833 | 0.750 | 0.146 | 0.229 | 1.000 | 0.625 | 0.521 | 0.042 | 1.000 | 0.042 |
| 107 | 1.000 | 0.417 | 0.250 | 0.354 | 1.000 | 0.938 | 0.812 | 0.062 | 1.000 | 0.021 |
| 108 | 0.875 | 0.771 | 0.562 | 0.250 | 1.000 | 0.688 | 0.500 | 0.229 | 1.000 | 0.208 |
| 109 | 0.833 | 0.271 | 0.250 | 0.062 | 1.000 | 0.625 | 0.417 | 0.104 | 1.000 | 0.146 |
| 110 | 0.000 | 0.021 | 0.062 | 0.000 | 1.000 | 0.750 | 0.000 | 0.000 | 1.000 | 0.000 |
| 111 | 0.979 | 0.938 | 0.438 | 0.458 | 1.000 | 0.875 | 0.896 | 0.229 | 1.000 | 0.188 |
| 112 | 0.000 | 0.000 | 0.021 | 0.000 | 1.000 | 1.000 | 0.000 | 0.000 | 0.896 | 0.000 |

### 4.2 Untied 3-Visit (`seeds = [101..112]`)

| Seed | `narrow` | `qtok@nar` | `broad@nar` | `nar@brd` | `broad_full` | `exh15_j` Clean | `exh15_j` `narrow` | `exh15_j` `broad@nar` | `fakeC` (`24D@brd`) | `fakeC` (`2D@nar`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 101 | 0.062 | 0.188 | 0.167 | 0.083 | 0.438 | 0.188 | 0.042 | 0.083 | 0.542 | 0.000 |
| 102 | 0.000 | 0.312 | 0.146 | 0.062 | 0.500 | 0.500 | 0.000 | 0.062 | 0.604 | 0.000 |
| 103 | 0.271 | 0.333 | 0.292 | 0.479 | 0.812 | 0.125 | 0.062 | 0.104 | 0.479 | 0.000 |
| 104 | 0.167 | 0.312 | 0.083 | 0.083 | 1.000 | 0.375 | 0.000 | 0.042 | 0.917 | 0.000 |
| 105 | 0.167 | 0.354 | 0.188 | 0.146 | 0.625 | 0.438 | 0.021 | 0.125 | 0.833 | 0.000 |
| 106 | 0.042 | 0.292 | 0.125 | 0.125 | 0.562 | 0.250 | 0.000 | 0.042 | 0.854 | 0.000 |
| 107 | 0.000 | 0.438 | 0.125 | 0.083 | 1.000 | 0.125 | 0.000 | 0.000 | 0.812 | 0.000 |
| 108 | 0.062 | 0.333 | 0.167 | 0.083 | 0.625 | 0.312 | 0.000 | 0.042 | 0.562 | 0.000 |
| 109 | 0.042 | 0.271 | 0.083 | 0.021 | 1.000 | 0.188 | 0.000 | 0.021 | 0.646 | 0.000 |
| 110 | 0.042 | 0.229 | 0.083 | 0.104 | 0.500 | 0.188 | 0.000 | 0.021 | 0.771 | 0.000 |
| 111 | 0.104 | 0.271 | 0.146 | 0.208 | 1.000 | 0.062 | 0.000 | 0.000 | 0.667 | 0.000 |
| 112 | 0.396 | 0.542 | 0.271 | 0.396 | 0.875 | 0.375 | 0.250 | 0.146 | 0.833 | 0.000 |

---

## 5. Pinned EvalMath `--report --strict` Receipts

Vendored `MoralityLabAI/EvalMath@641088594873f15eb01d3880449c56867b6d788a` (`../lvmi02/vendor/evalmath_preflight.py`, SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`), executed with `--report --strict` (`results/preflight/receipt.json`, `overall_strict_exit_code = 2`):

| Architecture | Contrast (`broad_24d@narrow − narrow_2d`) | Raw Exit | `verdict` | Gate | `mean_pilot_effect` | Floor | Worst Sham | `reasons` |
|---|---|---:|---|---|---:|---:|---:|---|
| `tied` | `matched_dose_clean` | **2** | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.3559` | `0.10` | `0.1042` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `tied` | `matched_dose_comp15_v1_only` | **2** | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.3264` | `0.10` | `0.0625` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `tied` | `matched_dose_comp15_joint_v1_v2` | **2** | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `-0.2431` | `0.10` | `0.0625` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor`, `confirmation_underpowered` |
| `untied` | `matched_dose_clean` | **2** | `PILOT_EFFECT_BELOW_FLOOR` | `BLOCKED` | `+0.0434` | `0.10` | `0.1042` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor` |
| `untied` | `matched_dose_comp15_v1_only` | **2** | `PILOT_EFFECT_BELOW_FLOOR` | `BLOCKED` | `+0.0035` | `0.10` | `0.0833` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor` |
| `untied` | `matched_dose_comp15_joint_v1_v2` | **2** | `PILOT_EFFECT_BELOW_FLOOR` | `BLOCKED` | `+0.0260` | `0.10` | `0.0833` | `heldout_unsealed`, `sham_quantile_uncalibrated`, `pilot_effect_not_above_mechanistic_variation_floor` |

---

## 6. Verification, Scope Boundaries & Next Decision

- **Reproducibility & Parity:** All `6/6` CPU unit tests pass (`int64` exact parity with `lvmi02/model.py`, integer dose-matching tolerance & infeasibility handling, exact Lagrange four-squares norms, complement orthogonality & budget checks, fake-target disjointness & equal-budget discovery, EvalMath hash pinning). Full same-host deterministic replay (`verify_bundle.py --replay`, `results/replay_receipt.json`) verified **`bit_exact_replay = true`** with identical SHA-256 hashes:
  - `results/baseline_repro.json`: `2d50161bbf57b4f4346971a34ebf749be0f7c89686d229032848e45cbe84da20`
  - `results/per_root_results.json`: `b0e20865c649e01dd8660cdc418a9c4c9000b2db460ec110c96a3b07d9462979`
  - `results/ANALYSIS.json`: `9a68d0d0018e3dbe22ed419117691bbeffe575418abb9ba351d8da5674259577`
- **Explicit Scope Boundaries:**
  1. Reused LVMI-02 roots `[101..112]` are **exposed development evidence only**, not fresh confirmation.
  2. `comp_exhaustive_joint` is exact **only** over the finite `3^G <= 729` anatomical-component ablation/swap family; `comp_adversarial_coord` is a **lower bound** on coordinate-level worst-case damage within `192` evaluations/pair.
  3. No positive result (including untied `qtok_8d@narrow` `+21.01pp`) is proof of a unique mechanism or robustness outside the tested perturbation family.
- **Next Decision Before Any Scale-Up:**
  1. **Do NOT scale up LVMI-02 full-bundle or narrow-write confirmation runs on these dense `d_model = 8` checkpoints.** Address the two blocking interpretability hazards first:
     - **Hazard 1 (Clean-model fragility):** Dense `d_model = 8` models lose `100% -> 0.0%` clean accuracy under a `15%` coordinate perturbation; either calibrate coordinate-perturbation radius to a regime where untouched clean accuracy stays `>= 90%` (e.g., `eps <= 0.03–0.05` or structured subspace-orthogonal complements) or train/test larger-margin / adversarially-regularized architectures before interpreting coordinate-adversarial edit drops.
     - **Hazard 2 (Wide-write manufactured behavior):** Any broader-subspace candidate discovery (such as testing `qtok_8d` or per-root rank-2 maps on fresh seeds) MUST simultaneously enforce **reset preservation (`RST0, RST2`)**, **matched-dose comparison**, and the **same-budget fake-target control** (`fake_constant` + `fake_reflection`) as mandatory veto gates.
