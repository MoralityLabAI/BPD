# BPD-UNTIED-QTOK8-01 Results: Does the Untied 8D Query-Token Edit Survive a Fair Stress Test?

**Date:** 2026-12-19  
**Starting commit:** `520dc43334eb3acd6f98374b686e552cdc45630d` (`MoralityLabAI/BPD`, Draft PR `#427`; zero files under `lvmi02/` or `comp_robust01/` modified)  
**Branch:** `research/bpd-untied-qtok8-stress`  
**Pre-readout frozen protocol + calibration commit:** `fda1f03efb0f2da9e3df5e93dfd3c53b7fbece9a`  
**Pre-readout frozen experiment code commit:** `884cb0347bbc0211965755e5362827cd1893fb96`  
**Hardware / Scheduling:** GPU-first on `NVIDIA GeForce RTX 5080 Laptop GPU` (CUDA `float64` exact-integer arithmetic, `max |accum| = 6.20e5 << 2^53`), scheduled via `vramorama` (`2G` VRAM lease, non-destructive coexistence alongside other GPU jobs).  
**Evidence classification:** **Fresh development roots only** (`n = 24` independent untied 3-visit `v1_causal_iit` roots, `seeds = [201..224]`, strictly disjoint from LVMI-02 `[0, 1]`, `[10..17]`, `[101..112]`; all `24/24` retained in ITT; `heldout_sealed = false`, `confirmation_authorized = false`). **Same-visit Visit-2 edits only**; no cross-visit transport or confirmation cohort.

---

## Executive Verdict & Gate Scorecard

> **DECISION: `RETIRE_UNTIED_QTOK8_DO_NOT_SPEND_CROSS_VISIT_COMPUTE`**  
> On `n = 24` fresh untied roots, the frozen 8D query-token edit (`T3[0:8]`) **replicated and beat every matched-dose location, complement, and reset gate (`24/24` roots)** — proving that the query-token location genuinely carries more real causal state than 2D or random 8D supports. **However, it FAILED the pre-committed equal-budget fake-target veto (`V3`):** with the exact same `192`-eval target-agnostic search budget at narrow dose, `T3[0:8]` manufactures the inert `fake_reflection` (`INC ↔ DEC` swap) behavior at **`36.37%` unchallenged** (`>= 15%` veto limit, failing on `24/24` roots!) and **`13.72%` surviving BOTH calibrated `eps = 0.02` coordinate complement perturbation AND reset preservation** (`>= 5%` veto limit, failing on `23/24` roots!). Per the frozen veto rule, **retire the unconstrained 8D edit and do not spend compute on cross-visit transport.**

| Gate / Veto | Pre-Committed Criterion | Measured Outcome (`n = 24` fresh untied roots) | Status |
|---|---|---|---|
| **Step 0 — GPU Bit-Exact Parity Gate** | `0` bit mismatches vs `#427` saved fixture (`untied seed 101`) & `lvmi02/model.py` before batching fresh roots | `2/2` GPU parity tests passed (`0` logit diffs, exact Module A & B counts matched `#427`); all `24/24` trained fresh exports verified `0` mismatches vs `lvmi02/model.py` | **PASS** |
| **V1 — Clean Control Intact (`eps = 0.02`)** | Calibrated `v2_only` clean retention `>= 80%` (`coord192`) and `>= 85%` (`exh`) | Clean `rev_sim = 80.73% -> 73.70%` (`91.29%` retention `coord192`), `79.17%` (`98.06%` `exh`), `99.7%` reset | **PASS** |
| **G1 — Beats 2D Narrow at Matched Dose** | `qtok8@nar − narrow2d >= +10pp` (Holm `p < 0.05`) unchallenged AND under `v2_only` `coord192` (`eps=0.02`) | Unchal: **`+22.74pp`** (`34.81%` vs `12.07%`, `24/0/0`, Holm `p = 0.0002`); `coord192`: **`+21.18pp`** (`28.91%` vs `7.73%`, `24/0/0`, Holm `p = 0.0002`) | **PASS** |
| **G2 — Beats Random 8D Supports (Location Matters)** | `qtok8@nar − mean(rand8d_uncon) >= +10pp` (Holm `p < 0.05`), beats `best(rand8d_uncon)` & `mean(rand8d_anch)` unchal AND `coord192` | Unchal: **`+24.96pp`** vs `mean_uncon` (`9.85%`, `24/0/0`, Holm `p = 0.0002`), **`+17.27pp`** vs best random 8D (`17.53%`, `23/0/1`), **`+27.34pp`** vs `mean_anch` (`7.47%`, `24/0/0`). `coord192`: **`+22.14pp`** / **`+16.58pp`** / **`+23.94pp`** (`24/0/0` all!) | **PASS** |
| **V2 — Reset Preservation Veto (`RST0, RST2`)** | Unchal `rst >= 90%` (`corr <= 5%`), `comp002` `rst >= 85%` (`excess corr <= 5pp`), same-state corr `<= narrow2d` | Unchal `rst = 98.96%` (`0.69%` corr); `comp002` `coord192` `rst = 98.96%` (`0.74%` vs `0.13%` clean); same-state corr `19.52% <= 31.02%` (`narrow2d`) | **PASS** |
| **V3 — Equal-Budget Fake-Target Veto (`192` evals/pair)** | Unchal fake `< 15.0%` AND `comp002_coord & rst` fake survival `< 5.0%` AND `real − max_fake >= +20pp` on `qtok_8d@nar` | **`fake_reflection` unchal = `36.37%` (`>= 15%`, FAIL!)**, **`comp002_coord & rst` survival = `13.72%` (`>= 5%`, FAIL!)**; `fake_constant` unchal = `12.59%` (`1.48%` surv&rst); `real − max_fake = +44.18pp` | **FAIL (VETOED)** |
| **G4 — Pinned EvalMath `--report --strict`** | Preserved verbatim (`64108859`, SHA-256 `9b6ce098...`) | All 4 contrasts report `PILOT_SIGNAL_ABOVE_FLOOR` (`+21.18pp` to `+24.96pp`), `verdict = CALIBRATE_SHAMS`, `BLOCKED`, raw exit **`2`** (`heldout_unsealed`, `sham_quantile_uncalibrated`) | **BLOCKED (exit `2`)** |

---

## 1. Clean-Only Complement Budget Calibration (Pre-Readout, Disjoint Roots `[10..17]`)

Swept strictly on **untouched clean runs** of LVMI-02's disjoint `transport_fit/untied` cohort (`seeds = [10..17]`, `n = 8`, `base_clean_rev_sim = 0.750`, `mean ||B^(2)||_2 = 90.0`; zero edits inspected; `results/clean_budget_calibration.json`):

| `eps_comp_rel` | Mean `B_comp` (L2) | `v2_only` `rand` | `v2_only` `exh` (`ret`) | `v2_only` `coord192` (`ret` / `rst`) | `joint` `exh` (`ret`) | `joint` `coord192` (`ret`) | Role Frozen Pre-Readout |
|---:|---:|---:|---:|---:|---:|---:|---|
| `0.00` | `0.0` | `0.750` | `0.750` (`100.0%`) | `0.750` (`100.0%` / `1.000`) | `0.750` (`100.0%`) | `0.750` (`100.0%`) | Unperturbed baseline |
| `0.01` | `1.0` | `0.748` | `0.750` (`100.0%`) | `0.727` (`96.9%` / `1.000`) | `0.750` (`100.0%`) | `0.711` (`94.8%`) | — |
| **`0.02`** | **`1.9`** | **`0.742`** | **`0.727` (`96.9%`)** | **`0.672` (`89.6%` / `1.000`)** | **`0.711` (`94.8%`)** | **`0.680` (`90.6%`)** | **PRIMARY CALIBRATED BUDGET** |
| `0.03` | `2.7` | `0.742` | `0.727` (`96.9%`) | `0.617` (`82.3%` / `1.000`) | `0.695` (`92.7%`) | `0.609` (`81.2%`) | — |
| **`0.05`** | **`4.5`** | `0.730` | `0.703` (`93.8%`) | `0.547` (`72.9%` / `1.000`) | `0.664` (`88.5%`) | `0.539` (`71.9%`) | Secondary moderate stress |
| **`0.10`** | **`9.0`** | `0.691` | `0.617` (`82.3%`) | `0.234` (`31.2%` / `1.000`) | `0.516` (`68.8%`) | `0.250` (`33.3%`) | Secondary exhaustive stress |
| `0.15` (`#427`) | `13.5` | `0.627` | `0.453` (`60.4%`) | `0.062` (`8.3%` / `0.984`) | `0.352` (`46.9%`) | `0.094` (`12.5%`) | Old `#427` (flattened clean) |

---

## 2. Module 1 & Module 2: Same-Visit 8D Location Specificity & Calibrated Complement Robustness (`n = 24` Fresh Untied Roots)

All `24` fresh independent untied 3-visit `v1_causal_iit` roots (`[201..224]`) trained on GPU in `159.70s` and passed `0`-mismatch exact export parity against `lvmi02/model.py` (`clean_overall_acc = 94.75%`, `clean_rev_sim = 80.73%`, `v1_pos = 81.51%`, `||B^(2)||_2 = 95.20`). All **`1,152/1,152`** opposite-state pairs per dose-matched arm were feasible and met the frozen integer L2 tolerance (`0` tolerance failures; mean relative L2 error `<= 0.0004`, mean `||δ||_2 = 41.93`). Scorer = **complete 4-op reversible continuation signature** `{ID, INC, DEC, ADD2}` only.

| Same-Visit Arm (Donor Visit = 2) | Support | `||δ||_2` | Unchal Rev Sim `[95% CI]` | Unchal Rst (Corr) | `v2_only` `eps=0.02` `exh` | **`v2_only` `eps=0.02` `coord192`** (Rst) | `v2_only` `eps=0.05` `coord192` | `joint` `eps=0.02` `coord192` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `clean_untouched` | `0D` | `0.00` | `80.73%` `[72.9, 88.3]` | `100.0%` (`0.00%`) | `79.17%` | **`73.70%`** (`99.7%`) | `57.55%` | `70.57%` |
| `same_state_narrow_2d` | `2D` | `31.94` | `54.69%` (`31.0%` corr) | `94.53%` (`3.65%`) | `53.12%` | `47.92%` (`94.0%`) | `35.68%` | `46.88%` |
| `same_state_qtok_8d_matched` | `8D` | `31.94` | `64.84%` (`19.5%` corr) | `98.44%` (`0.91%`) | `64.06%` | `57.03%` (`98.2%`) | `45.57%` | `52.34%` |
| `same_state_rand8d_uncon_0` | `8D` | `31.94` | `64.32%` (`20.3%` corr) | `96.61%` (`2.34%`) | `63.54%` | `56.51%` (`96.4%`) | `44.53%` | `54.95%` |
| **`v2_qtok_8d_at_narrow_dose`** | **`T3[0:8]`** | **`41.93`** | **`34.81%`** `[31.0, 38.7]` | **`98.96%`** (`0.69%`) | **`34.03%`** | **`28.91%`** (`98.96%`) | **`18.06%`** | **`24.13%`** |
| `v2_narrow_2d` | `T3[0:2]` | `41.93` | `12.07%` `[8.9, 15.5]` | `97.74%` (`1.43%`) | `10.85%` | `7.73%` (`97.7%`) | `4.77%` | `7.12%` |
| **Mean of 8 `rand8d_uncon_0..7`** | `8D` rand | `41.93` | **`9.85%`** (`2.7–17.5%`) | `96.67%` (`2.17%`) | `9.40%` | **`6.76%`** (`96.3%`) | `3.90%` | `6.13%` |
| Best single `rand8d_uncon_7` (5/8 in `T3`) | `8D` rand | `41.93` | `17.53%` `[14.8, 20.2]` | `96.96%` (`1.91%`) | `17.10%` | `12.33%` (`96.4%`) | `7.81%` | `11.11%` |
| **Mean of 4 `rand8d_anch_0..3`** | `T3[0:2]+6` | `41.93` | **`7.47%`** (`6.2–9.0%`) | `98.26%` (`1.14%`) | `6.94%` | **`4.97%`** (`97.6%`) | `2.47%` | `4.21%` |
| `v2_token0_8d_at_narrow_dose` | `T0[0:8]` | `41.93` | `0.52%` `[0.1, 1.0]` | `98.09%` (`1.39%`) | `0.52%` | `0.09%` (`96.9%`) | `0.00%` | `0.17%` |
| `v2_token1_8d_at_narrow_dose` | `T1[0:8]` | `41.93` | `0.35%` `[0.1, 0.7]` | `98.35%` (`1.04%`) | `0.35%` | `0.09%` (`97.4%`) | `0.00%` | `0.17%` |
| `v2_broad_24d_at_narrow_dose` | `24D` | `41.93` | `12.07%` `[9.5, 14.7]` | `100.0%` (`0.00%`) | `12.07%`* | `12.07%`* (`100%`) | `12.07%`* | `5.90%` |
| `v2_qtok_8d_natural` (separate dose) | `T3[0:8]` | `58.55` | `58.07%` `[53.0, 63.2]` | `94.97%` (`3.60%`) | `57.20%` | `51.30%` (`95.1%`) | `41.41%` | `46.27%` |
| `v2_broad_24d_full_diagnostic` (separate) | `24D` | `100.86` | `80.73%` `[72.9, 88.0]` | `100.0%` (`0.00%`) | — | — | — | — |

*\*`v2_broad_24d_at_narrow_dose` has `complement_dim_v2 = 0` on `v2_only`; under `joint_v1_v2` (`eps=0.02`, `24D` V1 complement) it drops to `5.90%` vs `qtok_8d = 24.13%`.*

**Paired location & complement contrasts (`n = 24`, sign-flip `20,000` permutations, Holm family-adjusted):**
- `qtok8@nar − narrow2d`: **`+22.74pp`** `[+19.70, +26.13]` (`24/0/0`, Holm `p = 0.0002`) unchallenged; **`+21.18pp`** `[+18.06, +24.39]` (`24/0/0`, Holm `p = 0.0002`) under `v2_only` `coord192` (`eps=0.02`); **`+17.01pp`** (`24/0/0`) under `joint_v1_v2` `coord192`.
- `qtok8@nar − mean(rand8d_uncon_0..7)`: **`+24.96pp`** `[+21.90, +28.27]` (`24/0/0`, Holm `p = 0.0002`) unchallenged; **`+22.14pp`** `[+19.11, +25.38]` (`24/0/0`, Holm `p = 0.0002`) under `v2_only` `coord192` (`eps=0.02`).
- `qtok8@nar − best(rand8d_uncon_7)`: **`+17.27pp`** (`23/0/1`, `p = 0.00005`) unchallenged; **`+16.58pp`** (`24/0/0`, `p = 0.00005`) under `coord192`.
- `qtok8@nar − mean(rand8d_anch_0..3)`: **`+27.34pp`** (`24/0/0`, `p = 0.00005`) unchallenged; **`+23.94pp`** (`24/0/0`, `p = 0.00005`) under `coord192`.
- Matched random & shuffled complement controls at `eps = 0.02` barely perturb `qtok_8d` (`rand = 34.7%`, `shuf = 34.8%` vs `34.8%` unchal), whereas `coord192` reduces it by `−5.9pp` (`34.8% -> 28.9%`), closely tracking clean's `−7.0pp` drop (`80.7% -> 73.7%`).

---

## 3. Module 3: Equal-Budget Fake-Target Veto (Why `qtok_8d` Was Retired)

Untouched clean baseline across the 24 fresh untied roots: `real_target = 80.73%`, **`fake_constant = 0.00%`**, **`fake_reflection = 1.56%`** (`2.60%` any-$s$). Identical `192`-eval target-agnostic candidate discovery was given to `real_target`, `fake_constant`, and `fake_reflection`:

| Regime `(Support, Budget)` | Target | Unchal Discovery `[95% CI]` | Unchal Rst | `comp002` `exh` | `comp002` `coord192` | `comp002` `coord192` Rst | **`comp002` `coord192` & Rst Survival** | V3 Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`qtok_8d` @ `narrow_dose` (`41.9`)** | `real_target` | `80.56%` `[75.9, 84.8]` | `88.89%` | `78.39%` | `61.02%` | `91.06%` | `53.91%` | Reference |
| **`qtok_8d` @ `narrow_dose` (`41.9`)** | `fake_constant` | `12.59%` `[9.0, 16.4]` | `77.69%` | `12.07%` | `8.07%` | `78.30%` | `1.48%` | Below cutoff |
| **`qtok_8d` @ `narrow_dose` (`41.9`)** | **`fake_reflection`** | **`36.37%`** `[32.6, 40.6]` | **`92.36%`** | **`31.51%`** | **`14.50%`** | **`92.10%`** | **`13.72%`** | **VETO FIRED (`>=15%` & `>=5%`)** |
| `qtok_8d` @ `natural_dose` (`58.6`) | `real_target` | `94.36%` `[91.7, 96.7]` | `81.77%` | `92.80%` | `77.69%` | `84.11%` | `63.28%` | Reference |
| `qtok_8d` @ `natural_dose` (`58.6`) | `fake_constant` | **`24.39%`** `[18.7, 30.0]` | `61.63%` | `22.83%` | `14.67%` | `62.41%` | `2.43%` | Over `15%` |
| `qtok_8d` @ `natural_dose` (`58.6`) | **`fake_reflection`** | **`45.14%`** `[41.8, 49.1]` | `85.33%` | `41.84%` | `21.35%` | `85.76%` | **`19.79%`** | Over `15%` & `5%` |
| `narrow_2d` @ `narrow_dose` (`41.9`) | `real_target` | `28.47%` `[22.1, 35.5]` | `97.22%` | `25.09%` | `18.23%` | `97.22%` | `17.62%` | Reference |
| `narrow_2d` @ `narrow_dose` (`41.9`) | `fake_constant` | `0.95%` `[0.3, 1.8]` | `94.79%` | `0.78%` | `0.35%` | `94.97%` | **`0.26%`** | Passes V3 |
| `narrow_2d` @ `narrow_dose` (`41.9`) | `fake_reflection` | `7.81%` `[5.7, 10.1]` | `97.83%` | `5.03%` | `1.65%` | `97.40%` | **`1.56%`** | Passes V3 |
| `rand8d_uncon_0` @ `narrow_dose` | `real_target` | `73.96%` `[68.5, 79.3]` | `84.98%` | `70.14%` | `56.77%` | `86.98%` | `45.14%` | Reference |
| `rand8d_uncon_0` @ `narrow_dose` | `fake_reflection` | **`25.00%`** `[21.4, 28.9]` | `96.70%` | `18.40%` | `6.42%` | `96.88%` | **`6.34%`** | Over `15%` & `5%` |
| `rand8d_anch_0` @ `narrow_dose` | `real_target` | `65.80%` `[60.2, 71.1]` | `90.19%` | `61.02%` | `45.83%` | `91.23%` | `38.98%` | Reference |
| `rand8d_anch_0` @ `narrow_dose` | `fake_reflection` | **`24.31%`** `[21.1, 28.0]` | `95.92%` | `17.71%` | `7.29%` | `95.75%` | **`6.77%`** | Over `15%` & `5%` |

**Mechanistic diagnosis of the veto:** Because `head_logits` and Block 3's 24-neuron ReLU MLP read `Token 3` directly, granting an edit all 8 coordinates of `Token 3` provides more nonlinear steering capacity for **both** real state changes (`80.56%` discovery / `34.81%` donor) **and** inert fake targets (`fake_reflection` `36.37%` unchallenged vs `24.3%–25.0%` in random 8D and `7.81%` in 2D), with `13.72%` of manufactured fake reflections surviving both calibrated `eps = 0.02` coordinate complement perturbation and `RST0/RST2` reset checks. Crucially, `fake_reflection` triggers the veto on **every single one of the `24/24` fresh roots** (`20.8%–70.8%` unchal), including all perfect-clean (`1.000`) roots!

---

## 4. Per-Root Breakdown (`n = 24` Fresh Untied Roots, All Retained in ITT)

| Seed | Clean | V1-Pos | `narrow` | `qtok8@nar` | `mean_r8u` | `mean_r8a` | `c02` Clean | `c02` `narrow` | `c02` `qtok8` | `c02` `r8u` | `q8` `fakeRef` | `q8` `fakeRef` c02&rst |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 201 | 0.500 | 0.500 | 0.146 | 0.312 | 0.091 | 0.094 | 0.500 | 0.125 | 0.292 | 0.073 | 0.333 | 0.146 |
| 202 | 0.500 | 0.583 | 0.146 | 0.375 | 0.102 | 0.130 | 0.500 | 0.125 | 0.354 | 0.083 | 0.354 | 0.167 |
| 203 | 0.812 | 0.750 | 0.042 | 0.188 | 0.076 | 0.021 | 0.688 | 0.021 | 0.146 | 0.044 | 0.417 | 0.208 |
| 204 | 1.000 | 1.000 | 0.104 | 0.333 | 0.089 | 0.042 | 0.938 | 0.062 | 0.312 | 0.042 | 0.375 | 0.062 |
| 205 | 0.500 | 0.500 | 0.042 | 0.250 | 0.065 | 0.026 | 0.500 | 0.021 | 0.167 | 0.036 | 0.417 | 0.229 |
| 206 | 0.938 | 0.958 | 0.042 | 0.375 | 0.060 | 0.005 | 0.938 | 0.042 | 0.292 | 0.036 | 0.333 | 0.104 |
| 207 | 1.000 | 1.000 | 0.104 | 0.500 | 0.130 | 0.115 | 1.000 | 0.083 | 0.458 | 0.102 | 0.271 | 0.062 |
| 208 | 1.000 | 0.958 | 0.271 | 0.375 | 0.125 | 0.141 | 0.750 | 0.146 | 0.271 | 0.083 | 0.417 | 0.146 |
| 209 | 1.000 | 1.000 | 0.354 | 0.500 | 0.219 | 0.224 | 1.000 | 0.229 | 0.354 | 0.151 | 0.312 | 0.083 |
| 210 | 0.750 | 0.833 | 0.125 | 0.271 | 0.091 | 0.062 | 0.625 | 0.104 | 0.250 | 0.076 | 0.396 | 0.146 |
| 211 | 0.812 | 0.896 | 0.167 | 0.333 | 0.099 | 0.083 | 0.812 | 0.104 | 0.271 | 0.052 | 0.479 | 0.250 |
| 212 | 0.875 | 0.833 | 0.000 | 0.167 | 0.042 | 0.005 | 0.562 | 0.000 | 0.104 | 0.021 | 0.229 | 0.083 |
| 213 | 0.875 | 0.938 | 0.167 | 0.417 | 0.143 | 0.156 | 0.812 | 0.125 | 0.333 | 0.099 | 0.292 | 0.083 |
| 214 | 0.688 | 0.667 | 0.250 | 0.542 | 0.112 | 0.083 | 0.500 | 0.104 | 0.479 | 0.065 | 0.354 | 0.104 |
| 215 | 1.000 | 1.000 | 0.000 | 0.333 | 0.073 | 0.010 | 1.000 | 0.000 | 0.271 | 0.052 | 0.292 | 0.167 |
| 216 | 0.875 | 0.896 | 0.167 | 0.312 | 0.141 | 0.115 | 0.750 | 0.125 | 0.292 | 0.107 | 0.354 | 0.083 |
| 217 | 0.688 | 0.708 | 0.125 | 0.271 | 0.023 | 0.042 | 0.562 | 0.083 | 0.188 | 0.010 | 0.208 | 0.042 |
| 218 | 0.500 | 0.583 | 0.042 | 0.250 | 0.073 | 0.052 | 0.500 | 0.021 | 0.167 | 0.047 | 0.396 | 0.104 |
| 219 | 1.000 | 0.979 | 0.062 | 0.333 | 0.122 | 0.062 | 1.000 | 0.000 | 0.292 | 0.104 | 0.333 | 0.104 |
| 220 | 1.000 | 0.979 | 0.188 | 0.458 | 0.104 | 0.115 | 0.812 | 0.146 | 0.375 | 0.065 | 0.500 | 0.208 |
| 221 | 0.500 | 0.500 | 0.104 | 0.333 | 0.133 | 0.078 | 0.500 | 0.042 | 0.333 | 0.096 | 0.708 | 0.250 |
| 222 | 0.625 | 0.542 | 0.083 | 0.312 | 0.099 | 0.047 | 0.625 | 0.062 | 0.292 | 0.070 | 0.292 | 0.104 |
| 223 | 1.000 | 1.000 | 0.083 | 0.500 | 0.081 | 0.047 | 1.000 | 0.083 | 0.417 | 0.060 | 0.250 | 0.062 |
| 224 | 0.938 | 0.958 | 0.083 | 0.312 | 0.073 | 0.036 | 0.812 | 0.000 | 0.229 | 0.049 | 0.417 | 0.292 |

---

## 5. Pinned EvalMath `--report --strict` Receipts

Vendored `MoralityLabAI/EvalMath@641088594873f15eb01d3880449c56867b6d788a` (`../lvmi02/vendor/evalmath_preflight.py`, SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`), executed with `--report --strict` (`results/preflight/receipt.json`, `overall_strict_exit_code = 2`):

| Contrast (`n = 24` fresh untied roots) | Raw Exit | `pilot_observation` | `verdict` | Gate | `mean_pilot_effect` | Floor | Worst Sham | `reasons` |
|---|---:|---|---|---|---:|---:|---:|---|
| `qtok8_vs_narrow2d_unchal` | **2** | `PILOT_SIGNAL_ABOVE_FLOOR` | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.2274` | `0.10` | `0.1042` | `heldout_unsealed`, `sham_quantile_uncalibrated` |
| `qtok8_vs_narrow2d_comp002_coord192` | **2** | `PILOT_SIGNAL_ABOVE_FLOOR` | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.2118` | `0.10` | `0.1042` | `heldout_unsealed`, `sham_quantile_uncalibrated` |
| `qtok8_vs_mean_rand8d_uncon_unchal` | **2** | `PILOT_SIGNAL_ABOVE_FLOOR` | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.2496` | `0.10` | `0.1042` | `heldout_unsealed`, `sham_quantile_uncalibrated` |
| `qtok8_vs_mean_rand8d_uncon_comp002_coord192` | **2** | `PILOT_SIGNAL_ABOVE_FLOOR` | `CALIBRATE_SHAMS` | `BLOCKED` | `+0.2214` | `0.10` | `0.1042` | `heldout_unsealed`, `sham_quantile_uncalibrated` |

---

## 6. Next Decision

1. **Retire the unconstrained 8D `T3[0:8]` edit and do NOT spend compute on cross-visit transport yet.** Although `T3[0:8]` genuinely encodes more real same-visit causal state than `T3[0:2]` (`+22.74pp`, `24/24` roots) or random 8D supports (`+24.96pp`, `24/24` roots) while preserving `98.96%` resets and surviving clean-calibrated `eps = 0.02` complement perturbation (`+21.18pp` / `+22.14pp`), an unconstrained 8D write on Token 3 also gives an equal-budget search enough steering capacity to manufacture `fake_reflection` at `36.37%` (`13.72%` surviving both `eps = 0.02` complement challenge and resets), violating the pre-committed `V3` veto gate.
2. **Only viable path if revisiting untied Token-3 edits later:** Restrict the candidate write to a **low-rank (`rank <= 2`) linear subspace inside `T3[0:8]`** (e.g., per-root 2D subspace inside `T3[0:8]` fit strictly on disjoint `TRANSPORT_FIT_OPS`) rather than an unconstrained 8D slice, and require that rank-2 Token-3 subspace to clear BOTH `G1/G2` AND the `V3` fake-target veto (`fake_reflection < 15%` unchallenged, `< 5%` surviving `coord192 + rst`) before touching cross-visit transport.
