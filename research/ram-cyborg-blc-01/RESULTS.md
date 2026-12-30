# RAM-CYBORG-BLC-01 Results: Unified Support-Mismatch Repair, Calibrated 24D Cyborg Splicing, and Gold-Free Conditional Invocation

**Status:** Exposed development unified pilot (`n = 12` primary `tied/v1_causal_iit` roots + `12 untied/v1_causal_iit` + `12 tied/task_only` negative boundary comparators = **`36` independently trained saved LVMI-02 exact-integer 3-visit TRMs**, `seeds = [101..112]`, full ITT, `0` dropped, `0` new models trained, `0 MiB` GPU VRAM; `heldout_sealed = false`, `confirmation_authorized = false`). Zero sealed confirmation cohorts were opened or touched.

**Frozen Pre-Readout Lineage:**
- Stacked Base (`BPD-CYBORG-04`, `#434`): `04ec618e15ba1bd34c34b2163f38f6f48110ba43` (zero edits outside `research/ram-cyborg-blc-01/`).
- Pre-readout Commit 1 (`PROTOCOL.md`, `REGISTRATION.json`, `CROSS_REFERENCE.md`, `22/22` git audit, fit-only gate thresholds `transport_fit [10..17]`): `a642cea4`
- Pre-readout Commit 2 (frozen runner, analysis/EvalMath script, replay verifier, `8/8` passing pre-readout tests): `19e33f1c`
- Reused `#428` `tied_artifacts.json` SHA-256: `448175396891866861938b526a6c58aad7571c75bb7931dad7c58bee50aec04b` (inner `bounded_fsm` SHA-256 `b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535`)
- Reused `#431` `interface_24d.py` SHA-256: `20f7cd8d5eed841a6e6d03240791a67ca4dc65e436476bc93dc1dc5f6625a46a`
- Pinned `EvalMath@64108859` SHA-256: `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`
- Total CPU evaluation runtime (`8` workers, `36` roots × `7` noise levels × `2` visits + uncached CPU break-even benchmark): **`81.943 s`** (`0 MiB` GPU VRAM).

---

## 1. Frozen Gate Scorecard (`G1–G6`, Zero Post-Readout Retuning)

| Gate | Requirement (Frozen in `PROTOCOL.md` / `REGISTRATION.json`) | Measured Result (`tied/v1_causal_iit`, `n = 12`) | Status |
|---|---|---|---|
| **`G1`** | At `sigma = 32`, `cyborg_cal_24d_io - intact_noisy >= +40.0 pp` (Holm `p < 0.05`) & `rst_sim >= 90.0%` at V2 & V3 | V2 **`+73.44 pp`** (`rst = 100.00%`, Holm `p = 0.001465`); V3 **`+83.33 pp`** (`rst = 100.00%`, Holm `p = 0.001465`) | **PASS** |
| **`G2`** | At `sigma = 32`, `cyborg_cal_24d_io - tiny_mlp_h16 >= +25.0 pp` (Holm `p < 0.05`) at V2 & V3 | V2 **`+44.01 pp`** (Holm `p = 0.001465`); V3 **`+65.10 pp`** (Holm `p = 0.001465`) | **PASS** |
| **`G3`** | At `sigma = 32`, `cyborg_cal_24d_io` beats `max(wrong_rules, max_sham)` by `>= +40.0 pp` (Holm `p < 0.05`) & `100%` exact $L_2^2$ shams | V2 **`+70.57 pp`**; V3 **`+87.24 pp`** (both Holm `p = 0.001465`, `100%` exact integer $L_2^2$ match) | **PASS** |
| **`G4`** | `sigma=0` `vc_gated` c2w `<= 5%`, inv `<= 15%`; `sigma=32` gated gain `>= +35/+25 pp`; mean Spearman $\rho \ge 0.60$ | Clean c2w `3.91% / 0.26%` (PASS), inv `12.5% / 2.34%` (PASS), `s=32` gain `+56.51 / +30.73 pp` (PASS); **Spearman $\rho = 0.5756$ (V2) / $0.5972$ (V3) `< 0.60`** | **FAIL** (Voronoi turnover¹) |
| **`G5`** | Uncached CPU cold `Q = 1` `< 1.0×` AND amortized `Q = 1,000` `>= 1.15×` at V2 & V3 | V2 `Q=1`: **`0.0215×`**, `Q* = 92`, `Q=1000`: **`1.839×`**; V3 `Q=1`: **`0.0122×`**, `Q* = 89`, `Q=1000`: **`6.542×`** | **PASS** |
| **`G6`** | Pinned `EvalMath@64108859 --report --strict` integrity & raw exit code `2` preserved | Exact SHA verified, `8/8` contrasts v2 schema, `confirmation_authorized = false`, raw exit code **`2`** | **PASS** |

¹ **Why `G4` missed solely on Spearman $\rho$ (`0.5756 / 0.5972` vs `0.6000`):** Across `sigma = 0 -> 32`, both gold-free $V_{\text{exc}}$ and repair gain (`cal24d - intact`) increase monotonically (`-8.6 -> +74.7 pp` V2; `-5.7 -> +83.3 pp` V3). Above `sigma = 32`, $V_{\text{exc}}$ continues rising (`0.79 -> 1.57` V2; `0.44 -> 1.28` V3) while repair gain **turns downward** (`+73.4 -> +61.5 pp` V2; `+83.3 -> +69.3 pp` V3) because extreme noise crosses 24D Voronoi cell boundaries and induces **geometric false consistency** ($\Delta_{\text{FC}}^{\text{splice}} = 30.5\text{–}37.0\%$). That inverted-U behavior — rather than gate failure — caps global rank correlation across `0..64` just below `0.60`. Per preregistration, the frozen threshold is NOT retuned.

---

## 2. Primary Cohort: Full Off-Prototype Noise Sweep (`tied/v1_causal_iit`, `n = 12`, `0%` Complement Flow)

### 2.1 Visit 2 Full-24D Replacement (`H^(1) + eta`, followed by frozen native Visit 3 + frozen readout head)

| `sigma` | `intact_noisy` | `shared` (`#428`) | `cal_2d_enc` (`#431`) | **`cal_24d_io`** | **`vc_gated`** | `tiny_mlp_h16` | `max_wrong` | `max_sham` | Gate Inv% | Mean `V_exc` | 24D Enc Agree | Geo $\Delta_{\text{FC}}$ | `cal24d` Reset |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0`** | `99.22%` | `70.83%` | **`100.00%`** | `90.62%` | `95.83%` | `49.48%` | `5.73%` | `7.55%` | `12.5%` | `0.286` | `100.0%` | `9.4%` | `100.00%` |
| **`8`** | `61.46%` | `70.83%` | **`99.74%`** | `89.84%` | `62.24%` | `46.61%` | `5.99%` | `4.43%` | `15.4%` | `0.327` | `97.1%` | `10.2%` | `100.00%` |
| **`16`** | `22.40%` | `66.93%` | **`95.57%`** | `87.50%` | `33.07%` | `41.67%` | `6.51%` | `4.43%` | `24.0%` | `0.430` | `93.2%` | `12.5%` | `100.00%` |
| **`24`** | `11.20%` | `63.02%` | **`89.58%`** | `85.94%` | `43.23%` | `36.20%` | `6.77%` | `3.39%` | `47.1%` | `0.591` | `91.7%` | `14.1%` | `100.00%` |
| **`32`** | `5.21%` | `57.81%` | `78.65%` | **`78.65%`** | `61.72%` | `34.64%` | `7.29%` | `1.56%` | `77.1%` | `0.794` | `82.0%` | `21.4%` | `100.00%` |
| **`48`** | `2.08%` | `42.97%` | `59.90%` | **`69.53%`** | `68.49%` | `25.78%` | `9.11%` | `0.78%` | `98.4%` | `1.157` | `73.7%` | `30.5%` | `100.00%` |
| **`64`** | `1.56%` | `39.06%` | `54.17%` | **`63.02%`** | **`63.02%`** | `22.92%` | `12.50%` | `0.78%` | `100.0%` | `1.567` | `63.5%` | `37.0%` | `100.00%` |

### 2.2 Visit 3 Direct Full-24D Replacement (`H^(2) + eta`, followed by frozen readout head only)

| `sigma` | `intact_noisy` | `shared` (`#428`) | **`cal_24d_io`** | **`vc_gated`** | `tiny_mlp_h16` | `max_wrong` | `max_sham` | Gate Inv% | Mean `V_exc` | 24D Enc Agree | Geo $\Delta_{\text{FC}}$ | `cal24d` Reset |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0`** | `99.22%` | `71.09%` | `93.49%` | **`98.96%`** | `39.84%` | `0.00%` | `0.00%` | `2.3%` | `0.043` | `100.0%` | `6.5%` | `100.00%` |
| **`8`** | `61.72%` | `71.35%` | **`93.23%`** | `62.24%` | `38.80%` | `0.00%` | `0.00%` | `2.1%` | `0.057` | `98.4%` | `6.8%` | `100.00%` |
| **`16`** | `20.83%` | `69.79%` | **`91.41%`** | `23.70%` | `33.59%` | `0.00%` | `0.00%` | `4.7%` | `0.125` | `95.6%` | `8.6%` | `100.00%` |
| **`24`** | `5.99%` | `65.36%` | **`87.24%`** | `13.80%` | `26.04%` | `0.00%` | `0.26%` | `10.9%` | `0.250` | `91.7%` | `12.8%` | `100.00%` |
| **`32`** | `3.91%` | `57.81%` | **`87.24%`** | `34.64%` | `22.14%` | `0.00%` | `0.00%` | `37.5%` | `0.437` | `89.8%` | `12.8%` | `100.00%` |
| **`48`** | `1.30%` | `48.70%` | **`75.26%`** | `69.53%` | `15.62%` | `0.00%` | `0.00%` | `91.9%` | `0.830` | `76.3%` | `24.7%` | `100.00%` |
| **`64`** | `0.26%` | `39.58%` | **`69.53%`** | `69.27%` | `10.42%` | `0.00%` | `0.26%` | `99.7%` | `1.277` | `70.3%` | `30.5%` | `100.00%` |

### 2.3 Paired Root Contrasts at Primary Stress Point (`sigma = 32`, `n = 12` `tied/v1_causal_iit`)

| Contrast (`sigma = 32`) | Visit | Mean Diff | 95% Root Bootstrap CI | Pos / Neg / Tie | Raw 1-Sided Sign `p` | Holm `p` (`m=6`) |
|---|---|---:|---|---:|---:|---:|
| **`H1`**: `cal_24d_io - intact_noisy` | V2 | **`+73.44 pp`** | `[+66.41, +80.21]` | `12 / 0 / 0` | `0.000244` | **`0.001465`** |
| **`H2`**: `cal_24d_io - intact_noisy` | V3 | **`+83.33 pp`** | `[+75.78, +89.58]` | `12 / 0 / 0` | `0.000244` | **`0.001465`** |
| **`H3`**: `cal_24d_io - tiny_mlp_h16` | V2 | **`+44.01 pp`** | `[+36.46, +51.56]` | `12 / 0 / 0` | `0.000244` | **`0.001465`** |
| **`H4`**: `cal_24d_io - tiny_mlp_h16` | V3 | **`+65.10 pp`** | `[+57.81, +73.18]` | `12 / 0 / 0` | `0.000244` | **`0.001465`** |
| **`H5`**: `cal_24d_io - max(wrong, sham)` | V2 | **`+70.57 pp`** | `[+59.90, +80.73]` | `12 / 0 / 0` | `0.000244` | **`0.001465`** |
| **`H6`**: `cal_24d_io - max(wrong, sham)` | V3 | **`+87.24 pp`** | `[+79.69, +93.23]` | `12 / 0 / 0` | `0.000244` | **`0.001465`** |
| *Secondary*: `cal_24d_io - shared (#428)` | V2 / V3 | `+20.83 / +29.43 pp` | `[+10.68, +30.47]` / `[+12.50, +48.44]` | `11/1/0` / `10/2/0` | `0.00317 / 0.0193` | — |
| *Secondary*: `vc_gated - intact_noisy` | V2 / V3 | `+56.51 / +30.73 pp` | `[+47.14, +66.15]` / `[+19.79, +43.75]` | `12/0/0` / `11/0/1` | `0.000244 / 0.000488` | — |

---

## 3. Mechanistic Diagnostics Linking `RAM-BPD`, `BPD-CYBORG`, and `BLC`

1. **Whole-Signature Coherence & Exact Repair vs Corruption (`RAM-03` + `BLC-15` Thm 1):**
   - At `sigma = 32`, continuous `tiny_mlp_h16` achieves `51.89%` (V2) / `55.14%` (V3) per-op accuracy yet collapses to **`34.64%` / `22.14%`** joint 4-continuation accuracy (`intact_noisy`: `27.08% / 29.23%` per-op → `5.21% / 3.91%` joint).
   - Hard discrete `cyborg_cal_24d_io` maintains **`joint == per_op` identically** (`78.65% == 78.65%` V2; `87.24% == 87.24%` V3; `69.53% == 69.53%` V3 at `sigma = 64`), delivering **`73.96%` `wrong -> right`** exact repair with only **`0.52%` `clean -> wrong`** at Visit 2 (`dL2 = 231.7` vs `340.9` intact on `rad = 211.9`) and **`83.85%` `wrong -> right`** with **`0.52%` `clean -> wrong`** at Visit 3 (`dL2 = 243.3` vs `341.9` intact on `rad = 213.7`). Every `BLC-15` accounting identity (`arm - intact == w2r - c2w`) verified to exact zero integer residual across all `36` roots × `7` noise levels.
2. **2D vs 24D Input Encoder Tradeoff at Visit 2:**
   - At clean-to-mild noise (`sigma = 0..24`), `#431`'s 2D Visit-1 slice encoder (`cal_2d_enc`) outperforms 24D `P_v1` Voronoi (`100.00%` vs `90.62%` at `sigma = 0`; `95.57%` vs `87.50%` at `sigma = 16`) because `Token 3 [0:2]` avoids `Token 0/1` op-history nuisance variance.
   - At `sigma = 32`, both tie at `78.65%`. Under severe isotropic 24D noise (`sigma = 48, 64`), 24D Voronoi **overtakes** 2D encoding by **`+9.63 pp`** (`69.53%` vs `59.90%`) and **`+8.85 pp`** (`63.02%` vs `54.17%`) via $\sqrt{12}\times$ SNR averaging.
3. **Sub-Nuisance Blind Spot & Voronoi Geometric False Consistency ($\Delta_{\text{FC}}^{\text{splice}}$):**
   - **Blind spot (`sigma = 8, 16`):** Isotropic noise norm ($\sqrt{24} \cdot 16 \approx 78.4$) still sits inside the clean `DEV`-vs-`FIT` nuisance envelope, so distance-only `vc_gated_cyborg` invokes only `15.4%–24.0%` (V2) / `2.1%–4.7%` (V3) while native `intact_noisy` already drops to `22.4% / 20.8%`. Thus, on verified converged tied roots, unconditional calibrated splicing beats gated splicing across mild noise.
   - **Voronoi false consistency (`sigma = 48, 64`):** Every FSM output sits at exact $V_{\text{exc}}(\text{post}) = 0$ on the calibrated prototype manifold, yet Voronoi encoder agreement drops (`73.7% -> 63.5%` V2; `76.3% -> 70.3%` V3) and geometric false consistency $\Delta_{\text{FC}}^{\text{splice}} = 1 - \text{rev\_sim}$ rises to **`30.5%–37.0%`** (tracking `1 - encAgree` closely at V3: `23.7% -> 29.7%` vs `24.7% -> 30.5%`). Just as `BLC-14/16/17` showed for symbolic constraints, zero post-projection manifold distance does NOT guarantee semantic correctness once input noise crosses cell boundaries.

---

## 4. Negative Structural-Boundary Comparators (`untied/v1_causal_iit` & `tied/task_only`, `n = 12` Each)

Here the `BLC-15` conditional gate earns its keep directly: on structurally mismatched models where unconditional Cyborg splicing severely harms clean accuracy at `sigma = 0`, `vc_gated_cyborg` abstains cleanly and preserves near-native performance.

| Cohort (`n = 12` each) | Visit | `sigma=0` `intact` | `sigma=0` `cal24d` (harm) | **`sigma=0` `vc_gated`** (inv%) | `sigma=32` `intact` | `sigma=32` `cal24d` | `sigma=32` `vc_gated` | Mean Spearman $\rho$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`untied/v1_causal_iit`** | V2 | `74.74%` | `16.67%` (`-58.1 pp`) | **`65.10%`** (`17.7%`) | `7.29%` | `14.32%` | `14.06%` | `+0.9167` |
| **`untied/v1_causal_iit`** | V3 | `74.74%` | `0.00%` (`-74.7 pp`) | **`61.98%`** (`14.8%`) | `3.12%` | `0.00%` | `0.26%` | `+0.9720` |
| **`tied/task_only`** | V2 | `73.70%` | `26.30%` (`-47.4 pp`) | **`72.66%`** (`4.2%`) | `3.39%` | `23.70%` | `18.23%` | `+0.7824` |
| **`tied/task_only`** | V3 | `73.70%` | `38.02%` (`-35.7 pp`) | **`73.18%`** (`0.8%`) | `1.56%` | `34.38%` | `9.11%` | `+0.7796` |

Note that on `untied/v1_causal_iit` Visit 3, `cal24d` scores `0.00%` (`rst_sim = 0.00%`) at every noise level because untied Visit 2 and Visit 3 learn distinct non-transferring maps, while on `tied/task_only` without `v1_causal_iit` supervision `cal24d` caps at `26.3% / 38.0%` (`rst_sim = 33.3%` at V3).

---

## 5. `BLC-15` Theorem 4 Cold vs. Amortized Exact-Integer CPU Break-Even (`seed 101`, Uncached)

One-time `N_cal = 16` (`48` native blocks + unlabeled manifold stats) calibration cost: **`38,893.28 us` (`38.89 ms`)**. Visit-2 timings measure `[Visit 2 + frozen Visit 3 + Head]`; Visit-3 timings measure `[Visit 3 + Head]` (excluding shared Visit 1/2 prefix work; full 3-visit E2E speedups were separately measured in `BPD-CYBORG-04` at `1.477× / 1.381× / 2.587×`).

| Stage & Arm (`2,560` uncached trajs) | Native (`us/traj`) | Arm (`us/traj`) | One-Time Cal (`us`) | Cold `Q=1` Speedup | Break-Even `Q*` | `Q=100` Speedup | **`Q=1,000` Speedup** | Steady State |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **V2+V3+Head** `cyborg_cal_24d_io` | `846.67` | `421.47` | `38,893.28` | **`0.0215×`** | **`92`** | `1.045×` | **`1.839×`** | `2.009×` |
| **V2+V3+Head** `vc_gated (s=0)` | `846.67` | `756.65` | `38,893.28` | `0.0214×` | `433` | `0.739×` | `1.064×` | `1.119×` |
| **V2+V3+Head** `vc_gated (s=32)` | `846.67` | `539.98` | `38,893.28` | `0.0215×` | `127` | `0.912×` | `1.463×` | `1.568×` |
| **V2+V3+Head** `tiny_mlp_h16` (no cal) | `846.67` | `571.78` | `0.00` | `1.481×` | `0` | `1.481×` | `1.481×` | `1.481×` |
| **V3+Head** `cyborg_cal_24d_io` | `473.47` | `33.48` | `38,893.28` | **`0.0122×`** | **`89`** | `1.121×` | **`6.542×`** | `14.141×` |
| **V3+Head** `vc_gated (s=0)` | `473.47` | `389.60` | `38,893.28` | `0.0121×` | `464` | `0.608×` | `1.105×` | `1.215×` |
| **V3+Head** `vc_gated (s=32)` | `473.47` | `228.48` | `38,893.28` | `0.0121×` | `159` | `0.767×` | `1.771×` | `2.072×` |
| **V3+Head** `tiny_mlp_h16` (no cal) | `473.47` | `124.73` | `0.00` | `3.796×` | `0` | `3.796×` | `3.796×` | `3.796×` |

---

## 6. Pinned `EvalMath@64108859 --report --strict` Preflight Summary (`results/preflight/receipt.json`)

Exact vendored planner `research/lean_mechinterp/lvmi02/vendor/evalmath_preflight.py` (SHA-256 `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`), `pilot_from_development_only = true`, `heldout_sealed = false`, `planned_comparisons = 6`, `scientific_min_effect = 0.15`, `n = 12` primary `tied/v1_causal_iit` roots at `sigma = 32`. **Overall raw strict exit code = `2` preserved verbatim.**

| Contrast (`sigma = 32`) | Raw Exit | `verdict` | `pilot_observation` | `statistical_gate` | Mean Effect | Floor | Worst Sham | 80% Power Worlds | `confirmation_authorized` |
|---|---:|---|---|---|---:|---:|---:|---:|---|
| `v2_s32_cal24d_vs_intact` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+73.44 pp` | `15.00 pp` | `3.12 pp` | `7` | `false` |
| `v3_s32_cal24d_vs_intact` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+83.33 pp` | `15.00 pp` | `0.00 pp` | `7` | `false` |
| `v2_s32_cal24d_vs_mlp16` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+44.01 pp` | `15.00 pp` | `3.12 pp` | `24` | `false` |
| `v3_s32_cal24d_vs_mlp16` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+65.10 pp` | `15.00 pp` | `0.00 pp` | `25` | `false` |
| `v2_s32_cal24d_vs_max_wrong_and_sham` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+70.57 pp` | `15.00 pp` | `3.12 pp` | `8` | `false` |
| `v3_s32_cal24d_vs_max_wrong_and_sham` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+87.24 pp` | `15.00 pp` | `0.00 pp` | `7` | `false` |
| `v2_s32_vc_gated_vs_intact` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+56.51 pp` | `15.00 pp` | `3.12 pp` | `10` | `false` |
| `v3_s32_vc_gated_vs_intact` | `2` | `CALIBRATE_SHAMS` | `PILOT_SIGNAL_ABOVE_FLOOR` | `BLOCKED` | `+30.73 pp` | `15.00 pp` | `0.00 pp` | `62` | `false` |

**Next Unresolved Decision:** Because this unified pilot uses the `n = 12` exposed `LVMI-02` development roots (`< 59` sham-calibration minimum, `heldout_unsealed`), `EvalMath` properly blocks confirmation (`CALIBRATE_SHAMS`). Promoting the off-prototype noise-repair and conditional-gate claim beyond exposed development requires (i) replacing raw distance $V_{\text{exc}}$ with a nuisance-projected or orthogonal-complement detector to close the `sigma = 8..16` sub-nuisance blind spot, and (ii) evaluating on `n >= 64` fresh disjoint development roots before requesting human authorization for any sealed confirmation cohort.
