# BLC-18 Verdict — Stagecraft: From Theatre to Constraints

**Verdict ID:** `CLV-18` (Claim-Local Verdict)  
**Foundation Pin:** `BLC-17 @ 4b929d250dcdbd9ca49999e07db029d6d41862b1`  
**Unmodified EvalMath Preflight Blob:** `bc45006d675378ab963aae42dd3270939e25e150`  
**Sealed Reserve Governance:** BLC-17's `72`-world confirmation reserve (`blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) remains **strictly unopened** (`evaluated: false`, `0` canonical-CSP overlaps across all `684` BLC-18 worlds + `6` live NPU plays).

---

## Executive Answer to the Decisive Question

> **Question:** *Does BLC improve robustness to imperfect narrative extraction at equal cost, or does the model simply need a better evidence-grounded extractor?*

**Claim-Local Verdict: The model overwhelmingly needs a better evidence-grounded extractor — NOT BLC as a crutch for imperfect extraction.**

1. **Upgrading Stage 1 extraction completely dominates keeping an imperfect extractor + bounded BLC:**
   - Moving from `surface_fast + blc_bounded` (`0.453` Ver, `0.082` FC) to `evidence_grounded + exact` (`1.000` Ver, `0.000` FC) yields **`+54.7 pp`** (`+0.5469`, 95% CI `[+0.5226, +0.5712]`, `64/0/0` independent roots, $p < 10^{-19}$, $\Delta\mathrm{FC} = -8.2\text{ pp}$) — and is the **only** primary contrast that clears unmodified `EvalMath` (`bc45006d...`, `mean = +0.5469 > upper_sham_quantile = 0.33333`, `statistical_gate = READY_FOR_REVIEW`, `confirmation_authorized = false`).
   - Even holding Stage 2 fixed at bounded BLC, upgrading Stage 1 (`evid_plus_blc_bounded - surf_plus_blc_bounded`) gains **`+31.6 pp`** overall (`64/0/0` roots) and **`+47.4 pp`** on both `A1_indirect` and `A2_noisy_rumor`.
2. **Apparent BLC robustness to False-Positive (FP) rumors is actually *evidence-confidence gating*, NOT BLC backward compaction — and backfires under mixed FN+FP:**
   - On pure FP noise (`paraphrase_unfiltered` on `A2_noisy_rumor`), `para_plus_blc_bounded` rescues **`+31.8 pp`** over `para_plus_exact` (`46/2/16` roots) and **`+35.4 pp`** over `para_plus_blc_hard` (`50/1/13` roots).
   - **Matched-relaxation ablation falsifies BLC attribution:** giving the exact solver the identical observable confidence relaxation (`para_plus_exact_bounded`) jumps **`+56.8 pp`** on `A2` (`0.427 -> 0.995`, `63/0/1` roots) and beats `para_plus_blc_bounded` by **`+25.0 pp`** (`40/0/24` roots).
   - Under mixed FN+FP noise (`surface_fast` on `A2_noisy_rumor`), confidence relaxation **backfires**: `surf_plus_blc_bounded` drops **`-4.7 pp`** verified and increases False Consistency by **`+8.9 pp`** vs `surf_plus_exact` ($p = 0.0117$).
3. **End-to-end `MAM-02` frontier reversal (`evid_plus_exact` dominates `evid_plus_blc_bounded`):**
   - Because Stage 1 narrative extraction costs `~9.3 ms`/play while exact search takes only `0.57 ms` amortized (`0.70 ms` cold), **`evid_plus_exact` (`1.000` Ver, `0.000` FC, `9.86 ms` amort64) certifiably dominates `evid_plus_blc_bounded` (`0.769` Ver, `0.002` FC, `11.00 ms`)** across all `9` `MAM-02` 3D frontier slices (cold $Q=1$, amortized $Q=64/1024$, `A0`/`A1`/`A2`, `D3_long`, and `K=4`).
4. **Where BLC DOES retain a genuine scoped advantage (preserving BLC-17's positive):**
   - Strictly **within the non-exact stochastic rollout class once Stage 1 extraction is grounded**, multi-hop BLC still beats equal-cost refinement (`24` restarts, matched Stage 2 compute) by **`+12.3 pp`** overall (`43/7/14` roots, $p = 2.1 \times 10^{-7}$, $\Delta\mathrm{FC} = -5.0\text{ pp}$), **`+15.1 pp`** on `UNIQUE`, **`+16.1 pp`** on `K=4` (`17/0/3`), **`+19.6 pp`** on `W=3` (`19/0/2`), **`+21.1 pp`** on `C6_G10_T5_K4_W3`, and **`+11.1 pp`** on `D3_long` (`14/4/3`).
5. **Live Frozen 3B NPU Check confirms small neural models live in the mixed FN+FP regime:**
   - Read-only `Nanbeige 4.2-3B` on AMD Ryzen AI XDNA2 NPU (`0 MiB` GPU VRAM, `28` lines on fresh `A2` plays) achieved only `0.800` precision / `0.727` recall / `0.701` AUROC / `0.333` (`2/6`) rumor-rejection specificity — simultaneously accepting `4/6` non-binding rumors (FP) and dropping `6/22` real binding constraints (FN) — and verified `0.500` (`3/6`) at `306.5 s`/play vs `evid_plus_exact_cpu` `1.000` (`6/6`) in `5.02 ms` (`~61,000x` faster).

---

## 1. Qualification & Isolation Audit (`qualify_blc18.py`)

All `10/10` qualification gates passed (`receipts/qualification/blc18_qualification_receipt.json`):
- **API Signature Isolation:** `0` non-oracle extractors or Stage 2 resolvers accept `canonical_world`, `world`, `oracle_cert`, or `solutions`. Oracle upper-bound controls carry `is_oracle_upper_bound = true`.
- **Zero Silent Repair Proof:** Synthetic FP injection (`8` `UNIQUE` worlds) caused `8/8` `exact_solver` and `8/8` `blc_hard` runs to faithfully return `UNSAT` (`7/8` rescued by observable low-confidence relaxation); synthetic FN deletion (`6` `UNSAT` worlds) caused `6/6` `exact_solver` runs to emit falsely consistent `SAT` assignments flagged `6/6` by Stage 3.
- **Narrative Integrity:** `0` answer leaks across `108` qualification plays + `576` eval plays + `128` cross-style plays + `6` NPU plays; `100.0%` verbatim textual citation span validity across all three narrative extractors.
- **Dependency-Distance Control:** Monotonic mean max temporal span (`D1_local = 1.00 < D2_medium = 2.00 < D3_long = 2.67`).

---

## 2. Stage 1 Extraction Fidelity (`N = 64` Roots, `576` Unseen Worlds)

| Stage 1 Extractor | Ambiguity | Overall P / R / F1 | Rules+Goal P / R / F1 | Exact CSP Match | Verbatim Citation Valid | Extract ms |
|---|---|---:|---:|---:|---:|---:|
| `surface_fast` | `A0_explicit` | `1.000 / 1.000 / 1.000` | `1.000 / 1.000 / 1.000` | `1.000` | `1.000` | `9.16` |
| `surface_fast` | `A1_indirect` | `0.824 / 0.602 / 0.695` | `1.000 / 0.214 / 0.346` | `0.000` | `1.000` | `9.31` |
| `surface_fast` | `A2_noisy_rumor` | `0.786 / 0.602 / 0.681` | `0.481 / 0.211 / 0.285` | `0.000` | `1.000` | `9.23` |
| `paraphrase_unfiltered` | `A0_explicit` | `1.000 / 1.000 / 1.000` | `1.000 / 1.000 / 1.000` | `1.000` | `1.000` | `9.19` |
| `paraphrase_unfiltered` | `A1_indirect` | `1.000 / 1.000 / 1.000` | `1.000 / 1.000 / 1.000` | `1.000` | `1.000` | `9.80` |
| `paraphrase_unfiltered` | `A2_noisy_rumor` | `0.967 / 1.000 / 0.983` | `0.822 / 1.000 / 0.901` | `0.000` | `1.000` | `9.27` |
| `evidence_grounded` | `A0 / A1 / A2` | **`1.000 / 1.000 / 1.000`** | **`1.000 / 1.000 / 1.000`** | **`1.000`** | **`1.000`** | `9.29` |

---

## 3. End-to-End 64-Root Performance, Calibration & Stage-by-Stage Error Decomposition

(`576` fresh unseen certified worlds; DEV-calibrated `eq_cost_restarts = 24`, `blc_restarts = 4`, `hard_conf_threshold = 0.70`, frozen DEV Platt calibrators `refit_on_eval = false`.)

| Contestant | Verified [95% CI] | FC | Platt ECE | Cold Q1 (ms) | Amort64 (ms) | S1 Error | S2 Error | Prose Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `prose_only` | `0.012 [0.003, 0.023]` | `0.396` | `0.049` | `1.01` | `1.01` | — | — | `98.8%` |
| `surf_plus_exact` | `0.540 [0.517, 0.562]` | `0.050` | `0.005` | `10.03` | `9.83` | `46.0%` | `0.0%` | — |
| `surf_plus_exact_bounded` | `0.526 [0.502, 0.550]` | `0.087` | `0.055` | `10.84` | `10.65` | `47.4%` | `0.0%` | — |
| `surf_plus_eq_cost_rr` | `0.394 [0.363, 0.425]` | `0.104` | `0.074` | `10.56` | `10.39` | `48.4%` | `12.2%` | — |
| `surf_plus_blc_hard` | `0.465 [0.432, 0.498]` | `0.049` | `0.023` | `9.97` | `9.84` | `46.0%` | `7.5%` | — |
| `surf_plus_blc_bounded` | `0.453 [0.422, 0.484]` | `0.082` | `0.006` | `10.62` | `10.50` | `47.6%` | `7.1%` | — |
| `para_plus_exact` | `0.809 [0.793, 0.825]` | `0.000` | `0.050` | `10.19` | `10.00` | `19.1%` (FP) | `0.0%` | — |
| `para_plus_exact_bounded` | `0.997 [0.991, 1.000]` | `0.003` | `0.008` | `11.01` | `10.81` | `0.2%` | `0.2%` | — |
| `para_plus_eq_cost_rr` | `0.561 [0.526, 0.595]` | `0.071` | `0.118` | `10.82` | `10.66` | `20.3%` | `23.6%` | — |
| `para_plus_eq_cost_rr_bounded` | `0.649 [0.613, 0.684]` | `0.075` | `0.029` | `11.94` | `11.78` | `0.3%` | `34.7%` | — |
| `para_plus_blc_hard` | `0.649 [0.618, 0.682]` | `0.000` | `0.126` | `10.42` | `10.27` | `20.3%` (FP) | `14.8%` | — |
| `para_plus_blc_bounded` | `0.774 [0.740, 0.807]` | `0.002` | `0.202` | `11.40` | `11.25` | `8.5%` (FP) | `14.1%` | — |
| **`evid_plus_exact`** | **`1.000 [1.000, 1.000]`** | **`0.000`** | **`0.005`** | **`10.05`** | **`9.86`** | **`0.0%`** | **`0.0%`** | — |
| `evid_plus_eq_cost_rr` | `0.646 [0.609, 0.682]` | `0.052` | `0.046` | `10.57` | `10.40` | `0.0%` | `35.4%` | — |
| `evid_plus_blc_bounded` | `0.769 [0.733, 0.804]` | `0.002` | `0.180` | `11.18` | `11.00` | `0.0%` | `23.1%` | — |
| *`ORACLE_CTRL_exact` [UPPER-BOUND]* | *`1.000 [1.000, 1.000]`* | *`0.000`* | *`0.005`* | *`0.70`* | *`0.57`* | *`0.0%`* | *`0.0%`* | — |
| *`ORACLE_CTRL_blc` [UPPER-BOUND]* | *`0.760 [0.722, 0.797]`* | *`0.000`* | *`0.203`* | *`1.18`* | *`1.06`* | *`0.0%`* | *`24.0%`* | — |

*(Abstention rate = `0.000` across all `576` well-formed plays; synthetic incomplete-parse abstention verified separately in unit tests.)*

### Cross-Style Invariance (`16` Latent CSPs $\times$ `4` Styles $\times$ `2` Ambiguities = `128` Plays)
- **`evid_plus_exact`:** `1.000` exact 4-style status invariance, `1.000` exact 4-style verified invariance (`1.000` mean verified — matching `ORACLE_CTRL_exact`).
- **`para_plus_exact`:** drops to `0.781` 4-style invariance (`0.570` mean verified) due to style-specific rumor collisions on `A2`.
- **`evid_plus_blc_bounded` / `evid_plus_eq_cost_rr`:** `0.563` / `0.563` exact 4-style verified invariance (`0.500` vs `0.375` mean verified on these `UNIQUE` plays), limited purely by stochastic rollout variance.

---

## 4. MAM-02 3D Pareto Frontiers & Continuous-Root `EvalMath` Preflight

### MAM-02 3D Frontier `(Verified, 1-FC, -Complete Cost)` (`EvalMath #149 @ dc5a0d28`)
- **Narrative-Only Global Frontier (`overall_cold_Q1`, `overall_amort_Q64`, `overall_amort_Q1024`):**
  - Point Pareto frontier: **`evid_plus_exact`** (max accuracy `1.000`, `0.000` FC, `9.86 ms`), `prose_only` (min cost `1.01 ms`, unusable `0.012` Ver), `surf_plus_exact` / `surf_plus_blc_hard` (marginally cheaper `~9.83 ms`, `~0.47–0.54` Ver).
  - **`evid_plus_blc_bounded`, `evid_plus_eq_cost_rr`, `para_plus_blc_bounded`, and `para_plus_exact_bounded` are ALL certifiably globally dominated by `evid_plus_exact`** on cold and amortized end-to-end 3D frontiers!
- **With Explicitly Labeled Oracle Upper-Bound Control (`overall_amort_Q64`):** `ORACLE_CTRL_exact` (`1.000` Ver, `0.000` FC, `0.57 ms`) is the unique global frontier point, quantifying the exact `9.29 ms` Stage 1 extraction-cost overhead (`0.000` accuracy gap once grounded).

### Continuous-Root `EvalMath` Preflight (`evalmath_preflight.py` Unmodified `bc45006d...`)
Replacing BLC-17's single-world binary `{0,1}` outcomes (`upper_sham_quantile = 1.000`) with preregistered `9`-world independent season roots (`N = 64 >= 59`, resolution `1/9`) **resolved the discrete sham ceiling on `6/6` contrasts without modifying `EvalMath`**:

| Preregistered Contrast (`N = 64` Roots) | Sham Mode | Mean $\Delta$ | Upper Sham Q | Ceiling Resolved? | Statistical Gate | Verdict | Auth |
|---|---|---:|---:|:---:|---|---|:---:|
| **`evid_plus_exact - surf_plus_blc_bounded`** | `shuffled_blc` (`9`/root) | **`+0.5469`** | **`0.3333`** | **Yes** | **`READY_FOR_REVIEW`** | **`READY_FOR_CONFIRMATION`** | `false` |
| `evid_plus_blc_bounded - surf_plus_blc_bounded` | `shuffled_blc` (`9`/root) | `+0.3160` | `0.3333` | Yes | `BLOCKED` | `PILOT_EFFECT_BELOW_FLOOR` | `false` |
| `para_plus_blc_bounded - para_plus_exact` (all) | `shuffled_blc` (`9`/root) | `-0.0347` | `0.3333` | Yes | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `false` |
| `para_plus_blc_bounded - para_plus_exact` (`A2`) | `blc_seed` (`3`/root) | `+0.3177` | `0.6667` | Yes | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `false` |
| `evid_plus_blc_bounded - evid_plus_eq_cost_rr` | `blc_seed` (`9`/root) | `+0.1233` | `0.2222` | Yes | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `false` |
| `surf_plus_blc_hard - surf_plus_eq_cost_rr` | `shuffled_blc` (`9`/root) | `+0.0712` | `0.3333` | Yes | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `false` |

---

## 5. Bounded Read-Only XDNA2 NPU Check & Cached BLC-17 Synthesis

- **Cached BLC-17 NPU Pilot (`16` plays, `8` worlds, `69,960` NPU dispatches, `0 MiB` GPU VRAM):** Re-indexed explicitly with oracle-extraction caveat: BLC-17's `npu_blc_projected_l2` (`0.750`) and `npu_blc_verified_l2` (`0.875`) projected `Nanbeige 4.2-3B` logits using **privileged canonical CSP domains** (`npu_forward_l2 = 0.500`, `npu_extra_loop_l3 = 0.000`).
- **New Live BLC-18 XDNA2 NPU Check (`2` fresh `G=4,T=4,K=3,W=2` worlds $\times$ `3` ambiguities = `6` plays, `2,157.4s`, `0 MiB` GPU VRAM, `0` training):**
  - **Live Zero-Shot Neural Stage 1 Rumor Filter (`28` continuity/rumor lines on `A2`):** `TP=16, FP=4, FN=6, TN=2` -> Precision `0.800`, Recall `0.727`, F1 `0.762`, AUROC `0.701`, Rumor Specificity `0.333` (`2/6`).
  - **End-to-End Play Verification:** `npu_prose_only_l2 = 0.500` (`306.5 s`/play), `npu_plus_evid_blc_bounded = 0.500` (`306.5 s`), `ORACLE_CTRL_npu_blc = 0.500` (`306.5 s`, top-6 beam missed `blc18_npu_UNI_0`'s unique assignment across all `3` ambiguities), whereas **`evid_plus_exact_cpu = 1.000` (`6/6`, `FC = 0.000`, `5.02 ms`, `~61,000x` faster)**.

---

## 6. Claim-Local Decision Matrix (`CLV-18`)

| Claim ID | Claim | Status | Decision |
|---|---|---|---|
| `CLV-18.1` | Evidence-grounded Stage 1 extraction (`evid_plus_exact`) dominates imperfect extraction + bounded BLC (`+54.7 pp`, `64/0/0` roots, passes unmodified `EvalMath` gate) | **SUPPORTED** | **GO (Ready for Sealed Review)** |
| `CLV-18.2` | BLC backward compaction rescues imperfect Stage 1 extraction (FP or FN) on its own | **REFUTED** | **STOP / BANK NEGATIVE** (FP rescue = confidence gating, exact solver wins by `+25.0 pp`; FN unrecoverable; mixed FN+FP backfires `+8.9 pp` FC) |
| `CLV-18.3` | Once Stage 1 is grounded, BLC beats equal-cost stochastic refinement (`+12.3 pp` overall, `+16.1 pp` `K=4`, `+19.6 pp` `W=3`, `+11.1 pp` `D3_long`), yet `evid_plus_exact` dominates both end-to-end on `MAM-02` | **SUPPORTED (SCOPED)** | **HOLD (Use Exact When Symbolic CSP Tractable; Use BLC Only Inside Non-Exact/Neural Rollouts)** |
| `CLV-18.4` | Preregistered `9`-world continuous independent root clusters (`N=64`) resolve BLC-17's discrete `EvalMath` sham ceiling (`1.000 -> 0.333 / 0.222`) without modifying `evalmath_preflight.py` | **SUPPORTED** | **BANK METHOD (Adopt as Standard Stagecraft Gate)** |
| `CLV-18.5` | BLC-17's `72`-world confirmation reserve remains unopened (`evaluated: false`) awaiting explicit human confirmation sign-off | **ENFORCED** | **HOLD SEALED RESERVE** |
