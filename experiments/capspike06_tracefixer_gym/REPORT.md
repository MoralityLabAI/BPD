# CAPSPIKE-06 Report: Offline TraceFixer Ablation, Native Recurrent LDT Tournament, Theta Gauge-Invariance & VPD Controls, and Inky Transfer/Export Audit

- **Branch:** `research/capspike-06-tracefixer-gym`
- **Base Commit:** `1672e2f8a2e707cefdfc08e11a88d0af44ea8e06`
- **Scope:** Strictly offline, synthetic, CPU-only, development-only. Zero GPU runs, zero NPU runs, zero hosted API calls (`$0.00` spend), zero protected cohorts touched, `confirmation_authorized = false` across all receipts.
- **Pinned EvalMath Preflight:** `scripts/preflight.py` verified at exact git blob `bc45006d675378ab963aae42dd3270939e25e150` (`MoralityLabAI/EvalMath`).

---

## Executive Summary

CAPSPIKE-06 independently executed the Node reference gym (`dev01`), ported the equal-dose ablation tournament to the **native recurrent LDT** on fresh class-stratified synthetic worlds with successive repair cycles (`ldt_dev01`), ran the offline **Theta gauge-invariance & independently scored VPD study** (`vpd_gauge_dev01`), and built the offline **Inky formatting-vs-reasoning transfer benchmark + Tinker SDK export root-cause audit** (`inky_transfer_dev01`):

1. **G0 + G1 — Reference Node CLI (`v24.19.0`) & `dev01` CPU Proxy Pilot (`64` roots):**
   - `node gym.mjs --smoke`: **8/8 tests passed** (`SMOKE_PASS`).
   - `node gym.mjs --development --out-dir dev01`:
     - `B - A` (**Label Cleaning**): **`+14.49 pp`** (`80.70% -> 95.20%`, inappropriate accepts `103 -> 13`).
     - `C - B` (**Random Augmentation**): `+0.55 pp` (`95.20% -> 95.74%`).
     - `D - C` (**Verifier-Selected Repair**, registered primary): **`+0.66 pp`** (`95.74% -> 96.41%`, `17` pos / `7` neg / `40` tie, mean fallback `8.23/16`), well below the `+5.00 pp` mechanistic floor and inside `max|sham| = 7.50 pp`.
   - **Pinned EvalMath Strict Preflight (`dev01/preflight.json`):** `verdict = AUDIT_PROVENANCE`, `statistical_gate = BLOCKED`, `pilot_observation = PILOT_EFFECT_BELOW_FLOOR` (`mean_pilot_effect = 0.00664`, `mechanistic_variation_floor = 0.075`). Preserved raw and unmodified.

2. **G2 + G5 — Native Recurrent LDT Class-Stratified Tournament (`60` independent roots × `3` fit seeds, `ldt_dev01`) & Successive Repair Cycles (`0/1/2/4/8` cycles, `24` fresh roots):**
   - Solved the `96/6/25/1` imbalance via 4 new semantic policy families (`4096` states each, exact `12/16/16` per-class train/dev/readout splits) plus train-to-readout nuisance shift and an external deterministic authority gate.
   - **Negative Result on Targeted Selection (`D - C`):** At equal training budget (`64` rows, `80` steps) with virtually zero fallback (`0.03/16`), **label cleaning (`B - A`) drove nearly the entire gain** (`+9.87 pp` raw on LDT; `+7.31 pp` on matched-param MLP), while **verifier-selected repair (`D - C`) produced only `+0.71 pp` raw (`+0.38 pp` gated)** on LDT (`33/24/3` pos/neg/tie) and `+0.49 pp` raw (`+0.50 pp` gated) on MLP — inside the `10.42 pp` sham envelope (`EvalMath`: `BLOCKED`, `PILOT_EFFECT_BELOW_FLOOR`).
   - **Architecture Control:** Native recurrent LDT (`3,304` params) outperformed the matched non-recurrent MLP (`3,316` params) by **`+4.64 pp` raw / `+4.68 pp` gated** on `D_targeted` (`44.67%` vs `40.03%` raw; `47.14%` vs `42.46%` gated; symbolic ceiling `100.0%`).
   - **Successive Repair Cycles (`0/1/2/4/8`, `+4` rows/cycle, matched total additions & steps):** `D_iter - C_iter` was `+0.00, -0.65, +0.33, +1.82, -1.43 pp` (cycle 8: `7` pos / `14` neg / `3` tie). Under nuisance shift, repeated verifier-targeted selection shows **no monotonic advantage** over uniform clean additions and slightly overfits dev failures by cycle 8.

3. **G3 — Offline Theta Gauge-Invariance & Independently Scored VPD Controls (`64` roots, `vpd_gauge_dev01`, CPU-only):**
   - Equivalent factorizations $(B G^{-1})(G A) = BA$ and orthonormal sign/permutation gauges $Q \in O(r)$ matched algebraically to **`7.69e-16` / `1.46e-16`**.
   - **Negative Result on Naive QR-Core Edits:** Uncanonicalized QR-core coordinate edits suffered **`101.45%` physical edit drift** under invertible $G$ and **`94.63%` drift** under sign/permutation $Q$ — proving uncanonicalized QR cores are **gauge-broken**.
   - **Fix Verified:** Sign-canonicalized physical SVD-basis edits reduced physical drift to **`2.75e-15` / `2.89e-15`** (machine-precision gauge invariance).
   - **Independently Scored Fixed-Target MSE (`k=4`, matched Frobenius dose):** `correct_conditioning` (`0.025543`) beat `null_conditioning` (`0.027424`), `ordinary_svd` (`0.044456`), `dose_matched_random` (`0.045355`), and `shuffled_conditioning` (`0.045424`). `EvalMath` (`vpd_gauge_dev01/preflight.json`): `pilot_observation = PILOT_SIGNAL_ABOVE_FLOOR` (`mean = 0.28975`, `floor = 0.065`), `verdict = AUDIT_PROVENANCE` (`heldout_sealed = false`, `units_independent = false`).

4. **G4 — Offline Inky Formatting-vs-Reasoning Benchmark & Tinker SDK Export Audit (`inky_transfer_dev01`, `$0.00`):**
   - **CAPSPIKE-05 Step 7 Confound Audit:** 100% of Step 7's `+37.5 pp` exact gain (`15/24 -> 24/24`) coincided 1-for-1 with JSON validity (`15/24 -> 24/24`); conditional exactness `exact | valid` was **`100.0%` both before and after**.
   - Built a frozen 48-task novel benchmark (`4` new rule families × canonical & paraphrase variants, symbolic ceiling `100.0%` valid & exact, manifest SHA-256 `1fe070964ec232ad...`) separating `valid_rate`, `exact_rate`, and `exact | valid`.
   - **Tinker Export Bug Root Cause (Offline AST Inspection, `0` network calls):** Installed `tinker.RestClient` does **not** implement `get_checkpoint_archive_url_from_tinker_path`; its documented weight-URL export method is **`get_external_weights_urls(self, tinker_path)`** (plus `get_weights_info_by_tinker_path(self, tinker_path)`).

---

## Detailed Tables

### 1. Matched-Dose 5-Arm Ablations (Proxy vs Native Recurrent LDT vs Matched MLP)

| Suite | `A_noisy` | `B_clean` | `C_random` | `D_targeted` | `S_sham` | `B−A` (Clean) | `C−B` (Rand) | `D−C` (Primary) | `max|S−C|` | EvalMath |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Node Proxy `dev01` (64 roots) | `80.70%` | `95.20%` | `95.74%` | `96.41%` | `96.05%` | **`+14.49 pp`** | `+0.55 pp` | `+0.66 pp` | `7.50 pp` | `BLOCKED` |
| Native LDT Raw `ldt_dev01` (60×3) | `33.84%` | `43.71%` | `43.96%` | `44.67%` | `44.39%` | **`+9.87 pp`** | `+0.25 pp` | `+0.71 pp` | `10.42 pp` | `BLOCKED` |
| Native LDT Gated `ldt_dev01` (60×3) | `40.81%` | `46.96%` | `46.75%` | `47.14%` | `46.94%` | **`+6.15 pp`** | `-0.21 pp` | `+0.38 pp` | — | — |
| Matched MLP Raw `ldt_dev01` (60×3) | `32.50%` | `39.81%` | `39.55%` | `40.03%` | `39.55%` | **`+7.31 pp`** | `-0.26 pp` | `+0.49 pp` | `11.46 pp` | — |
| Matched MLP Gated `ldt_dev01` (60×3) | `39.48%` | `42.66%` | `41.95%` | `42.46%` | `42.03%` | **`+3.18 pp`** | `-0.71 pp` | `+0.50 pp` | — | — |

### 2. Native LDT Successive Repair Cycles (`24` Fresh Roots, `+4` Rows/Cycle, Equal Dose)

| Cycle | Added Rows | Total Train | `D_iter` Exact | `C_iter` Exact | `D_iter − C_iter` | Pos / Neg / Tie |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 0 | 48 | `41.86%` | `41.86%` | `+0.00 pp` | `0 / 0 / 24` |
| 1 | 4 | 52 | `42.45%` | `43.10%` | `-0.65 pp` | `9 / 11 / 4` |
| 2 | 8 | 56 | `41.73%` | `41.41%` | `+0.33 pp` | `11 / 7 / 6` |
| 4 | 16 | 64 | `44.21%` | `42.38%` | `+1.82 pp` | `13 / 11 / 0` |
| 8 | 32 | 80 | `41.99%` | `43.42%` | `-1.43 pp` | `7 / 14 / 3` |

### 3. Offline Theta Gauge-Invariance & Independently Scored VPD (`64` Roots, CPU)

| Metric / Condition | Value | Status |
|---|---:|---|
| Algebraic equivalence max error (`G` / `Q`) | `7.69e-16` / `1.46e-16` | Exact |
| Naive QR-core edit drift (`G` / `Q`) | `1.0145` / `0.9463` | **Gauge-broken** |
| Sign-canonicalized SVD-basis edit drift (`G` / `Q`) | `2.75e-15` / `2.89e-15` | **Gauge-invariant** |
| Fixed-target MSE: `correct_conditioning` | **`0.025543`** | Best |
| Fixed-target MSE: `null_conditioning` | `0.027424` | Baseline shrinkage |
| Fixed-target MSE: `ordinary_svd` | `0.044456` | Unedited top-k |
| Fixed-target MSE: `dose_matched_random` | `0.045355` | Sham |
| Fixed-target MSE: `shuffled_conditioning` | `0.045424` | Sham |

---

## Verification & Reproducibility

- **Local CPU Tests:** `node gym.mjs --smoke` (**8/8** passed, Node `v24.19.0`); `test_capspike06.py` (**5/5** passed); `py_compile` (**4/4** Python scripts passed).
- **Hosted / GPU / NPU / Confirmation Runs:** **0** (explicitly unauthorized and skipped by design).
- **Artifact SHA-256s:**
  - `dev01/receipt.json`: `451bfbddea627397de830aaab9c783de5c4e7d44ff9cb915f95c2fccf93dc28e`
  - `dev01/pilot.json`: `0dd8e103a7ccc8358cc6c1f7e7b7f5e00de329db46064190b3b5bbb1dfdb056f`
  - `inky_transfer_dev01/benchmark_manifest.json`: `1fe070964ec232ad...` (full hash recorded in `inky_transfer_dev01/receipt.json`).
- **Next Unresolved Decisions (Require Separate Authorization):**
  1. Do **not** promote single-step or iterative failure-targeted repair (`D`) over uniform clean data (`C`) for confirmation — label cleaning (`B - A`) is the verified dominant lever.
  2. Before any authorized NPU Theta-1B run, wrap LoRA cores in the sign-canonicalized SVD basis verified here (eliminating the `~100%` naive QR-core gauge drift).
  3. Before any authorized hosted Inky run, execute all 4 arms (`unconstrained_base`, `schema_constrained_base`, `longer_budget_base`, `trained_adapter`) on `inky_transfer_dev01/benchmark_manifest.json` and switch export calls to `RestClient.get_external_weights_urls`.
