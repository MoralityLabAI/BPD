# DQC-LOOP-02: Continuous Action-Fiber Confinement, Action-Sufficient Representations, and Recursive Fidelity in Looped Neural Networks

**Repository:** `MoralityLabAI/BPD`  
**Branch:** `research/dqc-loop-02`  
**Starting Commit:** `34a5cd2eaeabb0e3ca767274cd329985945f7451`  
**Draft PR:** https://github.com/MoralityLabAI/BPD/pull/369  
**Pinned Dependencies:** `theta02_functional` (`d5e4f666eda5a9f0ed7466fda692009ba0cf6f50`), DQC-LOOP-01 (`8aaf693cfa67a5a68c471aec074a92fa3bf93e2a`), EvalMath strict preflight (`814bc8f4bdac895f13c2811a204ba711503b8516`)  
**Hardware / Mode:** Neon RTX 3050 workstation, strictly CPU-first (2 host threads, FP32 reference, hard cap `<= 82.0°C`, free RAM floor `>= 2.0 GiB`)  
**Governance Status:** `confirmation_authorized = false` | `heldout_sealed = false` | `sealed_cohorts_touched = false` | EvalMath verdict: **`PILOT_EFFECT_BELOW_FLOOR`** (exit `2`, `statistical_gate = BLOCKED`)

---

## Executive Summary

DQC-LOOP-01 left an unresolved ambiguity: in a fixed 16-action discrete repair menu at exact `1%` state-norm dose, all observation interfaces—including `768-D` full-carry controllers—clustered near zero gain over no-op, making it impossible to tell whether the bottleneck was **observation ambiguity**, **actuator expressivity**, or **controller learning regret**. DQC-LOOP-02 resolves this three-way ambiguity using the exact failure decomposition

$$
1 - P \;=\; \underbrace{(1 - U)}_{\text{actuation deficit}} \;+\; \underbrace{(U - U_\phi)}_{\text{observation ambiguity}} \;+\; \underbrace{(U_\phi - P)}_{\text{controller / policy regret}},
$$

and extends the dimensional quarantine framework to continuous write subspaces, exact and approximate safe-action-cover communication bounds, prevalence-aware Fidelity Recursive Complexity (FRC), and evaluator-aware recurrent training.

**Principal Empirical & Mathematical Findings:**

1. **Actuator expressivity (`1 - U`) is decisively resolved at exact `1%` FP32 state-norm dose.** On the six exposed DQC-LOOP-01 DEV roots, moving from `original16` (`+5.34 pp`) to token-factored discrete `local64` doubles attainable recovery (`+10.55 pp`) and raises exact safe-action-cover complexity `2.65×` (`N_cover`: `3.33 -> 8.83`, `b_min`: `2–4` bits). Moving to continuous token-factored actuation (`local`, `m = 64`, 4 coefficients per Sudoku cell) reaches **`+18.75 pp`** on held-out exposed queries with **zero searched corruptions (`0.00/128`)** and zero FIT-to-Query generalization gap. On the **fresh prospective cohort (`DQC-LOOP-02-fresh`, 12 FIT + 12 DEV roots)**, `local64` clears the registered `+15 pp` expressivity gate on FIT (**`+20.83 pp`** query, `2.6×` stronger than rank-matched random bases) and delivers a **`+18.42 pp`** searched lower bound on fresh DEV (`53.91%` vs `35.48%` baseline, `0.00/128` corruptions).
2. **Observation ambiguity (`U - U_phi`) is small, and action-sufficient training reduces it nearly in half at tight bit budgets.** Across quantized `d = 8` observers on `local64`, exact observation regret is only `0.39–1.30 pp` at `b = 1` bit/coordinate (8 total bits), `0.00–0.39 pp` at `b = 2` bits/coordinate, and `0.00 pp` at `b = 4` bits/coordinate. Training an explicit **contrastive action-sufficient observer (`action_sufficient_d8`)** cuts `b = 1` quantized fiber regret nearly in half compared to an ordinary CE/failure regression observer (`0.65 pp` vs `1.17 pp`) and by `2×` relative to `coda_history` (`1.30 pp`).
3. **Finite-sample controller regret (`U_phi - P`) is the dominant remaining bottleneck (`~17 pp` on fresh DEV).** Even though `local64` provides `+18.42 pp` of verified physical headroom on fresh DEV, the deployed global-state-to-64-coefficient policy extracts only `+0.65` to `+1.43 pp` across all arms—including `768-D full_carry_learned` (`+1.43 pp`, `10/1/1`, 95% CI `[+0.72, +2.08] pp`, sign-test `p = 0.0117`). Our registered primary contrast (**`hybrid` vs FIT-locked `coda_readout`**, `d = 8`) yields **`+0.33 pp`** (`6/3/3`, 95% CI `[-0.26, +0.91] pp`, sign-test `p = 0.5078`, Holm `p = 1.0`) with clean 5-blank gross corruption **`0.72 pp <= 5.0 pp`**. Pinned EvalMath strict preflight honestly returns **`PILOT_EFFECT_BELOW_FLOOR`** (exit `2`, `confirmation_authorized = false`). The problem is no longer "can a 1% edit fix the recurrent trajectory?"—it can, by `+18.4 pp`—nor "does an 8-D observer lack distinguishing bits?"—rather, an unstructured global MLP regressing `64` per-cell repair coefficients from `n = 128` board demonstrations cannot generalize the combinatorial cell-to-cell repair map.
4. **Exact finite communication bounds & Helly-$k$ BPD interaction geometry are proven cleanly in finite domains.** Exhaustive enumeration of all `512` `3×3` binary safe-action matrices (`2,560` partitions, `29,184` policies) verifies both exact ($\delta = 0$) and approximate ($\delta$-failure) minimum-cover bounds $b_{\min}(\delta) = \lceil \log_2 N_{\mathrm{cover}}(\delta) \rceil$. Regular-simplex Helly-$k$ constructions ($k \in \{2,3,4,5\}$) prove that pure $k$-way BPD Möbius interaction (`-1`, with all lower-order residuals identically `0`) governs exact action-cover incompatibility.
5. **DQC-LOOP-01 FRC raw-accuracy gains were a prevalence artifact; localized TinyLoRA preserves both accuracy and action-cover complexity.** Reanalyzing ordinary supervised updates `k = 0..4` exposes that raw failure-classifier accuracy rising from `62.9% -> 83.7%` was entirely driven by failure prevalence jumping from `55.6% -> 84.4%`: balanced accuracy stays near chance (`0.494–0.514`), specificity collapses to `0.000` at `k = 3, 4`, and Brier skill against a FIT-calibrated constant prevalence baseline is negative (`-0.021` to `-0.169`). Coefficient-only recalibration (`0–10 ms`) matches full observer refitting (`~2,600 ms`, `~300×` faster). Replacing full-model updates at `k = 1` with **localized rank-4 TinyLoRA** on `core.inj_proj.weight` preserves `clean5` (`84.51%` vs `61.59%`), `disturbed` (`37.76%` vs `18.23%`), and **identically preserves `local64` exact action-cover complexity (`N_cover = 8.83, b_min = 3.50` bits, `U = 47.79%`, `+10.03 pp`)**.
6. **Exploratory evaluator-aware recurrent training stabilizes deep transient expansion (`5×–7.3×` lower $\sigma_{\max}(K_{32})$) and improves OOD 8-blank reasoning by `+7.0–7.2 pp`.** Across 4 fresh roots, both `isotropic_jacobian_reg` and `hidden_fiber_coda_null_reg` ($\lambda = 0.02$) curb explosive $T = 1..32$ JVP growth (`20.31 -> 2.79` and `4.05`), boost harder 8-blank generalization (`43.95% -> 50.98%` and `51.17%`), cut Coda-null hidden-fiber leakage by `30–43%`, and raise `local64` attainable recovery (`54.30% -> 61.52%` and `59.57%`) at `<1.4 pp` cost on `clean5@T8`.

---

## Epistemic Evidence Tiers & Custody Matrix

Every claim in this report is strictly separated into one of five epistemic tiers. No retrospective exposed measurement is promoted to fresh developmental status, and no finite combinatorial witness is overstated as a continuous dynamical theorem.

| Tier | Classification | Scope / Dataset | Artifact Receipt(s) | Confirmation / Sealing |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | **Exact Finite Enumeration** (`native_scored = 0`) | 512 `3×3` matrices, 2,560 partitions, 29,184 policies, Helly-$k$ ($k=2..5$) simplex BPD Möbius witnesses, synthetic $T/m/b$ dynamical scaling | [`finite_receipt.json`](finite_receipt.json), [`continuous_receipt.json`](continuous_receipt.json), [`results/section5_action_cover_math.json`](results/section5_action_cover_math.json) | Mathematical witness only |
| **Tier 2** | **Retrospective Exposed Calibration** | 6 saved DQC-LOOP-01 DEV checkpoints (`dev_root_00..05.pt`, `weights_only=True` SHA-verified) | [`results/dqc02_discrete_exposed.json`](results/dqc02_discrete_exposed.json), [`results/dqc02_continuous_exposed.json`](results/dqc02_continuous_exposed.json), [`results/section23_exposed_calibration.json`](results/section23_exposed_calibration.json), [`results/section6_frc_prevalence_and_cover.json`](results/section6_frc_prevalence_and_cover.json) | Exposed only; `confirmation_authorized = false` |
| **Tier 3** | **Fresh Prospective Developmental Pilot (ITT)** | Fresh disjoint namespace `DQC-LOOP-02-fresh`: 12 FIT + 12 fresh DEV roots; locked prior to DEV scoring (`REGISTRATION_DQC02_FRESH.json`) | [`REGISTRATION_DQC02_FRESH.json`](REGISTRATION_DQC02_FRESH.json), [`results/fresh_fit_lock.json`](results/fresh_fit_lock.json), [`results/dqc02_fresh_cohort_receipt.json`](results/dqc02_fresh_cohort_receipt.json), [`results/evalmath_preflight_dqc02_12dev.json`](results/evalmath_preflight_dqc02_12dev.json) | `heldout_sealed = false`, `confirmation_authorized = false`, EvalMath `BLOCKED` |
| **Tier 4** | **Exploratory Training Lane** | Fresh disjoint namespace `DQC-LOOP-02-eval-train`: 4 fresh roots × 3 training variants (`ordinary`, `isotropic_jacobian`, `hidden_fiber_coda_null`) | [`results/section7_evaluator_aware_training.json`](results/section7_evaluator_aware_training.json) | Exploratory; sampled JVP norms only |
| **Tier 5** | **Open Theoretical Conjectures & Next Design** | Continuous infinite-domain action-cover rates, operator-norm dynamical guarantees, `DQC-LOOP-03` structured equivariant controller design | Section 8 of this report | Unproven / prospective |

**Prepared Source Immutability:** All ten prepared repository files (`THEORY.md`, `PROTOCOL.md`, `CONTINUOUS_PREP.md`, `audit_discrete.py`, `continuous.py`, `run_continuous_exposed.py`, `test_continuous.py`, `finite_fibers.mjs`, `finite_receipt.json`, `continuous_receipt.json`) were left completely unmodified and retain their exact starting-commit SHA-256 digests (indexed in [`BUNDLE_MANIFEST.json`](BUNDLE_MANIFEST.json)).

---

## 1. Replay of Prepared Instruments & Parity Custody (Tier 1 & Tier 2)

1. **Synthetic Continuous Fixture (`test_continuous.py`):** Passed verbatim on Neon (`Torch 2.10.0+cu128`, CPU-first): `8/8` synthetic continuous recoveries using `18` forwards and `16` backwards per case, exact `1%` sphere projection and zero/NaN fail-closed rejection, and exact prevalence-metric verification (`0.75` raw accuracy = `0.50` balanced accuracy when `sensitivity = 1.0, specificity = 0.0`). Because `node` is not installed in Neon's shell `PATH`, the exact 512-matrix enumeration in `finite_fibers.mjs` was replayed verbatim in Python inside `action_cover_math.py` with `0` discrepancies against `finite_receipt.json`.
2. **Checkpoint Custody & Split Parity (`audit_discrete.py`):** All six saved DQC-LOOP-01 DEV checkpoints loaded under `torch.load(..., weights_only=True)` with exact SHA-256 match against the parent DQC-LOOP-01 receipt (`de71de47fce30a1c631cc4ab4f94373d467c0f865f3e847a15998724eabff183`). All `6/6` roots passed exact baseline accuracy parity (`baseline_parity = true`, disturbed baseline `44.40%`, clean 5-blank baseline `88.41%`) and exact historical policy parity across all five DQC-LOOP-01 arms, with FP32 dose delivery error `<= 6.20e-7` across all enumerated menus and `0.00/128` forced nonzero corruptions.

---

## 2. Resolving Actuator Expressivity (Tier 2 Exposed Calibration)

We evaluated three finite menus (`original16`, `global64`, `local64`) alongside continuous sphere-projected actuators (`local`, `global`, `random_local`, `random_global`) matched in independent coefficient count ($m \in \{16, 32, 64\}$), exact `1%` FP32 state-norm dose (`max_dose_err <= 4.77e-7`), and projected-gradient search budget (`18` forwards / `16` backwards per board). Continuous search yields an empirical **lower bound** $U_{\mathrm{search}} \le U$ on true continuous attainable success.

| Actuator Family | Mode | Coeffs / Menu Size | FIT Gain vs No-Op | Query Attainable $U$ / $U_{\mathrm{search}}$ | Query Gain vs No-Op | Query Corruptions (/128) | Exact Cover $N_{\mathrm{cover}}$ (Mean [Roots]) | Exact $b_{\min}$ (bits) | $\delta=5\%$ Cover |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `original16` | Discrete | 16 actions | `+9.38 pp` | `49.74%` | `+5.34 pp` | `0.00` | `3.67` `[3,5,2,3,5,4]` (6/6 cert) | `1–3` | `1.17` |
| `global64` | Discrete | 64 actions | `+9.51 pp` | `50.13%` | `+5.73 pp` | `0.00` | `3.33` `[3,4,2,3,5,3]` (6/6 cert) | `1–3` | `1.17` |
| **`local64`** | **Discrete** | **64 token-local** | **`+10.29 pp`** | **`54.95%`** | **`+10.55 pp`** | **`0.00`** | **`8.83` `[9,14,4,6,9,11]` (6/6 cert)** | **`2–4`** | **`4.00`** |
| `random_local` | Continuous | `m = 32` | `+4.17 pp` | `49.48%` | `+5.08 pp` | `0.00` | — | — | — |
| `random_global` | Continuous | `m = 32` | `+5.21 pp` | `49.87%` | `+5.47 pp` | `0.00` | — | — | — |
| `local` (`r_cell=1`) | Continuous | `m = 16` | `+10.29 pp` | `53.91%` | `+9.51 pp` | `0.00` | — | — | — |
| `global` | Continuous | `m = 16` | `+15.23 pp` | `54.17%` | `+9.77 pp` | `0.00` | — | — | — |
| `global` | Continuous | `m = 32` | `+19.53 pp` | `58.46%` | `+14.06 pp` | `0.00` | — | — | — |
| `local` (`r_cell=2`) | Continuous | `m = 32` | `+15.49 pp` | `58.98%` | `+14.58 pp` | `0.00` | — | — | — |
| `global` | Continuous | `m = 64` | `+21.35 pp` | `61.33%` | `+16.93 pp` | `0.00` | — | — | — |
| **`local` (`r_cell=4`)** | **Continuous** | **`m = 64`** | **`+18.62 pp`** | **`63.15%`** | **`+18.75 pp`** | **`0.00`** | — | — | — |

**Key Insight:** Expanding from global directions to **token-factored (cell-local) directions** is the decisive structural mechanism. Simply quadrupling global directions (`original16 -> global64`) adds only `+0.39 pp` (`5.34 -> 5.73 pp`). Factoring the same 64 directions across the 16 Sudoku cells (`local64`) **doubles** discrete attainable recovery (`+10.55 pp`) and increases safe-action-cover complexity `2.65×` (`N_cover = 8.83`). In continuous space, `local` scales smoothly with write rank (`+9.51 -> +14.71 -> +18.75 pp` at `m = 16, 32, 64`), outperforms rank-matched `global` on unseen query boards (`+18.75` vs `+16.93 pp`) with **zero FIT-to-Query overfitting gap**, and beats rank-matched random bases by `~3×`.

![Actuator Expressivity and Three-Term Failure Decomposition](plots/actuator_expressivity_and_decomposition.svg)

---

## 3. Action-Sufficient Representations & Three-Term Decomposition (Tier 2 Exposed Calibration)

On the six exposed roots, we decomposed failure into actuation deficit (`1 - U`), quantized observation ambiguity (`U - U_phi`), and learned policy regret (`U_phi - P`), comparing standard observers (`coda_readout`, `coda_history`, `pca_carry`, `bpd_carry`, `hybrid`, `random_carry`) against:
- **`action_sufficient_d8`**: orthonormal `768 -> 8` projection trained via a margin-contrastive loss separating carry states whose FIT-searched continuous repair actions are incompatible (negative cosine similarity) while pulling compatible pairs together;
- **`obs_regression_d8`**: matched-capacity orthonormal `768 -> 8` projection trained purely via ordinary observational regression (predicting final cross-entropy and failure indicator, blind to action compatibility).

| Observer (`d = 8` unless noted) | `local64` Obs Regret $U-U_\phi$ (`b=1` bit/coord, 8 bits) | `local64` Obs Regret (`b=2`, 16 bits) | `local64` Obs Regret (`b=4`, 32 bits) | Exposed `local32` Ridge Gain (`run_continuous_exposed`) | Exposed `local64` E2E MLP Gain (Clean5 Corr) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `coda_readout` | `0.391 pp` (74.5 grps) | `0.130 pp` | `0.000 pp` | `+0.91 pp` (`0.26 pp`) | `-0.13 pp` (`1.04 pp`) |
| `coda_history` (`1` buf, `2` ports) | `1.302 pp` (53.8 grps) | `0.391 pp` | `0.000 pp` | `+0.26 pp` (`0.78 pp`) | `-0.52 pp` (`0.78 pp`) |
| `pca_carry` | `0.521 pp` (74.5 grps) | `0.130 pp` | `0.000 pp` | `+1.04 pp` (`0.26 pp`) | `+0.13 pp` (`0.78 pp`) |
| `bpd_carry` | `0.651 pp` (81.0 grps) | `0.000 pp` | `0.000 pp` | `+0.65 pp` (`0.52 pp`) | **`+1.04 pp` (`0.52 pp`)** |
| `hybrid` (`4 PCA + 4 BPD`) | `0.781 pp` (73.0 grps) | `0.130 pp` | `0.000 pp` | `+0.65 pp` (`0.52 pp`) | `+0.00 pp` (`0.39 pp`) |
| **`action_sufficient_d8`** | **`0.651 pp` (78.3 grps)** | `0.130 pp` | `0.000 pp` | — | **`+1.04 pp` (`0.52 pp`)** |
| `obs_regression_d8` (control) | `1.172 pp` (67.3 grps) | `0.000 pp` | `0.000 pp` | — | `+0.39 pp` (`0.78 pp`) |
| `random_carry` | `0.911 pp` (79.8 grps) | `0.000 pp` | `0.000 pp` | `+0.65 pp` (`0.78 pp`) | `+0.26 pp` (`0.65 pp`) |
| `full_carry_learned` (`768-D`) | `0.000 pp` | `0.000 pp` | `0.000 pp` | `+1.43 pp` (`0.52 pp`) | `+0.65 pp` (`0.39 pp`) |

**Takeaway:** At extreme observation quantization (`8` total bits across 128 boards), `action_sufficient_d8` cuts quantized fiber regret nearly in half versus `obs_regression_d8` (`0.651 pp` vs `1.172 pp`) and leads the `local64` E2E MLP controller (`+1.04 pp` vs `+0.39 pp`). However, **observation ambiguity is `< 1.3 pp` even at 1 bit/coordinate and vanishes at 2–4 bits/coordinate**, whereas **deployed policy regret (`U_search - P`) is `~17–18 pp`** even when feeding the full `768-D` carry state to the controller!

---

## 4. Fresh Prospective Developmental Cohort (`12 FIT + 12 DEV`, Tier 3)

We locked [`REGISTRATION_DQC02_FRESH.json`](REGISTRATION_DQC02_FRESH.json) (`SHA-256: e0a6e662927b9392dc4e38901d742c473fad9f55c31be3554e61b970cc80b95d`) under the fresh namespace `DQC-LOOP-02-fresh`, programmatically asserted disjoint from `DQC-LOOP-01-new` and `DQC-LOOP-02-eval-train`.

### 4.1 Outer-FIT Selection & Pre-DEV Lock (`results/fresh_fit_lock.json`)
- **FIT Cohort:** 12 independently trained 8-pass recurrent Sudoku-4 networks (`11/12` met `>= 60%` clean 5-blank accuracy; all 12 retained under strict intention-to-treat).
- **Actuator Expressivity Gate (`>= +15 pp` required):**
  - `local` (`m = 64`): **`+21.81 pp` inner-FIT / `+20.83 pp` query** — **PASSES (`>= +15 pp`)**, locked as `local`.
  - `global` (`m = 64`): `+24.93 pp` FIT / `+20.31 pp` query (larger overfitting drop).
  - `random_local` (`m = 64`): `+8.27 pp` FIT / `+7.88 pp` query.
  - `random_global` (`m = 64`): `+8.92 pp` FIT / `+8.53 pp` query.
- **Strongest Coda Baseline Locked on FIT:** `coda_readout` (`47.14%`) slightly outperformed `coda_history` (`46.74%`), locking the primary developmental contrast as **`hybrid` vs `coda_readout`** at `d = 8`.

### 4.2 Fresh DEV Results (`12` Fresh DEV Roots, Strict ITT)
Across the 12 fresh DEV roots (`11/12` `>= 60%` clean5, mean `clean5 = 83.20%`, disturbed `T = 8` baseline `35.48%`, joint `T8 & T10` trajectory baseline `34.96%`; root `dev:r005` undertrained at `27.34%` clean5 and retained under ITT):
- **Offline Searched Continuous Lower Bounds (`0.00/128` corruptions across all arms):**
  - **`local` (`m = 64`, 12 roots):** `53.91%` (**`+18.42 pp`**, up to `+30.47 pp` on `dev:r008`).
  - `global` (`m = 64`, 6-root audit): `+12.76 pp` (`53.13%`).
  - `random_local` (`m = 64`, 6-root audit): `+5.99 pp`; `random_global`: `+5.60 pp`.
- **Fresh Discrete `local64` Cover Audit (6 DEV roots):** `U = 48.57%` (`+8.20 pp`), exact `N_cover = 6.67`, `b_min = 2.83` bits (`delta = 5%` cover `= 2.67`).

| Deployed Arm (Locked `local` `m=64` Actuator) | Read Dim $d$ | History Buffers | Read Ports | Write Coeffs $m$ | Mean DEV Exact Acc | Gain vs No-Op | Joint `T8&T10` Acc | Clean5 Gross Corr (Max) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `full_carry_learned` (wider bound, non-oracle) | `768` | `0` | `1` | `64` | `36.91%` | **`+1.43 pp`** | `36.13%` | `0.85 pp` (`2.34`) |
| `bpd_carry` | `8` | `0` | `1` | `64` | `36.59%` | `+1.11 pp` | `35.68%` | `0.78 pp` (`1.56`) |
| `action_sufficient_d8` | `8` | `0` | `1` | `64` | `36.52%` | `+1.04 pp` | `35.68%` | `0.72 pp` (`2.34`) |
| `coda_history` | `8` | **`1`** | **`2`** | `64` | `36.52%` | `+1.04 pp` | `35.81%` | `0.78 pp` (`2.34`) |
| **`hybrid` (`4 PCA + 4 BPD`, Primary)** | **`8`** | **`0`** | **`1`** | **`64`** | **`36.46%`** | **`+0.98 pp`** | **`35.68%`** | **`0.72 pp` (`2.34`)** |
| `pca_carry` | `8` | `0` | `1` | `64` | `36.26%` | `+0.78 pp` | `35.29%` | `0.85 pp` (`1.56`) |
| **`coda_readout` (FIT-Locked Primary Control)** | **`8`** | **`0`** | **`1`** | **`64`** | **`36.13%`** | **`+0.65 pp`** | **`35.29%`** | **`0.91 pp` (`1.56`)** |
| `obs_regression_d8` | `8` | `0` | `1` | `64` | `35.87%` | `+0.39 pp` | `34.83%` | `0.59 pp` (`1.56`) |
| `shuffled_observation` (sham) | `8` | `0` | `1` | `64` | `35.87%` | `+0.39 pp` | `35.35%` | `0.91 pp` (`2.34`) |
| `random_carry` | `8` | `0` | `1` | `64` | `35.81%` | `+0.33 pp` | `35.22%` | `0.72 pp` (`1.56`) |
| `fixed_best_action` (zero-read) | `0` | `0` | `1` | `64` | `35.61%` | `+0.13 pp` | `35.03%` | `0.46 pp` (`2.34`) |
| `random_action_sham` (zero-read) | `0` | `0` | `1` | `64` | `35.55%` | `+0.07 pp` | `35.03%` | `0.72 pp` (`2.34`) |
| `no_op_disturbed` | `0` | `0` | `0` | `0` | `35.48%` | `0.00 pp` | `34.96%` | `0.00 pp` (`0.00`) |

### 4.3 Registered Contrasts & Pinned EvalMath Strict Preflight

| Contrast (12 Independent Fresh DEV Roots) | Mean Effect | Root Std | 95% Root Bootstrap CI | Wins / Losses / Ties | Two-Sided Sign Test $p$ | Holm Adj $p$ (5-family) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Primary: `hybrid` vs `coda_readout`** | **`+0.33 pp`** | `1.08 pp` | `[-0.26, +0.91] pp` | `6 / 3 / 3` | `0.5078` | **`1.0000`** |
| Secondary: `hybrid` vs `pca_carry` | `+0.20 pp` | `1.21 pp` | `[-0.46, +0.85] pp` | `5 / 3 / 4` | `0.7266` | `1.0000` |
| Secondary: `hybrid` vs `bpd_carry` | `-0.13 pp` | `0.80 pp` | `[-0.59, +0.26] pp` | `3 / 3 / 6` | `1.0000` | `1.0000` |
| Secondary: `hybrid` vs `random_carry` | `+0.65 pp` | `1.79 pp` | `[-0.33, +1.63] pp` | `7 / 3 / 2` | `0.3438` | `1.0000` |
| Secondary: `hybrid` vs `shuffled_observation` | `+0.59 pp` | `1.25 pp` | `[-0.07, +1.30] pp` | `6 / 2 / 4` | `0.2891` | `1.0000` |
| Diagnostic: `action_sufficient_d8` vs `obs_regression_d8` | `+0.65 pp` | `1.88 pp` | `[-0.26, +1.76] pp` | `6 / 3 / 3` | `0.5078` | — |
| Diagnostic: `hybrid` vs `no_op_disturbed` | `+0.98 pp` | `1.11 pp` | `[+0.39, +1.56] pp` | `8 / 1 / 3` | `0.0391` | — |
| Diagnostic: `full_carry_learned` vs `no_op_disturbed` | `+1.43 pp` | `1.24 pp` | `[+0.72, +2.08] pp` | `10 / 1 / 1` | `0.0117` | — |

- **Pinned EvalMath Strict Preflight (`814bc8f4`, [`results/evalmath_preflight_dqc02_12dev.json`](results/evalmath_preflight_dqc02_12dev.json)):**
  - Exit code: **`2`** (`verdict = "PILOT_EFFECT_BELOW_FLOOR"`, `statistical_gate = "BLOCKED"`, `confirmation_authorized = false`).
  - `mean_pilot_effect = 0.003255` (`+0.33 pp`), `pilot_world_sigma = 0.010773`, `observed_worst_sham = 0.03125`, `mechanistic_variation_floor = 0.10` (`+10 pp`), `reasons = ["heldout_unsealed", "sham_quantile_uncalibrated", "pilot_effect_not_above_mechanistic_variation_floor"]`.
  - **Scientific Interpretation:** Both `hybrid` (`+0.98 pp`, `8/1/3`) and `full_carry_learned` (`+1.43 pp`, `10/1/1`) exhibit a consistent, low-corruption (`0.72–0.85 pp <= 5 pp`) positive repair signal above no-op, and `action_sufficient_d8` trends `+0.65 pp` above `obs_regression_d8`. Yet the primary contrast (`+0.33 pp`) sits far below the `+10 pp` mechanism floor because **controller regret (`~17 pp`) swamps observer differences (`< 1 pp`)** across all tested arms.

![Fresh Prospective 12-DEV Cohort Arms and Clean Corruption Cap](plots/fresh_cohort_12dev_arms.svg)

---

## 5. Exact Finite Action-Cover Mathematics & Helly-$k$ BPD Geometry (Tier 1)

Implemented and verified in [`action_cover_math.py`](action_cover_math.py) (`results/section5_action_cover_math.json`, `all_passed = true`, `native_scored = 0`):

1. **Exact & Approximate ($\delta$-Failure) Safe-Action-Cover Communication Bounds:** For any finite state set $\mathcal{X}$ with recoverable subset $\mathcal{X}_{\mathrm{rec}}$ and safe-action map $S(x) \subseteq \mathcal{A}$, let $N_{\mathrm{cover}}(\delta)$ be the minimum number of actions $A_1, \dots, A_N \subseteq \mathcal{A}$ whose union covers at least $(1 - \delta) |\mathcal{X}_{\mathrm{rec}}|$ recoverable states. Then every deterministic observer-policy pair achieving failure rate $\le \delta$ on $\mathcal{X}_{\mathrm{rec}}$ must transmit at least
   $$
   b_{\min}(\delta) \;=\; \lceil \log_2 N_{\mathrm{cover}}(\delta) \rceil \quad \text{bits.}
   $$
   Exhaustive enumeration across all `512` `3×3` binary safe-action matrices, `2,560` fiber partitions, and `29,184` deterministic policies verified both the exact ($\delta = 0$) and approximate ($\delta = 1/3$) theorems on `512/512` matrices, plus fail-closed rejection of outside-fiber policies.
2. **Higher-Order Helly-$k$ Action Conflicts & Exact BPD Möbius Interaction Geometry:** For each $k \in \{2, 3, 4, 5\}$, we construct $k$ recoverable states with safe-action sets $S_i = \{1,\dots,k\} \setminus \{i\}$ embedded on the vertices of the $(k-1)$-dimensional regular simplex in $\mathbb{R}^{k-1}$. Every proper subset $T \subsetneq \{1,\dots,k\}$ shares at least one common safe action ($I(T) = \mathbf{1}[\bigcap_{i\in T} S_i \ne \emptyset] = 1$), while the full intersection vanishes ($I(\{1,\dots,k\}) = 0$). Exact Möbius inversion confirms:
   - **All lower-order interaction residuals vanish identically (`0`)** for every subset of size $< k$;
   - **The unique $k$-way BPD interaction equals `-1`**, proving that pairwise/lower-order compatibility checks are completely blind to $k$-way Helly action conflicts;
   - Exact cover requires $N_{\mathrm{cover}}(0) = 2$ (`1` bit), whereas tolerating a single failure fraction $\delta = 1/k$ collapses the communication requirement to $N_{\mathrm{cover}}(1/k) = 1$ (`0` bits);
   - Exact separation between minimax deterministic success (`0.0`), expected single-action success (`(k-1)/k`), and uniform randomized minimax success (`(k-1)/k`).
3. **Synthetic Dynamical Cover Scaling ($T \in \{1,2,4,8\}$, $m \in \{1,2,4\}$, $b \in \{1,2,3,4\}$):** In a controlled 4-D nonnormal recurrent witness (`32` states), increasing recurrence depth $T$ shrinks fixed-dose attainability (`U`: `1.00 -> 0.375` at `m=4`), increasing write-subspace rank $m$ expands `U` (`0.125 -> 0.375` at `T=8`) while raising exact cover complexity (`N_cover`: `2 -> 4`, `b_min`: `1 -> 2` bits), and Coda quantization regret (`coda_2d` vs `full_4d`) vanishes monotonically from `b=1` (`12.5–25.0 pp`) to `b=3–4` (`0.0 pp`).

---

## 6. Prevalence-Aware FRC Audit & Safe-Action-Cover Stability (Tier 2)

Reanalyzing DQC-LOOP-01's `k = 0..4` supervised update trajectory on the six saved DEV checkpoints (`frc_prevalence_and_cover_audit.py`, [`results/section6_frc_prevalence_and_cover.json`](results/section6_frc_prevalence_and_cover.json)) reveals three decisive results:

| Update Regime | Whole-Model Drift | `clean5` Acc | `dist` Acc | Failure Prev | Stale `k=0` Hybrid (Acc / Bal / BSS / MAE) | Coef-Only `n=128` (`ms`, Acc / Bal / MAE) | Full Refit `n=128` (`ms`, Acc / Sens / Spec / Bal / BSS) | `local64` Exact $U$ (`+pp`) | `local64` Exact $N_{\mathrm{cover}}$ ($b_{\min}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ordinary `k = 0` | `0.00%` | `88.41%` | `44.40%` | `55.60%` | `0.629 / 0.514 / -0.021 / 0.308` | `0.0 ms`: `0.629 / 0.514 / 0.308` | `2656 ms`: `0.629 / 0.521 / 0.507 / 0.514 / -0.021` | `54.95%` (`+10.55`) | **`8.83` (`3.50`)** |
| Ordinary `k = 1` | `3.75%` | `61.59%` | `18.23%` | `81.77%` | `0.574 / 0.520 / -0.075 / 0.422` | `2.5 ms`: `0.794 / 0.498 / 0.422` | `2651 ms`: `0.803 / 0.965 / 0.047 / 0.506 / -0.077` | `24.87%` (`+6.64`) | `6.50` (`3.00`) |
| Ordinary `k = 2` | `5.04%` | `61.33%` | `19.79%` | `80.21%` | `0.559 / 0.508 / -0.079 / 0.381` | `0.0 ms`: `0.792 / 0.503 / 0.415` | `2586 ms`: `0.790 / 0.975 / 0.024 / 0.499 / -0.039` | `26.95%` (`+7.16`) | `6.67` (`2.83`) |
| Ordinary `k = 3` | `6.11%` | `61.85%` | `15.62%` | `84.38%` | `0.536 / 0.490 / -0.076 / 0.426` | `2.5 ms`: `0.844 / 0.500 / 0.405` | `2604 ms`: `0.837 / 0.992 / 0.000 / 0.496 / -0.054` | — | — |
| Ordinary `k = 4` | `6.92%` | `64.58%` | `21.09%` | `78.91%` | `0.582 / 0.500 / -0.072 / 0.343` | `10.3 ms`: `0.781 / 0.495 / 0.342` | `2485 ms`: `0.780 / 0.987 / 0.000 / 0.494 / -0.045` | `26.82%` (`+5.73`) | `6.17` (`2.67`) |
| **TinyLoRA `k = 1`** (`core.inj_proj`, `r=4`) | **`1.13%`** (`6.31%` layer) | **`84.51%`** | **`37.76%`** | **`62.24%`** | **`0.626 / 0.514 / -0.054 / 0.334`** | — | — | **`47.79%` (`+10.03`)** | **`8.83` (`3.50`)** |

1. **The Raw-Accuracy Prevalence Illusion:** At `k = 3`, `full_refit_n128` raw accuracy looks high (`83.7%`), yet `sensitivity = 0.992`, `specificity = 0.000`, `balanced_accuracy = 0.496`, and Brier skill against a FIT-calibrated constant-prevalence baseline is `-0.054`! The apparent accuracy jump from `k = 0` (`62.9%`) to `k = 3` (`83.7%`) is 100% majority-class collapse following the drop in disturbed task accuracy (`44.4% -> 15.6%`).
2. **Coefficient-Only Recalibration vs Full Refit:** Re-estimating only the linear classifier/regression coefficients on the frozen `k = 0` basis (`0–10 ms`) matches full basis refitting (`~2,500–2,650 ms`, **`~300×` faster**) on balanced accuracy and CE MAE at every `k = 1..4`.
3. **Localized Rank-4 TinyLoRA Preserves Action-Cover Geometry:** Restricting the `k = 1` weight update to a rank-4 update on `core.inj_proj.weight` (`1.13%` whole-model drift) retains **`+22.9 pp` higher `clean5` accuracy** (`84.51%` vs `61.59%`), **`+19.5 pp` higher disturbed accuracy** (`37.76%` vs `18.23%`), lower stale CE MAE (`0.334` vs `0.422`), and **identically preserves `local64` safe-action-cover complexity (`N_cover = 8.83`, `b_min = 3.50` bits, `+10.03 pp` repair headroom)**, whereas ordinary full-model updates slash `U` in half (`54.95% -> 24.87%`) and reduce `N_cover` (`8.83 -> 6.50`) only because previously repairable boards become unrecoverable.

![Prevalence-Aware FRC Audit and Safe-Action-Cover Stability](plots/frc_prevalence_and_cover_maintenance.svg)

---

## 7. Evaluator-Aware Recurrent Training (Tier 4 Exploratory Lane)

On `4` fresh independent roots under `DQC-LOOP-02-eval-train` (`evaluator_aware_training.py`, [`results/section7_evaluator_aware_training.json`](results/section7_evaluator_aware_training.json)), we compared matched-budget training (`95` epochs, `~87–94 s/root` on 2 CPU threads) of:
1. `ordinary_supervision`: standard cross-entropy supervision;
2. `isotropic_jacobian_reg` ($\lambda = 0.02$): penalizes isotropic finite-difference sensitivity of the recurrent core step $\Delta h_{\text{step}}$ across random unit directions;
3. `hidden_fiber_coda_null_reg` ($\lambda = 0.02$): projects random perturbations onto the **Coda readout nullspace** (directions invisible to a single-step Coda observer) and penalizes their amplification through the recurrent core into future Coda logits.

| Training Variant (`n = 4` Fresh Roots) | Train Time | `clean5@T8` | `clean5@T32` | **`shift8@T8` (OOD)** | `dist@T8` | Sampled JVP $\sigma_{\max}(K_T)$ (`T = 1, 2, 4, 8, 16, 32`) | Coda-Null Leak (`t2 -> t8`, Amp) | `local64` $U$ / $N_{\mathrm{cover}}$ ($b_{\min}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| `ordinary_supervision` | `86.5 s` | `92.97%` | `94.34%` | `43.95%` | `40.43%` | `0.84, 1.38, 2.71, 5.94, 9.06, 20.31` | `0.00155 -> 0.04796` (`30.9×`) | `54.30%` / `10.00` (`3.75`) |
| **`isotropic_jacobian_reg`** | `94.3 s` | `92.19%` | `90.43%` | **`50.98%`** (`+7.03`) | **`48.24%`** | **`0.86, 1.40, 2.73, 2.54, 5.00, 2.79`** | **`0.00160 -> 0.02739` (`16.9×`)** | **`61.52%`** / `11.75` (`4.00`) |
| **`hidden_fiber_coda_null_reg`** | `93.4 s` | `91.60%` | `89.65%` | **`51.17%`** (`+7.23`) | `46.88%` | **`0.87, 1.38, 2.95, 4.02, 5.79, 4.05`** | `0.00156 -> 0.03343` (`21.0×`) | `59.57%` / **`9.75` (`3.75`)** |

**Balanced Interpretation:** Both regularizers dramatically tame recurrent expansion (`5.0×` to `7.3×` lower sampled $\sigma_{\max}(K_{32})$), qualitatively reproducing the bounded transient behavior observed in `gaoxin492` while **improving harder 8-blank OOD reasoning by `+7.0–7.2 pp`** and disturbed robustness by `+6.5–7.8 pp` at `<1.4 pp` cost on `clean5@T8`. Notably, `isotropic_jacobian_reg` achieves stronger uniform contraction (`jvp_T32 = 2.79`, `leak_t8 = 0.0274`, `U = 61.5%`), whereas `hidden_fiber_coda_null_reg` achieves the highest `shift8@T8` (`51.17%`), higher effective JVP rank at `T=16, 32` (`2.54, 2.35`), and slightly lower `local64` action-cover complexity (`N_cover = 9.75` vs `11.75`). Because `n = 4` roots and sampled JVP spectra are not full worst-case operator norms, this remains an **exploratory Tier 4 signal** warranting dedicated fresh scaling.

![Evaluator-Aware Recurrent Training Dynamics](plots/evaluator_aware_training_dynamics.svg)

---

## 8. Conjectures, Limitations & Implications for `DQC-LOOP-03` (Tier 5)

1. **Finite vs Continuous Boundary:** Exact safe-action-cover theorems in Section 5 hold for finite domains and discrete menus. Extending $b_{\min}(\delta)$ to continuous write balls $B_\rho(0) \subset \mathbb{R}^m$ requires $\epsilon$-net / covering-number formulations over safe-action sets $S(x) \subset S^{m-1}$ coupled with Lipschitz moduli of the evaluator $v(C^{T-t}(\cdot))$; we keep this continuous generalization explicitly marked as an open theoretical conjecture.
2. **Why Controller Regret Dominates (`~17 pp` Gap) & Concrete Next Hypothesis (`DQC-LOOP-03`):**
   - DQC-LOOP-02 proved that a `1%` token-factored edit (`local64`, `4` coefficients per Sudoku cell) genuinely recovers `+18.4–20.8 pp` of disturbed failures with zero corruptions—yet a global MLP predicting a flat 64-D vector from an 8-D (or even 768-D) global summary recovers only `+1.0–1.4 pp`.
   - **Mechanistic Cause:** Sudoku repair is **token-equivariant and locally sparse**—which cells must be nudged depends on which specific cells currently hold conflicting beliefs. Regressing 64 cell-indexed coordinates from `n = 128` global examples via an unstructured dense head suffers severe sample-complexity mismatch and averages conflicting cell-specific signs into near-zero predictions.
   - **Next Experiment (`DQC-LOOP-03`):** Replace flat global coefficient regression with (i) a **cell-shared / token-factored policy head** $c_i = \pi_\theta(\phi(h_i), \bar{\phi}(h))$ predicting each cell's 4 local write coefficients from its own compressed token observation + global context, trained **end-to-end directly on differentiable task loss** (amortizing the offline projected-gradient search rather than imitating noisy per-board hindsight vectors), while comparing `hybrid` vs `coda_readout` under strictly matched per-token observation budgets (`d_tok = 1` or `2`).

---

## 9. Hardware, Thermal & Resource Telemetry

All native workloads executed strictly **CPU-first with 2 host threads** on the Neon RTX 3050 workstation (`8,723` total hardware telemetry samples across 6 native runs, hard temperature cap `82.0°C`, free host RAM floor `2.0 GiB`). Because Neon's laptop chassis shares CPU/GPU heatpipes (historically unstable near `87°C` under combined load), CPU-first execution maintained complete thermal stability with zero cooldown halts and zero GPU contention.

| Native Execution Run | Receipt / Telemetry Log | Samples | Max Temp (`<=82°C`) | Peak RSS | Min Free Host RAM (`>=2 GiB`) | Max VRAM Used | Cooldowns |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Exposed Discrete Audit (`6` roots) | `results/dqc02_discrete_exposed.telemetry.jsonl` | `1,734` | `75.0°C` | `0.648 GB` | `12.610 GiB` | `0 MiB` | `0` |
| 2. Exposed Continuous Replay (`6` roots) | `results/dqc02_continuous_exposed.telemetry.jsonl` | `1,104` | `78.0°C` | `0.628 GB` | `12.670 GiB` | `0 MiB` | `0` |
| 3. Write-Rank & Observer Study (`6` roots) | `results/section23_exposed_calibration.telemetry.jsonl` | `1,016` | `79.0°C` | `0.668 GB` | `12.526 GiB` | `9 MiB` | `0` |
| 4. Fresh Prospective Cohort (`12 FIT + 12 DEV`) | `results/dqc02_fresh_cohort_telemetry.jsonl` | `1,657` | `80.0°C` | `0.723 GB` | `12.604 GiB` | `0 MiB` | `0` |
| 5. FRC Prevalence & Cover Audit (`6` roots) | `results/section6_frc_prevalence_and_cover.telemetry.jsonl` | `2,431` | `79.0°C` | `0.712 GB` | `12.456 GiB` | `9 MiB` | `0` |
| 6. Evaluator-Aware Training (`4` roots × 3) | `results/section7_evaluator_aware_training.telemetry.jsonl` | `781` | `79.0°C` | `0.735 GB` | `12.586 GiB` | `0 MiB` | `0` |

---

## 10. Reproducible Verification & Replay Commands

All modules compile cleanly (`py_compile`), all `6/6` automated tests in [`test_dqc_loop02.py`](test_dqc_loop02.py) pass, and `test_continuous.py` passes verbatim:

```powershell
# 1. Prepared continuous fixture + comprehensive 6-test DQC-LOOP-02 verification suite
python research/bpd_foundations/dqc_loop02/test_continuous.py
python -m unittest -v research.bpd_foundations.dqc_loop02.test_dqc_loop02

# 2. Section 5 exact finite enumeration & Helly-k BPD interaction math (zero native data)
python -m research.bpd_foundations.dqc_loop02.action_cover_math --out research/bpd_foundations/dqc_loop02/results/section5_action_cover_math.json

# 3. Regenerate all 4 vector SVG figures from verified JSON receipts
python -m research.bpd_foundations.dqc_loop02.generate_plots_dqc02 --results-dir research/bpd_foundations/dqc_loop02/results --plots-dir research/bpd_foundations/dqc_loop02/plots
```
