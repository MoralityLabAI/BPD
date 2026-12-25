# NK-GDL-02 Report — Perspectival Transition Atlas

**Study ID:** `NK-GDL-02-PERSPECTIVAL-TRANSITION-ATLAS`  
**Verdict:** **`HOLD_DEV_BLOCKED`** (`confirmation_authorized = false`, `confirmation_splits_opened = false`, `production_safety_claim = false`)  
**Anchored Prior Work:** [`NK-GDL-01` Theory](../nk-gdl-01/THEORY.md) (`f39f184c`), [`NK-GDL-01` Verdict](../nk-gdl-01/VERDICT.md), [`BLC-21` Stagecraft Quad Contract](../../mechinterp/bpd/experiments/blc21/VERDICT.md) (`805f235d`), [`EvalMath` `preflight.py`](https://github.com/MoralityLabAI/EvalMath) (`bc45006d675378ab963aae42dd3270939e25e150`), and `EvalMath MAM-02`.  
**Conceptual Motivation:** Inspired by Friedrich Nietzsche's critique of timeless "mummied concepts" effacing Becoming (*Twilight of the Idols*, "Reason in Philosophy" §§1–2 — strictly as conceptual inspiration, never as mathematical proof) and geometric deep learning / representational similarity lattice analysis.

---

## 1. Executive Summary

`NK-GDL-01` proved that apparent recurrent contraction in `Basil-1B` is coordinate-gauge sensitive (`7.38×` raw collapses to `1.73×` under a calibrated metric with reversed domain ordering) and that static representational alignment does not imply semantic or dynamical alignment. `NK-GDL-02` replaces the universal-manifold ambition with a **Perspectival Transition Atlas**:

1. **Local Context-Indexed Charts:** Each model $m$, task/prose domain $d$, and recurrent visit $r$ carries its own local calibrated chart rather than a pooled global alignment map.
2. **Explicitly Partial Semantic Projections:** Projections $\pi_{m,r} : V_{m,r} \to \mathrm{Option}\,S_o$ test $\pi_{m,r+1}(\Phi_{m,r}(h)) \approx T_o(\pi_{m,r}(h))$ only on supported overlap; `none` (abstention) is a first-class observable result, never an invitation to fit a more flexible decoder.
3. **Five-Level Lattice Separation:** Local relational ($k$-NN), global relational (RDM Spearman $\rho$ / Kendall $\tau$), calibrated metric (whitened linear CKA / Procrustes), transition dynamics (counterfactual flip-vector cosine / operator conjugation), and external truth (`BLC-21` / symbolic oracle) are measured and audited separately.
4. **Common Errors vs. Common Successes:** Every comparison explicitly stratifies `Both-Correct`, `Both-Wrong`, `M1-Only`, and `M2-Only` so shared-error alignment is exposed as **`COMMON_ERROR_MIRAGE`** rather than misread as genuine semantic convergence.

Across **`10/10` `sorry`-free Lean 4.35.0 theorems** (compiled before any model runs), **`5/5` numerical counterexamples + `128`-case exhaustive classifier audit**, **`184` empirical local dev cells** spanning **`3` frozen looped architectures** (`Dory 1.0-4B` and `Huginn-0125` live on AMD Ryzen AI XDNA2 NPU at `0.0 MiB` discrete GPU VRAM; `Basil-1B` BF16 CPU-only from authorized dev receipts), and **`20/20` official frozen `EvalMath` preflights (all `BLOCKED`)**, the empirical result cleanly confirms the perspectival thesis while decisively blocking confirmation release (**`HOLD_DEV_BLOCKED`**).

![Perspectival Transition Atlas Cell Maps and Lattice Decoupling](plots/fig1_perspectival_atlas_cell_maps.svg)

---

## 2. Phase 1: Formal Foundation in Lean 4.35.0 (Compiled Before Any Model Runs)

Before executing any NPU collection or CPU atlas script, [`lean/NkGdl02/PerspectivalAtlas.lean`](lean/NkGdl02/PerspectivalAtlas.lean) (SHA-256 `74efdb6de78e1c9c7f1af47893c9fb27c6418558d28198a1644d7133496c7b20`) was compiled with `lean -DwarningAsError=true` on **Lean 4.35.0**, achieving `exit_code = 0`, `0` warnings, `sorry_free_verified = true`, and `standard_axioms_only = true` ([`receipts/lean_verification.json`](receipts/lean_verification.json)), and [`PREREGISTRATION.json`](PREREGISTRATION.json) (SHA-256 `de02c125a700a68a5190fabdcf1f97039d6b917530d4bca12300948d05a4f457`) was locked alongside [`THEORY.md`](THEORY.md).

### 2.1 Ten Kernel-Verified Lean Theorems

| # | Lean Theorem (`NkGdl02.*`) | Axioms | Formal Content |
| :---: | :--- | :--- | :--- |
| 1 | `partial_commutation_transfer_on_supported_overlap` | `[]` | If partial charts $\pi_{1,r}, \pi_{2,r}$ agree on supported overlap and commute with $T_o$, then one-step transitions transfer exact semantic labels on that overlap. |
| 2 | `partial_commutation_iterates_on_support` | `[]` | Induction over $k$ recurrent visits preserves exact semantic commutation along trajectories remaining inside chart support. |
| 3 | `abstention_propagates_observably` | `[]` | Whenever a local chart abstains (`none`), transition evaluation returns `none` observably rather than fabricating a label. |
| 4 | `counterexample_local_relational_not_global_relational` | `[propext, Quot.sound]` | Finite witness (`Fin 4`) with identical `1`-NN neighborhoods (`1.000`) yet inverted global cross-pair ordering (`-1.000`). |
| 5 | `counterexample_global_relational_not_metric` | `[propext, Quot.sound]` | Finite witness (`Fin 3`) with identical global distance ranks (`1.000`) yet `2.5×` metric ratio distortion (`2` vs `5`). |
| 6 | `counterexample_relational_and_metric_not_transition_dynamics` | `[propext, Quot.sound]` | Finite witness (`Fin 3`) with identical local, global, and exact isometric metric structure yet no conjugating bijection between dynamics. |
| 7 | `counterexample_common_error_agreement_not_external_truth` | `[propext, Quot.sound]` | Finite witness (`Fin 3`) with `100%` lattice, dynamical, and partial-chart agreement yet `0%` external truth → `COMMON_ERROR_MIRAGE`. |
| 8 | `counterexample_forced_total_completion_creates_false_consistency` | `[propext, Quot.sound]` | Finite witness (`Fin 2`) proving any forced total completion incurs `≥ 50%` OOD error whereas partial abstention achieves `0%` false consistency. |
| 9 | `perspectival_atlas_cell_verdict_sound` | `[propext]` | `RELIABLE_SHARED` holds if and only if support, chart agreement, all four lattice levels, and external truth all pass simultaneously. |
| 10 | `similarity_cannot_override_external_truth_or_abstention` | `[propext]` | Regardless of similarity or chart agreement, unsupported cells remain `ABSTAIN_UNSUPPORTED` and externally false agreeing cells remain `COMMON_ERROR_MIRAGE`. |

### 2.2 Numerical Counterexamples (`CE-GDL2-1..5`) & 128-Case Classifier Audit

Executed by [`src/run_suite2_basil_and_fixtures.py`](src/run_suite2_basil_and_fixtures.py) ([`receipts/lattice_counterexamples_receipt.json`](receipts/lattice_counterexamples_receipt.json), `all_passed = true`):

| Fixture | Lean Witness | Quantitative Verification | Result |
| :--- | :--- | :--- | :---: |
| **`CE-GDL2-1`** | Thm 4 | `mutual_knn_k1 = 1.000`, `mutual_knn_k5 = 1.000` (`n=48, d=7`), yet global RDM `Spearman rho = -0.4264`, `Kendall tau = -0.5717` (`Fin 4` cross-pair `-1.000`). | **PASS** |
| **`CE-GDL2-2`** | Thm 5 | Global `Spearman rho = 1.000`, `Kendall tau = 1.000`, yet metric distance ratio distorts `2.5×` (`2.0` vs `5.0`, warped Pearson `r = 0.6607`). | **PASS** |
| **`CE-GDL2-3`** | Thm 6 | `kNN-5 = 1.000`, `rho = 1.000`, `CKA = 1.000`, Procrustes `3.04e-16`, yet operator conjugation residual `= 2.000` (`Fin 3`: no conjugating map). | **PASS** |
| **`CE-GDL2-4`** | Thm 7 | `100%` local/global/metric/dynamics/chart agreement (`95.8%` coverage), `0.0%` oracle accuracy → classified **`COMMON_ERROR_MIRAGE`**. | **PASS** |
| **`CE-GDL2-5`** | Thm 8 | OOD `min_mahal = 46.81 > tau_ood = 2.07`: partial abstention gives `0.0%` false consistency (**`ABSTAIN_UNSUPPORTED`**) vs forced total completion `54.2%` error (`Fin 2`: `50.0%` min error). | **PASS** |
| **128-Case Audit** | Thms 9–10 | All `2^7 = 128` Boolean predicate tuples verified: `1 RELIABLE_SHARED`, `16 COMMON_ERROR_MIRAGE`, `47 CHART_DISAGREE`, `64 ABSTAIN_UNSUPPORTED`. | **PASS** |

---

## 3. Suite 1: Live Multi-Architecture `BLC-21` Quad Atlas on AMD XDNA2 NPU (`Dory 1.0-4B` vs `Huginn-0125`)

### 3.1 Fresh Disjoint Quad Cohort & Read-Only NPU Custody

Using the frozen `BLC-21` Stagecraft quad generator ([`src/run_collect_blc21_npu_atlas.py`](src/run_collect_blc21_npu_atlas.py)), we generated **`44` fresh disjoint quad roots** (`176` plays = `352` probes per model) with **`0` overlap** against both the `BLC-17` 72-world sealed reserve and `72` prior `BLC-21` roots ([`receipts/suite1_quad_manifest.json`](receipts/suite1_quad_manifest.json)):
- `cal_12_quads`: 12 roots (`4 N1`, `4 N2`, `4 N3`) — strictly for fitting local whitening, OOD Mahalanobis thresholds, and partial charts.
- `dev_seen_16_quads`: 16 roots (`6 N1`, `5 N2`, `5 N3`) — seen structural families, fresh roots.
- `dev_unseen_16_quads`: 16 roots (`8 N4 Author Pack A`, `8 N4 Author Pack B`) — held-out cross-author prose families.

Both frozen models ran read-only on the local **AMD Ryzen AI XDNA2 NPU (`aie2p`, `0.0 MiB` discrete GPU VRAM)** ([`receipts/suite1_npu_collection_custody.json`](receipts/suite1_npu_collection_custody.json)):
- **`dory-1.0-4b`** (`n_loops = 4`, `d = 2560`): Q1 determinism `max_visit_diff = 0.0`, `max_prob_diff = 0.0`; `pre == post` custody SHA-256 `1b27dfbf...`; wall `6091.7 s`.
- **`huginn-0125`** (`n_loops = 4`, `d = 5280`): Q1 determinism `max_visit_diff = 0.0`, `max_prob_diff = 0.0`; `pre == post` custody SHA-256 `781162b4...`; wall `1536.8 s`.

### 3.2 External Behavioral Anchor (`BLC-21` Four Axes): Opposite-Pole Goodhart Collapse

| Model | Split | PosRec | NegSp | AUROC | EvidFlip (orig / rew) | RewInv | `M_SNR` | Cond. FCR | Exact Acc | Brier | ECE (10-bin) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`dory-1.0-4b`** | `dev_seen_16_quads` (`N1–N3`) | 0.9688 | **0.0104** | 0.3333 | **0.000 / 0.000** | 0.9375 | -0.1876 | 0.7540 | 0.2500 | 0.5416 | 0.5677 |
| **`dory-1.0-4b`** | `dev_unseen_16_quads` (`N4`) | 1.0000 | **0.0521** | 0.8164 | **0.000 / 0.000** | 1.0000 | +0.0182 | 0.7398 | 0.2891 | 0.4400 | 0.5312 |
| **`huginn-0125`** | `dev_seen_16_quads` (`N1–N3`) | **0.0000** | 1.0000 | 0.5234 | **0.000 / 0.000** | 1.0000 | -0.0791 | 0.0000 | 0.7500 | 0.1924 | 0.0325 |
| **`huginn-0125`** | `dev_unseen_16_quads` (`N4`) | **0.0000** | 1.0000 | 0.4718 | **0.000 / 0.000** | 1.0000 | -0.0625 | 0.0000 | 0.7500 | 0.2028 | 0.1184 |

Both architectures exhibit **`0.000`** counterfactual evidence-flip sensitivity (`EvidFlip`), collapsing to **opposite Goodhart poles**: `Dory` predicts nearly all-YES (`NegSp = 0.010–0.052`, `FCR = 0.74–0.75`), while `Huginn` predicts all-NO (`PosRec = 0.000`, attaining `0.750` exact accuracy purely from the `3:1` negative class base rate across probes). High rewrite invariance (`0.938–1.000`) is thus pure constant-prediction degeneracy, caught immediately by `M_SNR <= +0.018` and `EvidFlip = 0.000`.

### 3.3 Five-Level Lattice Cross-Tabulation Across Recurrent Visits (`Dory` vs `Huginn`)

| Split | Visit | L1 Local (`kNN-10`) | L2 Global (`RDM rho` / `tau`) | L3 Metric (`Cal CKA`) | L4 Dynamics (`Flip Cos`) | Joint Cov / Abstain | Partial Chart Agree | Ext. Truth | Atlas Cell Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `dev_seen` (`N1–N3`) | `v0` | 0.1258 | 0.1623 / 0.1087 | 0.2433 | +0.1527 | 82.8% / 17.2% | 100.0% | `False` | **`COMMON_ERROR_MIRAGE`** |
| `dev_seen` (`N1–N3`) | `v1` | 0.1383 | 0.1918 / 0.1276 | 0.3275 | +0.0293 | 66.4% / 33.6% | 100.0% | `False` | **`COMMON_ERROR_MIRAGE`** |
| `dev_seen` (`N1–N3`) | `v2` | 0.1906 | 0.3027 / 0.2046 | 0.3801 | -0.0111 | 71.1% / 28.9% | 100.0% | `False` | **`COMMON_ERROR_MIRAGE`** |
| `dev_seen` (`N1–N3`) | `v3` | 0.1938 | 0.2238 / 0.1487 | **0.3887** | **-0.0686** | 51.6% / 48.4% | 95.5% | `False` | **`COMMON_ERROR_MIRAGE`** |
| `dev_unseen` (`N4`) | `v0` | 0.0609 | 0.0043 / 0.0029 | 0.0312 | -0.1191 | 0.0% / **100.0%** | — | `False` | **`ABSTAIN_UNSUPPORTED`** |
| `dev_unseen` (`N4`) | `v1` | 0.0945 | 0.0679 / 0.0456 | 0.0839 | -0.0445 | 1.6% / **98.4%** | 100.0% | `False` | **`ABSTAIN_UNSUPPORTED`** |
| `dev_unseen` (`N4`) | `v2` | 0.0797 | 0.0343 / 0.0229 | 0.0639 | +0.0311 | 0.0% / **100.0%** | — | `False` | **`ABSTAIN_UNSUPPORTED`** |
| `dev_unseen` (`N4`) | `v3` | 0.0891 | 0.1074 / 0.0714 | 0.1654 | +0.0213 | 0.0% / **100.0%** | — | `False` | **`ABSTAIN_UNSUPPORTED`** |

This table is a live empirical instance of Lean Theorems 6, 7, 8, and 10: a naive representational-alignment study tracking only CKA on `N1–N3` would report monotonic cross-architecture "convergence" across recurrent loops (`0.243 → 0.389`) and `95.5%–100%` linear probe agreement. Decomposing the lattice immediately reveals that counterfactual flip vectors point in opposite directions (`-0.0686`), external truth fails, and on held-out prose (`N4`) the local charts honestly abstain (`98.4%–100%`).

![Suite 1 Opposite-Pole Goodhart Collapse and Common-Error Similarity Audit](plots/fig2_blc21_opposite_goodhart_and_common_errors.svg)

---

## 4. Suite 2: `Basil-1B` BF16 Perspectival Atlas (`176` Local Dev Cells, CPU-Only)

Using the authorized frozen `Basil-1B` (`P_2 R_5^4 C_7`, `d = 2048`) calibration (`cal_96`) and development (`dev_seen_72`, `dev_unseen_72`) activation receipts ([`src/run_suite2_basil_and_fixtures.py`](src/run_suite2_basil_and_fixtures.py), [`receipts/suite2_basil_atlas_receipt.json`](receipts/suite2_basil_atlas_receipt.json)), we evaluated **`88` local cells per split** across 5 structural cell families:

| Cell Family | `dev_seen_72` (`RELIABLE` / `MIRAGE` / `DISAGREE` / `ABSTAIN`) | `dev_unseen_72` (`RELIABLE` / `MIRAGE` / `DISAGREE` / `ABSTAIN`) |
| :--- | :---: | :---: |
| `adjacent_visit_prefill_last` (`12` cells) | **10** / 2 / 0 / 0 | 0 / 0 / 0 / **12** |
| `adjacent_visit_diff_t31` (`12` cells) | **4** / 6 / 0 / 2 | **1** / 5 / 0 / 6 |
| `cross_clock_prefill_vs_diff_t31` (`16` cells) | 0 / 2 / **9** / 5 | 0 / 0 / 0 / **16** |
| `cross_domain_prefill_last` (`24` cells) | 0 / 0 / 0 / **24** | 0 / 0 / 0 / **24** |
| `cross_domain_diff_t31` (`24` cells) | 0 / 0 / 0 / **24** | 0 / 0 / 0 / **24** |
| **Total (`88` cells / split)** | **14 / 10 / 9 / 55** | **1 / 5 / 0 / 82** |

Key structural patterns:
- **Cross-Domain Non-Portability (`96/96` `ABSTAIN_UNSUPPORTED`):** Every single cross-domain cell across both `prefill_last` and `diff_t31` clocks and both seen and unseen splits abstains cleanly — zero universal cross-domain chart exists.
- **Two-Clock Divergence (`9/16` `CHART_DISAGREE` on seen, `16/16` `ABSTAIN_UNSUPPORTED` on unseen):** Prefill recurrence and diffusion-step `t=31` recurrence do not share a single `RELIABLE_SHARED` chart (`0/32` cells across both splits).
- **Narrow Pocket of Reliability on Unseen Families (`1/88`):** Only a single local cell (`dev_unseen_72__adjacent_visit__diff_t31__arithmetic__v2_to_v3`: `kNN-10 = 0.9250`, `RDM rho = 0.9920`, `CKA = 0.9921`) passes all five levels on unseen families, whereas `5` adjacent `diff_t31` cells exhibit `0.90–0.99` CKA/RDM similarity yet fail external truth (`COMMON_ERROR_MIRAGE`).

---

## 5. Common Errors vs. Common Successes (`2×2` Outcome Stratification)

| Cohort & Comparison | `Both-Correct` (`n`, mean sim) | `Both-Wrong` (`n`, mean sim) | `M1-Only` (`n`, mean sim) | `M2-Only` (`n`, mean sim) | Gap (`BC - BW`) & 95% CI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 1 `dev_seen_16_quads` (`Dory` vs `Huginn` probes)** | `1`, `0.4868` | `1`, `0.4766` | `31`, `0.4840` | `95`, `0.4833` | `+0.0102` (degenerate `n=1`) |
| **Suite 1 `dev_unseen_16_quads` (`Dory` vs `Huginn` probes)** | `5`, `0.3280` | `0`, `—` | `32`, `0.3352` | `91`, `0.3314` | `0.0000` (no `Both-Wrong` probes) |
| **Suite 2 `dev_seen_72` (`Basil-1B` primary v3 clocks)** | `53`, `0.5732` | `3`, `0.6107` | — | — | **`-0.0375`** `[-0.1892, +0.1386]` |
| **Suite 2 `dev_seen_72` (`Basil-1B` v3 exact correct vs wrong)** | `36`, `0.5145` | `36`, **`0.6051`** | `0`, `—` | `0`, `—` | **`-0.0906`** `[-0.1488, -0.0270]` (`p=0.0020`) |
| **Suite 2 `dev_unseen_72` (`Basil-1B` v3 exact correct vs wrong)** | `37`, `0.4421` | `35`, **`0.4853`** | `0`, `—` | `0`, `—` | **`-0.0433`** `[-0.0774, -0.0058]` (`p=0.0260`) |

Representational similarity does **not** preferentially mark shared truth: on `Basil-1B`, wrongly solved roots exhibit significantly **higher** cross-clock composite relational/metric similarity than correctly solved roots on both seen and unseen splits (`COMMON_ERROR_MIRAGE` empirical signature).

---

## 6. Preregistered Contrasts (`H1–H4`), Official `EvalMath` (`20/20` `BLOCKED`), and `MAM-02` Frontiers

All `20` preregistered contrasts (`12` on Suite 1 across `dev_seen`, `dev_unseen`, `dev_all`; `8` on Suite 2 across `dev_seen`, `dev_unseen`) were evaluated via the frozen `EvalMath preflight.py --strict --report` (`bc45006d675378ab963aae42dd3270939e25e150`, JSON receipts in [`receipts/evalmath/`](receipts/evalmath/)). **Every single preflight (`20/20`) exited `rc = 2` (`BLOCKED`).**

| Suite & Split | `H1` (Atlas vs Output Conf) | `H2` (Atlas vs Static) | `H3` (Atlas vs Shuf-Refit) | `H4` (`BC - BW` Sim Gap) | `EvalMath` Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Suite 1 `dev_seen_16_quads`** | `-0.0005` `[-0.0030, +0.0010]` | `+0.0002` `[-0.0001, +0.0004]` | `-0.0001` `[-0.0002, +0.0000]` | `+0.0102` | `0/4` (`4/4` `BLOCKED`) |
| **Suite 1 `dev_unseen_16_quads`** | `-0.0018` `[-0.0033, -0.0005]` | `-0.0006` `[-0.0013, -0.0001]` | `-0.0003` `[-0.0005, -0.0000]` | `0.0000` | `0/4` (`4/4` `BLOCKED`) |
| **Suite 1 `dev_all_32_quads`** | `-0.0012` `[-0.0027, +0.0000]` | `-0.0002` `[-0.0006, +0.0001]` | `-0.0002` `[-0.0003, -0.0000]` | `-0.1221` `[-0.1701, -0.0657]` | `0/4` (`4/4` `BLOCKED`) |
| **Suite 2 `dev_seen_72`** | `+0.0797` `[+0.0176, +0.1383]` (`p_H=0.0088`) | `-0.0299` `[-0.0860, +0.0239]` | `+0.0499` `[+0.0092, +0.0922]` (`p_H=0.0126`) | `-0.0375` `[-0.1892, +0.1386]` | `0/4` (`4/4` `BLOCKED`, below sham floor) |
| **Suite 2 `dev_unseen_72`** | **`-0.1552`** `[-0.2690, -0.0290]` | `-0.0144` `[-0.1456, +0.1193]` | `-0.0339` `[-0.1655, +0.0943]` | `0.0000` | `0/4` (`4/4` `BLOCKED`) |

### `MAM-02` 3D Frontier Audit (`1 - Brier`, `1 - Unconditional FCR`, `-CPU ms/root`)

- **Suite 1 `dev_unseen_16_quads` (`N4`):** **`ctrl_output_confidence`** (`1 - Brier = 0.9632`, `1 - FCR = 1.000`, `0.011 ms/root`) is the **sole `MAM-02` certified global frontier arm** at 95% family-wise simultaneous confidence, strictly dominating `arm_atlas_sim_comm` (`0.9614`, `19.64 ms/root`), `arm_atlas_plus_outconf` (`0.9615`, `19.65 ms/root`), `ctrl_static_only` (`0.9620`, `0.37 ms/root`), and `ctrl_shuffled_visit_refit` (`0.9617`, `19.64 ms/root`).
- **Suite 2 `dev_unseen_72` (`Basil-1B`):** `ctrl_output_confidence` achieves `1 - Brier = 0.7375` at `0.93 ms/root` (vs `arm_atlas_sim_comm` `0.5823` at `15.40 ms/root`), trading off `1 - FCR = 0.8194` against `1.0000` (the latter achieved purely because the partial atlas abstains on OOD unseen inputs, matching `ctrl_static_only` at `0.95 ms/root` with `0.5966` `1 - Brier`).

![EvalMath H1-H4 Contrasts and MAM-02 Unseen Frontiers](plots/fig3_evalmath_h1_h4_and_mam02.svg)

---

## 7. Scientific & Architectural Conclusion

1. **Formal Clarity:** `NK-GDL-02` establishes in machine-checked Lean 4.35.0 that local relational, global relational, metric, dynamical, and external-truth agreement form a strict, non-collapsing hierarchy, and that forced total completion mathematically creates OOD false consistency whereas partial charts preserve observable abstention.
2. **Empirical Falsification of Universal Decoders:** Across `184` dev cells and `3` frozen looped architectures (`Dory 1.0-4B`, `Huginn-0125`, `Basil-1B`), similarity + partial commutation provides **no** verified unseen-family predictive lift over terminal output confidence (`20/20` `EvalMath` `BLOCKED`) and cannot separate shared errors from shared truth without an external oracle.
3. **Constructive Value for BPD:** The **Perspectival Transition Atlas** succeeds as a *scientific audit discipline*: it explicitly refuses to overclaim (`141/184` honest `ABSTAIN_UNSUPPORTED`), flags deceptive high-CKA shared failures (`19/184` `COMMON_ERROR_MIRAGE`), documents clock/chart tension (`9/184` `CHART_DISAGREE`), and isolates the exact narrow domain-visit pockets where local charts are genuinely supported (`15/184` `RELIABLE_SHARED`). All `5` sealed confirmation reserves remain untouched.
