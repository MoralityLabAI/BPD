# BLC-19 Verdict — Stagecraft: Compositional Narrative Extraction

**Verdict ID:** `CLV-19` (Claim-Local Verdict)  
**Foundation Pin:** `BLC-18 @ a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c`  
**Frozen BLC-18 Extractor SHA-256 (Unmodified):** verified in `receipts/qualification/blc19_qualification_receipt.json`  
**Unmodified EvalMath Preflight Blob:** `bc45006d675378ab963aae42dd3270939e25e150`  
**Sealed Reserve Governance:** BLC-17's `72`-world confirmation reserve (`blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) remains **strictly unopened** (`evaluated: false`, `0` overlaps across all `700` BLC-19 CPU worlds + `4` live NPU worlds).

---

## Executive Verdict

**BLC-19 succeeds in moving Stagecraft decisively beyond Sudoku and template-familiar extraction: discovering the latent CSP from compositional narrative discourse is now the primary reasoning bottleneck.**

1. **Revoking Privileged Template Familiarity Completely Breaks BLC-18's `100%` Winner (`frozen_blc18_evid_exact`):**
   - On `640` fresh unseen `L_unseen` worlds (`64` independent `10`-world roots), `frozen_blc18_evid_exact` collapses from `1.000` to **`0.000` verified (`1.000` abstention)**.
   - Even on familiar `L_seen` lexical syntax (`160`-play paired shift audit), introducing compositional discourse collapses `frozen_blc18_evid_exact` from `1.000` (`C0`) down to **`0.250` (`C1`), `0.250` (`C2`), `0.313` (`C3`), and `0.250` (`C4`)**.
2. **Removing Lexical `[Rumor]` Cues Eliminates Stage 2 Confidence Relaxation Completely (`+0.0000`):**
   - Unlike BLC-18 (`A2_noisy_rumor`), BLC-19's `C2_contradictory_testimony` and `C3_temporal_exception` contain **zero lexical hedging tags**.
   - Both `stateless_plus_exact_bounded - stateless_plus_exact` (`+0.0000`, `0/0/64` roots) and `stateless_plus_blc_bounded - stateless_plus_blc_hard` (`+0.0000`, `0/0/64` roots) yield **exact zero rescue**.
3. **All Three Compositional Discourse Primitives Provide Orthogonal, Statistically Verified Gains:**
   - **2-Hop Indirect Obligation Chaining (`C1`):** **`+60.2 pp`** on `C1` (`57/0/7` roots, $p < 10^{-15}$, **`dFC = -33.6 pp`**) and **`+45.3 pp`** on `C4` (`49/0/15`, **`dFC = -27.3 pp`**).
   - **Epistemic Witness Provenance (`C2`):** **`+6.25 pp`** on `C2` (`8/0/56` roots, $p = 0.00781$) and **`+5.47 pp`** on `C4` (`7/0/57`, $p = 0.0156$).
   - **Temporal Non-Monotonic Decree Revision (`C3`):** **`+6.25 pp`** on `C3` (`8/0/56` roots, $p = 0.00781$) and **`+3.91 pp`** on `C4` (`5/0/59`).
   - Combined (`comp_full_plus_exact` vs `stateless_plus_blc_bounded`): **`+30.8 pp`** (`0.997` vs `0.689`, `63/0/1` roots, $\Delta\mathrm{FC} = -6.7\text{ pp}$), clearing unmodified `EvalMath` (`mean = +0.3078 > upper_sham_quantile = 0.300`, `statistical_gate = READY_FOR_REVIEW`, `confirmation_authorized = false`).
4. **Live Zero-Shot 4B Neural Compositional Extraction (`Dory 1.0-4B` on AMD XDNA2 NPU, `0 MiB` GPU VRAM) Exposes Catastrophic YES-Bias & Deceptive End-to-End Scoring:**
   - Across `192` balanced compositional probes (`16` fresh `L_unseen` plays, `C0`–`C3`), frozen `Dory 1.0-4B` (`n_loops=2`) achieved **`0.979` recall (`94/96`)** yet only **`0.042` specificity (`4/96`)** and **`0.435` AUROC** — predicting `YES` on `96.9%` (`186/192`) of candidates!
   - Despite near-chance `0.435` AUROC, `dory_4b_npu_plus_exact` deceptively scored `0.688` (`11/16`) end-to-end verified (via over-constraining `UNSAT` plays), while confidence relaxation (`dory_4b_npu_plus_exact_bounded`) **dropped verification to `0.625` and tripled False Consistency (`0.063 -> 0.188`)** due to miscalibrated neural probabilities!
5. **Banked Scoped BLC Positive Confirmed Again Once Compositional Extraction Succeeds:**
   - `comp_full_plus_blc_bounded - comp_full_plus_eq_cost_rr`: **`+12.8 pp`** overall (`45/5/14` roots, $\Delta\mathrm{FC} = -8.1\text{ pp}$; **`+12.5 pp`** on `K=4`, `16/1/3`), while `comp_full_plus_exact` (`0.997` Ver, `0.002` FC, `3.97 ms` amort64) still dominates `comp_full_plus_blc_bounded` (`0.833`, `0.000`, `5.20 ms`) on end-to-end accuracy and speed.

---

## 1. 64-Root (`640`-World `L_unseen`) End-to-End Summary

(`DEV`-calibrated `eq_cost_restarts = 24`, `blc_restarts = 4`, `hard_conf_threshold = 0.70`, frozen Platt calibrators `refit_on_eval = false`.)

| Contestant | Verified [95% CI] | FC | Abstained | Platt ECE | Amort64 (ms) | `C0` | `C1` | `C2` | `C3` | `C4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `frozen_blc18_evid_exact` | `0.000 [0.000, 0.000]` | `0.000` | `1.000` | `0.012` | `0.87` | `0.000` | `0.000` | `0.000` | `0.000` | `0.000` |
| `stateless_plus_exact` | `0.761 [0.736, 0.786]` | `0.116` | `0.000` | `0.095` | `4.18` | `1.000` | `0.383` | `0.938` | `0.938` | `0.547` |
| `stateless_plus_exact_bounded` | `0.761 [0.736, 0.786]` | `0.116` | `0.000` | `0.095` | `6.14` | `1.000` | `0.383` | `0.938` | `0.938` | `0.547` |
| `stateless_plus_eq_cost_rr` | `0.589 [0.556, 0.620]` | `0.148` | `0.000` | `0.083` | `4.46` | — | — | — | — | — |
| `stateless_plus_blc_hard` | `0.689 [0.656, 0.722]` | `0.069` | `0.000` | `0.078` | `4.39` | — | — | — | — | — |
| `stateless_plus_blc_bounded` | `0.689 [0.656, 0.722]` | `0.069` | `0.000` | `0.078` | `4.98` | `0.820` | `0.477` | `0.773` | `0.797` | `0.578` |
| `comp_no_chaining_exact` | `0.786 [0.758, 0.813]` | `0.123` | `0.000` | `0.054` | `3.75` | `1.000` | `0.383` | `1.000` | `1.000` | `0.547` |
| `comp_no_epistemic_exact` | `0.973 [0.961, 0.986]` | `0.002` | `0.000` | `0.007` | `3.29` | `1.000` | `0.984` | `0.938` | `1.000` | `0.945` |
| `comp_no_temporal_exact` | `0.977 [0.964, 0.988]` | `0.002` | `0.000` | `0.012` | `3.65` | `1.000` | `0.984` | `1.000` | `0.938` | `0.961` |
| **`comp_full_plus_exact`** | **`0.997 [0.992, 1.000]`** | **`0.002`** | `0.000` | `0.016` | **`3.97`** | **`1.000`** | **`0.984`** | **`1.000`** | **`1.000`** | **`1.000`** |
| `comp_full_plus_eq_cost_rr` | `0.705 [0.672, 0.736]` | `0.081` | `0.000` | `0.166` | `4.64` | — | — | — | — | — |
| `comp_full_plus_blc_bounded` | `0.833 [0.805, 0.859]` | `0.000` | `0.000` | `0.105` | `5.20` | `0.820` | `0.828` | `0.828` | `0.836` | `0.852` |
| *`ORACLE_CTRL_exact` [UPPER-BOUND]* | *`1.000 [1.000, 1.000]`* | *`0.000`* | *`0.000`* | *`0.005`* | *`1.03`* | *`1.000`* | *`1.000`* | *`1.000`* | *`1.000`* | *`1.000`* |
| *`ORACLE_CTRL_blc` [UPPER-BOUND]* | *`0.833 [0.806, 0.859]`* | *`0.000`* | *`0.000`* | *`0.108`* | *`1.54`* | — | — | — | — | — |

*(Note: `comp_full_plus_exact` missed `2/128` `C1` plays due to finite `16`-codeword aliasing on dense `G=10, W=3` worlds — zero misses on `C0`, `C2`, `C3`, or `C4`!)*

---

## 2. Paired Linguistic-Familiarity Shift (`80` Matched CSPs $\times$ `{L_seen, L_unseen}` = `160` Plays)

| Contestant | Family | Abstention | `C0` | `C1` | `C2` | `C3` | `C4` |
|---|---|---:|---:|---:|---:|---:|---:|
| `frozen_blc18_evid_exact` | `L_seen` | `0.000` | `1.000` | `0.250` | `0.250` | `0.313` | `0.250` |
| `frozen_blc18_evid_exact` | `L_unseen` | **`1.000`** | **`0.000`** | **`0.000`** | **`0.000`** | **`0.000`** | **`0.000`** |
| `stateless_plus_exact` | `L_unseen` | `0.000` | `1.000` | `0.250` | `0.938` | `0.875` | `0.500` |
| **`comp_full_plus_exact`** | **`L_seen` & `L_unseen`** | `0.000` | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** | **`1.000`** |

---

## 3. Continuous-Root `EvalMath` Preflight (`bc45006d` Unmodified, `N = 64` `10`-World Roots)

| Preregistered Contrast | Sham Mode | Mean $\Delta$ | Upper Sham Q | Gate | Verdict | Auth |
|---|---|---:|---:|---|---|:---:|
| **`comp_full_plus_exact - frozen_blc18_evid_exact`** | `shuffled_blc` | **`+0.9969`** | **`0.300`** | **`READY_FOR_REVIEW`** | **`READY_FOR_CONFIRMATION`** | `false` |
| **`comp_full_plus_exact - stateless_plus_blc_bounded`** | `shuffled_blc` | **`+0.3078`** | **`0.300`** | **`READY_FOR_REVIEW`** | **`READY_FOR_CONFIRMATION`** | `false` |
| `comp_full_plus_exact - stateless_plus_exact` | `shuffled_blc` | `+0.2359` | `0.300` | `BLOCKED` | `PILOT_EFFECT_BELOW_FLOOR` | `false` |
| `stateless_plus_exact_bounded - stateless_plus_exact` | `shuffled_blc` | `+0.0000` | `0.300` | `BLOCKED` | `NO_POSITIVE_PILOT_SIGNAL` | `false` |
| `comp_full_plus_blc_bounded - comp_full_plus_eq_cost_rr` | `blc_seed` | `+0.1281` | `0.200` | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `false` |

---

## 4. Live Zero-Shot Neural Compositional Extraction (`Dory 1.0-4B`, AMD XDNA2 NPU, `0 MiB` GPU VRAM)

- **Stage 1 Zero-Shot Probes (`192` probes across `16` fresh `L_unseen` plays, `1,338.6s`, `0` training):**
  - Overall: `TP=94, FP=92, FN=2, TN=4` -> **Precision `0.505`, Recall `0.979`, F1 `0.667`, Specificity `0.042`, AUROC `0.435`**.
  - By regime AUROC / Specificity: `C0` (`0.335 / 0.000`), `C1` (`0.464 / 0.167`), `C2` (`0.536 / 0.000`), `C3` (`0.300 / 0.000`).
- **End-to-End `16`-Play Verification (`dory_4b_npu` vs CPU baselines):**
  - `frozen_blc18_evid_exact`: `0.000` (`Abst = 1.000`, `0.39 ms`)
  - `stateless_plus_exact`: `0.750` (`FC = 0.125`, `0.000` on `C1`, `1.52 ms`)
  - `dory_4b_npu_plus_exact`: `0.688` (`FC = 0.063`, `80,308 ms` — inflated by `UNSAT` over-constraining despite `0.435` AUROC!)
  - `dory_4b_npu_plus_exact_bounded`: `0.625` (`FC = 0.188` — miscalibrated probability relaxation backfired!)
  - `dory_4b_npu_plus_blc_bounded`: `0.688` (`FC = 0.125`)
  - `comp_full_plus_exact`: `1.000` (`FC = 0.000`, `1.30 ms`)

---

## 5. Claim-Local Decision Matrix (`CLV-19`)

| Claim ID | Claim | Status | Decision |
|---|---|---|---|
| `CLV-19.1` | Stripping generator familiarity breaks BLC-18's `100%` extractor (`0.000` on `L_unseen`, `0.250–0.313` on `L_seen / C1–C4`) | **SUPPORTED** | **GO (Adopt BLC-19 `L_unseen` + `C1–C4` as Core Stagecraft Benchmark)** |
| `CLV-19.2` | Removing lexical `[Rumor]` tags neutralizes Stage 2 confidence relaxation (`+0.0000` for both exact and BLC) | **SUPPORTED** | **BANK NEGATIVE ON HEURISTIC RELAXATION** |
| `CLV-19.3` | Indirect chaining (`+60.2 pp`), witness corroboration (`+6.25 pp`), and temporal decree revision (`+6.25 pp`) are orthogonal, necessary compositional primitives | **SUPPORTED** | **GO (Ready for Sealed Review on `comp_full` vs `frozen_blc18` & `stateless+BLC`)** |
| `CLV-19.4` | Frozen zero-shot 4B neural extraction (`Dory 1.0-4B` NPU) suffers severe YES-bias (`4.2%` specificity, `0.435` AUROC) masked by naive end-to-end play accuracy (`68.8%`) | **SUPPORTED (EXPLORATORY)** | **REQUIRE STAGE-1 AUROC/SPECIFICITY GATES FOR ALL FUTURE NEURAL EXTRACTORS** |
| `CLV-19.5` | BLC-17's `72`-world reserve stays unopened (`evaluated: false`) | **ENFORCED** | **HOLD SEALED RESERVE** |
