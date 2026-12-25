# BLC-20 Anti-Goodhart Counterexamples & Dual-NPU Live Witnesses

All witnesses below come directly from BLC-20's 64-root paired-twin evaluation (`receipts/e2e_eval/blc20_e2e_summary.json`, `cb22_evalmath_handoff.json`) and live dual-model XDNA2 NPU benchmark (`receipts/npu_anti_goodhart/blc20_npu_dual_twins_summary.json`).

---

## Witness W1 — Goodhart Over-Constrainer Caught by Dim 1 & Dim 2 (`N1`–`N3`, `384` Twin Pairs)

- **Contestant:** `goodhart_overconstrain_exact` (admits every positive AND negative constraint mentioned in prose, paired with exact symbolic solver).
- **Naive 1D Score (Deceptive):** `overall_play_verified = 0.500` (`SAT = 0.000`, **`UNSAT = 1.000`**).
- **BLC-20 3D Anti-Goodhart Verdict:**
  - **Dim 1:** `pos_recall = 1.000`, **`neg_specificity = 0.000`** -> **`GOODHART_FLAGGED` / `feasible_anti_goodhart = false`** (formally excluded from the certified `MAM-02` 3D frontier!).
  - **Dim 2:** **`paired_counterfactual_flip_acc = 0.000` (`0 / 384`)**.

---

## Witness W2 — Flat BLC-19 `comp_full` (`99.7%` in BLC-19) Gets `0 / 384` Paired Flips on Nested Primitives

- **Contestant:** `frozen_blc19_comp_full_exact` (unmodified BLC-19 `99.7%` winner).
- **Regime-by-Regime Collapse (`384` `N1`–`N3` twin pairs + `128` `N4` independent-prose twin pairs):**
  - **`N1_repealed_protocol` (`C3 x C1`):** `SAT = 1.000, UNS = 0.000, PairFlip = 0.000` (misses numbered `Pact #1` trigger -> under-constrains `UNSAT`).
  - **`N2_perjured_supersession` (`C2 x C3`):** `SAT = 0.000, UNS = 1.000, PairFlip = 0.000, NegSp = 0.000` (`goodhart_flagged = true` — swallows Act I decrees and ignores sworn vs perjured repeal!).
  - **`N3_corroborated_indirect` (`C2 x C1`):** `SAT = 1.000, UNS = 0.000, PairFlip = 0.000` (misses warden-attested Protocol Mandate -> under-constrains `UNSAT`).
  - **`N4_independent_prose`:** `SAT = 0.000, UNS = 0.000, PairFlip = 0.000, Abst = 1.000`.
- **Lesson:** Naive 1D play accuracy (`0.500` on `N1`–`N3`) hides **`0.0%` paired counterfactual sensitivity**; `comp_full` was strictly a generated-discourse reference, never open-ended language understanding.

---

## Witness W3 — Dual-Model Live XDNA2 NPU Symmetry: YES-Bias (`Dory 1.0-4B`) vs. NO-Bias (`Nanbeige 4.2-3B`)

From `receipts/npu_anti_goodhart/blc20_npu_dual_twins_summary.json` (`8` fresh minimal-edit twin pairs = `16` plays across `N1`–`N4` including independent literary prose, AMD Ryzen AI XDNA2 NPU, `0 MiB` GPU VRAM, `384.0s`):

| Model (XDNA2 NPU, `n_loops=2`) | PosR | NegSp | AUROC | Dim 1 Gate | BinFlip | DirFlip (`p_ACT > p_VOID`) | Mean $\Delta p$ |
|---|---:|---:|---:|---|---:|---:|---:|
| **`Dory 1.0-4B`** | `1.000` | **`0.000`** | `0.490` | **`GOODHART_FLAGGED`** | **`0.000`** (`0/8`) | `0.375` (`3/8`) | `-0.0323` |
| **`Nanbeige 4.2-3B`** | `0.250` | **`0.875`** | **`0.771`** | `FEASIBLE` | **`0.000`** (`0/8`) | `0.250` (`2/8`) | `-0.0671` |

- **Concrete Live `N2_perjured_supersession` Twin (`npu20_N2_0`, Sworn Repeal `VOID` vs. Perjured Repeal `ACTIVE`):**
  - `Dory 1.0-4B`: `p_VOID = 0.850 -> p_ACTIVE = 0.724` ($\Delta p = -0.125$, inverted direction + both `>= 0.5` -> `BinFlip = 0`, `DirFlip = 0`).
  - `Nanbeige 4.2-3B`: `p_VOID = 0.500 -> p_ACTIVE = 0.500` ($\Delta p = 0.000$ -> `BinFlip = 0`, `DirFlip = 0`).
- **Concrete Live `N4_independent_prose` Twin (`npu20_N4_0`, Connected Literary Prose):**
  - `Dory 1.0-4B`: `p_VOID = 0.980 -> p_ACTIVE = 0.968` ($\Delta p = -0.011$, `BinFlip = 0`, `DirFlip = 0`).
  - `Nanbeige 4.2-3B`: `p_VOID = 0.165 -> p_ACTIVE = 0.182` ($\Delta p = +0.018$, slight positive directional shift yet both `< 0.5` -> `BinFlip = 0`, `DirFlip = 1`).
- **Why Both Dim 1 AND Dim 2 Are Essential:** `Dory 1.0-4B` is caught by Dim 1 (`NegSp = 0.000`, `AUROC = 0.490`), whereas `Nanbeige 4.2-3B` *passes* Dim 1 (`NegSp = 0.875`, `AUROC = 0.771`) by rejecting decoys yet is cleanly exposed by Dim 2 (`BinFlip = 0.000`, `DirFlip = 0.250`)!
