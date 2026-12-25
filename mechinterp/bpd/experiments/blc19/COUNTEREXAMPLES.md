# BLC-19 Empirical Counterexamples & Live Compositional Failure Witnesses

All witnesses below are concrete, reproducible instances harvested directly from BLC-19's preregistered 64-root evaluation (`receipts/e2e_eval/live_counterexamples.json`, `receipts/e2e_eval/blc19_e2e_summary.json`) and live `Dory 1.0-4B` AMD XDNA2 NPU benchmark (`receipts/npu_compositional/blc19_npu_dory4b_summary.json`). Zero privileged world data was ever exposed to any non-oracle extractor or Stage 2 resolver.

---

## Witness W1 — 2-Hop Indirect Obligation FN False Consistency (`EVAL19_R01_C1_UNS_3`)

- **Instance:** `EVAL19_R01_C1_UNS_3` (`C2_G6_T4_K3_W2`, `L_unseen`, `C1_indirect_obligation`, canonical regime `UNSAT`)
- **Canonical CSP SHA-256:** `2ce44f436470a4cc7ee6d0c3eee4102dfd52d4632178d7bdd7819e3591f26058`
- **Stage 1 Contrast:**
  - `frozen_blc18_evidence`: fails to parse `L_unseen` (`parse_complete = false`, `0/9` rules).
  - `comp_no_chaining` / `stateless_lexical`: recovers only the `3` direct rules, missing all `6` 2-hop protocol chains (`cross_rules R = 0.333`).
  - `comp_full`: joins all `6` trigger–mandate pairs (`9/9` rules, `6` two-span provenance chains, `mean_spans = 1.667`, `100%` verbatim valid).

| Contestant | Predicted | Verified | FC | Abstained | Amort64 (ms) | Stage 3 Error Bucket |
|---|---|---:|---:|---:|---:|---|
| `frozen_blc18_evid_exact` | `ABSTAIN` | `0.0` | `0.0` | **`1.0`** | `0.28` | `ABSTAINED_PARSE_OR_CONFLICT` |
| `stateless_plus_exact` | `SAT` (conf `0.96`) | `0.0` | **`1.0`** | `0.0` | `1.10` | `ERR_S1_MISSED_FN_FALSE_CONSISTENCY` |
| `comp_no_chaining_exact` | `SAT` (conf `0.96`) | `0.0` | **`1.0`** | `0.0` | `1.69` | `ERR_S1_MISSED_FN_FALSE_CONSISTENCY` |
| `comp_full_plus_exact` | `UNSAT` (conf `0.94`) | **`1.0`** | `0.0` | `0.0` | `1.63` | `VERIFIED_CORRECT` |

**Lesson:** Omitting 2-hop obligation chaining turns an unsatisfiable play into a high-confidence (`0.96`) falsely consistent `SAT` output even under an exact symbolic solver.

---

## Witness W2 — Contradictory Testimony FP Crash Immune to Confidence Relaxation (`EVAL19_R08_C2_UNI_4`)

- **Instance:** `EVAL19_R08_C2_UNI_4` (`C3_G8_T4_K3_W2`, `L_unseen`, `C2_contradictory_testimony`, canonical regime `UNIQUE`)
- **Canonical CSP SHA-256:** `84812c017ba567f8cb9f58b32dd0078f0e86cee1ab4511c470a2d32766eb2a7e`
- **Stage 1 Contrast:**
  - `comp_no_epistemic` / `stateless_lexical`: admits `12 TP + 2 FP` (`cross_rules P = 0.857`: `1` deposition from an impeached perjurer + `1` from an uncorroborated single warden), with **zero lexical hedging markers**.
  - `comp_full`: enforces Witness Registry + 2-warden corroboration (`12/12` 2-span provenance chains, `mean_spans = 2.000`, `100%` valid).

| Contestant | Predicted | Verified | FC | Amort64 (ms) | Stage 3 Error Bucket |
|---|---|---:|---:|---:|---|
| `stateless_plus_exact` | `UNSAT` (`0.94`) | `0.0` | `0.0` | `1.45` | `ERR_S1_HALLUCINATED_FP_FALSE_UNSAT` |
| `stateless_plus_exact_bounded` | `UNSAT` (`0.94`) | `0.0` | `0.0` | `2.31` | `ERR_S1_HALLUCINATED_FP_FALSE_UNSAT` |
| `stateless_plus_blc_bounded` | `UNSAT` (`0.78`) | `0.0` | `0.0` | `2.86` | `ERR_S1_HALLUCINATED_FP_FALSE_UNSAT` |
| `comp_no_epistemic_exact` | `UNSAT` (`0.94`) | `0.0` | `0.0` | `1.40` | `ERR_S1_HALLUCINATED_FP_FALSE_UNSAT` |
| `comp_full_plus_exact` | `SAT` (`0.96`) | **`1.0`** | `0.0` | `2.04` | `VERIFIED_CORRECT` |

**Lesson (Proposition 2):** Removing `[Rumor]` lexical tags completely defeats BLC-18's Stage 2 confidence relaxation for **both** exact search (`stateless_plus_exact_bounded`) and bounded BLC (`stateless_plus_blc_bounded`). Only witness-provenance reasoning recovers the unique solution.

---

## Witness W3 — Temporal Decree Repeal FP Crash (`EVAL19_R00_C3_UNI_6`)

- **Instance:** `EVAL19_R00_C3_UNI_6` (`C1_G4_T4_K3_W2`, `L_unseen`, `C3_temporal_exception`, canonical regime `UNIQUE`)
- **Canonical CSP SHA-256:** `ff98d281941c9fe643ab74b7c84e5a3d53d2b1056c2c2619256e0d57bd410d91`
- **Stage 1 Contrast:** `comp_no_temporal` / `stateless_lexical` retain `3` repealed/superseded Act I decrees (`6 TP + 3 FP`, `cross_rules P = 0.667`). `comp_full` applies non-monotonic decree revision (`6 TP + 0 FP`, `2` multi-span supersession chains, `mean_spans = 1.333`).
- **Outcome:** `stateless_plus_exact`, `stateless_plus_exact_bounded`, and `comp_no_temporal_exact` all crash to `UNSAT` (`ERR_S1_HALLUCINATED_FP_FALSE_UNSAT`); `comp_full_plus_exact` verifies `SAT` in `0.86 ms`.

---

## Witness W4 — Live Frozen 4B Neural YES-Bias Sycophancy & Deceptive End-to-End Accuracy (`blc19_npu_dory4b_summary.json`)

From `receipts/npu_compositional/blc19_npu_dory4b_summary.json` (read-only `NVIDIA-Nemotron-Labs-Dory1.0-4B`, Q4_1, `n_loops=2`, AMD Ryzen AI XDNA2 NPU, `0 MiB` GPU VRAM, `192` balanced compositional probes across `16` fresh `L_unseen` plays):
- **Stage 1 Probe Collapse:** `TP=94, FP=92, FN=2, TN=4` -> **Recall `0.979`, Precision `0.505`, Specificity `0.042` (`4/96`), AUROC `0.435`**.
  - On `blc19_npu_w0_UNI @ C0_direct_novel`, `Dory 1.0-4B` assigned `p_binding = 0.778` to a true binding constraint (`Tableau I (A) + Tableau III (B)`), yet assigned **higher** probability **`p_binding = 0.894`** to a swapped-option false negative (`Tableau I (B) + Tableau III (B)`)!
- **Deceptive End-to-End Verification Masking:** Despite `4.2%` specificity and `0.435` AUROC, `dory_4b_npu_plus_exact` still scored **`0.688` (`11/16`)** end-to-end verified (over-constraining trivially yields `UNSAT` on `7/8` `UNSAT` plays, and lucky non-colliding FPs left `w0_UNI` solvable while crashing `w2_UNI` to `0/4`!).
- **Miscalibrated Confidence-Relaxation Backfire:** On `blc19_npu_w1_UNS @ C1_indirect_obligation`, relaxing low-confidence neural clauses flipped `dory_4b_npu_plus_exact_bounded` from verified `UNSAT` to False Consistency — lowering overall 16-play verification (`0.688 -> 0.625`) and **tripling False Consistency (`0.063 -> 0.188`)**!
