# BLC-18 Empirical Counterexamples & Live Failure-Mode Witnesses

All witnesses below are concrete, reproducible instances harvested directly from BLC-18's qualification (`receipts/qualification/blc18_qualification_receipt.json`) and preregistered 64-root evaluation (`receipts/e2e_eval/live_counterexamples.json`, `receipts/e2e_eval/blc18_e2e_summary.json`). Zero privileged data was ever passed to any non-oracle extractor or Stage 2 resolver.

---

## Witness W1 — Pure False-Positive Brittleness vs. Confidence-Gating Decoupling (`EVAL_R00_A2_UNI`)

- **Instance:** `EVAL_R00_A2_UNI` (`C1_G4_T4_K3_W2`, `elizabethan`, `A2_noisy_rumor`, `D1_local`, canonical regime `UNIQUE`)
- **Canonical CSP SHA-256:** `4a48818e45294b8dbec54acbba933e3cdd83565987e72745cecf4c9784840cd5`
- **Stage 1 Extraction Contrast:**
  - `paraphrase_unfiltered`: `71 TP, 4 FP, 0 FN` (`options P=1.000`, `cross_rules P=0.750 [2 FP rumors]`, `terminal_goal P=0.714 [2 FP counterfactual aside clauses]`, `15/15` verbatim quotes valid, `exact_csp_match = false`).
  - `evidence_grounded`: `71 TP, 0 FP, 0 FN` (`F1 = 1.000`, `11/11` verbatim quotes valid, `exact_csp_match = true`).

| Contestant | Predicted | Verified | FC | Relaxed Clauses | Amort64 (ms) | Stage 3 Error Bucket |
|---|---|---:|---:|---:|---:|---|
| `para_plus_exact` | `UNSAT` (conf `0.94`) | `0.0` | `0.0` | `0` | `5.27` | `ERR_S1_HALLUCINATED_FP_FALSE_UNSAT` |
| `para_plus_blc_hard` | `UNSAT` (conf `0.96`) | `0.0` | `0.0` | `0` | `5.34` | `ERR_S1_HALLUCINATED_FP_FALSE_UNSAT` |
| `para_plus_blc_bounded` | `SAT` (conf `0.80`) | **`1.0`** | `0.0` | `4` | `6.36` | `VERIFIED_CORRECT` |
| `para_plus_exact_bounded` | `SAT` (conf `0.90`) | **`1.0`** | `0.0` | `4` | `7.16` | `VERIFIED_CORRECT` |
| `evid_plus_exact` | `SAT` (conf `0.96`) | **`1.0`** | `0.0` | `0` | **`5.65`** | `VERIFIED_CORRECT` |
| `evid_plus_blc_bounded` | `SAT` (conf `0.86`) | **`1.0`** | `0.0` | `0` | `6.11` | `VERIFIED_CORRECT` |

**Mechanistic Lesson (Proposition 2):** Both hard exact search and hard BLC crash to high-confidence false `UNSAT` from `4` hallucinated rumor clauses. Relaxing low-confidence clauses (`evidence_confidence = 0.42 < 0.70`) rescues BOTH `para_plus_blc_bounded` AND `para_plus_exact_bounded` — proving FP rescue is caused by **evidence-confidence gating**, NOT BLC backward compaction — while fixing Stage 1 (`evid_plus_exact`) solves the world cleaner and faster (`5.65 ms`) with `0` relaxations.

---

## Witness W2 — False-Negative False Consistency That No Stage 2 Solver Can Fix (`EVAL_R06_A1_UNS`)

- **Instance:** `EVAL_R06_A1_UNS` (`C1_G4_T4_K3_W2`, `promptbook`, `A1_indirect`, `D1_local`, canonical regime `UNSAT`)
- **Canonical CSP SHA-256:** `0064eb5adb5b46ef1620ef9f327038ff0753717ce6cdb7c26d68ddb6f7ea5ebc`
- **Stage 1 Extraction Contrast:**
  - `surface_fast`: `44 TP, 4 FP, 21 FN` (`cross_rules R=0.000 [0/6]`, `terminal_goal R=0.600 [3/5]`, `options R=0.759` from unresolved anaphora, `3/3` verbatim quotes valid).
  - `evidence_grounded`: `65 TP, 0 FP, 0 FN` (`F1 = 1.000`, `11/11` verbatim quotes valid).

| Contestant | Predicted | Verified | FC | Amort64 (ms) | Stage 3 Error Bucket |
|---|---|---:|---:|---:|---|
| `surf_plus_exact` | `SAT` (conf `0.96`) | `0.0` | **`1.0`** | `3.23` | `ERR_S1_MIXED_EXTRACTION` |
| `surf_plus_eq_cost_rr` | `SAT` (conf `0.64`) | `0.0` | **`1.0`** | `3.28` | `ERR_S1_MIXED_EXTRACTION` |
| `surf_plus_blc_bounded` | `SAT` (conf `0.65`) | `0.0` | **`1.0`** | `3.44` | `ERR_S1_MIXED_EXTRACTION` |
| `evid_plus_exact` | `UNSAT` (conf `0.94`) | **`1.0`** | `0.0` | **`3.18`** | `VERIFIED_CORRECT` |
| `evid_plus_blc_bounded` | `UNSAT` (conf `0.78`) | **`1.0`** | `0.0` | `3.92` | `VERIFIED_CORRECT` |

**Mechanistic Lesson (Proposition 1):** Because `surface_fast` missed all `6` indirect cross-scene prohibitions and `2` paraphrased finale goals, the extracted CSP became genuinely satisfiable ($\mathcal{F}(\hat{C}) \neq \emptyset = \mathcal{F}(C)$). Every isolated Stage 2 solver — exact, refinement, and bounded BLC alike — faithfully solved $\hat{C}$ and emitted a falsely consistent `SAT` assignment (`FC = 1.0`). Without silent cheating, **only upgrading Stage 1 extraction** recovers verified `UNSAT`.

---

## Witness W3 — Genuine Scoped BLC Advantage Over Equal-Cost Refinement Once Grounded (`EVAL_R11_A1_UNI`)

- **Instance:** `EVAL_R11_A1_UNI` (`C6_G10_T5_K4_W3`, `comedy`, `A1_indirect`, `D3_long`, canonical regime `UNIQUE`)
- **Canonical CSP SHA-256:** `9803b4de282f701b1d26d88e01be6e305ed0a736e4fe357eee8c496501a06e17`

| Contestant | Predicted | Verified | FC | Amort64 (ms) | Stage 3 Error Bucket |
|---|---|---:|---:|---:|---|
| `prose_only` | `SAT` | `0.0` | `0.0` | `0.96` | `ERR_PROSE_ONLY_WRONG` |
| `evid_plus_eq_cost_rr` (`24` restarts) | `UNSAT` (conf `0.85`) | `0.0` | `0.0` | `16.91` | `ERR_S2_SOLVER_FAILURE_UNDER_PERFECT_EXTRACTION` |
| `evid_plus_blc_bounded` (`4` restarts) | `SAT` (conf `0.97`) | **`1.0`** | `0.0` | `16.94` | `VERIFIED_CORRECT` |
| `evid_plus_exact` | `SAT` (conf `0.96`) | **`1.0`** | `0.0` | `16.96` | `VERIFIED_CORRECT` |

**Mechanistic Lesson (Proposition 3):** Once Stage 1 extraction is evidence-grounded (`15.12 ms`), forward equal-cost refinement (`24` restarts) fails on this wide-branching (`K=4, W=3, D3_long`) unique-solution play, while multi-hop BLC backward compaction prunes dead branches and finds the exact unique trajectory at matched compute (`16.94 ms` vs `16.91 ms`) — yet because Stage 1 extraction accounts for `89%` of end-to-end latency, `evid_plus_exact` (`16.96 ms`, `1.000` overall verified) eliminates Stage 2 solver failure at essentially identical end-to-end cost.

---

## Witness W4 — Cross-Style Invariance Break Under Unfiltered Rumors (`EVAL_R00_A1_UNI @ A2_noisy_rumor`)

- **Instance:** Latent CSP `EVAL_R00_A1_UNI` (`C1_G4_T4_K3_W2`, `UNIQUE`) rendered in all `4` isomorphic theatrical styles (`elizabethan`, `noir`, `promptbook`, `comedy`) under `A2_noisy_rumor`:

| Contestant | `elizabethan` | `noir` | `promptbook` | `comedy` | 4-Style Invariant? |
|---|---:|---:|---:|---:|---|
| `prose_only` | `0` | `0` | `0` | `0` | Trivially wrong |
| `para_plus_exact` | `1` | `0` | `0` | `1` | **No** (breaks invariance under per-style rumor wording!) |
| `para_plus_blc_bounded` | `1` | `1` | `1` | `1` | Yes (via confidence relaxation) |
| `evid_plus_blc_bounded` | `1` | `1` | `1` | `1` | Yes |
| `evid_plus_exact` | `1` | `1` | `1` | `1` | **Yes (`1.000` across all `128` invariance plays)** |

---

## Qualification Witness W5 — Synthetic Zero-Silent-Repair Proof (`qualify_blc18.py`)

From `receipts/qualification/blc18_qualification_receipt.json`:
- **Synthetic FP injection (`8` fresh `UNIQUE` worlds):** Appending a single synthetic `pair_forbid` blocking `(E0=x*[0], E1=x*[1])` with `evidence_confidence = 0.42` caused **`8/8`** exact-solver runs and **`8/8`** hard-BLC runs to faithfully return `UNSAT` (zero silent repair from canonical world), while confidence-bounded BLC rescued **`7/8`** using strictly the observable lexical tag.
- **Synthetic FN deletion (`6` fresh `UNSAT` worlds):** Dropping Stage 1 cross-scene & finale clauses caused **`6/6`** exact-solver runs to faithfully solve the weakened extracted CSP (`SAT`, zero silent repair), and Stage 3 independently classified **`6/6`** as `ERR_S1_MISSED_FN_FALSE_CONSISTENCY` (`verified = 0.0, FC = 1.0`).

---

## Witness W6 — Live Frozen 3B Neural Stage 1 Epistemic Imperfection on AMD XDNA2 NPU (`blc18_npu_check_summary.json`)

From `receipts/npu_check/blc18_npu_check_summary.json` (read-only `Nanbeige/Nanbeige4.2-3B` Q4_1, `n_loops=2`, AMD Ryzen AI XDNA2 NPU, `0 MiB` GPU VRAM, `28` continuity/rumor lines across `2` fresh `A2_noisy_rumor` plays):
- **Aggregate Zero-Shot Epistemic Classification:** `TP=16, FP=4, FN=6, TN=2` -> **Precision `0.800`, Recall `0.727`, F1 `0.762`, AUROC `0.701`, Rumor-Rejection Specificity `0.333` (`2/6`)**.
- **Concrete Live Neural FP:** `"- [Rumor — unverified gossip] Idle tongues claim Should Scene E2 enact Choice B, Scene E3 may by no means enact..."` -> `npu_p_binding = 0.622` (incorrectly accepted as binding!).
- **Concrete Live Neural FN:** `"- [cast] Whenever motif 'Lantern Signal' governs E2, Lord Cassian is bound to appear on stage in E3."` -> `npu_p_binding = 0.095` (real binding cast commitment dropped!).
- **Takeaway:** Real small looped neural models naturally inhabit the **mixed FN + FP extraction regime** — the exact regime where our 64-root study proves Stage 2 confidence relaxation can backfire and upgrading Stage 1 evidence-grounded extraction is the decisive lever.

