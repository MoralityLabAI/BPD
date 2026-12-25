# BLC-21 Claim-Local Verdict: Evidence-Checked Directed Paired Flips, Meaning-Preserving Rewrite Invariance & Audited Authorship Independence

**Decision:** **BANK & HANDOFF `CB22-BLC` / `EvalMath` v2 (`stagecraft.cb22_evalmath_handoff.v2`)** — Keep `BLC-17`'s `72`-world confirmation reserve **SEALED (`evaluated: false`)**, preserve `nested_evid_ref` strictly as the `[GENERATED-GRAMMAR REFERENCE CEILING: N1-N3 ONLY]`, keep `N4` cross-author independent prose genuinely unresolved for deterministic parsers, and bank `BLC`'s narrower advantage over matched restarts (`+14.3 pp` overall, `+22.5 pp` on `K=4`) while confirming exact symbolic solving dominates once extraction succeeds.

---

## 1. Executive Summary of Receipts

| Artifact | Path | Key Verified Metric |
|---|---|---|
| Qualification Gate (`32` quads = `128` plays) | `receipts/qualification/blc21_qualification_receipt.json` | `10/10` PASS (`0` leakage, `0` sealed overlap) |
| Frozen Conditions Manifest (DEV `12` roots = `144` plays) | `receipts/e2e_eval/frozen_conditions_manifest.json` | `eq_cost_restarts = 40` locked before EVAL |
| 64-Root Quad Eval (`512` quads = `2,048` unseen plays) | `receipts/e2e_eval/blc21_e2e_summary.json` | `185.3s`, `0` DEV/sealed overlaps |
| **`CB22-BLC` / `EvalMath` Handoff v2** | `receipts/e2e_eval/cb22_evalmath_handoff_v2.json` | `stagecraft.cb22_evalmath_handoff.v2`, `evalmath_preflight.py == bc45006d...` |
| Live Dual-NPU Flip vs Rewrite Invariance (`0 MiB` GPU VRAM) | `receipts/npu_invariance/blc21_npu_dual_quads_summary.json` | `Dory 1.0-4B` (`M_SNR=-0.030`, `GH`) vs `Nanbeige 4.2-3B` (`AUROC=0.844`, `Drift=0.159`, `M_SNR=-0.138`) |

---

## 2. Main `64`-Root Evaluation (`384` `N1–N3` Quads = `1,536` Plays; `128` `N4` Quads = `512` Plays)

### 2.1 Structured Nested Regimes (`N1`–`N3`, `384` Quads / `1,536` Plays)

| Contestant | PosRec | NegSp | VoidEv | NaiveFlip (orig) | EvidFlip (orig) | EvidFlip (rew) | RewInv | **JOINT** | Amort64 (ms) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `frozen_blc18_evid_exact` | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** | 0.40 | `GOODHART_FLAGGED` |
| `frozen_blc19_comp_full_exact` | 0.966 | 0.833 | 0.000 | 0.000 | 0.000 | 0.000 | 0.667 | **0.000** | 1.82 | `FEASIBLE` |
| `goodhart_overconstrain_exact` | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 1.000 | **0.000** | 2.42 | `GOODHART_FLAGGED` |
| `ungrounded_no_void_evid_exact` | 1.000 | 1.000 | **0.000** | **1.000** | **0.000** | **0.000** | 1.000 | **0.000** | 2.27 | `FEASIBLE` |
| `unstable_rewrite_sens_exact` | 0.980 | 1.000 | 0.500 | 1.000 | **1.000** | **0.000** | **0.000** | **0.000** | 2.03 | `FEASIBLE` |
| `nested_evid_ref_plus_exact` *(Ceiling N1–N3)* | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | **2.60** | `FEASIBLE` |
| `nested_evid_ref_plus_eq_cost_rr` | 1.000 | 1.000 | 1.000 | 0.385 | 0.385 | 0.352 | 0.724 | **0.242** | 3.92 | `FEASIBLE` |
| `nested_evid_ref_plus_blc_bounded` | 1.000 | 1.000 | 1.000 | 0.516 | 0.516 | 0.523 | 0.732 | **0.385** | 4.14 | `FEASIBLE` |
| `ORACLE_CTRL_exact` *(Upper Bound)* | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | **1.000** | 0.67 | `FEASIBLE` |
| `ORACLE_CTRL_blc` *(Upper Bound)* | 1.000 | 1.000 | 1.000 | 0.516 | 0.516 | 0.523 | 0.732 | **0.385** | 1.06 | `FEASIBLE` |

### 2.2 Independent Cross-Author Prose (`N4_independent_prose`, `128` Quads / `512` Plays: Author Pack A vs Author Pack B)

- **ALL `8` narrative deterministic contestants** — including the `100%` `N1–N3` ceiling `nested_evid_ref_plus_exact` — score **`JOINT = 0.000`** (`Abst = 1.000`, `RewInv = 1.000` by uniform abstention) across BOTH Author Pack A (*Epistolary Director Letter*) and Author Pack B (*Formal Legal Continuity Audit Memorandum*).
- **`ORACLE_CTRL_exact`** achieves **`JOINT = 1.000`** (`Abst = 0.000`, `64/0/0` roots vs `nested_evid_ref_plus_exact`), confirming `N4` remains genuinely solvable yet completely unresolved by generated-grammar parsers.

### 2.3 Quantitative Authorship-Independence Audit (`64` Roots = `1,280` Audited Plays)

| Independence Criterion | `N1–N3` vs `N4` Author A | `N1–N3` vs `N4` Author B | `N4` Author A vs `N4` Author B | Threshold / Result |
|---|---:|---:|---:|---|
| Entity-scrubbed 3-gram Jaccard | `0.00245` | `0.00301` | `0.00678` | Near-zero |
| Entity-scrubbed 4-gram Jaccard | **`0.00020`** | **`0.00020`** | **`0.00000`** | `< 0.05` / `< 0.08` (**PASS**) |
| Structural-template marker Jaccard | **`0.00000`** | **`0.00000`** | **`0.00000`** | `== 0.000` (**PASS**) |
| Zero-shot ridge BoW transfer AUROC (`N1–N3 -> N4`) | **`0.58191`** | **`0.54047`** | — | `|AUROC - 0.50| <= 0.15` (**PASS**) |
| Cross-author deterministic parser transfer (`JOINT`) | `0.000` (`Abst=1.000`) | `0.000` (`Abst=1.000`) | `0.000` | `== 0.000` (**PASS**) |

---

## 3. Paired Contrasts, `MAM-02` Frontiers & Unmodified `EvalMath` (`bc45006d...`)

1. **Dual-Side Evidence Auditing Catches Ungrounded Flips (`CE-21.1`):**
   - Naive flip (`nested_evid_ref_plus_exact - ungrounded_no_void_evid_exact`): `delta = 0.000` (`0/0/64` roots, `p = 1.0`).
   - Evidence-checked `JOINT`: **`delta = +1.000`** (`CI95 [+1.000, +1.000]`, `64/0/0` roots, `sign_test_p = 0.0`), unmodified `EvalMath`: **`READY_FOR_REVIEW`** (`upper_sham_q = 0.16667`).
2. **Meaning-Preserving Rewrite Invariance Catches Brittle Template Dependence (`CE-21.2`):**
   - Single-shot `EvidFlip_orig` (`nested_evid_ref_plus_exact - unstable_rewrite_sens_exact`): `delta = 0.000` (`0/0/64` roots, `p = 1.0`).
   - Rewrite-invariant `JOINT`: **`delta = +1.000`** (`CI95 [+1.000, +1.000]`, `64/0/0` roots, `sign_test_p = 0.0`), unmodified `EvalMath`: **`READY_FOR_REVIEW`** (`upper_sham_q = 0.16667`).
3. **Banked `BLC` Advantage vs Exact Dominance Under `JOINT`:**
   - `BLC - EqCostRR` (`N1–N3`, `64` roots, `eq_cost_restarts = 40`): **`+14.3 pp`** (`0.3854` vs `0.2422`, `CI95 [+0.0755, +0.2109]`, `33/14/17` roots, `sign_test_p = 0.00794`).
   - High-branching `K=4` (`20` roots): **`+22.5 pp`** (`0.2417` vs `0.0167`, `CI95 [+0.1333, +0.3250]`, **`13/0/7` roots**, `sign_test_p = 0.000244`).
   - **Critical stochastic-invariance finding:** Requiring rewrite invariance quadratically penalizes stochastic Stage 2 solvers (`BLC` drops `0.516 -> 0.385`; `EqCostRR` drops `0.385 -> 0.242`), so unmodified `EvalMath` honestly **`BLOCKED`** `BLC - EqCostRR` under stochastic `blc_seed_joint` sham noise (`upper_sham_q = 0.500 > +0.1432`), while deterministic **exact solving** remains fixed at **`1.000`** (`2.60 ms`, beating `BLC` by `+61.5 pp` and `-1.54 ms`)!
4. **3D + Invariance `MAM-02` Frontier:**
   - `goodhart_overconstrain_exact` and `frozen_blc18_evid_exact` are **disqualified** (`GOODHART_FLAGGED`).
   - `nested_evid_ref_plus_exact` (`JOINT=1.000`, `2.60 ms`) is the **UNIQUE positive-utility (`JOINT > 0`) narrative frontier winner** on `N1–N3`, strictly dominating both `BLC` and `EqCostRR` on all coordinates (faster `JOINT = 0.000` controls sit only on the trivial-cheap zero-utility Pareto leg; see `CE-21.4`).

---

## 4. Live Dual-Model AMD XDNA2 NPU Check (`0 MiB` GPU VRAM, `495.2s`, Exploratory)

Tested `4` fresh 4-play Quads (`1` each of `N1`, `N2`, `N3`, `N4` Author A vs Author B = `16` plays, `32` probes/model) read-only on local AMD Ryzen AI XDNA2 NPU:

| Model (`n_loops = 2`, Q4_1 NPU) | PosRec | NegSp | AUROC | BinFlip (orig) | BinFlip (rew) | BinInv | **BinJoint** | $\Delta p_{\mathrm{flip}}$ | Rewrite Drift $\|\Delta p_{\mathrm{rew}}\|$ | **$M_{\mathrm{SNR}}$** | Anti-Goodhart Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Dory 1.0-4B` | 1.000 | **0.000** | 0.521 | 0.000 | 0.000 | **1.000** | **0.000** | `+0.0083` | `0.0383` | **`-0.0300`** | **`GOODHART_FLAGGED`** |
| `Nanbeige 4.2-3B` | 0.375 | 0.875 | **0.844** | **0.250** | **0.000** | **0.250** | **0.000** | `+0.0217` | **`0.1592`** | **`-0.1375`** | `FEASIBLE` (fails invariance!) |

**Decisive live neural validation of BLC-21's core thesis:**
1. **`Dory 1.0-4B`** empirically demonstrates **`CE-21.3`** live on silicon: `100%` binary rewrite invariance (`4/4`) solely via `YES`-collapse (`NegSp = 0.000`, `AUROC = 0.521`, `BinJoint = 0/4`, rewrite drift `4.6×` larger than semantic flip).
2. **`Nanbeige 4.2-3B`** empirically demonstrates **`CE-21.2`** live on silicon: despite an impressive pooled **`0.844` AUROC** and `0.875` negative specificity — and even achieving a **correct binary directed flip on `N1_orig`** (`0.469 -> 0.651`) — **applying the meaning-preserving rewrite (`Pact #1 -> #11`, reordered sections) immediately broke the flip (`0.469 -> 0.469`)**! Across all `4` quads, `Nanbeige` flipped binary decisions on `3/4` meaning-preserving rewrites (`BinInv = 25%`) and suffered mean rewrite probability drift **`0.1592` (`7.3×` larger than its `+0.0217` semantic flip)**, yielding **$M_{\mathrm{SNR}} = -0.1375$** (`0/4` quads positive) and **`BinJoint = 0/4`**.

---

## 5. Claim-Local Boundaries & Next Direction

- **Claim-local scope:** All `N1–N3` `100%` scores belong strictly to the labeled generated-grammar reference ceiling (`nested_evid_ref_plus_exact`). Live NPU runs (`4` quads = `16` plays) are bounded exploratory read-only diagnostics (`0` training, `0` paid compute, `0 MiB` GPU VRAM).
- **No overlap with Nietzsche's Key:** Purely computational/provenance consistency and rewrite invariance; zero latent representation stability claims.
- **Unopened reserve:** `blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json` (`72` worlds) remains strictly untouched (`evaluated: false`).
- **Ready for `CB22-BLC` & `EvalMath`:** Consume [`cb22_evalmath_handoff_v2.json`](receipts/e2e_eval/cb22_evalmath_handoff_v2.json) as the canonical Stagecraft v2 evaluation contract, with **`N4` cross-author independent prose + evidence-checked rewrite-invariant neural extraction** as the open challenge.
