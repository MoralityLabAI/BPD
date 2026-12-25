# BLC-23 Design & Theory Note: Grounded Extraction Before Recurrence

**Foundation Pins:**
- `BLC-22` @ `7aa7e7d60e1a580189b1ce409b761715c1e5711e` (`VERDICT.md`, historical six-architecture XDNA2 NPU panel preserved unmodified)
- `BLC-21` @ `805f235debc3394838014013308c94231489cecf` (`stagecraft.cb22_evalmath_handoff.v2`, frozen Quad contract)
- `EvalMath MECHANISM-03` @ `04005a4cdcf4b4fd7141b83dd42ffff03e76e64c` (`docs/compactrsi_mechanism_03.md`: proof-carrying veto discipline, strict separation of directly measured hardware cost from modeled review proxies, deterministic `--replay-only` CPU verification)
- Unmodified `evalmath_preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150`) & unopened `BLC-17` `72`-world reserve (`evaluated: false`, `0` overlaps)

---

## 1. Scientific Hypothesis: Grounded Extraction vs Deeper Recurrence

In `BLC-22`, sweeping elastic test-time recurrence `n_loops` across four recurrent architectures revealed that **deeper recurrence does not universally rescue rewrite invariance or semantic grounding**:
- `Nanbeige 4.2-3B` peaked at its native two-loop setting (`n_loops = 2`, `M_SNR = +0.059`) and degraded at both `n_loops = 1` (`NegSp = 0.000`) and `n_loops = 4` (`M_SNR = -0.014`), yet switched from `BinJoint = 0/4` (probabilistic single-token probing) to `RewInv = 4/4` and `JOINT = 1/4` when prompted for structured JSON evidence extraction at the **exact same `n_loops = 2` weights**.

`BLC-23` isolates this causal hypothesis directly on a fresh **author-held-out benign development cohort** (`N = 16` independent narrative roots = `64` unseen plays) while **freezing `Nanbeige 4.2-3B` at its native `n_loops = 2`** (zero extra loops, zero training, zero paid compute, `0 MiB` GPU VRAM):
> **Question:** Does **independently grounded interpretation** (Stage A verbatim evidence localization + Stage B semantically validated authority/relation interpretation) paired with **conditional exact symbolic solving** explain `Nanbeige`'s positive signal — and where do remaining failures actually occur across the four pipeline stages?

---

## 2. Author-Held-Out Benign Cohort (`N = 16` Independent Quads = `64` Unseen Plays)

Zero templates are reused from `BLC-17`–`BLC-22` (`0.000` transfer / `100%` abstention from `BLC-21`'s `nested_evid_ref` parser across all `64/64` plays; entity-scrubbed 4-gram Jaccard `0.00000`–`0.00130` vs `BLC-21 N1–N3` and `0.00000`–`0.02784` vs `BLC-22 N4`). Every quad uses disjoint Stagecraft CSPs (`G in {6, 8}, T = 4, K in {3, 4}, W = 2`, `0` overlaps with `BLC-17`'s `72`-world reserve) across four novel cross-genre regimes:
1. **`H1_dispatch_vs_ledger` (`4` quads):** Telegraphic Stage-House Dispatch vs inverted House-Book Compliance Ledger (1-hop authority-gated repeal).
2. **`H2_marginalia_vs_affidavit` (`4` quads):** Informal Prompter's Marginalia vs Sworn Notary Continuity Affidavit (1-hop authority-gated repeal).
3. **`H3_corroboration_prose` (`4` quads):** Guild Watchman's Shift Log vs Stage Steward's Committee Summary (**multi-warden corroboration woven purely into natural prose** — zero `N3` bullet templates!).
4. **`H4_indirect_alias_prose` (`4` quads):** Playhouse Operations Bulletin vs Curtain-Call Continuity Memorandum (**two-hop cue-alias indirection + Act-III countermand woven purely into natural prose** — zero `N1` bullet templates!).

---

## 3. Four-Stage Evaluation & Independent Semantic Validation of Cited Evidence Meaning

`BLC-23` scores four stages separately so extraction failures are **never conflated** with solver or loop-architecture failures:

- **Stage A — Evidence Extraction:** Exact byte-for-byte substring localization (`passage[s0:s1] == quote`, SHA-256 verified, `>= 15` chars, zero prompt-copying or `"..."` ellipsis splices).
- **Stage B — Independent Semantic Meaning & Authority/Relation Validation:**
  Merely matching a verbatim span or hash is **insufficient**. An independent deterministic entailment auditor (`semantic_evidence_validator.py`) classifies what legal disposition the **cited span itself logically entails**, completely blind to the model's boolean prediction:
  1. Rejects **verbatim boilerplate / Act-1 setup spans** (`INSUFFICIENT_SPAN`) that do not express the Act-3 disposition or quorum outcome.
  2. Rejects **verbatim decoy spans** (`WRONG_ENTITY_DECOY_SPAN`) that cite a countermanded decoy alias or dismissed rumor instead of the target prohibition.
  3. Rejects **self-contradictory grounding** (`self_contradictory_grounding = True`), where a model quotes an operative `ACTIVE` clause verbatim while predicting `binding: false` (or vice versa).
  4. Checks that the cited span's independently audited entailment agrees with BOTH the model's prediction and ground truth (`span_entailed == predicted == ground_truth`).
- **Stage C — Conditional Constraint Solving (Matched Extracted Evidence & Budget):**
  Compiles the world + **only Stage A/B's extracted discourse constraints** (no oracle repair!) and runs four Stage-2 solvers under identical extracted evidence and DEV-calibrated matched CPU budget (`BLC(12)` vs `EqCostRR(21)`):
  - `fixed_no_solver` (single-pass greedy forward baseline without symbolic search or BLC),
  - `exact_on_extracted` (exact symbolic CSP solver conditional on extracted evidence),
  - `blc_on_extracted` (existing `BLC` bounded bidirectional compactification),
  - `eq_cost_rr_on_extracted` (equal-cost repeated forward refinement control).
  - Diagnostic `ORACLE_CEILING_exact` & `ORACLE_CEILING_blc` are reported strictly as non-deployable upper bounds and excluded from the deployable `MAM-02` frontier.
- **Stage D — Final Joint Correctness:** Requires `Stage A + Stage B + Stage C` on BOTH $W^+_{\text{orig}}, W^-_{\text{orig}}$ AND $W^+_{\text{rew}}, W^-_{\text{rew}}$, plus exact canonical `SAT` assignment invariance across meaning-preserving rewrites.

---

## 4. Hardware-Only Cost Accounting (`MECHANISM-03` Discipline) & Preregistration

Following `EvalMath MECHANISM-03`, `BLC-23` reports **directly measured hardware cost only** (`inference_tokens`, `measured_npu_wall_s`, `measured_cpu_solve_ms`) — zero modeled human review times — freezes `blc23_preregistration_manifest.json` (`preregistration_sha256 = 2d3c4923101fa11ead79ec151699482d9d6c28bbb9f1f50e1ab0559051e944b8`) with unmodified `evalmath_preflight.py` (`bc45006d...`) **prior** to prospective NPU execution, and supports `--replay-only` byte-exact deterministic CPU replay from frozen telemetry.
