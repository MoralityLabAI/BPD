# BLC-24 Design & Theory Note: Rewrite-Robust Strict Evidence-Binding

**Foundation Pins:**
- `BLC-23` @ `3fea310d` (grounded extraction before recurrence; all 4 `W3_grounded` failure plays isolated forensically read-only)
- `BLC-22` @ `7aa7e7d60e1a580189b1ce409b761715c1e5711e` (historical six-architecture XDNA2 NPU panel preserved unmodified)
- `BLC-21` @ `805f235debc3394838014013308c94231489cecf` (`stagecraft.cb22_evalmath_handoff.v2`, frozen Quad contract)
- `EvalMath MECHANISM-03` @ `04005a4cdcf4b4fd7141b83dd42ffff03e76e64c` (proof-carrying veto discipline, strictly measured hardware cost only, deterministic `--replay-only` CPU verification)
- Unmodified `evalmath_preflight.py` (git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`) & unopened `BLC-17` `72`-world reserve (`evaluated: false`, `0` overlaps)

---

## 1. Forensic Motivation from `BLC-23`: Why Verbatim Copying Breaks Under Prose Rewrites

In `BLC-23`, freezing `Nanbeige 4.2-3B` at its native `n_loops = 2` and switching to decomposed grounded extraction (`W3_grounded_decomposed`) lifted end-to-end `Stage D JOINT` to `0.750 (12/16)` with **`0/64` Stage C symbolic solver errors** once extraction succeeded. Forensic auditing of the exact four remaining `W3_grounded` failure plays (`receipts/forensics/blc23_four_failure_forensics.json`) isolates two crisp, orthogonal extraction vulnerabilities:

1. **Stage A Surface Copy Drift (`3/4 = 75%` of all BLC-23 failures, all on `rewrite/unsat`):**
   - `BLC23_HOLD_R00_H1` (`H1_dispatch_vs_ledger`, `rewrite/unsat`): single-character clause-start capitalization edit (`; because Scrivener Fitch...` copied as `"Because Scrivener Fitch..."`, Levenshtein distance `1`, `polarity_correct = True`, `stage_c_exact_verified = True`).
   - `BLC23_HOLD_R03_H1` (`H1_dispatch_vs_ledger`, `rewrite/unsat`): identical single-character clause-start capitalization edit (`; because Scribe Puddle...` -> `"Because Scribe Puddle..."`, Levenshtein distance `1`, `polarity_correct = True`, `stage_c_exact_verified = True`).
   - `BLC23_HOLD_R10_H3` (`H3_corroboration_prose`, `rewrite/unsat`): two-character parenthesis-wrapper deletion (`(choosing Gamma for Scene 4 precludes choosing Delta for Scene 6) enters full binding force tonight.` copied without `(` and `)`, Levenshtein distance `2`, `polarity_correct = True`, `stage_c_exact_verified = True`).
   - **Key Insight:** Free-text verbatim copying forces an autoregressive model to reproduce punctuation wrappers and mid-sentence casing byte-for-byte across 30–50 output tokens. Every single one of those 3 failures had the **exact right legal polarity**, **exact right Stage C solution**, and an enclosing sentence `[S2]` whose unmodified text independently entailed `ACTIVE`.

2. **Stage B Two-Hop Alias-Swap Self-Contradiction (`1/4 = 25%` of all BLC-23 failures):**
   - `BLC23_HOLD_R14_H4` (`H4_indirect_alias_prose`, `orig/unsat`): the model copied the Act-3 operational update sentence **verbatim** (`edit_distance = 0`, `span = [447, 672]`), yet bound the decoy alias `"Copper Key Rule"` instead of the target alias `"Green Curtain Provision"`, predicting `binding: false` against `ACTIVE` (self-contradictory grounding).
   - **Key Insight:** Because `W3_incumbent` requested only ONE disposition sentence, the model never had to explicitly anchor the target prohibition `(Beta, 3rd -> Beta, 8th)` to its alias-definition sentence before evaluating Act Three.

---

## 2. The `B24` Structural Remedy: Strict Indexed Evidence-Binding + Semantic Validator v2

`BLC-24` replaces free-text verbatim copying with **Strict Indexed Evidence-Binding (`W4_strict_bound`)** while strictly preserving zero-fabrication guarantees and **raising** (not relaxing!) semantic verification rigor:

1. **Deterministic Sentence Indexing (`[S1]..[Sk]`) with Byte-Offset & SHA-256 Receipts:**
   - Before inference, `index_passage_sentences(passage)` segments every passage deterministically into unmodified substrings `[S1]..[Sk]` with exact `(span_start, span_end, sha256)` offsets (`passage[s0:s1] == text`).
   - The model emits compact `evidence_sentence_ids` (e.g., `["S2"]` or `["S2", "S4"]`) rather than re-typing 40–60 tokens of prose.
   - **Zero-Fabrication & Anti-Gaming Stage A Rules (`bind_sentence_ids_strict`):**
     * Eliminates capitalization, punctuation-wrapper, and ellipsis copy slips **by construction** (bound bytes come strictly from `passage[s0:s1]`).
     * Rejects non-list/empty IDs, malformed IDs, out-of-range IDs (`S0`, `S99`), and **full-passage stuffing** (`len(unique_ids) >= k` or `> 3`) so a model can never game recall by citing the whole passage.
   - **Measured Hardware Latency Advantage:** Citing compact sentence IDs instead of re-copying full sentences cuts generated output tokens and directly reduces measured NPU wall-clock latency (`max_new_tokens = 96` vs `135`).

2. **Mandatory Two-Hop Multi-Span Alias Binding (`R4`):**
   - On two-hop indirect-alias passages (`R4_bulletin_vs_protocol`), `W4_strict_bound` is held to a **strictly higher** Stage B bar than `W3_incumbent`:
     * `W4_strict_bound` MUST cite **BOTH** (i) the alias-mapping sentence ID matching the exact `(src_var, src_scene, tgt_var, tgt_scene)` of the queried prohibition AND (ii) the Act-3 disposition sentence ID governing that exact alias, PLUS bind the matching `target_alias_or_actor`.
     * Citing the Act-3 disposition sentence alone without the alias-mapping sentence fails Stage B with `MISSING_TWO_HOP_ALIAS_LINK`; naming the decoy alias fails with `alias_swap_detected = True` and `self_contradictory_grounding = True`.
   - **Fair Head-to-Head Discipline:** `W3_incumbent_blc23` is graded strictly on its **exact native `BLC-23` Stage A/B bar** (requiring only 1 verbatim disposition sentence, never penalized for lacking a 2nd sentence ID on `R4`), ensuring any gain by `W4_strict_bound` is conservatively measured against an unhandicapped incumbent.

3. **Zero-Oracle Deployable Proof-Carrying Gate (`W4_strict_proof_gate`, `MECHANISM-03` Discipline):**
   - `verify_deployable_proof(passage, pivot_query, model_json_ok, model_predicted_binding, evidence_sentence_ids, target_alias_or_actor)` takes **zero oracle labels** (`expect_binding` and `semantic_meta` do not even exist in its function signature!).
   - Using strictly the public `(passage, pivot_query)` and model output, it enforces Stage A span binding, detects two-hop alias definitions purely from passage text, verifies the alias-mapping tuple matches `pivot_query`, catches alias-swap mismatches, independently entails the cited spans' operative legal status (`ACTIVE` vs `VOID`), and **abstains cleanly (`ABSTAIN`, `0.000` false consistency)** on any Stage A failure, boilerplate/decoy citation, missing two-hop link, or self-contradiction.

---

## 3. Fresh Unseen Prose-Rewrite Cohort (`N = 16` Independent Roots = `64` Plays)

Zero templates, zero witnesses, zero aliases, and zero CSP hashes are reused from `BLC-17`–`BLC-23` (`0` overlaps with `BLC-17`'s `72`-world sealed reserve; `0` overlaps with `BLC-23`'s `16` quads; `64/64 = 100%` abstention by `BLC-21`'s parser; entity-scrubbed 4-gram Jaccard `0.0000` vs `BLC-21 N1–N3`, `0.0000–0.0120` vs `BLC-22 N4`, `0.0008–0.0155` vs `BLC-23 H1–H4`, and `0.0000–0.0135` across `orig` vs `rewrite`):

1. **`R1_telegram_vs_chronicle` (`4` quads):** Backstage Telegram Log vs inverted Theatrical House Chronicle (1-hop authority-gated repeal with natural semicolon causal clauses and parenthetical mandates).
2. **`R2_playbill_vs_deposition` (`4` quads):** Playbill Erratum Slip vs formal Sworn Deposition Transcript (1-hop authority-gated repeal).
3. **`R3_minutes_vs_letter` (`4` quads):** Rehearsal Board Minutes vs House Director's Correspondence Letter (dual-censor corroboration purely in prose).
4. **`R4_bulletin_vs_protocol` (`4` quads):** Backstage Stage-Cue Bulletin vs inverted Formal Rigging & Cue Protocol (two-hop named cue-alias + Act-3 ruling with randomized target/decoy definition order across roots).

---

## 4. Preregistration, Hardware-Only Cost Discipline & Replayability

All CPU forensics, fresh cohort freezing (`af66d6c5722ecbb3...`), `448`-case adversarial audit (`100.0%` precision & recall on both Stage B and zero-oracle deployable proof gate), DEV matched-budget lock (`BLC(12)` vs `EqCostRR(17)`), and unmodified `evalmath_preflight.py` (`bc45006d...`) DEV-64 calibration (`BLOCKED`) were frozen into `receipts/preregistration/blc24_preregistration_manifest.json` **before** executing a single prospective forward pass on frozen `Nanbeige 4.2-3B` (`n_loops = 2`, AMD XDNA2 NPU, `0 MiB` GPU VRAM, zero training, zero paid compute). All cost accounting reports directly measured hardware telemetry only (`inference_tokens`, `measured_npu_wall_s`, `measured_cpu_solve_ms` — zero modeled human review time) with deterministic `--replay-only` CPU verification.
