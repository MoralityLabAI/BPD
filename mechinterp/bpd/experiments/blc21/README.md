# BLC-21 — Stagecraft: Evidence-Checked Directed Paired Flips, Meaning-Preserving Rewrite Invariance & Audited Authorship Independence

**Foundation Pin:** `BLC-20 @ caa66b34afe8cfe64221d0776493f895c34ab63b`  
**Sealed Reserve:** `BLC-17` `72`-world reserve (`../blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) strictly **unopened (`evaluated: false`)**.  
**Unmodified Preflight:** `evalmath_preflight.py` exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`.

## Overview

`BLC-21` upgrades Stagecraft from `BLC-20`'s minimal-edit paired twins to **4-play Quads** $(W^+_{\text{orig}}, W^-_{\text{orig}}, W^+_{\text{rew}}, W^-_{\text{rew}})$ enforcing three strict requirements simultaneously:

1. **Evidence-Checked Directed Paired Flips:** Credits a flip ONLY when $W^+$ (`SAT`) returns a replay-verified canonical assignment AND verbatim void-side textual evidence explaining why $r_{\mathrm{piv}}$ does not bind, AND $W^-$ (`UNSAT`) returns `UNSAT` AND verbatim active-side textual evidence explaining why $r_{\mathrm{piv}}$ binds.
2. **Complementary Meaning-Preserving Rewrite Invariance:** Credits a contestant ONLY when it flips on both `orig` and `rewrite` AND remains invariant (`status`, `verified`, canonical `assignment`) across meaning-preserving rewrites (`#1/#2 -> #11/#12`, swapped codewords, reordered bullets/sections on `N1–N3`; **Author Pack A Epistolary Letter** vs **Author Pack B Legal Continuity Audit Memorandum** on `N4`).
3. **Quantitatively Audited Authorship Independence:** Empirically verifies `N4` independence via entity-scrubbed 3/4-gram Jaccard overlap (`0.00020` vs `N1–N3`; `0.00000` between `N4_A` and `N4_B`), structural-template marker Jaccard (`0.00000`), zero-shot BoW transfer AUROC (`0.582` / `0.540`), and `0.000` cross-author deterministic parser transfer (`Abst = 1.000`).

## Key Files

- Theory & Counterexamples: [`THEORY_NOTE.md`](THEORY_NOTE.md), [`COUNTEREXAMPLES.md`](COUNTEREXAMPLES.md), [`VERDICT.md`](VERDICT.md)
- Quad-Play Generator & Authorship Auditor: [`stagecraft_quad_plays.py`](stagecraft_quad_plays.py)
- Dual-Side Evidence Extractors, Adversarial Controls & Stage 3 Grader: [`stagecraft_quad_extractors.py`](stagecraft_quad_extractors.py)
- Qualification Gate (`32` quads = `128` plays): [`qualify_blc21.py`](qualify_blc21.py) -> [`receipts/qualification/blc21_qualification_receipt.json`](receipts/qualification/blc21_qualification_receipt.json)
- `64`-Root Quad Evaluation (`512` quads = `2,048` plays) & **`CB22-BLC` / `EvalMath` Handoff v2**: [`run_blc21_eval.py`](run_blc21_eval.py) -> [`receipts/e2e_eval/blc21_e2e_summary.json`](receipts/e2e_eval/blc21_e2e_summary.json), [`receipts/e2e_eval/cb22_evalmath_handoff_v2.json`](receipts/e2e_eval/cb22_evalmath_handoff_v2.json)
- Live Dual-Model XDNA2 NPU Check (`0 MiB` GPU VRAM): [`run_blc21_npu_quads.py`](run_blc21_npu_quads.py) -> [`receipts/npu_invariance/blc21_npu_dual_quads_summary.json`](receipts/npu_invariance/blc21_npu_dual_quads_summary.json)
- Verification & Integrity: [`test_blc21.py`](test_blc21.py), [`generate_manifest.py`](generate_manifest.py), [`SHA256SUMS.txt`](SHA256SUMS.txt)

## Reproducibility

```bash
python mechinterp/bpd/experiments/blc21/qualify_blc21.py
python mechinterp/bpd/experiments/blc21/run_blc21_eval.py
python -m unittest -v mechinterp/bpd/experiments/blc21/test_blc21.py
python mechinterp/bpd/experiments/blc21/generate_manifest.py
```
