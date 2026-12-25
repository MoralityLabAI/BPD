# BLC-18 — Stagecraft: From Theatre to Constraints

End-to-end narrative-to-constraint reasoning evaluation built on **`BLC-17 @ 4b929d250dcdbd9ca49999e07db029d6d41862b1`**. Every non-oracle contestant receives **only the rendered theatrical play (`rendered_text: str`)**, never the canonical CSP, across a strictly separated 3-stage pipeline:

1. **Stage 1 (`stagecraft_extractor.py`):** Extract CSP + verbatim textual span citations (`rendered_text[s0:s1] == quote`) and purely observable lexical confidence tags.
2. **Stage 2 (`stagecraft_pipeline.py`):** Isolated resolution (prose-only, exact solver, equal-cost refinement, hard BLC, confidence-bounded BLC, plus matched-relaxation ablations) with **zero silent repair**. Oracle extraction (`ORACLE_CTRL_*`) is strictly separated and explicitly labeled as an upper-bound control.
3. **Stage 3 (`stagecraft_pipeline.py`):** Independent canonical replay verification (`StagecraftReplayEngine`) and mutually exclusive stage-by-stage error attribution.

## Core Findings (Summary)
- **Decisive Question Answer:** Upgrading Stage 1 to an evidence-grounded extractor overwhelmingly beats relying on BLC over imperfect extraction (`evid_plus_exact - surf_plus_blc_bounded = +54.7 pp`, `64/0/0` independent roots, `dFC = -8.2 pp`, clearing unmodified `EvalMath` `bc45006d...` `statistical_gate = READY_FOR_REVIEW`).
- **Matched-Relaxation Ablation:** Apparent FP robustness of bounded BLC on `A2_noisy_rumor` (`+31.8 pp` over hard exact) is causally driven by **evidence-confidence gating** (`para_plus_exact_bounded` gains `+56.8 pp` and beats `para_plus_blc_bounded` by `+25.0 pp`), while confidence relaxation **backfires** under mixed FN+FP (`surf_plus_blc_bounded` loses `-4.7 pp` verified and adds `+8.9 pp` FC).
- **MAM-02 3D Frontier:** End-to-end extraction overhead (`~9.3 ms`/play) makes `evid_plus_exact` (`1.000` Ver, `0.000` FC, `9.86 ms`) certifiably dominate `evid_plus_blc_bounded` (`0.769`, `0.002`, `11.00 ms`) across all `9` frontier slices; within the non-exact stochastic rollout class, grounded BLC still beats equal-cost refinement by `+12.3 pp` overall and `+19.6 pp` on `W=3`.
- **EvalMath Discrete Sham Ceiling Resolved:** Preregistered `9`-world independent root clusters (`N = 64 >= 59`, `576` unseen worlds) contract `upper_sham_quantile` from `1.000` to `0.3333` (`shuffled_blc`) / `0.2222` (`blc_seed`) without modifying `evalmath_preflight.py` (`bc45006d...`).
- **Live Read-Only XDNA2 NPU Check (`0 MiB` GPU VRAM):** Frozen `Nanbeige 4.2-3B` zero-shot rumor filtering on `28` `A2` lines yields `0.800` P / `0.727` R / `0.701` AUROC / `0.333` rumor specificity, confirming small neural models inhabit the mixed FN+FP regime.
- **Sealed Reserve Governance:** BLC-17's `72`-world reserve (`blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) remains strictly unopened (`evaluated: false`, `0` overlaps).

## File Map
- [THEORY_NOTE.md](THEORY_NOTE.md) — Formal 3-stage observability, Propositions 1–4, and continuous-root EvalMath proof.
- [VERDICT.md](VERDICT.md) — Complete `CLV-18` claim-local verdict, error decomposition, `MAM-02` frontiers, and NPU synthesis.
- [COUNTEREXAMPLES.md](COUNTEREXAMPLES.md) — Concrete live witnesses `W1`–`W6` (FP brittleness, FN false consistency, grounded K=4 BLC win, 4-style invariance break, zero-silent-repair, live NPU epistemic FP/FN).
- [stagecraft_narrative_v2.py](stagecraft_narrative_v2.py) — Ambiguity (`A0`/`A1`/`A2`) & dependency-distance (`D1`/`D2`/`D3`) controlled renderer.
- [stagecraft_extractor.py](stagecraft_extractor.py) — Strictly narrative-only Stage 1 extractors & atomic P/R/F1/citation auditor.
- [stagecraft_pipeline.py](stagecraft_pipeline.py) — Strictly isolated Stage 2 resolvers (with matched-relaxation ablations) & Stage 3 grader.
- [qualify_blc18.py](qualify_blc18.py) — Qualification gate (`10/10` PASS) -> `receipts/qualification/blc18_qualification_receipt.json`.
- [run_blc18_eval.py](run_blc18_eval.py) — Frozen `64`-root (`576`-world) eval + `128`-play cross-style invariance -> `receipts/e2e_eval/`.
- [run_blc18_npu_check.py](run_blc18_npu_check.py) — Bounded read-only XDNA2 NPU check + BLC-17 NPU synthesis -> `receipts/npu_check/`.
- [test_blc18.py](test_blc18.py) & [generate_manifest.py](generate_manifest.py) — Unit tests, hygiene audit, and `SHA256SUMS.txt`.

## Reproduction Commands
```bash
python -u mechinterp/bpd/experiments/blc18/qualify_blc18.py
python -u mechinterp/bpd/experiments/blc18/run_blc18_eval.py
python -u mechinterp/bpd/experiments/blc18/run_blc18_npu_check.py
python -u mechinterp/bpd/experiments/blc18/generate_manifest.py
python -m unittest -v mechinterp/bpd/experiments/blc18/test_blc18.py
```
