# BLC-19 — Stagecraft: Compositional Narrative Extraction

Built on **`BLC-18 @ a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c`**, BLC-19 strips deterministic extractors of privileged familiarity with the generator's language (`L_seen` vs held-out `L_unseen`) and makes **discovering the latent CSP itself a multi-sentence compositional reasoning problem** across four discourse regimes:
- **`C0_direct_novel`:** Unseen dramaturgical syntax (`Tableau I..X`, litotes, passive bars) strictly unseen by frozen BLC-18 extractors.
- **`C1_indirect_obligation`:** 2-hop Dramatic Protocol chaining across separated script sections + untriggered/unenforced decoy protocols.
- **`C2_contradictory_testimony`:** Witness Provenance Registry (Sworn vs Impeached Perjurer vs 2-Warden Corroboration) with **zero `[Rumor]` lexical hedging tags**.
- **`C3_temporal_exception`:** Non-monotonic chronological decrees with later-act repeals and superseding edicts.
- **`C4_full_compositional`:** Joint `L_unseen` + `C1` + `C2` + `C3` in one play.

## Headline Outcomes
- **Zero-Familiarity Collapse:** Unmodified frozen `BLC-18` `evidence_grounded` collapses to **`0.000` (`Abst = 1.000`)** across `640` `L_unseen` worlds (`64` independent `10`-world roots) and **`0.250–0.313`** on `L_seen / C1`–`C4`.
- **Stage 2 Confidence Relaxation Neutralized:** Without lexical `[Rumor]` cues, confidence relaxation gives **`+0.0000`** rescue (`0/0/64` roots) for both exact search and bounded BLC.
- **Orthogonal Discourse Primitives:** Ablations verify independent gains for `C1` chaining (`+60.2 pp`, `-33.6 pp` FC), `C2` witness provenance (`+6.25 pp`, $p = 0.0078$), and `C3` temporal revision (`+6.25 pp`, $p = 0.0078$). `comp_full_plus_exact` (`0.997` Ver, `3.97 ms`) clears unmodified `EvalMath` (`bc45006d...`, `upper_sham_quantile = 0.30`) against both `frozen_blc18` (`+99.7 pp`) and `stateless_plus_blc_bounded` (`+30.8 pp`).
- **Live Zero-Shot 4B NPU Compositional Extraction (`Dory 1.0-4B`, AMD XDNA2 NPU, `0 MiB` GPU VRAM):** Across `192` balanced probes (`16` plays), frozen `Dory 1.0-4B` exhibited severe YES-bias (`97.9%` recall, **`4.2%` specificity, `0.435` AUROC**), exposing how end-to-end play accuracy (`68.8%`) can mask catastrophic Stage 1 grounding failure unless Stage 1 specificity/AUROC is scored separately.
- **Sealed Reserve Governance:** BLC-17's `72`-world reserve remains strictly unopened (`evaluated: false`).

## File Map
- [THEORY_NOTE.md](THEORY_NOTE.md) · [VERDICT.md](VERDICT.md) · [COUNTEREXAMPLES.md](COUNTEREXAMPLES.md)
- [stagecraft_compositional.py](stagecraft_compositional.py) — Compositional narrative renderer (`C0`–`C4`, `L_seen`/`L_unseen`).
- [stagecraft_comp_extractors.py](stagecraft_comp_extractors.py) — Frozen BLC-18 baselines, stateless lexical parser, compositional discourse ablations & multi-span provenance scorer.
- [qualify_blc19.py](qualify_blc19.py) -> `receipts/qualification/blc19_qualification_receipt.json`
- [run_blc19_eval.py](run_blc19_eval.py) -> `receipts/e2e_eval/`
- [run_blc19_npu_compositional.py](run_blc19_npu_compositional.py) -> `receipts/npu_compositional/blc19_npu_dory4b_summary.json`
- [test_blc19.py](test_blc19.py) · [generate_manifest.py](generate_manifest.py) · [SHA256SUMS.txt](SHA256SUMS.txt)

## Reproduction Commands
```bash
python -u mechinterp/bpd/experiments/blc19/qualify_blc19.py
python -u mechinterp/bpd/experiments/blc19/run_blc19_eval.py
python -u mechinterp/bpd/experiments/blc19/run_blc19_npu_compositional.py
python -u mechinterp/bpd/experiments/blc19/generate_manifest.py
python -m unittest -v mechinterp/bpd/experiments/blc19/test_blc19.py
```
