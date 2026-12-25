# BLC-22 — Stagecraft: Independent Narrative Construction & Six-Architecture AMD XDNA2 NPU Evaluation on the Frozen BLC-21 Quad Contract

**Frozen Contract Pin:** `BLC-21 @ 805f235debc3394838014013308c94231489cecf` (`stagecraft.cb22_evalmath_handoff.v2`, `handoff_sha256 = f43a4668982e0a2e8b677f7661c5848ebfd6a2023fcd05746e9b4f2cbbd2336d`)  
**Zero New Scoring Machinery:** Reuses `BLC-21`'s exact Quad metrics, Anti-Goodhart Gate, and $M_{\mathrm{SNR}}$ verbatim.  
**Sealed Reserve:** `BLC-17` `72`-world reserve (`../blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json`) strictly **unopened (`evaluated: false`)**.  
**Unmodified Preflight:** `evalmath_preflight.py` exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`.

## Key Files

- Design, Provenance & Verdict: [`THEORY_NOTE.md`](THEORY_NOTE.md), [`VERDICT.md`](VERDICT.md)
- Unified 6-Architecture AMD XDNA2 NPU Adapter (`0 MiB` GPU VRAM): [`npu_panel_adapter.py`](npu_panel_adapter.py)
- Audited Independent Narrative Corpus Builder (`12` roots = `48` plays): [`build_independent_corpus.py`](build_independent_corpus.py) -> [`receipts/indep_corpus/blc22_independent_narrative_corpus.json`](receipts/indep_corpus/blc22_independent_narrative_corpus.json)
- Six-Model XDNA2 NPU Panel (`576` live probes): [`run_blc22_model_panel.py`](run_blc22_model_panel.py) -> [`receipts/model_panel/blc22_six_model_npu_quad_panel.json`](receipts/model_panel/blc22_six_model_npu_quad_panel.json)
- Elastic `n_loops` Sweep & Generative JSON Dual-Side Evidence Extraction Ablations: [`run_blc22_ablations.py`](run_blc22_ablations.py) -> [`receipts/ablations/blc22_recurrence_and_extraction_ablations.json`](receipts/ablations/blc22_recurrence_and_extraction_ablations.json)
- Integrity & Tests: [`test_blc22.py`](test_blc22.py), [`generate_manifest.py`](generate_manifest.py), [`SHA256SUMS.txt`](SHA256SUMS.txt)

## Reproducibility

```bash
python -m unittest -v mechinterp/bpd/experiments/blc22/test_blc22.py
python mechinterp/bpd/experiments/blc22/generate_manifest.py
```
