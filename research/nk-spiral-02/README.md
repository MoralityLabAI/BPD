# NK-SPIRAL-02 — Semantic Transport and Wrong-Basin Separation

CPU-only theory, Lean 4.35.0 formalization (`27/27` declarations, zero `sorry`), archived-bank conditioning audit (`Nanbeige`, `Inky`, `Basil`, `NK-RIVER` `pairs.jsonl`; `0.0 MiB` GPU VRAM; `0` sealed reads; `0` $\Omega/\zeta$ revisited), and pure-NumPy Beholder observable export (`NK-SPIRAL-02-BEHOLDER-OBSERVABLE-CONTRACT/v1`).

## Start Here
- **[`VERDICT.md`](VERDICT.md)** — `HOLD_DEV_BLOCKED_THEORY_LEAN_AND_WITNESS_EXPORT_VALIDATED` (`EvalMath` `0/11` READY).
- **[`THEORY.md`](THEORY.md)** & **[`PROOFS.md`](PROOFS.md)** — Leaky approximate semiconjugacy, explicit successive chart-change bounds, `WBI` impossibility theorem, and minimality/dark-fiber iff boundary of the 1D signed contragredient semantic witness (`NK-WBS`).
- **[`formal/NkSpiral02/SemanticTransport.lean`](formal/NkSpiral02/SemanticTransport.lean)** — Pure Init-only Lean 4.35.0 (`2,802` lines, `27/27` verified, `#print axioms` audited in `receipts/lean_audit_receipt.json`).
- **[`REPORT.md`](REPORT.md)** — Full empirical results conditioned on visit clock + baseline confidence, honest counterexamples, and SVG plots.
- **[`beholder_export/EXPORT_README.md`](beholder_export/EXPORT_README.md)** — Pure-NumPy export (`nk_wbs_observable.py` + `OBSERVABLE_CONTRACT.json`) for the next Beholder training stage.

## Verify
```bash
python -u research/nk-spiral-02/tests/test_nk_spiral_02.py
```
