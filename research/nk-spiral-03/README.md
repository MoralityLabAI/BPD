# NK-SPIRAL-03 — Prospective Prefix-Only NK-WBS Observer

Strictly CPU-only (`0.0 MiB` GPU VRAM, `0` sealed reserve reads, no geometry tournament, no $\Omega/\zeta$ weighting) evaluation of a frozen, causally sealed prefix-only `NK-WBS` observer (`GL(r)`-invariant signed semantic witness) predicting wrong-basin convergence **strictly before the final visit or terminal LM-head verdict exists**, with calibrated coverage alongside abstention and exact `EvalMath --strict` (`bc45006d`) preflight receipts.

## Artifacts
- [VERDICT.md](VERDICT.md) — Executive verdict, honest negatives & boundaries, and Beholder recommendation
- [REPORT.md](REPORT.md) — Complete prospective prefix-only analysis, risk-coverage/abstention tables, and `EvalMath` breakdown
- [PREREGISTRATION.json](PREREGISTRATION.json) — Locked experimental specification, split boundaries, and constraints
- [beholder_export/prospective_nk_wbs.py](beholder_export/prospective_nk_wbs.py) — Pure-NumPy `ProspectiveNKWBSObserver` (`0.10-0.25 ms/traj` CPU, enforced causality barrier, exact `GL(r) x R^r` invariance)
- [beholder_export/PROSPECTIVE_CONTRACT.json](beholder_export/PROSPECTIVE_CONTRACT.json) · [beholder_export/EXPORT_README.md](beholder_export/EXPORT_README.md) — Machine-readable contract and Beholder Stage-2 usage guide
- [src/run_nk_spiral_03_prospective_prefix.py](src/run_nk_spiral_03_prospective_prefix.py) · [src/bank_loader_firewall.py](src/bank_loader_firewall.py) · [src/make_plots_and_verdict.py](src/make_plots_and_verdict.py) — Reproducible CPU audit, sealed-reserve firewall, and deterministic SVG plot/verdict generators
- [receipts/nk_spiral_03_prospective_audit.json](receipts/nk_spiral_03_prospective_audit.json) · [receipts/nk_spiral_03_verdict.json](receipts/nk_spiral_03_verdict.json) · `receipts/evalmath/` — Full empirical & `EvalMath --strict` receipts
- [plots/fig1_prospective_prefix_curves.svg](plots/fig1_prospective_prefix_curves.svg) · [plots/fig2_coverage_abstention_risk.svg](plots/fig2_coverage_abstention_risk.svg) · [plots/fig3_wrong_basin_anticipation_and_evalmath.svg](plots/fig3_wrong_basin_anticipation_and_evalmath.svg) — Deterministic SVG figures
- [tests/test_nk_spiral_03.py](tests/test_nk_spiral_03.py) · [SHA256SUMS](SHA256SUMS) — Verification suite and integrity manifest
