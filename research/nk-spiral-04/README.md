# NK-SPIRAL-04 — Live Prospective Prefix-Only Forecasting on 120 Fresh Nanbeige 4.3-3B Roots

Freezes the unmodified `NK-SPIRAL-03` 1D scalar `ProspectiveNKWBSObserver` (`NK_WBS_1d`, zero feature search, zero refitting) strictly on archived `nb43_44v` splits and executes **120 genuinely fresh disjoint Nanbeige 4.3-3B roots (`480` plays)** on the **AMD Ryzen AI XDNA2 NPU (`0.0 MiB` discrete GPU VRAM, `cuda_initialized = False`)** under a physical 3-stage split-execution barrier where every pre-terminal forecast is SHA-256 hash-chained and `os.fsync()`'d to disk strictly **before** the remaining layers and terminal LM-head answer execute.

## Artifacts
- [VERDICT.md](VERDICT.md) — Executive verdict, live fresh-root replication metrics, honest boundaries, and `EvalMath` status
- [REPORT.md](REPORT.md) — Full experimental report, physical causality receipts, coverage/abstention & per-regime tables
- [PREREGISTRATION.json](PREREGISTRATION.json) — Locked fresh seed bands, observer freeze rules, and 3-stage causality specification
- [beholder_export/prospective_nk_wbs.py](beholder_export/prospective_nk_wbs.py) — Unmodified `NK-SPIRAL-03 @ 2e1f31d3` pure-NumPy observer
- [src/fresh_stagecraft_generator.py](src/fresh_stagecraft_generator.py) · [src/freeze_observers_and_run_fresh_npu.py](src/freeze_observers_and_run_fresh_npu.py) · [src/evaluate_fresh_prospective_run.py](src/evaluate_fresh_prospective_run.py) · [src/make_plots_and_verdict.py](src/make_plots_and_verdict.py) — Reproducible fresh generator, 3-stage NPU runner, pure-CPU evaluator, and SVG generator
- [receipts/frozen_observers_manifest.json](receipts/frozen_observers_manifest.json) · [receipts/live_pre_terminal_forecasts.jsonl](receipts/live_pre_terminal_forecasts.jsonl) · [receipts/live_terminal_outcomes.jsonl](receipts/live_terminal_outcomes.jsonl) · [receipts/live_npu_run_receipt.json](receipts/live_npu_run_receipt.json) — Committed freeze manifest, hash-chained pre-terminal ledger (`2,400` lines), and separate terminal ledger (`480` lines)
- [receipts/nk_spiral_04_prospective_evaluation.json](receipts/nk_spiral_04_prospective_evaluation.json) · [receipts/nk_spiral_04_verdict.json](receipts/nk_spiral_04_verdict.json) · `receipts/evalmath/` — Full evaluation & `EvalMath --strict` receipts
- [plots/fig1_fresh_live_prospective_curves.svg](plots/fig1_fresh_live_prospective_curves.svg) · [plots/fig2_fresh_coverage_abstention_and_ood.svg](plots/fig2_fresh_coverage_abstention_and_ood.svg) · [plots/fig3_fresh_resolve_vs_rw_and_evalmath.svg](plots/fig3_fresh_resolve_vs_rw_and_evalmath.svg) — Deterministic SVG figures
- [tests/test_nk_spiral_04.py](tests/test_nk_spiral_04.py) · [SHA256SUMS](SHA256SUMS) — Verification suite and integrity manifest
