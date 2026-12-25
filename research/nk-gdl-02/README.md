# NK-GDL-02 — Perspectival Transition Atlas

Local context-indexed semantic charts, five-level representational similarity lattice decomposition, common-error vs. common-success stratification, and `sorry`-free Lean 4.35.0 conditional foundations across three frozen looped architectures (`Dory 1.0-4B`, `Huginn-0125`, and `Basil-1B`).

- **Overall Verdict:** [`HOLD_DEV_BLOCKED`](VERDICT.md) (`0/20` `EvalMath` `READY`; `15/184` `RELIABLE_SHARED`, `19/184` `COMMON_ERROR_MIRAGE`, `9/184` `CHART_DISAGREE`, `141/184` `ABSTAIN_UNSUPPORTED`; all 5 sealed reserves `SEALED_UNTOUCHED`; `0.0 MiB` discrete GPU VRAM; `0` training).
- **Start here:** [`VERDICT.md`](VERDICT.md) · [`REPORT.md`](REPORT.md) · [`THEORY.md`](THEORY.md) · [`PREREGISTRATION.json`](PREREGISTRATION.json)

## Directory Map

| Path | Description |
| :--- | :--- |
| [`THEORY.md`](THEORY.md) | Formal theory of perspectival transition atlases, partial projections $\pi_{m,r} : V_{m,r} \to \mathrm{Option}\,S_o$, five-level similarity lattice, and four-valued cell verdicts. |
| [`PREREGISTRATION.json`](PREREGISTRATION.json) | Preregistered hypotheses `H1–H4`, stopping gates `G0–G4`, and frozen anchor hashes locked before any model runs. |
| [`VERDICT.md`](VERDICT.md) | Non-compensatory verdict scorecard, 184-cell atlas counts, and BPD strategic decision. |
| [`REPORT.md`](REPORT.md) | Full receipt-pinned empirical and formal report embedding SVG figures. |
| [`lean/NkGdl02/PerspectivalAtlas.lean`](lean/NkGdl02/PerspectivalAtlas.lean) | `10/10` kernel-verified `sorry`-free Lean 4.35.0 theorems (`lean/lean-toolchain` pinned to `v4.35.0`). |
| [`src/lattice_and_atlas_core.py`](src/lattice_and_atlas_core.py) | Shared CPU core for calibrated whitening, partial charts, 5-level lattice metrics, `2×2` outcome stratification, `MAM-02`, and `EvalMath` preflight runner. |
| [`src/run_collect_blc21_npu_atlas.py`](src/run_collect_blc21_npu_atlas.py) | Suite 1 read-only AMD XDNA2 NPU quad generator and deterministic activation collector (`Dory 1.0-4B`, `Huginn-0125`). |
| [`src/run_suite1_npu_atlas.py`](src/run_suite1_npu_atlas.py) | Suite 1 multi-architecture atlas, `BLC-21` 4-axis audit, `2×2` common-error analysis, and 12 `EvalMath` preflights. |
| [`src/run_suite2_basil_and_fixtures.py`](src/run_suite2_basil_and_fixtures.py) | `CE-GDL2-1..5` counterexamples, 128-case classifier audit, Suite 2 `Basil-1B` 176-cell atlas, and 8 `EvalMath` preflights. |
| [`src/run_nk_gdl_02_master.py`](src/run_nk_gdl_02_master.py) | Master verdict integrator writing [`receipts/nk_gdl_02_verdict.json`](receipts/nk_gdl_02_verdict.json). |
| [`src/make_plots_nk_gdl_02.py`](src/make_plots_nk_gdl_02.py) | Generates the three SVG figures in [`plots/`](plots/). |
| [`tests/test_nk_gdl_02.py`](tests/test_nk_gdl_02.py) | Regression, optional live Lean 4.35.0 recompile (`LEAN_BIN`), custody, counterexample, LF, and zero-local-path hygiene suite. |
| [`receipts/`](receipts/) | All JSON verification receipts (`nk_gdl_02_verdict.json`, `lean_verification.json`, `lattice_counterexamples_receipt.json`, `suite1_*`, `suite2_*`, and `evalmath/*.json`). |
| [`plots/`](plots/) | Three publication-grade SVG figures referenced in [`REPORT.md`](REPORT.md). |
| [`SHA256SUMS`](SHA256SUMS) | Canonical LF SHA-256 manifest matching Git blob digests 1:1. |

## Verification Commands

```bash
# 1. Verify Lean 4.35.0 theorems (0 warnings, sorry-free)
lean -DwarningAsError=true research/nk-gdl-02/lean/NkGdl02/PerspectivalAtlas.lean

# 2. Rebuild master verdict & SVG plots from committed JSON receipts
python -u research/nk-gdl-02/src/run_nk_gdl_02_master.py --study-dir research/nk-gdl-02
python -u research/nk-gdl-02/src/make_plots_nk_gdl_02.py --study-dir research/nk-gdl-02

# 3. Run full regression, live Lean, custody, counterexample & hygiene test suite
LEAN_BIN="$(which lean)" python -u research/nk-gdl-02/tests/test_nk_gdl_02.py
```
