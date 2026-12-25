# NIETZSCHE-KEY-01 — Recurrent-Phase Representation Stability on Basil-1B

**Status:** `HOLD_STOPPED_AT_DEV_NO_RELIABLE_BENEFIT_OVER_SIMPLE_CONTROLS`  
**Confirmation Splits (`confirm_seen_72`, `confirm_unseen_72`):** Strictly sealed (`0` runs executed).  
**Scope:** Visit-resolved representation stability atlas and Bottleneck Autoencoder (BAE) feasibility verdict on official frozen BF16 `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` ($P_2 R_5^4 C_7$, `29` executed blocks/forward pass). Read-only inspection only; zero steering, zero latent communication, and **no production safety claim**.

## Key Entry Points

- **Full Report:** [`REPORT.md`](REPORT.md)
- **Preregistration & Stopping Rule:** [`PREREGISTRATION.json`](PREREGISTRATION.json)
- **Disjoint Splits Custody Manifest (`396` roots, `0` overlaps):** [`SPLITS_MANIFEST.json`](SPLITS_MANIFEST.json)
- **SHA-256 Custody Ledger:** [`SHA256SUMS`](SHA256SUMS)

## Directory Layout

- `src/` — Deterministic procedural workload & exact oracles (`workload.py`), CPU prep (`run_prepare_cpu.py`), low-RAM Triton-free read-only Basil BF16 tracer & determinism qualifier (`basil_readonly.py`), bounded GPU collector (`run_collect_gpu.py`), 2D stability atlas + readout/BAE/control & EvalMath analysis (`analysis.py`, `run_analyze_cpu.py`), and SVG plotting (`make_plots.py`).
- `tests/` — CPU unit and synthetic end-to-end pipeline verification (`test_nietzsche_key_01.py`).
- `receipts/` — Complete structured JSON receipts:
  - `hardware_vramorama_preflight.json` (sanitized disk/GPU/VRAMorama preflight)
  - `determinism_qualification.json` (`Q1`–`Q4` results)
  - `collection_custody_dev.json` (`pre == post` checkpoint & parameter digests, `confirmation_splits_touched = false`)
  - `behavioral_summary.json` (independent verified task competence)
  - `stability_atlas.json` (2D recurrent-depth × diffusion-timestep CKA/cosine/contraction/effective-rank/SNR atlas)
  - `readout_comparison.json` (ordinary visit-wise, shared, PCA, BAE linear/1-bit, random subspace, shuffled-phase post-fit & refit, output-only, LODO, global shared)
  - `diagnostic_confound_audit.json` (post-hoc dev audit of domain-difficulty shortcut and `S1` lexical cues)
  - `bae_feasibility_verdict.json` (G0–G3 gates, paired bootstrap CIs, final verdict)
  - `evalmath_{input,preflight}_{diff_t16,prefill_last}_{oracle,brier}_{seen,unseen}.json` (`8/8` official upstream `EvalMath` `preflight.py --strict --report` inputs and outputs)
- `plots/` — 4 vector figures (`fig1_stability_atlas_2d.svg`, `fig2_readout_comparison_seen_unseen.svg`, `fig3_recon_vs_behavioral_sufficiency.svg`, `fig4_behavior_and_coverage.svg`).

## Quick Verification (CPU)

```bash
cd research/nietzsche-key-01
python -m tests.test_nietzsche_key_01
sha256sum -c SHA256SUMS
```
