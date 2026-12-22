# BASIL-THETA-01: Frozen Pretrained Theta-200M Latent Optimization on Native Basil-1B

End-to-end differentiable weight-space programming of `Rhine-AI/basil-1b` (`1.0B` looped block-diffusion LM) through frozen pretrained `weightspacelabs/theta-200M` on a 4 GiB RTX 3050.

See [RESULTS.md](RESULTS.md) for full experimental findings, paired statistical tables, plots, and thermal/custody audits.

## Bundle Contents

- `basil_theta_bridge.py`: Exact packed `[x0; xt]` block-diffusion forward pass, two-stage chain-rule VJP (`BasilThetaBridge`), fused single-swap `theta_vjp_step_and_apply`, and `SafeThermalGuard`.
- `verify_bridge.py`: Phase 1 forward parity, anchored zero-init, finite-difference gradient agreement, and native Basil-1B tensor audits.
- `benchmark_optimizer_alignment.py`: Phase 1b matched-norm latent optimizer comparison (`Adam sign` vs `Steepest-Descent SGD` vs `Top-10% Sparse SGD`).
- `eval_datasets.py`: Strictly disjoint `train` / `val` / `test` / `gauntlet_dev` dataset builder with SHA-256 collision and `confirmatory_reserved` sealing assertions.
- `eval_basil.py` & `run_eval_suite.py`: Resumable live BF16 `PyTorchBlockEngine` (`gated_of`, `R=4`) exact-verifier evaluation harness with automatic `>55 W` thermal duty-cycle pacing.
- `train_basil_theta.py`: Multi-arm training runner (`theta_latent`, `direct_weight_adamw`, `theta_wrong_lape_sham`) with validation-only model selection and atomic checkpointing.
- `make_random_theta_sham.py`: Secant-calibrated realized-`rel_frob`-matched random-latent Theta sham builder.
- `analyze_results.py` & `generate_plots_basil_theta.py`: Exact McNemar / bootstrap paired statistics and pure-Python vector SVG plotter (`plots/fig1..fig4`).
- `test_basil_theta01.py`: Fast CPU-only verification suite (`python -m unittest research.bpd_foundations.basil_theta01.test_basil_theta01 -v`).
- `results/`: Sanitized numeric receipts (zero raw Basil generations or model weights) and `telemetry_audit_summary.json`.
- `BUNDLE_MANIFEST.json`: Cryptographic SHA-256 manifest of all bundle files and custody invariants.

## Reproducibility

```powershell
# 1. CPU unit tests (disjointness, sealing, diffusion mask, McNemar math, receipt thermal invariants, SVG XML)
python -m unittest research.bpd_foundations.basil_theta01.test_basil_theta01 -v

# 2. Recompute paired statistics & regenerate SVG figures from committed receipts
python -m research.bpd_foundations.basil_theta01.analyze_results --results-dir research/bpd_foundations/basil_theta01/results
python -m research.bpd_foundations.basil_theta01.generate_plots_basil_theta --results-dir research/bpd_foundations/basil_theta01/results --plots-dir research/bpd_foundations/basil_theta01/plots --primary-train-receipt research/bpd_foundations/basil_theta01/results/train_theta_core_coda_16win_v6.json
```
