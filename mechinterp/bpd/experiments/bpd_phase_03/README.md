# BPD-PHASE-03: objective-conditioned spectral transport

**Verdict: REDESIGN_OR_PILOT_ONLY.** Local CPU development run on three frozen PHASE-02b routing-biased surrogate checkpoints (seeds 739, 853, 967), not production BPD/Inkling checkpoints. All four corruption magnitudes were run; fractions 1.5 and 2.0 met the preregistered competence/repair-opportunity gates for all three models. The fit, dev, and readout roots were checked against prior phase-02 roots and each checkpoint's training roots. They use separate seed offsets. The study was unsealed and adaptive across earlier phases.

## Results

Six eligible conditions, 1,152 distinct roots, 2,304 paired root-dose cases, baseline 1,976 correct. All seven non-oracle arms caused zero clean harms across the eligible cases (also zero in the other six conditions). Exact undo is a privileged unequal-dose control. All other edit arms used the same fixed L2 dose. Calibration gradients use known terminal targets, but learned readout policies depend only on observed h4. Isotropic L2 is the cost metric, so the rank-three objective basis is the leading right singular subspace of calibration gradients; the high-GEVP comparator still uses empirical feature moments. Calibration labels are not provided to readout policies. The full-rank gradient arm is a capacity diagnostic, not a rank-matched comparator.

| Arm | Repairs | Harms | Net |
|---|---:|---:|---:|
| Objective rank 3 | 54 | 56 | -2 |
| Random rank 3 gradient | 22 | 24 | -2 |
| Denoising rank 3 | 26 | 25 | +1 |
| High GEVP shrinkage | 29 | 49 | -20 |
| Sign flip | 52 | 64 | -12 |
| Shuffled | 44 | 62 | -18 |
| Full gradient | 50 | 54 | -4 |
| Matched-dose oracle | 72 | 3 | +69 |
| Exact undo | 328 | 0 | +328 |

Objective minus zero edit: -0.0868 pp, conditional paired root-cluster bootstrap interval [-0.9983,+0.8681] pp. Objective minus denoise: -0.1302 pp [-1.1285,+0.8691]. Objective minus high GEVP: +0.7813 pp [-0.2604,+1.8229]. Objective minus random gradient: 0 pp [-0.8247,+0.8247]. No rank-matched advantage of at least 2 pp, and two checkpoint effects versus zero were negative. Clean safety passed. Confidence intervals are conditional on the three trained checkpoints; they do not certify population generalization or equivalence.

## Derivative diagnostic

The top-three gradient subspace captured median 99.9988% of squared calibration gradient energy in eligible conditions. Nevertheless the median dev central-difference relative RMSE was 140.5 (ratio, not percent), median full-dose relative remainder 7.09e6 and median sign agreement 21.875%. The gradient norms are often extremely small, making relative denominators and direction normalization unstable. FP32 cancellation and saturation can contribute to these diagnostics, and the pilot does not separate them from genuinely nonlinear effects. The first attempted run stopped at a dose assertion: the 1e-12 normalization floor shrank some random-gradient controls. It was removed before the completed readout; finite nonzero directions were normalized exactly. This is an implementation correction, not a hyperparameter sweep. Near-zero direction reliability remains unaddressed. The next registered study should evaluate FP64 derivative sweeps, finite-dose secant supervision, and an abstention gate on directional signal, then compare graph-context policies and denoising on fresh roots.

## Replay

Run with the PHASE-02 routing_extension checkpoints and trace files present. From the experiment parent directory, `python bpd_phase_03/run.py` generates all twelve conditions; `python bpd_phase_03/audit.py` replays the archived predictions, root IDs, dose, counts, derivative diagnostic arithmetic and paired bootstrap summary. The audit passed 12/12 conditions locally. It does not independently refit the policy or verify the derivative model; no formal Lean or external EvalMath check was run. The runner uses local CPU PyTorch and the requirements of PHASE-02. Runtime 3.4196 s, peak RSS 420108 KiB. Keep archived receipts before regenerating. The branch includes source, protocols, reports and numerical receipts; binary checkpoints and NPZ arrays are separate local artifacts and must be restored or regenerated before full frozen replay. No hosted CI completed in this run.
