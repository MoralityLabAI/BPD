# BPD-RLG-01: recurrent length generalization (development only)

2026-12-11. Authorized repo MoralityLabAI/BPD, dedicated branch research/bpd-rlg01-20261211. RLG avoids collision with historical BPD-LG-01 Lean curriculum. No protected roots, external checkpoints, GPUs, or API spend. Motivating paper: Kamber and Parhi, [arXiv:2611.35584](https://arxiv.org/abs/2611.35584), whose trainable linear RNN/gradient-descent edge-of-stability finding is not tested as a faithful replication here.

## Method
12 independent synthetic teacher/init roots (seeds 26012100..26012111), each with a two-dimensional unit-radius rotation teacher (angle uniform 0.20..1.25 radians), 10-dimensional student, fixed coordinate embedding B and readout C=B^T. Fit C A^k B to teacher rotation powers for k=1..6, 100 common warmup steps at LR .025, then 800 full-batch GD steps. No stochastic optimizer. All arms have identical steps and parameter count, not matched terminal losses. LRs .025/.1/.25 and .1->.025 (at step 400). Target: rank-2 top right singular directions of stacked C A^k restricted to ker C at the common warm checkpoint, k=1..6. Freeze basis before evaluation. This is a linear observability-inspired proxy, not native BPD parameter decomposition. Regularize 0.02 ||A U||_F^2/rank with base LR; two independent Haar-random rank-2 hidden directions and full hidden-subspace rank-normalized penalty as controls. The training penalties have matched coefficient/rank normalization, not matched cumulative weight displacement or penalty gradients. Full-rank control is a stronger null than random low-rank. Post-training edit baseline A by -0.05 ||A||_F * A U U^T / ||A U U^T||_F; rank and Frobenius displacement matched (max error 4.17e-17). No state-space causal ablation, no train-loss-matched checkpoints, no learned B/C or nonlinear/AdamW models. Full A spectral radius, not paper's controllable/observable restriction. Evaluate 256 fresh unit-circle inputs per root, exact quadrant agreement at depths 6,8,16,32,64,128. All results are development-exposed. Root is independent unit; loops, inputs and arms repeated within root. All 96 fits completed. No missing edit arms.

## Results
Accuracy (%) by depth (see integer counts for all roots):
|arm|6|8|16|32|64|128|mean train loss|mean full rho|median hidden-to-readout gain at 64|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|low|98.93|96.61|78.61|76.37|56.45|50.16|.00075993|1.01897|2.21642|
|base|99.54|97.43|85.55|69.89|47.23|21.52|.00008368|1.00178|.88297|
|high|96.68|96.19|92.02|83.59|66.44|33.17|.00073105|1.00173|.30613|
|anneal|99.51|96.88|83.33|66.21|41.44|20.51|.00016084|1.00417|.96698|
|target|99.71|99.22|97.17|93.03|85.64|73.93|.00002841|.99623|.23452|
|random1|99.64|98.63|92.61|84.90|68.65|43.88|.00004705|.99436|.52673|
|random2|99.51|98.34|93.49|85.81|66.73|47.75|.00005473|1.00418|.61449|
|isotropic|99.71|99.38|97.75|93.39|88.05|74.74|.00002871|.99714|.35424|

At 128, target vs baseline +52.4089pp (descriptive root bootstrap 95% interval +29.036..+74.935; 10 wins/1 loss/1 tie); target vs random1 +30.0456pp; target vs random2 +26.1719pp; target vs full hidden -0.8138pp (descriptive interval -13.770..+10.124). These are unadjusted exploratory intervals, not prospective inference. Targeted penalty improves mean training loss relative to baseline, confounding mechanism. High LR exceeds baseline at depth 64; no monotonic LR effect, no Hessian/EOS audit. Post-training equal-Frobenius edit accuracy at depth 128: target 24.25%, random1 28.97%, random2 31.09%. Target minus mean random -5.778pp (depth 64: -5.078pp). The post-training directional hypothesis receives no positive pilot signal. Full hidden penalty rivals targeted training, so specificity is unresolved.

## EvalMath
Read root AGENTS and EvalMath skill; use source-identical preflight.py (Git blob bc45006d675378ab963aae42dd3270939e25e150). Both retrospective pilot lanes strictly exit 2, confirmation_authorized=false, statistical_gate=BLOCKED. Primary planning contrast target minus mean random at depth 128, random1-random2 matched sham difference, scientific floor 8pp, hypothetical target 20pp, resolution 1/256, illustrative 48-comparison future planning family, 64 proposed confirmation units. These planning values chosen for development; no preregistered familywise inference across this exploratory grid. 12 independent roots, 95/95 sham floor unavailable (59 minimum), no sealed fresh confirmation split.
- Training: +28.1087pp mean, root sigma .35219, worst observed sham 30.0781pp, CALIBRATE_SHAMS; approximate 147 roots conditional on uncalibrated 8pp floor; no authorization. Heldout unsealed, sham quantile uncalibrated, proposed 64 underpowered.
- Edit: -5.7780pp mean, root sigma .22093, worst observed sham 82.4219pp, NO_POSITIVE_PILOT_SIGNAL; no positive directional effect. Heldout unsealed, sham quantile uncalibrated, effect below floor.
- Evidence class: synthetic development pilot only. Do not treat as trained transformer mechanism, equivalence, or replication of the paper.

## Reproducibility
Local Python 3.13.5, NumPy 2.3.5, CPU, OPENBLAS_NUM_THREADS=1. pilot.py includes finite-difference gradient, orthogonality/nullspace, edit dose and batch parity assertions, passed both runs; py_compile passed. Full JSON regenerated byte-identically on same host.
- pilot.py SHA256 fdb60afe440e2af70703d4fe4a8abb3d7e23a2e918e785fcfb8f56522dd10cbd
- Original results.json SHA256 e37360128d1452d18d2c5d73ca1a8c17965261b47eb705d7b7b833ebe9648a98
- accuracy_counts.csv contains exact integer numerator counts for all 12 roots, 8 fit + 3 edit arms, 6 depths, denominator 256. Replay with python replay.py to produce full detailed receipt and preflight inputs/outputs, checking every count. Exact floating-point cross-host portability remains untested. Hosted CI not run locally. No scientific confirmation.
- Local full JSON and preflight receipts retained separately in the transfer bundle; repository stores the compact lossless accuracy counts and regeneration code.

## Next
Design fresh development roots with train-loss-matched checkpoints plus compute-matched reporting, track Hessian sharpness and per-mode phase error, exact finite-time singular gain, and compare stronger isotropic/orthogonal/task-state-preserving regularization. Introduce nonlinear tied-core and AdamW in a separate preregistered CPU study with native BPD factor-level attribution, task-null perturbations and matched state displacement plus full-head parity. Separate error correction from reduced corruption; require coda readout parity and actual task outcomes. Fix the identifiability challenge before GPU use. Keep prior sealed cohorts untouched and acquire independent sham calibration prior to any confirmation protocol.
