# TRMP-GYM-02D and 03A: outcome gate and CPU autograd

## 02D: counterfactual outcome target
The previous alignment target was insufficient. Start from fixed four-round truncated BPTT and compare two candidate equal-round exchange schedules (strict reversal detector and broader weak/reversal detector, at most four exchanges of two rounds). Fit 12-feature ridge to same-state validation-loss reduction relative to fixed, using actual alternate SGD updates and separate IID validation batches. Use randomized development trajectories to expose the model to policy-induced state changes. No test labels or full-gradient oracle enter the evaluated controller.

16 fit roots, 504 counterfactual labels, 12 distinct threshold calibration roots. Fit costs: 4,608 training-example forwards, 25,344 validation-example forwards, 26,464 backward example-rounds, 2,678 proposal sort comparisons. Seven thresholds searched, calibration uses final IID loss only. Threshold .0005 selected by largest positive mean-minus-two-SE heuristic. This is a tuning rule, not an uncertainty guarantee. The later 8 exploratory roots are distinct from fit/calibration and the reserved confirmation seeds.

| Arm | OOD accuracy | OOD loss |
|---|---:|---:|
| Fixed | 88.23% | .404314 |
| Full (LR .11) | 88.67% | .424796 |
| Strict | 88.09% | .405382 |
| Broad | 87.16% | .416454 |
| Learned gated | 88.57% | .400264 |
| Same-dose sham | 87.06% | .412385 |
| Learned threshold 0 | 87.60% | .412276 |

Gated vs fixed +0.342 pp (4/8 wins, 1 tie); gated vs sham +1.514 pp (5/8 wins). The gate has 360 average prediction MACs, 159.5 sort comparisons, 1152 recorded trace reads, and 25 average exchanges/root, plus candidate enumeration and feature extraction overhead. Same scheduled 1152 backward rounds for all non-full arms, not equal end-to-end compute. The complete fit/calibration costs and rows are in receipt_outcome.json; overhead amortization has not been established. No claim of a deployable speed advantage. Gated controller fell short of the prior suggested +2 pp floor against fixed and sham. Do not open confirmation. JS execution in a sandbox; Node replay still pending.

## 03A: independent actual PyTorch CPU run
Executed torch_pilot.py locally with torch 2.10.0+cpu, 1 intraop thread, 1 interop thread. Git blob hash of committed source exactly matches executed source: ff59bbf02bf7427e2ebb99f7319b7eef83397de8. Compact receipt contains tuning IID losses, per-root correct counts, OOD losses, rounded training times, exchange doses and paired effects. Full original local JSON SHA256 6e0eee641ac023c70a385b5cdc8866d84ee636ada6fd8f262c3bc6e15af2a94c; it is supplied in the downloadable archive separately. Recreate it with python torch_pilot.py > receipt_torch.json; measured times and platform-dependent floating point may differ.

Scalar manual reverse recurrence matches torch float64 autograd in 756 elements across 9 graphs and 6 horizons. Max absolute error 2.22e-16; 54 forward-logit parity comparisons. Separate wider model: shared 16-dim trainable node state and answer state, 1169 parameters, independent integer recurrence for terminal gain labels. Six wider-model forward parity checks across horizons. 24 batches of 16, 8 independent fresh teacher/data/model initialization roots, 256 OOD examples/root. Dense adjacency; fixed graph structure, no upstream model import or BPD decomposition. No GPU used. Peak whole-process RSS 340228 KiB (332.25 MiB). Three tuning roots, 3 learning rates per fixed/full family, choose independently by IID loss: fixed .11, full .22. Random/trace/sham use fixed's LR; these arms were not separately tuned.

| Arm | OOD accuracy | OOD loss | Mean training-loop seconds | Backward example-rounds |
|---|---:|---:|---:|---:|
| Fixed | 86.035% | .333319 | .050965 | 1536 |
| Full | 87.598% | .375022 | .074228 | 3840 |
| Random half 2/half 6 | 88.379% | .317151 | .081151 | 1536 |
| Trace exchange | 86.133% | .339723 | .142878 | 1536 |
| Dose-matched sham | 85.400% | .359650 | .106012 | 1536 |

Random vs fixed +2.344 pp (5/8 wins, 1 tie). Trace vs fixed +.098 pp (3/8 wins), trace vs sham +.732 pp. Full vs fixed +1.563 pp (5/8). Trace requires extra forward pass (384 additional example forwards/root) and grouped backward calls. Groups repeat forward computation by horizon; trace overhead is included in timing. Train times exclude preprocessing, model/optimizer setup, tuning, scalar audit, and evaluation, single pass in fixed order. Millisecond-level timing is hardware/runtime-specific, subject to noise, and not a matched-time experiment. The random schedule takes more time than full despite a smaller backward-round count. This establishes the importance of actual wall-time controls.

## EvalMath gate and next work
Independent unit = teacher/data/initialization root, not examples, horizon elements or updates. 8 evaluated roots/arm, 256 OOD examples/root. 02D compared seven arms after 7 threshold candidates on a separate calibration partition. 03A compared five arms with six fixed/full LR configurations (3 roots each). Physical dose: 4 mean retained rounds per example, 10 common forward rounds, with extra trace forwards; full uses 10 retained rounds. 02D primary gated vs fixed and dose-matched sham; 03A diagnostic trace vs fixed and sham, plus full/random baselines. Suggested minimum effect +2 pp under matched end-to-end resources is inherited from the exploratory 02A-C report, not a prospective gate sufficient for confirmation. Sham floor and power remain unresolved; 8 roots cannot calibrate a 95%/95% sham-tail bound. Confirmation seeds 610000..610063 remain unused; ARG-03-N seal untouched. No statistical significance or native BPD claim.

Verdict: REDESIGN_OR_PILOT_ONLY. First optimize a cheap randomized curriculum and a fused masked-backward implementation; measure wall time over longer alternating runs with warmup and repeated timing blocks. Compare equal CPU-time SGD updates and separate LR tuning, including random and learned arms. Train actual component models with the existing BPD decomposition and test same-dose random subspace/norm-matched edits. The outcome gate uses final validation-loss labels and an uncalibrated heuristic; require calibrated uncertainty, negative controls, amortized development overhead and independent topology families. A genuine TRMP reproduction needs upstream license/dependency review and an actual factor graph model; only a TRMP-inspired recurrence was implemented here. Do not export to the pretraining corpus until independent verifier and source-rights checks pass.
