# BPD-RLG-02: nonlinear recurrent stability, phase drift and AdamW

2026-12-11. Development-only CPU pilot, continuing RLG01 from `36ff258328aad7db2073dc351ec07515d3aeb849`. Dedicated branch `research/bpd-rlg02-20261211`. Motivated by [arXiv:2611.35584](https://arxiv.org/abs/2611.35584). No sealed cohorts, external checkpoints, GPU or API compute.

## Method and evidence boundary

12 new independent teacher/init/evaluation roots, seeds 26121100..26121111. Teacher is a radius-preserving planar rotation with angular increment a+b(r^2-0.6); a and signed b vary by root. Student is an eight-dimensional tied core h'=A h+0.25 tanh(W h), fixed visible coordinates 0 and 1. Train 24 radius/phase inputs through six steps, evaluate 128 distinct inputs per root at depths 6,8,16,32,64,128. Full-batch AdamW, 100 common warmup updates at .008, 700 arm updates, weight decay .001. Eight arms: LR .002, .008, .02, .008->.002, targeted, two random rank-2 hidden subspaces, full rank-6 hidden subspace. All regularized arms use LR .008 and beta .02, with a Jacobian Frobenius penalty averaged over 16 frozen training-only state anchors and normalized by rank. The target is the top two singular directions of stacked finite-horizon hidden-to-visible Jacobians at the warm checkpoint. This is an observability-inspired BPD proxy; it is not native BPD factor attribution. Training updates are matched, per-update FLOPs and final losses are not. Fixed loss-threshold checkpoints .001 and .0002 record first crossings, not exact loss equality. All data are development-exposed. Four-quadrant agreement is the task metric; loop, case and signed intervention rows are repeated within root, not independent units.

## Primary results

Accuracy (%) at the six tested depths:

| arm | 6 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| low |90.95|84.57|47.66|31.12|23.89|28.39|
| base |95.83|91.86|65.49|26.37|19.86|25.33|
| high |96.29|95.70|72.72|38.74|30.60|22.85|
| anneal |94.92|88.80|55.73|25.39|25.91|25.13|
| target |95.25|91.34|59.77|31.84|28.97|23.96|
| random1 |96.03|93.10|71.55|37.96|30.99|24.87|
| random2 |95.25|93.55|71.74|40.43|30.21|24.93|
| full_hidden |93.75|93.49|78.52|48.89|34.77|23.89|

96 fits completed. Base, target and full-hidden mean terminal training losses .002763, .002613, .003390; median hidden-to-visible input perturbation gain at loop 64 is 16.675, 4.715, 1.701 respectively. Full-hidden improves 32-loop accuracy by 22.526 pp, while every arm is near chance at 128. The target underperforms mean random by 0.944 pp at 128. No monotonic learning-rate effect. Threshold .001 was reached by 4 baseline and 4 target roots (four paired roots, target minus baseline -5.273 pp at 128); zero arms reached .0002. Threshold-selected analysis is incomplete and cannot establish loss-matched generalization. The targeted penalty is rank-normalized, not matched in cumulative optimization displacement. Reported gains measure singular amplification, not Lyapunov exponents or a controllable/observable spectral radius. The changed nonlinear task and optimizer confound cross-study comparison with RLG01; no faithful replication of the motivating paper or native transformer test.

## Selection-exposed structural follow-up

After inspecting primary results, re-use the same 12 roots for five arms (60 fits including baseline replay): baseline, radial rescaling of A after each update to ||A||_2<=1, cap plus full-hidden penalty, state-energy penalty eta=.05 times average squared deviation of full-state energy from input energy, cap plus energy penalty. No new independent roots. The cap constrains only the linear matrix, not the whole nonlinear Jacobian or global contractivity. The fitted two-coefficient rotation formula uses the known teacher model class and only first-step training targets; it is a structural ceiling, not a matched neural arm.

| arm | 6 | 8 | 16 | 32 | 64 | 128 | median radial error at 128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| base replay |95.83|91.86|65.49|26.37|19.86|25.33|4.778e10|
| spectral cap |90.49|86.39|57.42|33.85|22.59|26.95|0.660|
| cap+full hidden |86.98|82.42|59.96|33.66|23.63|27.93|0.250|
| energy |95.44|94.66|73.24|31.38|27.34|26.89|2.559e11|
| cap+energy |90.04|85.09|62.83|34.51|24.35|23.70|0.321|
| structural ceiling |100|100|100|100|100|100|NA|

Base linear matrix spectral radius exceeded one on 12/12 roots; capped arms 0/12. Capped arms also had larger training loss than baseline. Cap+full-hidden mean absolute phase error at 128 remains 1.488 radians, despite sharply smaller radial error. The two-coefficient fit solves all 1536/1536 cases at every measured depth, maximum root MSE at 128 1.31e-27. This separates amplitude control from learning accurate state evolution on this task. It does not prove a universal mechanism.

## Causal state edit and EvalMath

On each baseline root at loop six, apply both signs of one frozen direction in each rank-2 subspace, 5% of full-state Euclidean norm per case. Visible coordinates unchanged to 1e-12; actual displacement checked at 1e-12. Count recovery and corruption separately at depths 8..128. Mean target minus mean random net recovery at depth 128 is +0.244 pp, below the 8 pp scientific floor. Matched random-sham worst absolute root difference 10.156 pp; 95/95 tolerance bound unavailable. Training contrast at 128 is -0.944 pp, worst sham 14.063 pp. Preflight uses 12 independent teacher/init/evaluation roots, 128 cases per root, a 48-comparison exploratory planning family, 8 pp minimum effect, 20 pp target, 1/256 resolution, 64 planned confirmation roots. Strict exit 2 in both lanes: training NO_POSITIVE_PILOT_SIGNAL; state edit PILOT_EFFECT_BELOW_FLOOR. Both heldout_unsealed, sham_quantile_uncalibrated, pilot_effect_not_above_mechanistic_variation_floor. No confirmation authorization. A better intervention and independent sham calibration are required. No equivalence or population-refutation claim.

## Reproduction

Python 3.13.5, NumPy 2.3.5, CPU, OPENBLAS_NUM_THREADS=1. Commands from this directory:

```
OPENBLAS_NUM_THREADS=1 python pilot.py > results.json 2> run.log
OPENBLAS_NUM_THREADS=1 python structural.py > structural.json 2> structural.log
python analyze.py
python -m py_compile pilot.py structural.py analyze.py
base64 -d root_counts.tsv.gz.b64 | gzip -d > root_counts.tsv
```

Self-tests include finite-difference task and Jacobian-penalty gradients, Jacobian-vector parity, orthogonality/null-space, energy-penalty gradient; passed. Dose and visible parity checks passed for all delivered edits. All 12 repeated baseline depth-metric receipts identical. Both full receipts byte-identical on a second same-host replay; no cross-host numerical portability audit. Compact receipt has exact per-root counts (denominator 128) and both signs of recoveries/corruptions at depths 8,16,32,64,128 for each edit arm. Source-identical EvalMath preflight copied from RLG01 (git blob bc45006d675378ab963aae42dd3270939e25e150). Full raw JSON, preflight outputs, logs and source in separate transfer ZIP. SHA-256:

- pilot.py `efb8b6b7b950b9b0c65c65238808ba70428d66ae85dc26110b4c8bf99d20f835`
- structural.py `a20b521708e8050e96ab96e3f878b4114b18622154fa949416afc83cf376319a`
- analyze.py `7d8eb09b6f6c67e248b6928d6aca7b655c04ba56b5f20a4768cbdd9dec470bc9`
- preflight.py `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`
- results.json `5b7fb75942c0ab52e6a4acefbbdefb41c0641058dff387a83fe1e9c7a31c0040`
- structural.json `12dfa50a53f81304a78a8b15df09fcde678d5d64eb08915fd92598ddb00c1441`
- preflight_training.json `7c96a03d79c59b28679f77c0eee4069bd55ffa3dcca4410239d02aeac8c81df8`
- preflight_state_edit.json `b010756de777c5cb220ca21f716d042250589220e8241d2a87dc71b888dd07b3`
- decoded root_counts.tsv `b4477f33af57007243d254a0872b6116faf5757af483311ca6a46323d54f9da4`

## Next decision

Do not scale the same targeted contraction experiment. RLG03 should use fresh development roots and compare task-state transition preservation against radius-preserving but phase-inaccurate controls, with a learned coordinate chart and matched parameter/FLOP budgets. For a general algorithmic task, measure the one-step error of a learned observable quotient and its accumulation, including discrete pointer/state transitions, then test paired task-state and nuisance-state interventions at equal dose. Separate structural ceilings from general neural architectures. No GPU or sealed confirmation until a meaningful matched causal effect exceeds the calibrated floor.
