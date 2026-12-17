# Preflight provenance

The repository requires the EvalMath mechanistic-resolution skill before a new
benchmark. CTC-01 read that skill and ran its strict planner on 64 fresh linear
recurrence roots, each with eight equal-dose sham pairs.

The source repository was `MoralityLabAI/EvalMath` at
`ac0bcde393b57cf8dd61abe4a9a1576ae7ee03ae`.
The planner path was `skills/evalmath-mechinterp-power/scripts/preflight.py`.

```bash
python -m experiments.ctc01.calibrate --output /tmp/ctc01-calibration
python ../EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot /tmp/ctc01-calibration/preflight_input.json --out /tmp/ctc01-calibration/preflight.json --strict
```

The strict command returns exit status 2 for the retained
`REDESIGN_OR_PILOT_ONLY` outcome. The original inputs, per-root results and
planner receipt are in `results/`.

The comparison applies an additive recurrent-input edit of Euclidean norm
0.02. An exact adjoint maximizes the bounded sigmoid readout under that dose.
The regularized direction therefore has nonpositive excess gain by
Cauchy-Schwarz. This deliberately tests a known optimum and the planner's
response to a null mechanism claim.

The mean paired effect was -0.0000146730. The independent-root 95/95 sham
envelope was 0.0105140624, above the declared 0.005 readout floor. The suggested
0.01 target also fell within that envelope. Every root is exposed development
data. The hypothetical count of 128 confirmation roots is a planning input;
no such cohort was generated.

The main finite calculations are exact-domain and numerical diagnostics. G's
five-method training experiment uses a separate 0.01 minimum on its own loss
scale. A conclusion about native transformer mechanisms needs a prospective
study with its own matched controls and checkpoint-bound outcomes.
