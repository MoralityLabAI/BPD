# BPD-CV-03: CPU development gym

Procedural calibration of EvalMath compute allocation for signed additive
recurrent-state repair. Evidence: synthetic development only. No native BPD
checkpoint, no confirmation outcomes and no significance claim.

## Setup (Linux / WSL)

Python 3.11+ and NumPy. The pilot used Python 3.13.5 and NumPy 2.3.5.
Use the pinned EvalMath CV-02 source:

    git clone https://github.com/MoralityLabAI/EvalMath.git
    git -C EvalMath checkout f59c001152e37aad5e09095cc0a340b0089f53f1
    export PYTHONPATH="$PWD/EvalMath/src"
    cd /path/to/BPD/mechinterp/bpd/experiments/cv03_cpu_gym
    python -m unittest -v test_gym
    python gym.py --panels 16 --reference-roots 128 --out output/pilot.json

The gym sets a hard 2 GiB process address-space limit before importing NumPy,
disables CUDA, uses one BLAS thread and a 25-second alarm per fit, root score
or reference-fit evaluation. It spawns no children. This is a single-process
Linux/WSL bound, not a portable process-tree supervisor. Larger native
models require a separately audited resource supervisor.

## Registered fixture and allocation comparison

Each independent panel has its own randomly rotated, frozen 12-coordinate
linear recurrent transition; six steps with a corruption at step three.
Each root has eight correlated views, two difficulty strata, a shared signed
corruption cue and a clean-trajectory label. Train a rank-one correction
direction on signed clean-minus-corrupt state pairs by eight stochastic
minibatch updates. The matched sham uses randomized balanced training-root
sign flips; both arms apply a 1.5-norm state pulse. Score causal, sham,
zero-edit and sign-reversed interventions. The clean target is generated
from the same procedural recurrence, so this measures toy mechanism repair.

Pilot: 30 development roots, five stratified splits, two seeds per split,
six held-out roots per fit (60 root-fit rows). Three candidate schedules
are constructed and audited before scoring. Each adds exactly 140 declared
work units: eight per paired fit, one per paired root score and four per
fresh root. Fresh roots: ten roots across ten existing fits. Fit seeds:
ten new fits on the five existing partitions. Resample: ten new fits on
five new splits drawn from already observed roots. The pilot floor of
0.05 is illustrative, not a calibrated sham tolerance bound.

The root-balanced CV-02 planner chooses using only pilot effects. Then
all three frozen counterfactual schedules are replayed for offline policy
comparison. Independent reference roots are generated and scored only after
the allocation and replay. Compare the root-balanced mean squared
benchmark-adjusted error, using a finite per-fit reference risk estimate.
Measure CPU time separately for fitting, scoring and root generation;
reference benchmarking is excluded from the tranche cost. No sealed root
is generated, trained on or scored. Root IDs are panel-local.

The full output includes raw root-level scores, intervention directions,
training and candidate manifest hashes, reference contrasts, and resource
receipts. Source hashes include the exact two EvalMath modules. The
committed pilot_summary.json is a compact summary; regenerate full raw
receipts via the commands above. Timings and floating point may vary.

## Initial CPU pilot

16 panels, 128 reference roots per panel. Three unit tests passed. 480
paired fits, 4480 scored root/fit combinations; 7.38 CPU seconds, 106968
KiB peak RSS. Mean measured tranche costs: fresh roots 16.45 ms, fit
seeds 16.25 ms, resampling 16.68 ms. Adaptive choice counts: 2 fresh,
9 seeds, 5 splits. Adaptive MSE 0.00092419 versus pilot-only 0.00114375.
Fixed seed expansion was better in this small sample (0.00085832).
No inference about superiority, and no universal equal CPU cost claim.

## Next registered experiment (fresh development panels)

Use a new seed namespace and keep the 16 pilot panels out of the next
comparison. Freeze costs from a separate timing calibration before
scoring, retain a root-balanced primary estimand, compare fixed policies
against the adaptive policy on paired independent outer panels, and
report uncertainty on paired error differences and abstention. Expand
to 5/10/20 splits, include low-signal and high-overlap controls, and
increase finite reference precision. Do not tune a policy on the
comparison panels. For native BPD, replace only the fixture/fit/score
backend using pinned checkpoint and read-edge hooks, preserve model
and independent-world identity, record exact signed-vector delivery
and use the existing EvalMath preflight evidence gate. No use of this
synthetic planner to authorize confirmation or significance.
