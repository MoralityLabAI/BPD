# BPD method families and tournament

**Created 5 December 2026 from `6a7eca333f635c79b0f25f74d51c46c2fab9ea38`.**

The four directories give each research method a source boundary and an
entry point. [versions.json](versions.json) records the same map for tools.

| Family | Question | Source | Current scope |
|---|---|---|---|
| **v1** | Which shared parameter components sustain a recurrent computation? | [v1](v1/README.md), using the existing BPD engine | Existing engine; common tournament adapter pending |
| **v2** | Which compact states preserve observable behavior under composed interventions? | [v2](v2/README.md) | Exact finite transition systems, horizon-indexed quotients and composition checks |
| **v2b** | What downstream response will a finite edit produce? | [v2b](v2b/README.md) | Fitted response predictor with interaction terms |
| **v2c** | Can training produce a reusable dictionary of state transitions? | [v2c](v2c/README.md) | CPU reference dictionary training and mechanism snapshots |

The v2-family kernels provide executable starting points. Their transformer
integration, native calibration and competitive scores remain pending.

## Where the existing work belongs

| Directory | Place in this layout |
|---|---|
| `mechinterp/bpd` | v1 implementation and historical studies |
| `mechinterp/bpd/v3` | Historical FLOOR-01 / BASIS-01 study names |
| `mechinterp/loopscope01`, `loopscope02`, `loopscope03` | Shared recurrence instruments and earlier state-space work |
| `mechinterp/dark_fiber_gyms` | Shared observable-state research and registered cohorts |
| `experiments/bpd_lean_curriculum*`, `formal` | Existing formal and finite-domain support |
| `experiments/isp04_nullspace_recovery` | Shared nullspace experiment |
| `Curvature`, `Manifold` | Shared geometry research |
| `papers`, `notes`, `supplements` | Published arguments and their evidence |
| `tools` | Shared development utilities and the version-layout audit |
| `tournament` | Common plans, receipt validation and scoring |

[v1/EXPERIMENT_INDEX.md](v1/EXPERIMENT_INDEX.md) lists every historical BPD
experiment and theory subdirectory at the baseline snapshot. A reuse tag
indicates a source of methods or evidence for a family. It does not change
an earlier experiment's claim, cohort or protocol.

## Tournament tracks

The **frozen_model** track compares v1, v2 and v2b on the same checkpoint.
Each method predicts changes in a declared bounded observable under the
same intervention family. Calibration and fitting consume a recorded
budget. The scorer averages case losses within each independent root and
then gives roots equal weight.

The **training** track pairs initializations and data streams across all
four families. Every method receives the same resource limits and training
access while learning a fixed teacher's response to interventions. This
track admits v2c's mechanism-learning objective. Verified gains on external
tasks require a separately declared endpoint.

The [tournament protocol](tournament/PROTOCOL.md) specifies evidence labels,
failure handling and access accounting. Stage 0 exercises the source and
receipt machinery with constructed data. A native run needs local pinned
weights or a separately trained checkpoint, a fresh development manifest,
matched controls and the repository's EvalMath preflight.

## Start here

```bash
python -m tournament list
python -m tournament plan
python tools/check_version_layout.py
python -m tournament self-test --output runs/bpd_t01/stage0.json
```

The layout check reads version metadata and hashes the declared v1 engine
files. It leaves historical datasets unopened. Tests for the new kernels
run through `python tools/check_version_layout.py --test`.

## Implementation sequence for native entries

1. Add a common adapter over the existing v1 loop runner and establish
   parity with its captured clean readouts.
2. Export state, physical-action and continuation records from a fresh
   development population. Charge every call to the resource ledger.
3. Fit v2 and v2b using the same discovery and calibration access. Validate
   finite edits through the complete recurrent continuation.
4. Wire the v2c objective into a small recurrent training recipe. Pair it
   with training arms for the other families under the same budgets.
5. Register the resulting controls, measured development effects and
   independent unit before scoring a prospective competition.

The source-level finite quotient needs special care when connected to a
neural model. At horizon H, one transition maps a class at H to a class at
H-1. A stationary abstract transition is available after the partition
stabilizes. The v2 tests cover this distinction and preserve the immediate
readout in every class.
