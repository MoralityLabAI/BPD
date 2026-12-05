# CTC-01

CPU experiments on fixed-point projection, stationary readouts and implicit
credit assignment, prompted by Aaronson and Watrous's 2008 CTC paper.

Read [RESULTS.md](RESULTS.md) for the measured outcomes and
[docs/THEORY.md](docs/THEORY.md) for the mathematical derivations.

## Run

The primary receipts used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.
Matplotlib is needed only when exporting the figure.

```bash
python -m unittest discover -s experiments/ctc01 -t . -p 'test_*.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.ctc01.run_finite --output /tmp/ctc01-finite
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.ctc01.run_implicit --output /tmp/ctc01-implicit.json
python -m experiments.ctc01.witnesses --output /tmp/ctc01-witnesses.json
python -m experiments.ctc01.stationary --cases experiments/ctc01/results/finite_cases.jsonl --output /tmp/ctc01-stationary.json
python -m experiments.ctc01.audit_receipts
python -m experiments.ctc01.make_report
```

Use a fresh output directory for a new run. The committed `results/` directory
contains the original receipts and their replay audit.

## Components

| Path | Purpose |
|---|---|
| `finite.py` | Finite generators and structural target distributions |
| `solvers.py` | Forward, Cesaro, Abel restart, direct and Anderson methods |
| `learned.py` | Ridge predictor fitted on training roots |
| `sudoku.py` | Fresh 4x4 and 9x9 propagation traces with independent task checks |
| `implicit.py` | Tied tanh block, explicit BPTT and matrix-free implicit gradients |
| `stationary.py` | Structural exact-limit baseline with absorption-selected mixtures |
| `bridge.py` | Callback instrumentation and tournament receipts |
| `witnesses.py` | Exact rational counterexamples and one-qubit channel checks |
| `calibrate.py` | Equal-dose linear negative-control calibration |
| `REGISTRATION.json` | Scope and primary experiment contract |

The six finite families contribute 192 scored roots and 1,344 retained rows.
The G experiment contains 40 fits across eight paired model roots. Every arm
keeps its task score, residual and resource ledger.

## Scope

This package supplies exact finite examples and synthetic development evidence.
The Sudoku matrix is built from an already executed propagation trace, with
that cost retained. Local model callbacks can use the same instruments once
their checkpoint and input provenance are supplied. The primary run used CPU
arrays and the existing LoopScope Sudoku rule.

The separate EvalMath preflight is a negative-control instrument calibration.
Its recipe and all observed rows are retained. Instructions for reproducing
that planner, including its source pin, appear in `docs/PREFLIGHT.md`.
