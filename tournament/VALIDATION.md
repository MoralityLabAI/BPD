# Source validation, 5 December 2026

All **56 source tests passed** under Python 3.12.16 and NumPy 2.3.5.
The [validation receipt](evidence/SOURCE_VALIDATION.json) binds the tested
source files, registry, baseline manifest and workflow with SHA-256.

| Suite | Tests | Main checks |
|---|---:|---|
| v1 | 2 | Lazy entry point and optional neural dependency boundary |
| v2 | 11 | Delayed visibility, horizon closure, exact composition, readout preservation |
| v2b | 7 | Finite edit responses, unused doses and horizons, fit exposure, intervention semantics |
| v2c | 10 | Multistep gradients, dictionary learning, sparse removal, clipping and access accounting |
| Tournament | 26 | Paired identity, exposure, budgets, failure denominators, native admission and output paths |

`python tools/check_version_layout.py --test` verified all 23 v1 engine
hashes and the 105 historical study directories. Python compilation and the
new documentation links passed their checks. The original engine files
retain the bytes recorded at the baseline commit.

The separate [Stage 0 receipt](evidence/STAGE0.json) reruns the 26 harness
tests and binds the sources used by that check. Those tests are included in
the total of 56 above. Constructed records exercise scoring and rejection
paths; native model runs and native tournament scores are both zero.

The [workflow](../.github/workflows/bpd-versions-tournament.yml) repeats the
reference checks and runs an additional CPU PyTorch job. That job compares
every v1 public object with the original engine and executes the five
existing core regression tests. The local receipt above covers the NumPy
and standard-library checks; GitHub Actions records the PyTorch job.

The native experiment requires its common adapters and a complete
development registration. The current [plan](plan.json) records these
inputs as pending, with no development cohort allocated.
