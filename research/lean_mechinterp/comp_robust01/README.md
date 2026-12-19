# BPD-COMP-ROBUST-01: Dose-Matched Width, Complement Robustness & Manufactured-Behavior Audit of LVMI-02 State Edits

Standalone CPU-only follow-up branched from LVMI-02 commit `2aeb7e100130a404a17641c2dfd9247430383314` (Draft PR `#424`) on `research/lvmi02-complement-robustness`. Zero files under `research/lean_mechinterp/lvmi02/` are modified.

## Contents

- [PROTOCOL.md](PROTOCOL.md) — Preregistered protocol frozen prior to running new development readouts (commit `b43735df`).
- [REGISTRATION.json](REGISTRATION.json) — Machine-readable preregistration of seeds, supports, integer dose tolerances, complement budgets, fake targets, and EvalMath pins.
- [RESULTS.md](RESULTS.md) — Full empirical readout, control/fake-target warnings, paired root-level statistics, EvalMath strict receipts, and decision verdict.
- [core.py](core.py) — Exact vectorized `int64` engine (bit-exact with `lvmi02/model.py`), exact integer dose matcher, Lagrange four-squares complement generator, exhaustive finite anatomical-component complement enumerator (`3^G <= 729`), bounded coordinate adversarial complement search (`192` evals/pair), and target-agnostic candidate discovery (`192` evals/pair).
- [run_experiment.py](run_experiment.py) — Automated LVMI-02 baseline reproduction + Modules A, B, and C across all 24 saved public synthetic development checkpoints (`12` `tied`, `12` `untied`).
- [run_preflight.py](run_preflight.py) — Pinned `MoralityLabAI/EvalMath@64108859` (`--report --strict`) runner preserving raw exit codes.
- [verify_bundle.py](verify_bundle.py) — LF-canonical `SHA256SUMS.json` manifest generator/verifier and bit-exact deterministic replay audit.
- [tests/test_comp_robust01.py](tests/test_comp_robust01.py) — CPU unit tests for `int64` parity, dose matching, complement orthogonality/bounds, fake-target hygiene, and EvalMath hash pinning.
- [SHA256SUMS.json](SHA256SUMS.json) — Complete LF-canonical SHA-256 manifest of all shareable files in this directory.

## Quick CPU Reproduction

```bash
python -m unittest discover -s research/lean_mechinterp/comp_robust01/tests -v
python research/lean_mechinterp/comp_robust01/run_experiment.py
python research/lean_mechinterp/comp_robust01/run_preflight.py
python research/lean_mechinterp/comp_robust01/verify_bundle.py --verify-manifest --replay
```

All reused LVMI-02 checkpoints (`development_seeds = [101..112]`) are **exposed development evidence only** (`heldout_sealed = false`, `confirmation_authorized = false`). No training, GPU, remote inference, downloads, or sealed data are used.
