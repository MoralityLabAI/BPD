# BPD-CYBORG-01: Replacing One Recurrent Update with an Executable Program

`BPD-CYBORG-01` tests whether a tiny, stateful deterministic program (`152` integers; `4` discrete states, `48` transition rules, zero floats, zero matrix multiplies) can **completely replace one recurrent block update** in a frozen three-visit LVMI-02 integer TRM (`524` params tied / `1,500` params untied), preserve full joint behavior across the four registered reversible continuations `{ID, INC, DEC, ADD2}`, and transfer to the next visit with zero retuning — while auditing complement leakage and keeping all downstream weights frozen.

Strictly separate from `COMP-ROBUST-01` (which challenges the complement of an edit) and built on top of pinned LVMI-02 commit `2aeb7e100130a404a17641c2dfd9247430383314` without modifying any LVMI-02 files.

## Quick Reproduction

From the repository root:

```powershell
# 1. CPU preflight on saved LVMI-02 fit roots (seed 10 tied & untied)
python research/bpd-cyborg-01/preflight_cpu.py

# 2. Fit frozen executable program, controls, and alignment map strictly on fit roots [10..17]
python research/bpd-cyborg-01/fit_programs.py

# 3. Evaluate all 48 exposed LVMI-02 development roots [101..112] + CPU & RTX 3050 latency benchmarks
python research/bpd-cyborg-01/evaluate_cyborg.py

# 4. Run root-level statistical analysis, gate audit, and pinned EvalMath --report --strict
python research/bpd-cyborg-01/analyze_and_preflight.py

# 5. Verify complete SHA-256 manifest and deterministic seed-101 replay on CPU
python research/bpd-cyborg-01/replay_manifest.py --verify

# 6. Run unit, non-leakage, zero-complement-bypass, sham-dose, and manifest tests
python -m unittest discover -s research/bpd-cyborg-01/tests -v
```

## Bundle Contents

- `PROTOCOL.md`, `REGISTRATION.json`: prospectively frozen registration (committed at `eb86a5cd` before opening any development root `[101..112]`).
- `preflight_cpu.py`, `results/preflight_receipt.json`: CPU replay preflight on LVMI-02 fit roots (`seed 10`).
- `programs.py`: pure-stdlib deployable `BoundedFSMProgram`, `SimpleLookupProgram`, `IntegerMLPProgram`, `LinearAlignmentMap`, separately labeled `OracleDiagnosticTransition`, and exact integer $L_2^2$-preserving derangement & random-write shams.
- `fit_programs.py`, `results/fitted_artifacts/`: fit-root-only (`seeds 10..17`) unlabeled transition fitting (zero oracle labels, zero future inputs, zero target answers) with RTX 3050 telemetry receipt.
- `evaluate_cyborg.py`, `results/development_evaluation.json`: complete evaluation across all 48 exposed LVMI-02 dev roots + complement-flow audit + CPU/CUDA latency benchmarks.
- `analyze_and_preflight.py`, `results/ANALYSIS.json`, `results/preflight/`: root-level bootstrap CIs, exact root sign tests, Holm-Bonferroni adjustment, gate audit, and pinned EvalMath `--report --strict` v2 reports.
- `replay_manifest.py`, `SHA256SUMS.json`: scrubbed replay verifier and complete POSIX-normalized SHA-256 manifest.
- `tests/test_cyborg01.py`: 10 unit/invariant tests including a direct weight-destruction test proving 0% complement leakage under `full_bundle_24d`.
- `RESULTS.md`: complete empirical report, all negative results, per-root tables, latency receipts, and next justified experiment.
