# BPD-UNTIED-QTOK8-01: Clean-Calibrated Complement, Random-8D Location, & Fake-Target Veto Stress Test of the Untied 8D Query-Token Edit

GPU-first follow-up branched from PR `#427` commit `520dc43334eb3acd6f98374b686e552cdc45630d` on `research/bpd-untied-qtok8-stress`. Zero files under `research/lean_mechinterp/lvmi02/` or `research/lean_mechinterp/comp_robust01/` are modified.

## Contents

- [PROTOCOL.md](PROTOCOL.md) — Preregistered protocol frozen after clean-only budget calibration, strictly prior to training or reading edited outcomes on fresh roots (commit `fda1f03e`).
- [REGISTRATION.json](REGISTRATION.json) — Machine-readable registration of calibrated complement budgets (`eps = 0.02` primary, `0.05` & `0.10` secondary), `24` fresh untied seeds `[201..224]`, fixed random 8D supports, hard reset & fake-target veto thresholds, and EvalMath pins.
- [RESULTS.md](RESULTS.md) — Full readout, gate & veto scorecard, per-root breakdown (`n = 24`), EvalMath strict receipts, and retirement decision.
- [gpu_engine.py](gpu_engine.py) — Batched CUDA `float64` exact-integer evaluator (`max |accum| < 2^53`) and independent per-root batched GPU trainer.
- [calibrate_clean_budget.py](calibrate_clean_budget.py) — Clean-only complement budget sweep on disjoint `transport_fit/untied` roots `[10..17]`.
- [run_qtok8_stress.py](run_qtok8_stress.py) — Trains `24` fresh untied 3-visit `v1_causal_iit` roots on GPU, verifies bit-exact parity against `lvmi02/model.py`, and runs Modules 1–3 (same-visit only, complete continuation signatures only).
- [run_preflight.py](run_preflight.py) — Pinned `MoralityLabAI/EvalMath@64108859` (`--report --strict`) runner preserving raw exit codes.
- [verify_bundle.py](verify_bundle.py) — LF-canonical `SHA256SUMS.json` generator/verifier and GPU exact replay checker.
- [tests/test_gpu_parity.py](tests/test_gpu_parity.py) — Bit-for-bit GPU parity gate against `#427`'s saved `untied seed 101` fixture plus fresh-checkpoint exact replay verification.
- [SHA256SUMS.json](SHA256SUMS.json) — Complete LF-canonical SHA-256 manifest of all shareable files in this directory.

## GPU-First Reproduction (via `vramorama`)

```bash
vramorama run --vram 2G --owner bpd-qtok8-test --max-commit 92 -- python -m unittest discover -s research/lean_mechinterp/untied_qtok8_01/tests -v
vramorama run --vram 2G --owner bpd-qtok8-cal --max-commit 92 -- python research/lean_mechinterp/untied_qtok8_01/calibrate_clean_budget.py
vramorama run --vram 2G --owner bpd-qtok8-run --max-commit 92 -- python research/lean_mechinterp/untied_qtok8_01/run_qtok8_stress.py
python research/lean_mechinterp/untied_qtok8_01/run_preflight.py
python research/lean_mechinterp/untied_qtok8_01/verify_bundle.py --verify-manifest
```

All `24` fresh untied roots (`[201..224]`) are **fresh development evidence only** (`heldout_sealed = false`, `confirmation_authorized = false`). Same-visit Visit-2 edits only; no cross-visit transport or confirmation cohort was run.
