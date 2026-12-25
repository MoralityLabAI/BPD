# `NB-SPHERE-ENERGY-01` — Nanbeige Recurrent Geometry Tournament

Isolated experimental build investigating whether hyperspherical coordinate geometry (with separately retained radius) and visit-level constraint-consistency energy diagnostics improve BPD's mathematical account of nested recurrence on benign Stagecraft reasoning tasks around frozen `Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d`.

- **Status:** Stage A CPU-fixture apparatus qualification complete; real-checkpoint status remains **`HOLD`** (`0 MiB` discrete GPU VRAM, `0` training, `0` paid compute, all sealed cohorts strictly unopened).
- **Primary Report:** [`REPORT.md`](REPORT.md)
- **LSA Notation & Non-Interference Proofs:** [`LSA_SPEC.md`](LSA_SPEC.md)
- **Parameter & Footprint Estimates:** [`FOOTPRINT_ESTIMATES.md`](FOOTPRINT_ESTIMATES.md)
- **Prospective Nested-Loop Proposals (Review Only):** [`ARCHITECTURE_PROPOSALS.md`](ARCHITECTURE_PROPOSALS.md)
- **VRAMorama GPU & XDNA2 NPU Compatibility Manifests:** [`manifests/HARDWARE_COMPATIBILITY.md`](manifests/HARDWARE_COMPATIBILITY.md)

## Quick Replay (CPU Only, `0 MiB` GPU VRAM)

```bash
python research/nb_sphere_energy_01/src/run_tournament.py
pytest -v research/nb_sphere_energy_01/tests/test_nb_sphere_energy_01.py
```

## Directory Layout

- `configs/` — Exact resolved upstream pins (`upstream_pins.json`), tournament matrix (`tournament_matrix.json`), four independently configurable frozen arms (`arm_a_*.json` .. `arm_d_*.json`), and separately specified prospective nested-loop architectures (`prospective_nested_loops.json`).
- `manifests/` — Dry-run-only `vramorama` GPU scheduling manifest, AMD XDNA2 `npu_deli` NPU manifest, and compatibility matrix.
- `src/` — LSA algebra & non-interference verifier, safetensors-verified footprint estimator, independent Stagecraft symbolic CSP/Horn verifier, frozen micro-Nanbeige CPU fixture model, four read-only observer arms, 3-dimension scoring + controls, and tournament runner.
- `tests/` — Deterministic unit, invariance, control, negative-finding, manifest-scrubbing, and SHA-256 receipt integrity tests.
- `receipts/` — Replayable JSON receipts and `SHA256SUMS.txt`.
