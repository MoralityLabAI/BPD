# NK-COHOMOLOGY-02 — Empirical Audit of `P1–P5` & Principled Coverage Specification (`COHOM-COV-SPEC/v1`)

Read-only CPU empirical audit testing the locked [`P1–P5` predictions](https://github.com/MoralityLabAI/BPD/blob/7bd48bdcb2b7ac72e173397463c00539a191b477/research/nk-cohomology-01/PREDICTIONS.md) from `NK-COHOMOLOGY-01` across **four frozen looped architectures** (`Nanbeige 4.3-3B`, `Dory 1.0-4B`, `Huginn-0125`, `Basil-1B` BF16; `8` authorized dev cohorts; `32` frozen `EvalMath` preflights; `0.0 MiB` GPU VRAM; `6/6` sealed reserves untouched).

## Start Here

- **[`VERDICT.md`](VERDICT.md)** — `HOLD_DEV_BLOCKED_COVERAGE_SPEC_VALIDATED` (`0/32` `EvalMath` READY, non-compensatory `P1–P5` scorecard).
- **[`COVERAGE_SPEC.md`](COVERAGE_SPEC.md)** — **`COHOM-COV-SPEC/v1`**: the empirically calibrated 5-gate (`G0` + `G1–G4`) fail-closed applicability and abstention specification for interpretable recurrent computation.
- **[`REPORT.md`](REPORT.md)** — Full empirical audit, cross-architecture tables, honest falsifications, and embedded SVG figures.
- **[`PREREGISTRATION.json`](PREREGISTRATION.json)** — Locked protocol, contrasts (`C1–C4`), compute envelope, and sealed-reserve manifest.

## Directory Layout

- `src/cohomology_eval_core.py` — Graph/prism/ladder builders, weighted Hodge projection, anchored gluing, partial-support `X_supp`, bootstrap paired CIs, frozen `EvalMath` runner (`bc45006d...`), and `MAM-02` 3D frontier.
- `src/run_p1_to_p5_audit.py` — End-to-end 8-cohort `P1–P5` + Coverage Spec empirical runner.
- `src/make_plots_nk_cohomology_02.py` — Deterministic SVG figure generator from frozen receipts.
- `receipts/` — `nk_cohomology_02_empirical_audit.json`, `nk_cohomology_02_verdict.json`, and `receipts/evalmath/` (`32` strict preflight input/report pairs).
- `plots/` — `fig1_p1_p2_prism_and_gauge_drift.svg`, `fig2_p3_bianchi_resolve_and_p5_xsupp.svg`, `fig3_p4_coverage_spec_and_evalmath.svg`.
- `tests/test_nk_cohomology_02.py` — Reproducible verification suite (receipt parity, `EvalMath` SHA-1, `P1–P5` invariants, hygiene, and `SHA256SUMS`).

## Verification

```bash
python -u research/nk-cohomology-02/tests/test_nk_cohomology_02.py
```
