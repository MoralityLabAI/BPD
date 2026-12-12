# DQC-LOOP-02

Action-fiber extension of July confinement-width theory and DQC-LOOP-01. Read THEORY.md and PROTOCOL.md. This preparation includes a finite mathematical test run in a JavaScript V8 isolate, plus a prospective Python replay instrument for the first six exposed saved DQC-01 checkpoints. The native runner has not been executed or compiled in this chat; host checkpoints are unavailable here, and container DNS for github.com failed. The finite JS source used for testing is committed verbatim. Native integration, continuous actuator fitting, fresh cohorts, and EvalMath native preflight remain unrun. No protected cohorts touched. Source hashes and tests must be checked on Neon before native execution.

---

## Completed Native Execution & Research Handoff (Neon RTX 3050, CPU-First)

Full empirical results, mathematical extensions, plots, hardware telemetry, and EvalMath strict preflight are reported in **[`RESULTS.md`](RESULTS.md)** and SHA-indexed in **[`BUNDLE_MANIFEST.json`](BUNDLE_MANIFEST.json)**.

- **Governance & Sealing:** `confirmation_authorized = false` | `heldout_sealed = false` | `sealed_cohorts_touched = false` | EvalMath verdict: **`PILOT_EFFECT_BELOW_FLOOR`** (exit `2`, `statistical_gate = BLOCKED`).
- **Prepared Files Immutability:** All ten prepared files (`THEORY.md`, `PROTOCOL.md`, `CONTINUOUS_PREP.md`, `audit_discrete.py`, `continuous.py`, `run_continuous_exposed.py`, `test_continuous.py`, `finite_fibers.mjs`, `finite_receipt.json`, `continuous_receipt.json`) remain untouched with exact starting-commit SHA-256 custody.

### Bundle Directory Index

- **Report & Registration:** [`RESULTS.md`](RESULTS.md), [`REGISTRATION_DQC02_FRESH.json`](REGISTRATION_DQC02_FRESH.json), [`BUNDLE_MANIFEST.json`](BUNDLE_MANIFEST.json)
- **Prepared Instruments (Untouched):** [`THEORY.md`](THEORY.md), [`PROTOCOL.md`](PROTOCOL.md), [`CONTINUOUS_PREP.md`](CONTINUOUS_PREP.md), [`audit_discrete.py`](audit_discrete.py), [`continuous.py`](continuous.py), [`run_continuous_exposed.py`](run_continuous_exposed.py), [`test_continuous.py`](test_continuous.py), [`finite_fibers.mjs`](finite_fibers.mjs), [`finite_receipt.json`](finite_receipt.json), [`continuous_receipt.json`](continuous_receipt.json)
- **New Research & Verification Modules:**
  - [`action_cover_math.py`](action_cover_math.py) — Section 5 exact finite enumeration (512 `3×3` matrices, 29,184 policies, approximate $\delta$-covers), Helly-$k$ ($k=2..5$) simplex BPD Möbius geometry, and synthetic dynamical scaling.
  - [`exposed_actuator_and_observer_study.py`](exposed_actuator_and_observer_study.py) — Sections 2–3 write-rank scaling ($m \in \{16, 32, 64\}$), contrastive action-sufficient observer (`action_sufficient_d8`), and ordinary regression control (`obs_regression_d8`).
  - [`dqc02_fresh_cohort.py`](dqc02_fresh_cohort.py) — Section 4 fresh prospective 12-FIT + 12-DEV cohort runner (`DQC-LOOP-02-fresh`), FIT-locked actuator/Coda selection, full 13-arm DEV ITT scoring, and EvalMath strict preflight.
  - [`frc_prevalence_and_cover_audit.py`](frc_prevalence_and_cover_audit.py) — Section 6 prevalence-aware FRC reanalysis (`k = 0..4`), coefficient-only vs full refit, and localized rank-4 TinyLoRA cover-stability audit.
  - [`evaluator_aware_training.py`](evaluator_aware_training.py) — Section 7 exploratory evaluator-aware recurrent training (`DQC-LOOP-02-eval-train`, 4 fresh roots × 3 variants).
  - [`generate_plots_dqc02.py`](generate_plots_dqc02.py) — Zero-dependency pure-Python vector SVG generator producing all 4 publication figures under [`plots/`](plots/).
  - [`test_dqc_loop02.py`](test_dqc_loop02.py) — 6-test automated `unittest` suite verifying exact math, continuous primitives, observers, namespace disjointness, receipt custody/sealing, and SVG XML validity.
- **Verified Receipts & Telemetry:** [`results/`](results/) (JSON receipts, EvalMath preflight, root ledger, FIT lock, and 6 JSONL telemetry logs covering `8,723` samples, peak `80.0°C <= 82.0°C`, `0` cooldowns).
- **Vector SVG Figures:** [`plots/actuator_expressivity_and_decomposition.svg`](plots/actuator_expressivity_and_decomposition.svg), [`plots/fresh_cohort_12dev_arms.svg`](plots/fresh_cohort_12dev_arms.svg), [`plots/frc_prevalence_and_cover_maintenance.svg`](plots/frc_prevalence_and_cover_maintenance.svg), [`plots/evaluator_aware_training_dynamics.svg`](plots/evaluator_aware_training_dynamics.svg).
