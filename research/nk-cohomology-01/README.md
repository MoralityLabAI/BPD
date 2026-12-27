# NK-COHOMOLOGY-01 — Local-to-Global Semantic Consistency (Centipede Local Observers)

Finite cellular sheaf cohomology, twisted 2-complex cochain complexes, weighted discrete Hodge decomposition, three-layer coordinate transport invariance, local-to-global semantic gluing characterization, six exact obstruction/non-transfer counterexamples, **`18/18` `sorry`-free Lean 4.35.0 theorems**, deterministic CPU fixtures, and five preregistered falsifiable predictions (`P1–P5`).

- **Formal & Fixture Verdict:** [`QUALIFIED_THEOREM_AND_PREDICTIONS_LOCKED`](VERDICT.md) (`0.0 MiB` discrete GPU VRAM, `0` training, `0/200` adversarial Loewner violations, all `5/5` sealed reserves `SEALED_UNTOUCHED`, `synthetic_wholesale_transfer_claimed = false`).
- **Start here:** [`VERDICT.md`](VERDICT.md) · [`REPORT.md`](REPORT.md) · [`THEORY.md`](THEORY.md) · [`PREDICTIONS.md`](PREDICTIONS.md) · [`PREREGISTRATION.json`](PREREGISTRATION.json)

## Directory Map

| Path | Description |
| :--- | :--- |
| [`THEORY.md`](THEORY.md) | Complete mathematical model of Centipede local observers, Centipede quad prism $P_{R+1} \times C_4$, cochain justification boundaries, discrete Hodge split, Bianchi conservation law, 3-layer invariance, gluing theorem, and `CE-1..6`. |
| [`PREDICTIONS.md`](PREDICTIONS.md) | Five sharp, falsifiable, preregisterable empirical predictions (`P1–P5`) for real looped models with explicit non-transfer caveats. |
| [`PREREGISTRATION.json`](PREREGISTRATION.json) | Machine-readable lock of all 18 Lean theorem names, 6 fixtures, 5 predictions, and seal status. |
| [`VERDICT.md`](VERDICT.md) | Scorecard of verified formal/CPU deliverables and explicit non-claims. |
| [`REPORT.md`](REPORT.md) | Complete receipt-pinned report embedding all three SVG figures. |
| [`lean/NkCohomology01/SemanticCohomology.lean`](lean/NkCohomology01/SemanticCohomology.lean) | `18/18` standalone Lean 4.35.0 theorems (no Mathlib, `-DwarningAsError=true`, `0` warnings, `0` `sorry`). |
| [`src/verify_lean_proofs.py`](src/verify_lean_proofs.py) | Compiles `SemanticCohomology.lean`, audits `#print axioms`, and writes [`receipts/lean_verification.json`](receipts/lean_verification.json). |
| [`src/cohomology_core.py`](src/cohomology_core.py) | Reusable exact-rational (`Fraction`) and SPD-weighted discrete Hodge / Loewner / $X_{\mathrm{supp}}$ engine. |
| [`src/run_cpu_fixtures.py`](src/run_cpu_fixtures.py) | Runs deterministic CPU fixtures `F1–F7` and writes [`receipts/cpu_fixtures_receipt.json`](receipts/cpu_fixtures_receipt.json) and [`receipts/nk_cohomology_01_verdict.json`](receipts/nk_cohomology_01_verdict.json). |
| [`src/make_plots_nk_cohomology_01.py`](src/make_plots_nk_cohomology_01.py) | Generates the three SVG figures in [`plots/`](plots/). |
| [`tests/test_nk_cohomology_01.py`](tests/test_nk_cohomology_01.py) | Regression, live Lean 4.35.0 recompile (`LEAN_BIN`), counterexample, Loewner, LF, and zero-local-path hygiene suite. |
| [`SHA256SUMS`](SHA256SUMS) | Canonical LF SHA-256 manifest matching Git blob digests 1:1. |

## Verification Commands

```bash
# 1. Verify all 18 standalone Lean 4.35.0 theorems (0 warnings, sorry-free)
python -u research/nk-cohomology-01/src/verify_lean_proofs.py --study-dir research/nk-cohomology-01

# 2. Run all 7 deterministic CPU fixtures (exact rational, Hodge, 200 Loewner trials, partial support)
python -u research/nk-cohomology-01/src/run_cpu_fixtures.py --study-dir research/nk-cohomology-01

# 3. Generate SVG figures
python -u research/nk-cohomology-01/src/make_plots_nk_cohomology_01.py --study-dir research/nk-cohomology-01

# 4. Run full regression, live Lean, counterexample & hygiene tests
LEAN_BIN="$(which lean)" python -u research/nk-cohomology-01/tests/test_nk_cohomology_01.py
```
