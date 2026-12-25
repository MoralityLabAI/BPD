# NK-GDL-01 — Nietzsche's Key: Geometry of Recurrent Semantic Transitions

Reformulates *Nietzsche's Key* using **Geometric Deep Learning** (Bronstein et al., `arXiv:2104.13478`, Ch. 3, 4, 7, 9) to distinguish **Layer 1 Coordinate Geometry**, **Layer 2 Shared Dynamical Structure (Transition Algebra)**, and **Layer 3 Behavioral Semantic Evidence** across CPU mathematical fixtures, Lean 4.35.0 kernel proofs, and already-authorized frozen receipts (`NK-01`, `NK-02`, `BLC-21`, `GAUGE-05`).

**Verdict:** **`HOLD_DEV_BLOCKED`** (`0 MiB` GPU VRAM, `0` new training, `0` paid compute, `production_safety_claim = false`, all sealed confirmation reserves strictly **`SEALED_UNTOUCHED`**).

## Key Documents
- [THEORY.md](THEORY.md) — Unified theory note (visit-indexed bundles, gauge conjugation $g_{r+1}\circ\Phi_r = \Phi'_r\circ g_r$, Stagecraft semantic commutation $\pi_{r+1}\circ\Phi_r \approx T\circ\pi_r$, manifold vs. transition algebra).
- [VERDICT.md](VERDICT.md) — Non-compensatory three-layer verdict & stopping gate (`HOLD_DEV_BLOCKED`).
- [REPORT.md](REPORT.md) — Full empirical, formal, `EvalMath`, and `MAM-02` report with SVG figures.
- [PREREGISTRATION.json](PREREGISTRATION.json) — Locked pre-EvalMath hypotheses (`H1–H4`), controls, calibration uncertainty metrics, and G0–G4 gates.
- Specialist technical notes: [docs/geometry_formalism.md](docs/geometry_formalism.md), [docs/semantics_projection.md](docs/semantics_projection.md), [docs/lean_evalmath_protocol.md](docs/lean_evalmath_protocol.md).

## Lean 4.35.0 Formalization & Receipts
- [lean/NkGdl01/TransitionAlgebra.lean](lean/NkGdl01/TransitionAlgebra.lean) (`12/12` `sorry`-free kernel-checked theorems under `lean -DwarningAsError=true`; receipt: [receipts/lean_verification.json](receipts/lean_verification.json)).
- [receipts/geometry_fixtures_receipt.json](receipts/geometry_fixtures_receipt.json) — 4D fixtures `G1–G3`, Basil-1B metric/anisotropy/gauge-drift audit, `GAUGE-05` cross-reference.
- [receipts/semantics_commutation_receipt.json](receipts/semantics_commutation_receipt.json) — `48`-quad (`192`-play) `M1–M5` Stagecraft commutation benchmark, frozen Basil-1B commutation audit, `BLC-21` dual-NPU four-axis audit.
- [receipts/evalmath_protocol_receipt.json](receipts/evalmath_protocol_receipt.json) & `receipts/evalmath/*.json` — `8/8` official frozen `EvalMath` preflights (`bc45006d...`), `MAM-02` 3D frontiers, `4/4` numerical counterexamples.
- [receipts/nk_gdl_01_verdict.json](receipts/nk_gdl_01_verdict.json) — Consolidated master verdict receipt.

## Reproducing Locally (CPU-Only)

```bash
# 1. Verify Lean 4.35.0 proofs (zero sorry, zero warnings)
lean -DwarningAsError=true lean/NkGdl01/TransitionAlgebra.lean

# 2. Run standalone CPU geometry fixtures (no external captures required)
python src/geometry_fixtures.py --out receipts/geometry_fixtures_receipt.json

# 3. Run full frozen-receipt pipeline (pass local paths to authorized dev captures & pinned repos)
python src/run_nk_gdl_01_all.py --study-dir . --rerun-all \
  --captures-dir /path/to/nk01_dev_captures \
  --gauge05-dir /path/to/bpd_gauge_05 \
  --blc21-dir /path/to/blc21 \
  --evalmath-preflight /path/to/evalmath/preflight.py \
  --lean-bin /path/to/lean

# 4. Regenerate SVG figures & run regression/custody/hygiene tests
python src/make_plots_nk_gdl_01.py --study-dir .
LEAN_BIN=/path/to/lean python tests/test_nk_gdl_01.py
```
