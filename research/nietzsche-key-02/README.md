# NIETZSCHE-KEY-02 — Two Clocks, Verified Correction

**Status:** `NEGATIVE_HOLD_CONTRACTION_NO_EXPLANATORY_POWER_OVER_CONTROLS`  
**Confirmation Authority:** `confirmation_authorized = false` (`8/8` frozen `EvalMath` `preflight.py --strict --report` checks `BLOCKED`; `NK-01` `confirm_seen_72` & `confirm_unseen_72` strictly sealed, `0` runs).  
**Compute:** CPU-only (`0 MiB` GPU VRAM, `0` new BAE training, `0` steering).  
**Lean 4 Proof:** `lean/NietzscheKey02/MeasurementLimitation.lean` (`Lean 4.35.0`, `sorry`-free, `7/7` kernel-verified theorems).  
**Scope:** Mechanistic & measurement-limitation audit of Basil-1B's two computational clocks (`r` recurrent visit vs. `t` diffusion step); **not a production safety claim**.

## Key Documents

- **Theoretical Framework & Counterexamples:** [`THEORY.md`](THEORY.md)
- **Claim-Local Verdict & MAM-02 Frontier:** [`VERDICT.md`](VERDICT.md)
- **Full Commit-Pinned Report:** [`REPORT.md`](REPORT.md)
- **Lean 4 Measurement-Limitation Proof:** [`lean/NietzscheKey02/MeasurementLimitation.lean`](lean/NietzscheKey02/MeasurementLimitation.lean)
- **SHA-256 Custody Ledger:** [`SHA256SUMS`](SHA256SUMS)

## Directory Layout

- `lean/` — Pure Lean 4 (`v4.35.0`) kernel-verified proofs of two-clock geometric decay, non-implication of correctness, wrong-attractor basin sharpening (`CE-NK02-A`), dark-fiber observer indistinguishability (`CE-NK02-B`), premature lock-in (`CE-NK02-C`), Simpson reversal (`CE-NK02-D`), and conditional Basin Soundness H1 (Theorem 2).
- `src/` — Exact counterexample verifier (`verify_counterexamples.py`), `EvalMath MAM-02` simultaneous paired frontier + frozen `preflight.py` runner (`mam02_frontier.py`), CPU two-clock + symbolic oracle + 5-control evaluator (`two_clock_eval.py`), CLI orchestrator (`run_nk02_cpu.py`), and SVG plotting (`make_plots.py`).
- `tests/` — Independent CPU unit & integration suite (`test_nietzsche_key_02.py`).
- `receipts/` — Complete CPU receipts (`custody_and_seal_check.json`, `counterexamples_verified.json`, `lean_verification.json`, `symbolic_oracle_audit.json`, `scalar_contraction_audit.json`, `controls_and_abstention_comparison.json`, `mam02_frontier_verdict.json`, `nk02_verdict.json`, and `evalmath/` `8×2` exact rational inputs & reports).
- `plots/` — 3 vector figures (`fig1_two_clock_contraction_vs_correctness.svg`, `fig2_false_consistency_and_abstention.svg`, `fig3_mam02_frontier_and_controls.svg`).

## Quick Verification

```bash
cd research/nietzsche-key-02
lean lean/NietzscheKey02/MeasurementLimitation.lean
python -m tests.test_nietzsche_key_02
sha256sum -c SHA256SUMS
```
