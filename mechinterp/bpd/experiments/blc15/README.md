# BLC-15: Conditional Value of Bidirectional Constraints

**Workstream:** Bidirectional Latent Compactification (`MoralityLabAI/BPD`)  
**Starting Point:** `BLC-14 @ 28c3622bd5fbab79b78f80a9215fdf10e9624dba` (`mechinterp/bpd/experiments/blc14`)  
**Scope Boundary:** Conditional missing-constraint invocation criterion, five-arm matched-compute comparison (including cold vs. amortized exact symbolic verification), explicit counterexamples, and GO/HOLD decision. Strictly non-overlapping with *Nietzsche's Key* (representation stability across recurrent visits).

## Core Deliverables

- **Theory Note (Theorems 1–5 & Frozen EvalMath Gate):** [`THEORY_NOTE.md`](THEORY_NOTE.md)
- **Explicit Verified Counterexamples (`CE-1`–`CE-4`):** [`COUNTEREXAMPLES.md`](COUNTEREXAMPLES.md) & [`receipts/counterexamples_verified.json`](receipts/counterexamples_verified.json)
- **GO / HOLD Decision & Invocation Criterion:** [`VERDICT.md`](VERDICT.md)
- **Cold vs. Amortized Compute Accounting:** [`receipts/compute_accounting.json`](receipts/compute_accounting.json)
- **384-Root CPU Suite + Out-of-Sample Predictor + Analytical Gate Receipts:** [`receipts/cpu_suite/cpu_suite_summary.json`](receipts/cpu_suite/cpu_suite_summary.json), [`receipts/cpu_suite/frozen_invocation_predictor.json`](receipts/cpu_suite/frozen_invocation_predictor.json), [`receipts/cpu_suite/analytical_vs_ridge_gate.json`](receipts/cpu_suite/analytical_vs_ridge_gate.json)
- **Held-Out Frozen 7M TRM Five-Arm Receipts (`gaoxin492` + `yagizdevre`, `row >= 15000`):** [`receipts/trm_heldout/trm_heldout_summary.json`](receipts/trm_heldout/trm_heldout_summary.json)
- **Canonical LF Manifest:** [`SHA256SUMS.txt`](SHA256SUMS.txt)

## Reproduction Commands

All commands run from the `MoralityLabAI/BPD` repository root on CPU (`0 MiB` GPU VRAM, zero weight edits, Basil logic lane held):

```bash
# 1. Verify all 4 counterexample classes (CE-1..CE-4) & cold-vs-amortized compute curves
python mechinterp/bpd/experiments/blc15/verify_counterexamples.py
python mechinterp/bpd/experiments/blc15/compute_accounting.py

# 2. Run 384-root CPU discovery, unseen same-family, and held-out task-family suite (~8 min CPU)
python mechinterp/bpd/experiments/blc15/run_blc15_cpu_suite.py --n-roots 64

# 3. Audit 0-parameter scale-free Theorem 1+2 analytical screen vs. discovery-fitted ridge
python mechinterp/bpd/experiments/blc15/evaluate_analytical_gate.py

# 4. Run held-out frozen 7M TRM five-arm evaluation (gaoxin492 + yagizdevre, row >= 15000, ~4 min CPU)
python mechinterp/bpd/experiments/blc15/run_blc15_trm_heldout.py \
  --models gaoxin492 yagizdevre --n-eval-per-stratum 24 --start-row 15000 --seed 20261230

# 5. Run regression, anti-leakage, Theorem 1, receipt-integrity & hygiene unit tests
python -m unittest -v mechinterp/bpd/experiments/blc15/test_blc15.py

# 6. Verify hygiene & regenerate canonical LF SHA256SUMS.txt
python mechinterp/bpd/experiments/blc15/generate_manifest.py
```

## Provenance & Sealing Policy

- **EvalMath pinned planner:** `MoralityLabAI/EvalMath` commit `98008b65123f2632f3979849d2bc36db05352c18`, `preflight.py` Git blob `bc45006d675378ab963aae42dd3270939e25e150`.
- **Sealing:** `confirmation_authorized = false` across all receipts; zero historical sealed confirmation cohorts accessed; all 72 held-out TRM boards (`row >= 15000`) verified full-automorphism-disjoint from `train.csv`, `test_sudoku_bench.csv`, `loopscope02/benchmark_bundle.json`, and all `120` `BLC-14` boards (`row 12000..14999`).
