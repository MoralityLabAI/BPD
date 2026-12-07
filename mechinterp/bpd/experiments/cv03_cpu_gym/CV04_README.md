# CV-04: frozen root-prior allocation

CPU-only procedural evaluation. The primary policy shrinks the estimated six-component covariance toward a pure root prior, preserving the baseline projected variance. Development calibration on the pinned CV-03 raw receipt (SHA-256 recorded in frozen_cv04.json) tested six strengths. Require >=8 overrides and a paired percentile bootstrap upper bound <=0 against fresh-root allocation; none qualified. Primary shrinkage=1, secondary=0.5. This heuristic was frozen before scoring fresh panels.

## Reproduce on Linux/WSL

From this directory, copy the two exact modules evaluation_cv.py and evaluation_cv02.py from EvalMath commit f59c001152e37aad5e09095cc0a340b0089f53f1 into a local spiral_ln/ directory; hashes are in cv04_compact_summary.json. Install NumPy. Supply the original CV-03 raw output/cv03.json from the 64-panel archive to replay calibration (the pre-frozen manifest can also run directly).

    python -m unittest -v test_gym test_cv04
    python cv04.py freeze --dev output/cv03.json --out frozen_replay.json
    cmp frozen_replay.json frozen_cv04.json
    python cv04.py run --frozen frozen_cv04.json --out output/cv04_replay.json

The standalone archive includes the exact two modules, source, raw CV-03 and CV-04 data, full summary and panel CSV. The git repository contains compact summary and hashes rather than full raw receipts. The script uses 2 GiB single-process address-space limit, one BLAS thread, GPU disabled, 25-second per-arm timeout. No subprocesses. Timings are machine-dependent; raw JSON hashes include time.

## Results and scope

48 standard panels in seed namespace 20261209; 16 weaker-fit panels in 20261210; 512 reference roots each. 1,920 paired fits, 17,920 scored root/fit rows, 983,040 reference scores. 90.35 CPU seconds; 137,432 KiB peak RSS. Local 9/9 tests passed with the original receipt present. Equal-dose and sealed-root checks passed. Gate passed 47/48 standard and 6/16 stress panels.

Standard: root-prior CV-04 MSE 0.00071637 vs 0.00100650 pilot and 0.00093297 CV-02. Reduction 28.83%, descriptive paired bootstrap 95% interval 8.10–46.82%. 50% shrinkage reduced MSE 18.58%; no evidence of improvement over fixed fresh roots. The paired CV-02-minus-fresh interval crosses zero. In stress, fixed additional seeds had the lowest observed MSE (49.48% reduction vs pilot), compared with fresh roots 30.71%. Only six stress panels passed the gate; fresh-vs-seed uncertainty crosses zero. Stress changes both initialization variance and optimization budget.

Fixed baselines obey the same original CV-02 toy signal gate; all counterfactual policies are replayed offline even on failures. The primary frozen policy is exactly gate-aware fixed fresh-root allocation here. Work units are matched; timing is measured separately, and excludes planner and offline reference overhead. Intervals are descriptive, unadjusted. No native checkpoint, full mechanistic preflight, or confirmation evidence. Next: develop and calibrate a regime-aware override against both stable and fit-unstable development populations, then test in fresh namespaces and native TRM with an audited resource supervisor.
