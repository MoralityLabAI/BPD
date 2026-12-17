# BPD-QV-04: residual-aware recurrent quantization repair

Development-only CPU synthetic pilot, 2026-12-12. Parent: `43478d53b507cb38b7f559e029db08459a7629a4` (QV-03). The registered donor-prior primary comparison failed; residual-aware receiver calibration gave a large descriptive repair signal. This is not confirmation or native BPD evidence.

## Protocol

12 independently initialized and relabeled 560-parameter recurrent attention models, 23 states, depth-four supervised training. Each root partitions all 483 affine transition maps into 291 training, 48 unlabeled fitting, 48 unlabeled budget-selection and 96 development maps. Fit one start/map, select on two distinct starts/map, and score all 23 starts/development map (2,208 cases/root; 26,496 total). Donors exclude affine receiver tables by construction but share the same task structure. The calibration uses FP hidden trajectories and complete logits through depth eight, without task labels. Development depths are 1,2,4,8,16. All twelve roots, including imperfect FP and QAT fits, are retained. No sealed cohort was generated or read. Local input lock predates the smoke and full run; no externally timestamped preregistration is claimed. Analysis code was written after the run.

Let `e=Q(W)-W`, and let `J` be the FP Jacobian of concatenated normalized hidden trajectories and logits on the fitting split. `C` is its Q/K/V column submatrix. The quadratic repair objective is `||Je+C delta||^2/s + lambda||delta-v_D||^2`, where `s=mean(diag(C^T C))`, `lambda=.25` for the donor and sham arms. Receiver-only repair sets lambda=0. Receiver PTQ scales and code lattice are frozen. At most one signed interior-code move per Q/K/V row; the residual-only greedy row ordering and unlabeled selection loss choose a budget from 0,1,2,4,8,16,24 (clipped to eligible rows). Each correction arm gets exactly those rows and the same physical dose. Linear fits use an initial greedy pass and three coordinate sweeps. Nonlinear arms refine their respective linear initialization for two sweeps using actual FP trajectory/logit reconstruction loss (donor prior rescaled by s). The exact delivered code values are audited; nonlinear candidate evaluation uses FP base+delta addition, which can differ from the delivered multiply by floating-point rounding. QAT is a separately fitted diagnostic with the same 100-step schedule as the matched FP receiver, not a tuned QAT upper bound. PTQ is simple symmetric rowwise quantization, not GPTQ/AWQ. All inference is floating-point simulated quantization.

## Results

| Arm | Mean % | Depth 1 | Depth 2 | Depth 4 | Depth 8 | Depth 16 |
|---|---:|---:|---:|---:|---:|---:|
| fp | 97.375 | 99.294 | 98.879 | 98.113 | 96.445 | 94.143 |
| ptq | 81.324 | 98.592 | 93.792 | 85.413 | 71.675 | 57.148 |
| qat | 89.594 | 97.747 | 95.886 | 92.316 | 85.568 | 76.453 |
| residual | 91.052 | 98.494 | 96.403 | 93.093 | 87.357 | 79.914 |
| donor | 89.931 | 98.864 | 96.309 | 92.055 | 85.164 | 77.261 |
| flip | 87.062 | 98.721 | 95.369 | 89.700 | 80.574 | 70.947 |
| prior_only | 80.616 | 98.030 | 92.376 | 83.643 | 70.784 | 58.247 |
| nonlinear | 95.373 | 98.921 | 97.845 | 96.377 | 93.675 | 90.048 |
| nonlinear_donor | 95.845 | 98.792 | 97.845 | 96.664 | 94.539 | 91.384 |
| sham0 | 88.112 | 98.581 | 95.026 | 89.715 | 82.363 | 74.875 |
| sham1 | 87.602 | 98.755 | 95.490 | 90.006 | 81.439 | 72.320 |
| sham2 | 89.254 | 98.502 | 95.648 | 91.384 | 84.469 | 76.268 |
| sham3 | 89.114 | 98.532 | 95.645 | 91.304 | 84.258 | 75.830 |

All contrasts below are depth-16 paired root means in pp, with descriptive 50,000-resample root-bootstrap 95% intervals and positive/negative/tied root counts. No multiplicity-adjusted discovery is claimed.

| Contrast | Mean pp | Interval pp | + / - / tie |
|---|---:|---|---|
| donor-residual | -2.653 | [-4.710, -0.849] | 1/6/5 |
| residual-ptq | +22.766 | [+9.326, +37.798] | 8/3/1 |
| nonlinear-ptq | +32.899 | [+15.931, +50.268] | 9/2/1 |
| nonlinear_donor-nonlinear | +1.336 | [+0.057, +3.661] | 6/0/6 |
| nonlinear-residual | +10.134 | [+3.238, +18.222] | 10/0/2 |
| donor-ptq | +20.112 | [+6.412, +35.394] | 8/3/1 |
| prior_only-residual | -21.667 | [-40.078, -5.333] | 1/10/1 |
| nonlinear-qat | +13.595 | [+2.140, +26.740] | 7/5/0 |

Primary: donor minus residual -2.653 pp (1/6/5). EvalMath strict exit 2, `NO_POSITIVE_PILOT_SIGNAL`, with 12 roots, an 8 pp science floor, 12 pp planning target, 60 comparisons, no sealed confirmation set and no calibrated 95/95 sham tolerance (59 independent roots minimum). Worst observed sham-vs-residual magnitude 46.558 pp is descriptive. Confirmation blocked. Nonlinear donor minus nonlinear residual is a small secondary effect (+1.336 pp, 6/0/6); different starting solutions and priors are jointly changed, so this does not identify an incremental donor mechanism. Do not scale donor transfer on this result.

Secondary engineering signal: nonlinear receiver-only repair improves PTQ at depth 16 by 32.899 pp (9/2/1), recovering 88.931% of the aggregate FP-PTQ accuracy gap. Linear residual repair recovers 61.538%; nonlinear donor recovers 92.542%. Selected move budgets `[4,8,2,8,8,24,0,4,24,24,2,4]`, median 6, mean 9.333. 11 roots select edits and one abstains. Nonlinear receiver-only repair recovers 8,887 PTQ-wrong cases and corrupts 170 PTQ-right cases; mean hidden RMS drift goes from 1.759756 to 0.750624. Exact-dose discrepancies <=2.918e-8, relative JVP audit errors <=2.326e-6. All split checks and packed correctness-bit accounting pass. One illustrative root, 2604101: 4 moves; depth16 PTQ 565/2208, residual 2186/2208, nonlinear 2204/2208. The two harmed nonlinear roots and the weak full-precision root are preserved. Secondary engineering comparison requires fresh validation and stronger controls; no confirmation gate has passed for it.

## Replay

Python/Torch/NumPy and timings in ENVIRONMENT.json. CPU single thread, torch 2.10.0+cpu. Original 27.985 s, replay 27.407 s, including training and all arms, not isolated quantizer timing. Exact same-host root dictionaries (12/12), 780 accuracy counts and all raw correctness bits/delivery records match; elapsed time excluded. Unit tests 5/5. `ROOT_DIGESTS.json` commits the full root records, including case bits. The separate downloadable archive contains the original full raw ledger (`results.json.gz`) and the original full-ledger replay verifier. The remote source and arm/count receipts reproduce that ledger without the binary artifact. Reproduce in a scratch copy:

```
sha256sum -c SHA256SUMS
python -m unittest -v test_experiment.py
python experiment.py --out replay.json
python verify_root_digests.py replay.json
python analyze.py replay.json
python evalmath_preflight.py --pilot pilot.json --out replay_preflight.json --strict --report
```

Expected last exit 2. No cross-host replay, native model, GPU allocation, packed kernel or hosted QV04-specific tests performed locally. Prior QV03 archive SHA verified and its pinned preflight replayed byte-identically with exit 2. Shared simulator dependencies are pinned copies from QV02/QV03. Do not infer transfer across architectures or production quantization latency.

## Next decision

Separate receiver repair engineering from the donor mechanism. QV05 should test low-cost residual-aware repair against equally calibrated stronger PTQ, equal-dose random edits, weight rounding-error-only edits, a local activation reconstruction method, and nonlinear coordinate repair. Fix the code format and row schedule policy; compare exact/full Jacobian with a matrix-free sketch or per-layer approximation, and measure actual calibration cost, peak memory, and gap recovery on fresh CPU roots and distinct task families. Use fresh held-out calibration/selection/development partitions and matched dose. Give the donor a separately registered optional ablation with identical initialization; no further donor scaling on QV04's negative primary. No confirmation release or GPU spending without authorization and the requisite development/sham gates.
