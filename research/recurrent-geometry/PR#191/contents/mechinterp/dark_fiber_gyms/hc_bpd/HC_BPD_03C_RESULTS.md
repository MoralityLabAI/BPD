# HC-BPD-03C: continuous transport measurements

CPU execution, Python 3.13.5, NumPy 2.3.5, one BLAS thread. Revised source commit 731698e10d2ac960110d0446740533bc873e5318; verified local/GitHub blob d5dad0d5b389d291c4f91a11df54b79c9a7af045. Source SHA256 e5b50d66a9d66c4c7b2355f575705d95f4b4b282bf9346c89036eb09a92691c6. Executed output SHA256 747fe7c7f426897a77898da82ed90906e4892e88c105f1c36e32b62c1fa128dd.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python continuous_transport.py > results.json
```

## Operational quantities

At the chosen reference dose, central signed differences estimate an odd linear map J on a 12-dimensional synthetic state space. For invertible J use the unique right polar decomposition J=QS with Q orthogonal and S symmetric positive definite. The summaries are -mean(log singular values), standard deviation of log singular values, ||Q-I||_F/sqrt(2), sqrt(d E||even response||^2) for isotropic unit directions, and angular change of separately probed unit readout vectors. These identify operational properties, not causal order or a unique physical mechanism. The even response is a central asymmetry at the specified dose. It can arise without any semantic notion of error or repair. A finite-dose odd secant need not be a derivative; the cubic shift specifically tests this distinction.

Fit an odd map and rank-one even-response predictor using signed writes on an orthonormal frame followed by random directions. Revised strength estimation uses even-response energy instead of rank-one amplitude. This handles multiple orthogonal nonlinear response axes as a measurement, but the predictor still fits only one axis. Validate predictive residual on 16 separate directions at three doses and compare rank-one even spectrum; novelty score is max(relative validation RMS, second even singular value times sqrt(d/budget)). Calibrate its 95% threshold and simultaneous component intervals (nominal 90%, max scaled error) on 192 distinct roots. Test all predeclared budgets on the same roots, with dependence across budgets. No conditional coverage guarantee after novelty selection, or under shifts. Intervals measure error in this simulator, where ground truth is available.

Each iteration contains 1,344 systems: 192 each for calibration, ordinary test, simultaneous high-strength combinations, reversed operator order, extra even axis, odd cubic term and increased observation noise. The initial run informed the revised gate and estimator; the revised run shifts every seed by 500,000 to create fresh disjoint roots. No third-party sealing or independent generator authorship. The original pilot is exploratory. The revised source is the reproducible release.

## Revised results (192 roots per panel)

| Fit directions | Ordinary accepted | Ordinary joint coverage | Extra axis rejected | Cubic rejected | High noise rejected | Ordinary h=4 error |
|---:|---:|---:|---:|---:|---:|---:|
| 1,4,8 | 0 | undefined | 192 each | 192 each | 192 each | undefined |
| 12 | 189 | 173 | 158 | 192 | 192 | .0639 |
| 24 | 189 | 174 | 159 | 192 | 192 | .0498 |
| 36 | 189 | 179 | 161 | 192 | 192 | .0409 |

Low-budget results are rank-based abstentions, not successful novelty detection. Full-space quantities are not identified by these rank-deficient fit panels. A projected subspace result would require a separately defined estimand and cross-subspace validation. Orthogonal frame construction is privileged in this synthetic system. The 36-direction budget actually uses 72 state fit calls, 48 additional validation calls, 72 scalar head measurements and separate evaluation-only trajectories. Runtime cost on a transformer is untested.

At 36 directions:

| Panel | Accepted | Joint covered (all) | Joint covered (accepted) |
|---|---:|---:|---:|
| Ordinary | 189 | 179 | 176 |
| High-strength mixture | 186 | 180 | 174 |
| Reversed order | 190 | 177 | 175 |
| Extra even axis | 31 | 187 | 31 |
| Odd cubic | 0 | 0 | 0 |
| Increased noise | 0 | 14 | 0 |

Ordinary component MAE in operational units: global log contraction .0018, log-stretch dispersion .0043, polar rotation .0060, even strength .0455, head angle .0385 (radians). Joint interval half-widths respectively .08501, .03400, .19836, .09918, .19836. Joint coverage among accepted ordinary roots 176/189, descriptive only.

Even-response energy MAE on extra-axis systems .0404 vs .0947 for rank-one amplitude (57% lower). On ordinary systems energy MAE .0455 vs .0053 for rank-one amplitude. Energy therefore trades single-axis precision for multi-axis robustness. For ordinary systems the 12-direction orthonormal frame energy MAE .0314 is lower than the 36-direction mixed-frame energy MAE .0455; additional random directions do not monotonically improve every component. Future estimators should preserve isotropic quadrature and account for noise bias.

| Ordinary trajectory horizon | Rank-one nonlinear predictor | Linear-only comparator |
|---:|---:|---:|
| 1 | .0214 | .0895 |
| 2 | .0318 | .1091 |
| 4 | .0409 | .1091 |

Entries are averages across all ordinary worlds of within-world trajectory RMS error relative to initial write norm. No selection by novelty. Four-step reduction ~62.5%. High-strength mixtures and reversed order remain accurately summarized without requiring rejection. Polar summary invariants alone cannot identify composition order; they intentionally omit stretch orientation. The second even axis remains a model inadequacy (31 false acceptances). At 36 directions the initial exploratory gate rejected 139/192 extra-axis roots and the revised gate 161/192 on different seeds; this is not a paired ablation. The initial pilot ordinary interval coverage was 161/192, below its nominal 90%; revised intervals are wider. Do not retroactively label the initial experiment a success.

## Next: 03D subspace-qualified identification

Fit a multi-axis even response model with orthogonal or general input/output axes, compare rank-one, rank-two and rank-adaptive predictions under identical fit budgets. Include explicit non-identifiability cases, e.g. hidden orthogonal complement contractions, and certify only restricted maps unless extra assumptions are independently justified. Use disjoint calibration/test roots, predefine acceptance and trajectory loss gates, and measure probe cost including validation. For real Dory/DataGoblin, a 12-dimensional intervention subspace cannot identify the full 2,560-dimensional state dynamics; measure leakage outside it and only claim the restricted map. Head changes require matched clean head probes. Introduce blind multi-horizon prediction as a transfer criterion. No real model, GPU, SAE or parameter-level BPD result is claimed here. The HC-BPD-01 replication gate is unchanged.
