# HC-BPD-03B: overlapping mechanisms

Executed CPU-only on NumPy 2.3.5 and scikit-learn 1.8.0. Source commit a7eee2e4d5671442e21d63a7774280ac71c50797; Git blob 6ffc630e0e0992a7965427b492de51ddcc51ef7e matches the executed local file. SHA256 f5368b5762270855d555c8b6b7a58fe1042922f96e0e8da71adcbebf1cb43647.

Reproduce from this directory:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python overlap_transport.py > results.json
```
Executed result SHA256 bbae412ad6dcb189f5006a3ef078154de195caf06cb4c932b9ccff0bf65a159e.

## Protocol

96 independent roots per family per split; 576 each for train, calibration, in-distribution test and shifted test, plus 96 mixed OOD roots (2,400 total). Split seed ranges are disjoint and specified in source. Six known families: contraction, rotation, head shift, sign-gated selective repair, anisotropic contraction, null (weak background dynamics). The mixed family combines contraction, rotation and head shift and is absent from training/calibration. These are generator labels, not mutually exclusive physical causes. Each world has weak background anisotropy and head drift, random coordinates, imperfect target localization, unknown context sign, and correlated observation noise. Shift increases direction error, context flips and observation noise. The experiment measures a single-step local map, not multi-horizon Lyapunov behavior.

Fit a local linear map using 36 random signed directions at 1% dose, separate from three target doses and four random orthogonal controls. Estimate readout sensitivities using fresh directions, then score held-out target responses, signed asymmetry, linear prediction residual, singular values and estimated head cosine. In this simulator fresh head probes are inexpensive and directly available; actual native feasibility is unknown. Target margin is computed using the simulated output head and observed residual, equivalent here to a linear-head readout. Classifier is a random forest (180 trees, minimum leaf 4); class-conditional split conformal thresholds use the finite-sample corrected 90% quantile of calibration nonconformity scores. Emit a mechanism only for singleton sets. The conformal guarantee applies to class-conditional set coverage under exchangeability, not accuracy conditional on singleton selection, not unknown families or distribution shift. Comparator uses margin-only features with the same fit/calibration scheme; 03A-style rule adapts the original thresholds to averaged random controls.

## Results

| Panel | Method | Assigned | Emitted | Correct | Wrong | Set contains label |
|---|---|---:|---:|---:|---:|---:|
| Known held-out | Full | 576 | 484 | 462 | 22 | 536 |
| Known held-out | Margin only | 576 | 0 | 0 | 0 | 516 |
| Known held-out | 03A-style | 576 | 74 | 74 | 0 | n/a |
| Shifted | Full | 576 | 364 | 284 | 80 | 412 |
| Shifted | Margin only | 576 | 0 | 0 | 0 | 478 |
| Shifted | 03A-style | 576 | 59 | 58 | 1 | n/a |
| Mixed OOD | Full | 96 | 86 | 0 | 86 | 0 |
| Mixed OOD | Margin only | 96 | 0 | 0 | 0 | 0 |
| Mixed OOD | 03A-style | 96 | 29 | 0 | 29 | n/a |

For mixed OOD, emitted single-family labels are counted as errors by the registered task semantics; the label is outside the vocabulary, and coverage is therefore zero by definition. No selective accuracy is defined when emitted=0.

Known-family full classifier: 84.03% emission coverage, 95.45% singleton accuracy, 93.06% label-set coverage. Shift: 63.19% emission coverage, 78.02% singleton accuracy, 71.53% label-set coverage. Mixed: 10/96 abstentions. The full classifier trades errors for much greater coverage than the conservative 03A-style rule. On mixed systems, it is unsafe to use singleton labels as mechanistic verdicts.

| Known family | Held-out emitted | Held-out correct | Shifted emitted | Shifted correct |
|---|---:|---:|---:|---:|
| Anisotropic | 83 | 80 | 46 | 40 |
| Contraction | 91 | 87 | 89 | 86 |
| Head shift | 81 | 77 | 48 | 45 |
| Null | 65 | 63 | 44 | 17 |
| Rotation | 89 | 85 | 68 | 35 |
| Selective repair | 75 | 70 | 69 | 61 |

## Scientific disposition

03B qualifies within-generator learned diagnostics and exposes a serious open-set failure. Splits were specified in source and no post-result tuning was used; the analyst authored the generator and feature definitions, so this is not independent third-party validation or a custody-sealed benchmark. Parameters, sample size, forest and thresholds are engineering choices, not power-optimized. Synthetic observation noise is not stochastic recurrence; this run has no real model, native GPU results, SAE, or parameter-level causal attribution. No inference-time deployment is justified.

03C should estimate mechanism components rather than force exclusive labels. Train on factorial mixtures with known continuous strengths; report component error and identifiability intervals. Include holdout combinations, order-of-composition shifts, unseen nonlinear maps and a calibrated residual-based novelty gate. Calibrate on new roots and test on untouched roots; retain the present mixed and shift panels as development counterexamples. Test probe-budget ablations (1, 4, 8, 12, 24, 36 directions), head-probe availability, and multi-horizon dynamics before a native transfer. Require demonstrated compound-mechanism handling and shift abstention before attributing real-model repair. No changes to the HC-BPD-01 sealed replication gate.
