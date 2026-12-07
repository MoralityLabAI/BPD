# TRMP-GYM-09A/B: source sample efficiency, reuse and GF(3) negative control

Executed CPU PyTorch 2.10.0+cpu, Python 3.13.5, one thread per run. New source files verified against local Git blob hashes. Full receipts and exact source files supplied in the downloadable archive; root-level solve counts and rounded CPU timings in receipt_reuse_repository.json.

```sh
python verify_mod3.py
python reuse.py --field 2 > receipt_gf2.json
python reuse.py --field 3 --roots 4 --tune-roots 2 > receipt_gf3_pilot.json
```

## Design
Use the existing GF(2) anchored XOR model and independent GF(3) model with 360 learned parameters (12-dimensional hidden state, 3-way categorical readout, shared recurrence). For GF(3), all nonzero coefficients 1 and 2 are allowed. The factor message for variable i and hypothesized value x is the probability that the weighted sum of other variables equals rhs-c_i*x mod 3, under independent categorical beliefs. Cyclic convolution computes this message. It is an engineered relation-aware operation, not a learned algorithm from scratch. The model learns aggregation and hidden dynamics. Independent integer modular elimination checks uniqueness and consistency of every generated system; predicted assignments are checked against all relations with anchors clamped. Independent exact Fraction enumeration agrees with the categorical message calculation on 1,440 probability elements, max absolute difference 1.11e-16. The verification script separately rejects inconsistent/underdetermined examples. Exact elimination is the structural solver ceiling.

Eight base training updates on pairwise source constraints, 12 graphs per minibatch. Source gradients measured at the frozen source checkpoint from independent 18-variable pairwise batches. Prefix averages of 1/2/4/8 gradients reused across 2/4/8 target datasets. Alternating mixed and all-ternary arity targets, independently generated but nested within each root and sharing the same base model; not independent task objectives or cross-model transfer. Each target uses four rank-two normalized SVD block updates, each based on at least one current target gradient, last four of six rounds differentiated. Evaluation at ten rounds and 26 variables, 48 systems per target. All edit norms and numerical rank bounds asserted. Source prior uses normalized blend; shuffled-label and isotropic random priors use same alpha and dose. Target-only equal-total baseline distributes the extra source call count across target datasets, then across four updates, averaging independent extra gradients at each current parameter state. It takes exactly 4*M+S total gradient calls as the source arm, with four same-norm rank-two edits per target. Remainder extra calls go to first targets/updates, hence small family-order bias; future rotate allocation. Target-only average-gradient comparator is one specific use of equivalent budget; alternatives such as extra updates, target-gradient pooled priors, momentum, or validation-based trust regions remain to be tested. No eval labels enter repair.

Separate tuning roots: GF(2) 3 roots 3100000..3100002, GF(3) 2 roots 3200000..3200001. Choose common dose and source/null mixing coefficient by minimum average development loss of target-only and S=4 source arm. Candidates .10/.20/.40/.80 and alpha .25/.50. Freeze parameters before each evaluation run. Equal-dose design; individual control-specific tuning would be a separate stronger comparison. GF(2) chooses .40/.50; GF(3) .80/.50 (dose at grid ceiling).

## GF(2) eight fresh roots 3110000..3110007
For eight reused targets, exact graph solve percentage:
| Source calls | Source prior | Equal total target | Random | Shuffled |
|---:|---:|---:|---:|---:|
| 1 | 28.22 | 11.56 | 13.80 | 1.69 |
| 2 | 27.99 | 11.59 | 13.31 | 2.08 |
| 4 | 29.23 | 12.92 | 13.28 | 2.38 |
| 8 | 29.04 | 13.44 | 14.39 | .81 |

At S=1 and M=8, 867/3072 vs 355/3072 exact solves (difference 512/3072 = 16.67 pp), all eight root differences positive. The independent unit is the base initialization/data root, not 3072 nested graphs. Total 33 gradient calls and 32 edits in both policies across 8 targets. At M=2/4/8, one-source exact 27.60/27.99/28.22%, equal-total target 10.55/10.09/11.56%; 8/8 root wins in each nested reuse comparison. Charged ms per target 18.55/16.65/15.58 vs 15.97/15.36/14.98. 8-target source mean ~4% larger measured charged time. No monotonic claim about S: single-source prior captures nearly all observed aggregate benefit at this grid. 944 unique evaluation policy/target runs, 72 tuning runs. Same target runs reused across grid prefixes, so 12 cells are correlated.

## GF(3) four-root pilot 3210000..3210003
Full eight-root job hit execution time limit before writing its receipt. Completed smaller rerun on first four roots with two tuning roots (the interrupted run had three). Same selected dose and alpha. These roots are exploratory and overlapping with the interrupted attempt, not a fresh confirmation.
| Source calls | Source prior | Equal total target | Random | Shuffled |
|---:|---:|---:|---:|---:|
| 1 | 24.35 | 27.54 | 27.60 | 0 |
| 2 | 24.15 | 27.34 | 19.86 | 1.11 |
| 4 | 23.57 | 27.15 | 19.66 | 0 |
| 8 | 23.70 | 27.67 | 20.90 | .46 |

At S=1/M=8, 374/1536 vs 423/1536, one of four roots wins. Source 23.20ms/target vs matched-access target 22.28ms. No replication of the positive binary prior effect. At S=8/M=8 zero of four wins vs equal-total target. 472 evaluation runs, 48 tuning runs. This is within-field relation-arity transfer with independently trained models, not transfer from GF(2) to GF(3). Small sample, high root variability and boundary-selected dose prevent broad generalizations.

## Cost and evidence boundary
Completed main process CPU 23.646 + 20.516 = 44.163s, excluding interrupted full GF(3) run, verification script and initial smoke. Max reported RSS 328588 KiB per process. GF(2) and interrupted GF(3) processes ran concurrently, while reduced GF(3) ran separately. CPU time measures source minibatch creation/verification and gradient calculation for the source arm plus update-loop work, including rank diagnostics. Prior averaging happens outside timers, shuffled baseline reuses cached source data without their creation cost, random prior generation excluded; target batches, model pretraining, checkpoint setup, tuning and evaluation excluded from charged times. Not an equal wall-time or exact CPU-matched experiment. No new equal-CPU trial performed due execution limit. Source overhead divided by actually evaluated reuse prefix; not projected arbitrary deployment volume. Raw receipt records full timing and all evaluated arms. No native BPDTrainer, no upstream TRMP implementation.

## Next mechanism discrimination
One source minibatch being sufficient in binary suggests source direction rather than expensive dictionary estimation may encode a useful inductive bias. Test source-only direction, target-only pooled prior across targets at the same initial checkpoint, matched-angle random and coordinate-shuffled source priors, and phase-dependent annealing. Separate estimator variance, direction stabilization, class symmetry, and genuine relation generalization. Compare against same total calls and separately tuned equal CPU budgets. Use fresh roots, rotate supplemental gradient allocation, freeze candidate policy and calibrate the sham floor before opening a new confirmation set. Do not keep tuning binary grids without a stronger control. GF(3) needs dose search expansion and new roots, not a positive claim.

EvalMath verdict REDESIGN_OR_PILOT_ONLY: 8 binary and 4 ternary evaluation roots; 5 tuning roots. 12 nested sample/reuse cells per field, multiple arms, no prospective calibrated sham-tail or power analysis. Reserved 610000..610063 and ARG-03-N sealed data untouched. No data promotion.
