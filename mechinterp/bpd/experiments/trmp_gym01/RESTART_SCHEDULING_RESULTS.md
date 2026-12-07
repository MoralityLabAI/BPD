# TRMP-GYM-12A/B: allocation of recurrent search computation

Executed NumPy 2.3.5 / Python 3.13.5 with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. CPU only. Source blobs match the executed files; full JSON receipts and scripts are supplied in the chat archive. Repository compact receipt contains all aggregate root counts and raw hashes.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python restart.py > receipt.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python restart_controls.py > receipt_controls.json
```

## Problem and policies

Full-rank, anchored GF(2) systems with two known variables. Each random arity-three or mixed arity-three/four relation contains at least two unknowns, so ordinary unit propagation cannot start. Every accepted generator instance is checked by integer elimination for uniqueness. Independent certificate checks use the original equations and fixed anchors; the planted assignment is used only to audit the verifier after candidate selection. No planted labels enter inference or controller features. Test strata (variables, density, relation arity): (26,2,3), (40,1.7,3), (40,2,3/4), (64,2,3/4). Forty-eight systems per stratum, four strata per root, eight roots per stage. Independent unit is the root; systems and strata are nested.

Scalar signed-product message recurrence from 11C, random Rademacher initial logits, four candidate hypotheses initialized once, prefix certificate selection after each pass, initial candidates also scored. These are allocations among preinitialized trajectories, not fresh replacement restarts after initialization. Four-hypothesis uniform assigns ten passes each, parallel or serial; adaptive policies warm up each candidate with four passes then allocate two-pass blocks. Greedy uses best satisfaction fraction plus half the most recent progress minus a staleness penalty; UCB heuristic adds exploration; random selects blocks uniformly. Learned policy uses ridge regression over nine label-free trajectory features: current/best satisfaction, progress, age, staleness, confidence, sign flips and squared satisfaction (plus intercept). Training labels measure best-so-far improvement across the next six passes plus .25 for newly attained exact certificate. Controller fit uses 11,520 overlapping rows per stage, 23,040 candidate passes, with training and policy selection sharing development roots; held-out roots are distinct. No learned neural recurrent weights, native TRMP or BPD components here. All policies keep the best certificate found; no early stopping after success. Fixed budget is exactly 40 candidate passes per instance (independent of number of trajectories); timed runs permit up to 80 passes and stop after crossing a nominal CPU budget at a pass boundary. Initialization and scheduler costs are included in run time. Preparation, model/controller development, dataset generation, tuning and final planted-label checks are excluded. Learned development cost .109/.183 seconds is additional. Timed results have coarse granularity, overshoot and runtime variance.

## 12A: initial controller comparison

4 development roots with 3 strata (18 variables arity3 density2, 26 arity3 density2, 26 mixed arity density1.7). Independently select gain in {2.4,4.8,9.6} and amplitude in {.05,.2} by development complete solves. 432 tuning runs. Fresh roots 3920000 + 100*i, i=0..7, with stratum offset j=0..3. All selected gain4.8; greedy amplitude .05, others .2. Fixed serial and parallel uniform success masks identical for all 32 evaluated batches. Time budget scaled by n*density from median development parallel 26-variable run, 7.98–19.64ms/batch. Timed policies reuse fixed-round tuning; not independently optimized for time.

| Mode | Fixed-round exact | Timed exact | Timed ms | Timed passes |
|---|---:|---:|---:|---:|
| Serial uniform | 29.04% | 18.29% | 12.966 | 31.03 |
| Parallel uniform | 29.04% | 28.26% | 13.426 | 39.13 |
| Random allocation | 29.43% | 20.57% | 12.970 | 30.34 |
| Greedy | 39.39% | 33.66% | 12.971 | 30.84 |
| UCB | 38.22% | 33.01% | 12.934 | 31.63 |
| Learned | 34.24% | 22.92% | 12.968 | 29.34 |

Greedy vs parallel fixed +10.35pp, 8/8 roots, timed +5.40pp, 6/8. Greedy uses a different selected amplitude. Greedy improves particularly on 64-variable mixed-arity systems, 21.61% vs 5.73%. Fixed-round execution is slower than parallel uniform (16.246 vs 14.019ms). Initial exact Gaussian elimination solves 1536/1536, mean 19.489ms per 48-system batch. The first exact implementation is deliberately simple and must not be treated as an optimized comparison. Max nominal time overshoot 13.1%.

## 12B: common initialization, stronger static and exact baselines

3 new development roots with all four evaluation-size strata, distinct from 8 fresh evaluation roots 3950000 + 100*i and stratum offsets. Fit controller again; changes include training size/density distribution. Test fixed gain4.8 at both common amplitudes, initial candidate RNG shared within root/stratum (one/two trajectory baselines use first one/two candidates). One×40 and two×20 fixed static baselines have fewer candidates but same total passes. For timed comparisons each mode independently tunes gain/amplitude with 432 development runs, budgets calibrated per stratum via 36 repeated parallel timing runs. Four nominal budgets 8.457/11.142/12.586/19.442ms. Policy fitting and timing selection have no access to fresh root outcomes.

| Policy | Fixed .05 | Fixed .20 | Timed exact | Timed ms | Timed passes |
|---|---:|---:|---:|---:|---:|
| One parallel trajectory | 29.04% | 26.69% | 28.13% | 13.287 | 37.03 |
| Two parallel trajectories | 35.35% | 35.09% | 36.13% | 13.413 | 41.19 |
| Four parallel trajectories | 29.82% | 30.79% | 33.59% | 13.748 | 43.63 |
| Greedy | 40.76% | 39.26% | 36.52% | 13.300 | 33.22 |
| UCB | 40.04% | 40.23% | 36.20% | 13.291 | 32.97 |
| Learned | 42.77% | 42.38% | 33.01% | 13.256 | 32.53 |

At equal passes the learned controller beats two-parallel by +7.42/+7.29pp at .05/.20 respectively, 8/8 roots each; greedy +5.40/+4.17pp, 7/8. Under timed tuning greedy vs two-parallel +.39pp, 5/8 wins, 1 tie, so practically unresolved; learned loses 3.13pp. Timed overshoot can reach 22.4%; these are approximate process CPU controls rather than strict hard-budget comparisons. No claim that adaptive allocation wins under precisely matched time. Fresh evaluation includes both amplitudes and multiple policy comparisons.

Optimized exact solver uses highest-pivot bitset basis with XOR elimination followed by ascending back substitution. 570 random consistent systems compare rank and solution against the generator's elimination, plus explicit underdetermined and inconsistent cases. Every test assignment is independently verified. It solves all 1536 systems, mean 6.848ms/batch, including conversion of public equations and certificate verification. Per stratum mean 3.072,5.340,6.821,12.159ms. Exact elimination is both more accurate and faster than the tested approximate search at these problem sizes. This controls a major weakness of the linear XOR benchmark; the scheduling effect is only meaningful within a recurrence-restricted problem. Timing is hardware-specific, not a general complexity benchmark.

## Disposition

16 new evaluation roots, 7 development roots, 960 main evaluated batch-policy runs, 64 exact-solver batches, 864 tuning runs, 36 timing calibration runs. CPU totals 11.812+16.480=28.292 seconds excluding smoke and packaging; peak RSS 116040 KiB. No data promotion, native BPD integration or upstream TRMP reproduction. Root-level multiple comparisons and adaptive study design remain exploratory; no calibrated sham tail or prospective power gate. Reserved roots 610000..610063 and ARG-03-N remain unopened. REDESIGN_OR_PILOT_ONLY.

Next: use genuinely nonlinear satisfiability/optimization constraints where GF(2) elimination is not a complete solver. Start with exact small-instance enumeration as structural ceiling, SAT/MaxSAT solver as practical comparator, and independent certificate checking. Freeze a pass scheduler before evaluating on unseen size and hardness; include one/two/four static schedules, gain/initialization tuning, diverse restart portfolios, exact residual bounds and same-clock controls that include policy fitting amortization. Test whether a controller yields fewer verifier calls or better exact solve rates at fixed time; use actual native TRMP/BPD only when separately implemented and checked.
