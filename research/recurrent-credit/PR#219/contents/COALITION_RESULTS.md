# TRMP-GYM-06A/B: rank-two and rank-four component coalitions

Executed CPU PyTorch 2.10.0+cpu / Python 3.13.5, one thread, peak RSS 338476 KiB. Script blob c35dd73ff1d1718388043895fd822df3b050ce58 matches executed source. Compact per-root counts and rounded timings are in receipt_coalition_compact.json; full original JSONs and dependencies are supplied in the downloadable archive.

Run from this directory:
```sh
python coalition.py --seed 2300000 > receipt_coalition.json
python coalition.py --roots 4 --seed 2400000 --timed --budget .35 > timed_part1.json
python coalition.py --roots 4 --seed 2400004 --timed --budget .35 > timed_part2.json
```

## Method
Same independently verified colored-pointer fixture and undertrained 400-parameter base (8 steps). Eight fresh independent initialization/data roots per stage. Smoke seed 2399000 excluded. Fit 24 rank-one atoms from common SVD/random initialization using 32 separate rank-two repair development episodes. Single fit uses 24 signed rank-one candidates per episode; pair fit uses 15 pairs from the six highest absolute gradient projections. Both optimize masked behavioral KL, fidelity, balance and softmax-weighted independent query CE after proposed edits. Both freeze dictionaries before evaluation. Equal fit steps, unequal candidate menus and fitting costs.

For normalized atoms a,b, correlation r and projections p,q, the exact two-atom projection uses coefficients (p-rq)/(1-r²), (q-rp)/(1-r²). Pairs with determinant <=1e-5 fall back to the better single atom. Exhaustive search checks all 276 pairs. Greedy function named omp is orthogonal least squares (normalized residualized-atom correlation, not ordinary OMP). Sum of k rank-one atoms has rank <= k. Normalize each edit to Frobenius dose .055; assert rank, norm and efficiency bound relative to the exact local rank-k SVD. 2208 pair least-squares checks in FP64 on eight random matrices, max error 1.11e-15; eight greedy parity checks, duplicate/opposite atom finite-output check. Repeated checks across invocations count once.

Rotated bank preserves unnormalized VU before normalization, max error 3.58e-7. Random and initial banks also contain 24 candidates. Random subset projects current gradient onto selected span. Direct SVD uses the same truncated gradient. Test: 128 fresh graphs per depth/root, depth 8/10 with 24/32 nodes, independent exact pointer-walk labels. Whole-graph accuracy requires every node correct.

## 06A: 16 equal-dose updates
| Arm | Node d8 | Node d10 | Exact d8 | Exact d10 | Local rank-k efficiency |
|---|---:|---:|---:|---:|---:|
| Noop | 49.37% | 41.53% | 0% | 0% | n/a |
| Initial greedy2 | 68.62% | 61.43% | 1.17% | 0% | .649 |
| Single-fit greedy2 | 67.16% | 63.89% | 1.37% | 0% | .786 |
| Pair-fit greedy2 | 73.52% | 69.76% | 1.66% | 0% | .823 |
| Pair-fit exhaustive2 | 73.63% | 69.92% | 1.66% | 0% | .823 |
| Pair-fit random subset2 | 60.31% | 52.79% | 0% | 0% | .221 |
| Random bank greedy2 | 54.98% | 50.53% | 0% | 0% | .248 |
| Rotated greedy2 | 61.98% | 58.49% | .78% | .20% | .496 |
| Initial greedy4 | 71.13% | 62.62% | 1.17% | 0% | .664 |
| Single-fit greedy4 | 69.12% | 64.94% | .98% | 0% | .800 |
| Pair-fit greedy4 | 75.06% | 70.82% | 1.76% | 0% | .844 |
| Random bank greedy4 | 56.59% | 51.20% | 0% | 0% | .292 |
| Rotated greedy4 | 69.54% | 63.60% | 2.05% | .20% | .565 |
| SVD2 | 77.66% | 71.33% | 2.93% | .10% | 1 |
| SVD4 | 78.44% | 72.08% | 3.52% | .20% | 1 |
| Unrestricted | 78.44% | 72.19% | 3.52% | .20% | 1 |

Pair-fit greedy2 vs initial +4.90/+8.33 pp d8/d10; vs SVD2 -4.14/-1.57 pp, wins 3/8 each depth (one d8 tie). Exhaustive selection adds only .11/.16 pp. Mean pair preparation .2514s; repair .0207s (rank2), .0233s (rank4); direct SVD2 repair .0195s. No observed positive marginal-time amortization crossover in this fixture.

## 06B: approximately equal CPU time
Fresh eight roots, split into two processes, nominal 350ms CPU/arm. Debit measured episode preparation, relevant fitting and shared bank construction once against each hypothetical arm. Stop after crossing the cap; observed 350.098–355.461ms. All 400-batch streams non-exhausted. Timing includes rank/SVD diagnostics even for dictionary arms; not minimal deployment. Initial factor generation/SVD of base weight occurred outside measured bank cost. Common base training, repair/test generation, optimizer construction before fit timer, evaluation and fixture startup excluded. Actual total campaign includes unused fitted variants; per-arm time is counterfactual accounting. Cumulative edit dose varies with updates; 06A isolates equal dose. Single timing run/arm/root, timing hardware-specific.

| Arm | Node d8 | Node d10 | Exact d8 | Exact d10 | Updates | Prep ms |
|---|---:|---:|---:|---:|---:|---:|
| Initial greedy2 | 93.66% | 93.74% | 54.49% | 52.25% | 253.625 | .317 |
| Pair-fit greedy2 | 92.53% | 89.66% | 59.38% | 50.10% | 69.5 | 258.319 |
| Pair-fit greedy4 | 95.02% | 91.46% | 63.77% | 53.03% | 62.375 | 258.319 |
| SVD2 | 98.30% | 96.53% | 81.74% | 78.91% | 286.25 | 0 |
| SVD4 | 98.52% | 96.89% | 88.57% | 87.50% | 279.625 | 0 |
| Unrestricted | 98.52% | 96.89% | 88.57% | 87.50% | 295.125 | 0 |

Pair-fit rank2 loses/ties SVD2 in all eight d8 roots, wins one d10 root. Strong baselines approach ceiling. New independent topology needed.

## EvalMath disposition and handoff
Independent unit = initialization/data root, n=8/stage; nodes nested within 128 graphs per depth. 16 equal-step arms and six timed arms, two readouts. All exploratory; 2pp proposed floor, no calibrated sham tail or confirmatory power analysis. Reserved seeds 610000..610063 and ARG-03-N seal untouched. REDESIGN_OR_PILOT_ONLY. Total new main-run CPU 27.176s excluding smoke and verification startup. Native BPDTrainer/TRMP, activation-dose calibration and corpus admission remain open.

Next test: transfer amortization, fitting one dictionary once and applying it across distinct task distributions or related checkpoints. Separate same-physical-coordinate transfer from cross-model transfer (latent permutation/alignment must be explicit, learned without test labels). Charge source fitting and target calibration; compare transferred random/SVD subspaces and local rank-k gradients. Include a failure-rich independent topology and exact whole-graph repairs, preregister target access and checkpoint drift. A dictionary must yield cheaper or more transferable repair than local rank-k SVD, which is first-order optimal for the declared local gradient. Avoid further tuning this same fixture absent a new discriminating hypothesis.
