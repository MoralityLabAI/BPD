# TRMP-GYM-05A/B: counterfactual repair dictionaries and coalition rank ceiling

Executed on CPU torch 2.10.0+cpu, Python 3.13.5, single thread. Source blobs byte-identical to executed files. Raw original receipts and scripts supplied in archive; compact per-root counts, timings and raw SHA256s committed. Reproduce from this directory with python repair_fit.py and python rank_sweep.py. These experiments extend the independent colored pointer-walk fixture, not native BPDTrainer/TRMP. The previous optional native wrapper remains untested.

## 05A method
Eight fresh initialization/data roots (2100000..2100007); root 2100000 also used for smoke debugging, so this is exploratory. Eight base training steps, 400 parameters, shared 12x12 message matrix. Independent exact pointer-walk target checks inherited from component_gauge.py. Initialize all trained dictionaries with the same 24 SVD/random factors. Generate 32 separate development episodes on four eight-update rank-one repair trajectories with resets; distinct training, query and behavior batches. Use a full-query forward after each hypothetical edit. The vectorized candidate loss agrees with scalar execution, max error 2.38e-7. Behavioral objective is the inherited masked distillation and weight-fidelity fit. Repair-only adds expected query CE loss over 24 norm-matched rank-one candidate edits with softmax of absolute truncated training-gradient projections (temperature .12); gradient sign detached. Joint combines behavior, faithfulness and repair. Fit 32 Adam steps; freeze dictionary. Final repair uses 16 new training batches, depth 6, four retained backward rounds except full-horizon rank-one control. Every applied step has Frobenius norm .055, and all rank-one arms check numerical rank. Every arm sees identical independent test graphs at depths 8 (24 nodes) and 10 (32 nodes), 128 graphs per depth per root. The cumulative edit is not restricted to rank one. The independent query labels are development supervision, not deployment test labels.

| Arm | Depth 8 node acc | Depth 10 node acc | Mean local rank-one efficiency |
|---|---:|---:|---:|
| Noop | 50.17% | 41.13% | n/a |
| Initial | 55.67% | 54.50% | .615 |
| Behavior | 55.73% | 54.39% | .630 |
| Repair | 55.41% | 53.69% | .799 |
| Joint | 57.11% | 56.14% | .808 |
| Joint random component | 49.84% | 42.08% | .073 |
| Random bank | 56.74% | 50.46% | .232 |
| Direct rank one | 60.89% | 56.41% | 1 |
| Full-horizon rank one | 64.05% | 60.01% | 1 |
| Unrestricted gradient | 84.62% | 80.41% | 1.228 (not rank one) |

Joint vs behavior +1.38/+1.75 pp (5/8, 3/8 wins at depths 8/10). Joint vs direct rank-one -3.78/-.27 pp (2/8, 1/8). Full-horizon rank-one and unrestricted gradient outperform. Whole-graph exact solves in joint: zero at both depths. Unrestricted: 20.80%/12.70%. All fits and failures retained. Mean behavior/repair/joint fitting CPU .049/.207/.244s, separate episode preparation .052s. Repair loops ~20ms each, unrestricted ~18ms, direct rank-one ~20ms. Fit arms have unequal training cost; same local dose/step counts, not same end-to-end budget. With the observed means there is no positive amortization crossover for joint vs direct rank-one because even its repair loop is slightly slower; tiny timing differences are noisy and no robust speed claim follows. The candidate batch forwards number 768 per repair-aware fit; episode preparation contains additional gradients, and overhead is not free.

## 05B rank sweep
Fresh eight roots 2200000..2200007. Same frozen non-message weights, 16 equal norm edits, same training minibatches. Normalized truncated SVD of the current four-round gradient, ranks 1,2,4,8 and unrestricted. This is the exact optimum of the *linearized surrogate* over rank <= k and fixed Frobenius dose, by von Neumann's trace inequality and Cauchy-Schwarz on singular values: max inner product = dose times sqrt(sum of the top k squared singular values), attained by the normalized top-k SVD. Truncated BPTT is a surrogate, not necessarily the full recurrent gradient. The theorem is not an exact finite-step loss guarantee. For a locally L-smooth objective and unit direction D, loss decrease differs from the linear prediction by at most L*dose^2/2. Neither L nor a finite-step guarantee is measured here. Rank-one query controls use the independent depth-6 query gradient, shuffled query-label gradient, or query-forward selection of six signed rank-one candidates (three top singular directions or the leading directions at suffix windows 2,4,6). No test queries enter selection. Extra gradient and candidate-forward calls recorded.

| Rank/method | Depth 8 node acc | Depth 10 node acc | Exact graph depth 8 | Mean repair CPU ms |
|---|---:|---:|---:|---:|
| Noop | 51.25% | 41.78% | 0% | .01 |
| 1 | 57.45% | 55.34% | 0% | 18.83 |
| 2 | 73.43% | 70.91% | 3.22% | 19.06 |
| 4 | 75.61% | 72.38% | 10.35% | 20.07 |
| 8 | 75.67% | 72.50% | 10.35% | 19.13 |
| Unrestricted | 75.68% | 72.50% | 10.35% | 18.57 |
| Full-horizon rank 1 | 63.35% | 60.26% | .10% | 19.93 |
| Query rank 1 | 60.70% | 57.89% | 0% | 32.80 |
| Shuffled query rank 1 | 48.07% | 35.00% | 0% | 31.83 |
| Query SVD candidates | 61.47% | 59.97% | .29% | 32.56 |
| Query multi-horizon candidates | 63.77% | 60.19% | 0% | 68.58 |

Rank 2 vs 1 +15.98/+15.57 pp (6/8 wins both); rank 4 vs 1 +18.15/+17.04 pp (7/8 and 6/8). Mean alignment with each arm's own current truncated gradient .881 (rank1), .984 (rank2), .9994 (rank4), essentially 1 at rank8. Similar mean gradient alignment does not establish equivalence of trained policies; all trajectories differ. Full gradient in 05B weaker than 05A because the seeds differ; compare only paired within-stage contrasts. Query-forward selection is expensive and adds little. Shuffled-label arm deliberately uses invalid query targets as a negative control, never exported as verified examples. Candidate SVD index "line_search" is a historical mode name; it searches signed directions at one fixed norm, not step size.

## Next preregistered design proposal: multi-component coalition
Given dictionary atoms A_i normalized in Frobenius norm, choose at most k atoms, solve Gram-system projection of current gradient onto their span, normalize projected sum to fixed dose. Sum of k rank-one matrices has rank <= k; use rank and norm assertions, handle near-singular Gram matrices with pseudoinverse and threshold. Compare greedy orthogonal matching pursuit, exhaustive pairs (276 for 24 atoms), random selection with same candidate count, initial and gauge-rotated bank, direct normalized rank-k SVD, full gradient. Record projection energy, verified node/whole-graph repairs, independent validation loss, per-pass activation intervention magnitude, net displacement and candidate-search CPU. Fit coalitions to downstream repair with held-out episodes and freeze before evaluation. Rank 2 and 4 are chosen from 05B exploratory observations, so fresh roots are necessary. Strong comparator is direct rank-k gradient, which is first-order optimal for the same local gradient and rank bound. To establish a dictionary advantage, it must offer downstream benefit, reduced compute or transferable structure above that comparator, not a claim that it beats the linear optimum.

## EvalMath disposition
Unit is independent base model/data seed, n=8 per stage; nodes and graphs are nested observations. A ten arms, B eleven, adaptive stages with multiple comparisons, two OOD readouts. No independent high-confidence sham floor, no confirmatory power analysis, no prospective evidence gate passed. The suggested 2pp minimum is inherited exploratory design reference. 16 new roots, reserved confirmation 610000..610063 untouched; ARG-03-N seal untouched. Rank-two results are exploratory evidence for further testing. REDESIGN_OR_PILOT_ONLY. Native BPD fit, exact rank/dose/time matched coalition tests, stronger independent topologies, actual end-to-end speed comparison, and data promotion remain open.
