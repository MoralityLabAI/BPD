# BPD-T03: BLC/CTC paired perturbation pilot

Stacked on BPD-T02. Old references and historical cohort paths remain unchanged.
Native attention TRMs on indexed permutation tables, multi-attractor absorbing
maps, and periodic finite maps, plus corrected Sudoku4, synthetic ARC and
storyworld. New tasks use disjoint hash-bucket graph groups including inverse
canonicalization; old tasks use fresh seeds with corrected DT03 generators,
without claiming cross-campaign content disjointness.

Two calibration and two comparison teacher roots per gym. Old teachers receive
128 CPU updates, new ones 256; the 14K native TRM architecture stays fixed.
12 discovery and 8 evaluation cases/root. Boundary depth 2, physical dose .5,
protected full 11-way head and H/L energy match. Fit at continuations 1/2/4;
evaluate total depths 4/8/16/32/64. Predictions committed before finite targets.
Failed rows receive MSE 4.

- v1: T02 native BPD factors, chunked static masks for depth64.
- v2: rank-eight covariance-weighted finite Krylov observability in reachable
  whitened coordinates of edited-minus-clean state trajectories.
- v2b: context/dose-conditioned first response, then propagation by v2's A.
- v2c: original OperatorDictionary trained on paired state differences and
  multistep causal response supervision.
- Controls: T02 v2/v2b/v2c, rank-matched PCA, adjoint-only and random basis,
  full data-supported parent rank, zero, privileged native directional JVP.

Common discovery data, differing actual fit costs; native v1 retains backbone
knowledge. Full rank and native JVP are privileged controls. No equal total
FLOP, native quotient, or implicit training claim. CTC-inspired finite-map
tasks and scalar near-critical/restart diagnostics do not imply native
equilibrium convergence. Six primary pairwise comparisons per gym (36 total)
run EvalMath on two calibration roots before comparison. Sham tail unresolved,
random sign contrasts physically matched but not signed-JVP matched.
No confirmation release or scientific winner. Teachers below 80% exact or
with negligible response signals remain engineering diagnostics.

This additive pilot uses T02 bounded effect MSE and root weighting; it is
not admission to the previous T01 receipt schema. Native data, predictions,
failures, target vectors, teacher checkpoints, fit arrays and root summaries
are archived by CI. No historical sealed cohort is opened.

Sources: BLC-01/09, PRs #243 and #244; CTC-01 #247; T02 #248.
