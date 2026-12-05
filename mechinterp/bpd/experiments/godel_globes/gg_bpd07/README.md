# GG-BPD-07: context-conditioned globe routing and soft gluing

Evidence: six frozen 24D Boolean executor checkpoints, 48 architectural rank-one components. No native Inkling/BPD model evidence. All six leave-one-instruction-out folds per checkpoint (36); the underlying model had trained every instruction. Each fit uses 384 RNG draws at depth 4 from programs excluding the held-out instruction throughout prefix and suffix. Evaluation uses paired 192 trajectories per depth (12,20) and condition (seen,excluded), eight random unit directions, dose .8. 27,648 evaluation trajectories including paired conditions; the excluded condition changes the first suffix instruction only. New random streams, not certified semantic-disjoint roots. First-transition finite pulse approximation with exact clean preactivation and three exact suffix transitions, not a reduced recurrent simulator.

## Methods

Physical factors selected per root: top 20 by activation, instantaneous reader derivative norm, learned ridge log-score, fixed training mean, random, or delayed-Jacobian diagnostic oracle. Instantaneous reader E=R diag(1-tanh(pre)^2) U diag(g); component score ||E_c||^2 ||v_c||^2. Learned score has component intercepts and shared four-feature log-scaled ridge regression; no instruction IDs, but the known local gate depends on instruction. Its four features are gained write norm, instantaneous reader norm, activation norm, gate squared. Fit frames from signed delayed responses on fitting roots only. Two free 5D frames, union rank 10; matched sparse comparison rotates within identical union span using training-response PCA and chooses 5 of 10 coordinates. Independent global PCA sparse comparator. Both dynamic routing methods use two coordinate-descent sweeps minimizing signed instantaneous reader residual; no destination future derivatives used in primary routing, even though computed for diagnostic scores. Full selected factors and global 10D projection use more coordinates. No actual runtime or storage comparison.

After primary results inspected, exploratory geodesic interpolation derives 3 or 5 charts from endpoint principal vectors; every chart has rank 5 and stays in the original union. Route with same instantaneous reader and two sweeps, starting at original endpoints. Fixed-length chart index 1,2,3 bits for 2,3,5 charts; sparse 5-of-10 index 8 bits. Excludes basis and component indices and computation overhead. No continuous per-component mixture or claim of semantic manifold geometry.

## Results

Mean fold-level finite intervention NRMSE (%) on excluded instructions, depths 12/20:
- Full selected, fixed: 59.760631 / 61.035258
- Activation: 52.067515 / 51.954108
- Immediate reader: 30.172356 / 32.146536
- Learned: 30.011555 / 32.150355
- Delayed oracle: 25.420398 / 27.044296
- Frozen globe: 42.399496 / 44.719673
- Dynamic globe: 42.004418 / 43.915451
- Frozen matched-union sparse: 41.015168 / 43.657761
- Dynamic matched-union sparse: 38.616042 / 41.102094
- Dynamic independent PCA sparse: 37.920845 / 40.253191
- Global union rank 10: 37.104621 / 39.604492
- Geodesic 3: 41.076796 / 43.394756
- Geodesic 5: 40.792936 / 43.010752

Learned full selected beats fixed 72/72 excluded fold-depth cells; two-chart globe beats dynamic matched sparse 5/72; five-chart geodesic beats endpoints 67/72 and matched sparse 16/72. Five-chart interior routing 31.888021% / 31.868490%. Mean principal cosines 0.924841,0.863577,0.776875,0.596927,0.234353; mean squared overlap 2.675002. Endpoint NRMSE replay exact in all 72 cells. Orthogonality, endpoint projector equality, selection and support budgets, and direct vs reconstructed finite-pulse parity are checked by source assertions. No CI claim. The 72 comparisons share six checkpoints and correlated folds; not independent statistical replicates. Report model-level averages. No evidence for geometry superiority or semantic mechanisms.

## Run

Use original checkpoint hashes from sibling gg_bpd06/summary.json. The separate local bundle includes the original six checkpoints, raw receipts and all dependencies. Repository branch contains source and compact results; checkpoint binaries and raw full arrays omitted.

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python soft_routing.py --checkpoint-dir checkpoints --output results
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python geodesic.py --checkpoint-dir checkpoints --output geo --primary results

Remove old result directories to force reruns. Local CPU PyTorch 2.10.0; NumPy/SciPy. Next: causal selection as primary native BPD hypothesis, full vs projected response test; sparse support as mandatory comparator, keep globe display exploratory. Use INK-BPD-06 capture closure and finite-pulse parity before attempting native model claims. No ARG-03-N sealed roots.
