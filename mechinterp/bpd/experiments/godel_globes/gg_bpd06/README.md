# GG-BPD-06: exact shared-backbone Gödel Globes

Six frozen 24D Boolean executor checkpoints with 48 architectural rank-one factors from GG-BPD-04/05. No native Inkling/BPD fit, no sealed data. Fit 768 independent RNG draws per checkpoint at depth four. Test 256 per checkpoint at depths 12,20,32, eight normalized directions, doses .15/.8/1.5. These are independent random streams, not certified disjoint semantic roots. Full clean preactivation and exact three-step suffix retained: first-pulse forecasting, not a reduced simulator.

Two 5D frames use a common orthonormal 24 x (10-s) basis with exactly s common columns and orthogonal private directions. Optimize signed downstream derivative residual of selected top-20 factors via five alternating rounds, 80 QR-constrained Adam steps per round plus routing coordinate descent. Shared frames start from free-overlap principal-vector bisectors, an extra favorable warm start, not compute matched. Sparse controls fit five-of-r support in common PCA basis at r=6..10. Global controls use all r coordinates. s=5 endpoint is ordinary global projection. Exact overlap and monotonic fit asserted; native finite-pulse equivalence asserted for each seed/depth/dose. All models remain frozen.

Mean model-level NRMSE at depth 20 and dose .8: disjoint 46.44%, free overlap 41.42%, shared2 42.73%, shared3 42.12%, sparse5-of-7 41.19%, global7 40.40%, full selected 37.47%. Shared3 beats disjoint 18/18 model-depth cells, sparse7 only 3/18. Full selected is a reference, not a mathematical lower bound due to cancellation. See summary.json for all aggregates and checkpoint SHA256s. No evidence for exact intersections as semantic mechanisms.

Exploratory held-out instruction pilot: one different instruction excluded from all atlas fitting prefixes/suffixes per checkpoint, global top-20 selection and action-agnostic route learned on five remaining instructions. At depth 20 dose .8, paired 256 roots per condition/model, replace first of four suffix instructions with excluded one, same rest and directions. Model previously trained all operations. Mean full-target error seen/excluded: free overlap 51.77/63.56%, shared3 53.42/66.52%, sparse7 53.06/63.52%, full selected 49.50/60.60%. Operation confounded with checkpoint; exploratory only. No zero-shot model claim.

## Replay

Python with NumPy, SciPy, CPU PyTorch, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Place original model_401.pt through model_406.pt in checkpoints/. Original checkpoints, raw JSON and offline visualizer are in the separate local conversation archive, not committed to GitHub. Verify SHA256s from summary.json. If unavailable regenerate with core.train(seed,1000) and save state_dict; version differences may change hashes, so label regeneration separately. Run:

    python shared_atlas.py --checkpoint-dir checkpoints --output results
    python transfer.py --checkpoint-dir checkpoints --output results

Seed 401 full result JSON exactly replayed locally after consolidating dependencies in core.py. No CI claim.

Next: soft continuous principal-angle overlap, destination-independent routing, rank/budget-matched sparse comparator, nested source/held-out operation split; test signed finite downstream effects before semantic interpretation. Native BPD requires capture closure and finite pulse parity via INK-BPD-06.
