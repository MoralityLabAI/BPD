# SDA-BPD-09: projection-guided bounded streaming routing

Development-only; stacked on SDA08 #206. Frozen source tested locally in FP64, synthetic linear worlds, no native LM claim or protected cohort. 60 independent dimension-stratified roots, 12 per d=64/128/256/512/1024, five nested regimes (local, rank2, moving, anisotropic, permutation), 8 epochs, 2048 writes at d<=128 and 4096 otherwise, 64 clean queries per arm. 9,093,120 write losses and 180,480 test losses preserved in separate full archive. No independent confirmation release.

## Reproduce

Build with GCC/OpenMP and LP64 OpenBLAS (standard unprefixed build path not executed here):
```sh
g++ -O3 -std=c++17 -march=native -fopenmp -fPIC -shared ../sda_bpd_07/native.cpp routing.cpp -lopenblas -o native.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot.py
python summarize.py
```
Actual run linked SciPy-prefixed OpenBLAS with -DSCIPY_BLAS and rpath; GCC 14.2.0, NumPy 2.3.5, Linux 6.18.57, virtualized AMD EPYC 9V74. Four workers, one native thread each. Restart by dimension and range, e.g. python pilot.py 1024 0 6. Existing roots skipped; use clean receipt directory for independent replay. Run pinned EvalMath preflight.py blob 0ff062f76f5534d9f18425f986ae3e750397f50c with --pilot preflight_input.json --out preflight_result.json --strict, expected exit 2.

Tested local Git blobs exactly match committed routing.cpp 3feb3dbc571494d3a03fde5f70898e97e91bcd36, pilot.py 88dd7e2c1d34d35c6647b420e4a09290e0f03d39, summarize.py c7912172762dddb2275fac6edf329f91b03298df. Parent SDA07 native blob e7ff4a57180bd12336a465602df9f107efe65eef. Full archive SHA256 029221efcb3d0a347c29c65cc3ed35d6ab9cac5933ec0c0a8776c9205affbc02. Full summary SHA256 b9dbfa8e57299fa765435456c76a44b4d05840d43a05539a0b14c4586af51be1. Full planner input/output hashes 2ca91bb541e11b8f57658f809832d96f74aba3c833cad46e4837d5cc55fd5343 and 8a94c20ca9a93af0d873324fd6b382fab68ab6962aa1d31747260259c112caaa. Full raw receipts supplied separately in user ZIP, not committed in full. Independent CI replay pending.

## Algorithm

32 temporal CountSketch buckets for each x/y coordinate, shared random bucket and sign per observation. Four 8-bit sign tables and complementary buckets, scan <=24 candidates/bucket; rank by normalized absolute sketch inner product. Retain six of twelve neighbors, attempt four sketch proposals (random fallback if none), two random replacements. Accumulate actual candidate edge cross-products next epoch. Native reserved vector storage, sorted sparse edges, greedy pairs then quartets. Migration preserves support intersection and rank factors, zeros newly supported weights. Gate accepts if observed normalized support-weight gain > .02 + .08 * fraction old block energy discarded. Gate, sketch and primary contrast frozen before scored roots, smoke seed excluded. Post-campaign numerical audit gave exact zero error for migration support and discarded energy, same-epoch parameter and loss parity with/without observations. Native FP32 not implemented.

## Results

Mean squared reconstruction error on unit inputs; source field nmse is not divided by actual world output energy. All nested regimes equally weighted.

| d | Uniform12 | Uniform24 | Projection12 | Gated projection | Projection state+workspace B | Uniform24 state+workspace B |
|---:|---:|---:|---:|---:|---:|---:|
|64|.247695|.142115|.154235|.145053|80928|81952|
|128|.419630|.284342|.197978|.191066|157728|159776|
|256|.551497|.420554|.205933|.204804|311328|315424|
|512|.655802|.575349|.255283|.244144|618528|626720|
|1024|.748438|.711586|.354654|.330496|1232928|1249312|

At d1024, ungated projection cuts uniform24 error 50.16%, gated 53.56%; moving regime .679717 vs .801326 uniform24. Final moving candidate coverage 19.52% vs 5.49%, quartet recall 33.26% vs 7.94%. Gated pooled mean discarded energy per proposed migration 3.970 vs ungated 9.943. Gate accepts all moving migrations at d1024 (no improvement over ungated in that regime). Known-original-route diagnostic stale for moving, arbitrary for permutation. Quartet coverage is meaningful only for quartet teachers. Dense baseline restricted to d64/128. Samples per dimension differ. Wider fixed block has lower total capacity at large d.

Projection persistent payload 700*d bytes, total reserved vector capacities plus update workspace 1200*d+4128, uniform24 total 1216*d+4128. This accounts for reserved sparse edge and migration workspace, not allocator/object overhead, sort stack, stream buffers, Python audit scratch, or actual RSS. At d1024 6.80x less than dense FP64 matrix alone; small dimensions do not show this saving. Concurrent-worker descriptive timing at d1024 projection12 99.38ms native train +45.23ms regroup vs uniform24 111.25+54.67ms. No isolated native latency or large-d dense speed comparison.

## Scientific gate

Primary root-mean bounded score gain 1/(1+MSE), projection12 vs uniform24: +.1012597601, SD .0706783328, 48 positive/12 negative. Prospective descriptive floor .02, target .05. Exact upstream strict planner REDESIGN_OR_PILOT_ONLY, adverse shuffled-response control magnitude .2951977326, unsealed holdout. Shuffled controls intentionally damage geometry and are not calibrated migration-matched shams; heterogeneous dimension strata make pooled tolerance calibration descriptive only. No statistical confirmation, no old protected roots.

## Next SDA10

Test lower-cost sketch schedules, separate proposal/migration periods, equal physical migration controls, native FP32 and isolated RSS/latency, scaling writes/dimension, alternative low-rank budgets, and a past-only adaptive choice of uniform vs projection. Keep full negative arms and sealed confirmation protocol. No DataGoblin pretrain change.
