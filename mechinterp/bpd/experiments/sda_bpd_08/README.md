# SDA-BPD-08: bounded streaming routing discovery

**Development only.** Stacked on SDA07 (#203). Native FP64 weight update and edge accumulator, Python sparse graph matching and migration. No pretrained models, native BPD/LM causal evidence, GPU, paid inference, protected historical roots or confirmation release.

## Reproduction and provenance

Linux, Python 3.11+, NumPy, GCC/OpenMP and LP64 OpenBLAS:
```sh
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared ../sda_bpd_07/native.cpp sketch.cpp -lopenblas -o native.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_chunk.py 1000 1016
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_chunk.py 1016 1040
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run_chunk.py 1040 1064
python summarize.py > summary.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scaling.py > scaling.json
```
Actual measured build used SciPy-prefixed OpenBLAS shared library with -DSCIPY_BLAS and rpath; unprefixed system build not independently run. The local root-0 smoke was excluded; added wider fixed controls and froze source locally before the main roots. Initial monolithic run exceeded execution limit and emitted no usable receipt. Restartable driver completed all 64 roots in three chunks using four worker processes with one native thread each. Training timing within these concurrent workers is descriptive; separate scaling smoke uses one process. No target-host/CI replay. All five committed new source blobs were fetched back and match tested local Git hashes exactly. Aggregation from compressed raw root records was replayed byte-for-byte and validates every loss count and query mean. STREAMING_RECEIPT.json includes rounded transcription of every arm/regime mean, resource measurements and planner output; full 64 gzip root receipts, exact aggregates, timing repetitions and strict preflight are separately in the user ZIP (83,934,522 bytes, SHA256 60df52f4447a441d8dd526a766f2b8bf23d4871fdd2f7fd21849d2b3d4aef2d4). Raw records and full exact summary are not fully committed. Hashes in STREAMING_RECEIPT. Counts: 8,519,680 write losses and 266,240 clean query losses, clustered within 64 independent synthetic generator roots.

## Algorithm and controls

For d coordinates, b=4 blocks, rank r=2, degree k=12, initialize a uniform random distinct non-self neighbor list per coordinate. Accumulate signed products y_i*x_j at sampled edges during each 256-write epoch. Alternative accumulates pre-update residual e_i*x_j. Native train_sketch calls SDA07 update, then adds observations to the fixed candidate sums; sketch does not affect same-step weights. At completed epochs (except final epoch), absolute sums produce undirected sparse weights by summing observed directions; greedy maximum-weight matching creates pairs then quartets using sparse pair-edge aggregation, random fallback for unmatched coordinates. No dense covariance or dense fitted operator. Keep six highest absolute observed neighbors per coordinate, sample six distinct replacement neighbors from the complement, reset all sums. The method observes past writes only. Migration copies exactly the intersection of old/new block support and zeros newly admitted entries, preserves U,V, reports discarded squared block weight energy; one independent dense audit at d16 gave exact entry and energy parity. No dense state inside learner or separate scaling teacher; d64 quality harness uses dense teacher/target generation and offline off-block diagnostics, none used by actual routing decisions. C ABI assumes valid nonaliasing arrays and valid route; not a hardened external API.

64 roots 1000..1063, five nested regimes, 13 arms; d64, 2048 sequential writes, clean 64-query evaluation, 10% random target replacements, LR .8 with previous clipped update. Local and anisotropic are hidden quartet targets, rank2 and moving mix local/global rank-two components (.8/.6 before renormalization), permutation is unrestricted signed permutation. Moving switches complete teacher and route after write 1024, fixed-route controls keep old topology. Anisotropic unit inputs rescale coordinates by exp(uniform(-1.3,1.3)) before normalization. Same input and output stream across all arms per root-regime. Supplied original routes are structural diagnostics and not available to learned policies; known16 groups consecutive sets of four original quartets. Random fixed and random block8, wide16+rank2 (10368 bytes vs adaptive 12032), learned prefix freezes after first epoch (retains allocated sketch for conservative matching), target sketch, residual sketch, four controls permuting response coordinates before accumulation, dense reference. All sketch arms have same k and update/route schedule except prefix, same initial route and initial candidate sets. Shuffled-response controls match schedule and degree, but not actual topology displacement or migration energy and not a calibrated physical sham. All arms and failures retained.

## Results

Mean clean squared reconstruction error, target normalized by Frobenius norm; under anisotropic input this is not precisely normalized by actual target output energy. Lower is better.

| Arm | Local | Rank2 | Moving | Anisotropic | Permutation |
|---|---:|---:|---:|---:|---:|
| Dense | .07213 | .06942 | .07409 | .07156 | .08096 |
| Random block8 | .70621 | .77607 | .79185 | .72386 | .92360 |
| Wide16+rank2 | .56965 | .49749 | .51696 | .50542 | .81331 |
| Supplied16+rank2 | .03174 | .06699 | .50911 | .03553 | .82180 |
| Supplied4+rank2 | .01575 | .05343 | .56860 | .01943 | .94021 |
| Random4+rank2 | .66794 | .55471 | .57561 | .60294 | .94372 |
| Prefix learned | .43954 | .42835 | .56940 | .44401 | .77580 |
| Target sketch | .10772 | .18167 | .33574 | .15566 | .47599 |
| Residual sketch | .40727 | .35713 | .41138 | .36512 | .69820 |
| Shuffled 0 | .62399 | .52996 | .54474 | .56109 | .95072 |
| Shuffled 1 | .62058 | .52099 | .55102 | .55569 | .95209 |
| Shuffled 2 | .61765 | .52468 | .55064 | .55722 | .94612 |
| Shuffled 3 | .61966 | .52668 | .55368 | .55200 | .94570 |

Pooled target .25135 vs prefix .53142, residual .44782, wide16 .58057, known16 .29303, known4 .31948, dense .07363. Supplied original geometry wins stationary structured comparisons. Target beats pooled supplied only because supplied is stale in moving worlds and arbitrary for permutation. Primary moving target vs prefix raw gain .23366445 (41.04% relative; 64/64 positive, SD .04740643). Moving target off-block mass .57511 at final route vs prefix .79435; target progression .67438,.61224,.57158,.53136 (old teacher), .67339,.62033,.57511 (new teacher). Residual sketch discards mean 4.14829 squared block weight energy per migration versus target 1.75566 in moving regime. Correlation with migration is descriptive, not proof of mechanism. For isotropic inputs, E[y x^T]=A/d and E[e x^T]=(A-W)/d for a fixed W, so residual estimates change with learner and target estimates are stable until teacher changes. In anisotropic inputs the relevant moment is A Sigma, not A; no unique covariance inversion. Dynamic model weights and corrupted labels complicate these identities. No claim that the greedy matching globally minimizes off-block mass.

## Resource and numerical checks

Packed inference/update state: 66*d bytes (FP64 b=4,r=2 plus uint16 route), sketch arrays 10*d*k bytes (uint16 indices, FP64 sums) and charged uint16 response permutation 2*d. Total 188*d bytes for k=12, excluding object/PRNG headers, stream data and migration scratch. Native scratch 8*(d+4) bytes. Matching maintains O(d*k) sparse edges and sorting O(d*k log(d*k)) work plus O(d*b) migration and bounded refresh; no dense covariance. At d64 target 12032 bytes vs dense 32768; wide16+rank2 10368. Native update + accumulation time per 2048 writes averaged 2.586 ms, regroup 16.967 ms across concurrent root workers, dense update 2.350 ms, so adaptive is slower end-to-end than dense at d64. Prefix freezes route after one epoch, though sketch storage retained. The numeric scratch column in root receipt is a lower bound, NOT full peak. Separate scaling tracemalloc measures Python/NumPy allocations traced during regroup, not full process RSS. Dense teacher and clean audit are outside adaptive operation; full quality harness stores stream arrays. RSS in separate children measures resident increments after 32 touched state allocations, not peak migration. Native accumulator agrees with independent dot products on three coordinates per scaling run; enabling sketch alone leaves same-epoch weights and loss arrays bit identical. No FP32 implementation in this turn.

| d | State B | Dense B | Update only ms/256 | Sketch update ms/256 | Regroup ms | Traced regroup peak B |
|---:|---:|---:|---:|---:|---:|---:|
|64|12032|32768|.17629|.26935|1.90601|105320|
|128|24064|131072|.37311|.50723|4.36763|397120|
|256|48128|524288|.67742|1.08847|8.89583|966472|
|512|96256|2097152|1.56577|2.23387|22.81250|2231792|
|1024|192512|8388608|3.31148|4.71667|42.41157|5462396|

Five alternating native update repeats; route time median of five. Timing excludes stream generation, audit, allocation outside measured functions and actual deployment. At 1024 state payload 43.57x smaller than dense, isolated RSS increase (32 states) 6447104 vs 268574720 bytes (~41.66x). Python matching temporaries are expensive; at d1024 traced peak ~5.21 MiB, native accumulation not bottleneck. Quality only evaluated d64. No end-to-end native speedup or target-host qualification.

## EvalMath and scope

Upstream EvalMath preflight.py reconstructed and Git hash-object matched fetched source blob 0ff062f76f5534d9f18425f986ae3e750397f50c; strict Python executed on exact input, exit 2. Moving bounded score 1/(1+error) gain .11191083 (64/64 positive, SD .02434830). Descriptive max absolute shuffled-control effect .05244058; max-order-statistic rank64 has nominal coverage 1-.95^64 = .96248 given i.i.d. controls. For illustration selected floor .08 and hypothetical target .15 **after pilot**, not prospective science gate. Planner reports REDESIGN_OR_PILOT_ONLY (heldout_unsealed). Control floor is not a validated matched-migration null, and power estimates are not actionable. Preserve source, raw losses, full planner input and outputs in raw archive. No confirmation roots generated or released.

## SDA-BPD-09 proposal

Native matching/migration/refresh with caller-owned typed arrays and fixed capacity O(d*k), eliminating Python edge dictionaries. Benchmark equal total persistent+peak scratch against dense and wider fixed blocks with native FP32 and FP64. Replace unconditional re-route with past-only gain-versus-migration criterion; separate route exploration from migration. Track prospective validation cost, migration energy, recovery time, and peak RSS. Critical scaling problem: a fixed candidate degree uniformly explores fewer relevant edges as d grows. For a particular never-observed nonself edge, initial k=12 and six replacements per refresh, probability of sampling by seven scored epochs is 1-(1-12/(d-1))*(1-6/(d-7))^6 under the stated uniform sampling. This is a proposal coverage identity, not a guarantee of recovery. Test structured candidate proposals (random projections / coordinate sketches with charged memory, reuse nearest buckets), random exploration and known-route oracle across d64..1024, equal budget, fresh roots, changing geometry, anisotropic and dense tails. Predeclare effect and resource gates and migration-matched controls before scoring. DataGoblin pretraining remains untouched.
