# SDA-BPD-10: cheaper projection schedules and migration controls

Development-only, stacked on SDA09 (#208). Native FP64 routing quality experiment; separate pinned-core FP32 fixed-route kernel and FP64 router RSS smoke. No native LLM or DataGoblin training, protected cohort use, or confirmation release.

## Reproduce

Linux, GCC/OpenMP, NumPy, LP64 OpenBLAS. From this directory:

```sh
python generate.py
g++ -O3 -std=c++17 -march=native -fopenmp -fPIC -shared ../sda_bpd_07/native.cpp routing10.cpp -lopenblas -o native.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot10.py 64 0 8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot10.py 256 0 8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot10.py 512 0 8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot10.py 1024 0 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot10.py 1024 4 8
python summarize10.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python profile10.py generate
g++ -O3 -std=c++17 -march=native -fopenmp -fPIC -shared native32.cpp -lopenblas -o native32.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python profile10.py > PROFILE.json
```

Actual tested build linked SciPy-prefixed LP64 OpenBLAS with -DSCIPY_BLAS and shared-library rpath, GCC 14.2, NumPy 2.3.5, virtualized AMD EPYC 9V74. Unprefixed build not independently executed. Source frozen locally before the main run. Four committed driver/generator/aggregation/profile files matched tested local Git blob hashes after publication. Root 999 smoke excluded. Initial streaming-session request unsupported; restartable synchronous chunks completed all roots. Existing receipts skipped; relocate before replay. Full 32 gzip root receipts, exact aggregate and profile JSON, generated C++ and pinned parent sources in separate 80,004,606-byte user ZIP; SHA256 6d5ca440dde85a019cef66706a0fcc98f25228b28a2fa7ce136bce7a8ecc7e50. RECEIPT.json rounded transcription. Independent CI/target-host replay pending.

## Frozen protocol and results

32 fresh roots, eight per d=64/256/512/1024; five nested regimes local/rank2/moving/anisotropic/permutation. Eight epochs, 2048/4096/4096/8192 writes, 64 clean queries, 10% target label replacement. Parent stream with new seeds and no dense teacher. Dense learner at d64 and d256 only. Mean squared output error on unit inputs, not divided by per-world target output energy. Cross-dimension sample counts differ; d1024 has twice SDA09's writes. 8,355,840 write and 117,760 test losses; repeated observations not independent roots.

Full and quarter-rate gated policies share 12 neighbors and sketch capacity. Actual candidate edge products always accumulated; only temporal sketch rate changes. Adaptive uses half-rate sketch observations and projected/random observed edge score ratio >1.15 on odd epochs, explores every even epoch. Alternate halves sketch rate and uses structured proposals every second epoch. No unconditional half-rate control, so adaptive gain cannot be attributed to policy. Migration-null permutes within old blocks on its own trajectory, selecting closest of eight candidates in discarded energy; exact support-intersection count checked per event. Native capacity charges all reserved vectors, excluding allocator headers, sort stack, Python audit, streams. Timings are native training plus regrouping in four concurrent single-thread workers, randomized arm order; not isolated end-to-end qualification.

| d | Full gated | Quarter-rate | Adaptive | Uniform24 | Full ms | Quarter ms |
|--:|--:|--:|--:|--:|--:|--:|
|64|.154384|.159414|.141863|.14237|4.16391|4.04789|
|256|.209874|.210504|.207402|.41975|30.90713|28.87581|
|512|.236588|.240014|.240114|.56946|64.14735|61.76997|
|1024|.253996|.254626|.252698|.65302|248.57099|231.39383|

Primary frozen descriptive gate per dimension: mean error gap <=.02 and mean runtime ratio <=.8. All four pass quality, all four fail cost. Cost ratios .97214/.93428/.96294/.93090. No noninferiority claim. Adaptive skips structured proposals on 31/280,20/280,16/280,8/280 refresh events. At d1024 adaptive reduces pooled error by ~61.3% vs uniform24; moving .42686 vs .59351. Wide128 lower combined capacity, worse quality and slower loop at larger dimensions. Small-d dense remains strong.

Migration-null relative absolute discarded-energy mismatch 73.46%/120.38%/154.03%/221.80%. All null proposals accepted on their own trajectories, informative full-gated acceptance 65.36%/76.79%/81.79%/83.57%. Support count matches the null's own counterfactual proposal, not physical dose or cross-arm trajectory. Structural negative control only. No calibrated matched shams or sealed cohort, no strict EvalMath run. REDESIGN_OR_PILOT_ONLY, eight roots per dimension insufficient for 95/95 sham tail.

## Separate resource profiling

d1024 projection state+workspace 1,263,648 B, uniform24 1,304,608 B, wide128 1,091,616 B, FP64 dense state 8,388,608 B. Fresh child RSS measurement of 32 touched states, router runs 32 writes and one regroup: incremental 40,046,592 B vs dense 268,570,624 B (~6.71x smaller). d256 increments 10,141,696 vs 16,719,872 B. Not total peak RSS. Small d64 router capacity exceeds dense.

Fixed-route FP32 block4+rank2 generated from SDA07, separate shared library, pinned logical CPU 0, one thread, matched equivalent SGEMV/SGEMM operator. Seven alternating warmed timing repetitions; separate 256-step FP32/FP64 trajectory from same FP32-rounded samples and initial weights. d1024 packed 3.60075 us vs dense 53.13819 us (14.76x); batch16 38.88578 vs 1112.55881 us (28.61x). Worst read discrepancy 1.78814e-7; worst parameter difference 1.37387e-6, write loss difference 4.06413e-7. Dense wins at d64. No FP32 adaptive routing or long-horizon FP32 quality claim.

## SDA11 proposal

Optimize actual candidate product accumulation and matching, rather than temporal sketch sampling alone. Instrument independent timing stages, test subsampled edge products and adaptive route refresh with fixed half-rate control. Profile pinned single-core repeats with matched streams. Build FP32 router and test partition-selection parity. Replace structural migration null with a genuinely matched intervention that enforces both energy and support tolerances, preserving infeasible cases and reporting matched coverage. Freeze effect/cost gates before new development scoring. Keep confirmation sealed; target-host qualification and native model integration separate.
