# SDA-BPD-11: native edge-budget optimization

Development-only study stacked on #209. Source frozen before scoring. All four committed Python source blobs match the locally executed files. Smoke root 999 excluded. Independent CI and target-device qualification pending. Raw receipts, generated C++ and pinned parent sources are packaged separately; archive SHA256 3ab217a65799bb3b700e5144617d89a6686b70efe43ee714d6b915656a8385b4 (36,415,973 bytes). RECEIPT.json is a rounded transcription; full SUMMARY.json and DIAGNOSTICS.json hashes are recorded there. Summary re-aggregation reproduced its exact SHA256.

## Reproduction

Linux, GCC/OpenMP, LP64 OpenBLAS, Python and NumPy. From this directory first generate the SDA10 parent and copy the SDA07 native implementation to the expected pinned-parent path (already provided in the ZIP):

```sh
python ../sda_bpd_10/generate.py
cp ../sda_bpd_07/native.cpp ../sda_bpd_09/parent_native.cpp
python generate11.py
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared ../sda_bpd_09/parent_native.cpp routing11.cpp -lopenblas -o native.so
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared native32.cpp routing11f.cpp -lopenblas -o native32.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot11.py 256 0 8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot11.py 1024 0 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python pilot11.py 1024 4 8
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python diagnostics11.py
python summarize11.py
```

The executed build used SciPy-prefixed OpenBLAS (-DSCIPY_BLAS, explicit shared library and rpath), GCC 14.2, Linux 6.18.57, NumPy 2.3.5 and SciPy 1.17.0 on virtualized AMD EPYC 9V74. The unprefixed build path is untested. Runner skips existing root records; relocate them before independent replay.

## Main development campaign

16 fresh roots (eight per dimension 256/1024), five nested regimes local/rank2/moving/anisotropic/permutation, seven arms, eight epochs, 4096/8192 writes, 64 clean queries; 3,440,640 write losses and 35,840 clean losses. Synthetic streams, 10% label replacement, no native LM. Native time excludes input generation, conversions, auditing, packing allocation and evaluation; four concurrent single-thread workers, randomized arm order. Edge sampling keeps every nth observation for all candidate edges, not just temporal sketch buckets. Temporal projection and edge sampling are independent in the configuration. Fixed temporal half-rate control added. Optimized scan uses one pass per input row to maintain four best distinct IDs, deterministic score/ID ordering. Hold2 skips alternate migration proposals but still refreshes neighbors; periodic schedules can alias correlated streams. No extrapolation to non-i.i.d. token streams.

|d|Arm|MSE|Train+regroup ms|
|--:|--|--:|--:|
|256|legacy|.20769878|33.80951|
|256|full|.20769878|33.65257|
|256|temporal_half|.20664666|32.10088|
|256|edge2|.20942164|27.47437|
|256|edge4|.22416306|24.96358|
|256|edge4_hold2|.22802089|23.39026|
|256|fp32|.20769878|29.93686|
|1024|legacy|.25255476|235.71639|
|1024|full|.25255476|231.04663|
|1024|temporal_half|.25559715|217.88791|
|1024|edge2|.25239099|201.16125|
|1024|edge4|.25861052|180.76635|
|1024|edge4_hold2|.26445441|177.84384|
|1024|fp32|.25255476|191.22660|

Frozen primary descriptive gate is edge4 vs optimized full: mean error gap <= .02 and mean cost ratio <= .8 at each dimension. Both pass (.01646428/.00605576 gaps; .741803/.782380 cost ratios). Two d256 roots exceed individual margin; mean rank2 and moving gaps .026625/.020566. All d1024 regime mean gaps <= .009632. No inferential noninferiority claim. Optimized and legacy exact equality of all route events, losses and clean queries in all 80 root-regimes. FP32 exact route event parity 560/560, maximum root-regime MSE difference 1.7316144e-7. Reserved FP64/FP32 combined capacities d256 319008/202256 B and d1024 1263648/796688 B. Counts include vector capacities, exclude allocator metadata, stack, input buffers, peak process memory. FP32 and edge4 tested separately, not together.

## Independent diagnostics

Three excluded diagnostic moving streams per dimension, pinned logical core 0, instrumented per-observation clock calls and alternating order. d1024 median full update/edge/projection stages 114.629/58.035/11.086 ms; edge4 108.939/14.698/11.269 ms. Median regroup legacy/full 42.529/31.706 ms. Clock overhead and host variation present; not the same timings as main campaign.

Separate eight fresh moving roots per dimension. Fork at first accepted post-shift migration, use exact same prestate and unchanged factors, 64 within-old-block permutations with distinct proposed support, exact old/new support intersection count and <=5% relative discarded energy error. Choose closest eligible energy match before future outcomes; preserve unmatched attempts. After 256 further common writes without rerouting, evaluate common clean queries. Matched 6/8 at d256 (all six informed wins, MSE .675417 vs .698148, hold .708210; max relative energy gap .031952); matched 5/8 at d1024 (all five informed wins, MSE .897412 vs .900128, hold .911891; max gap .043824). Five unmatched roots retained and not scored as matched. Conditional subset, small effect at high dimension; no calibrated sham distribution. A matched support count and energy do not establish equivalence of all migration geometry. No strict EvalMath planner run; REDESIGN_OR_PILOT_ONLY. No confirmation authorization.

## SDA12 proposal

Combine FP32 with quarter-rate edges on new roots and compare against separately measured FP64 full, FP32 full, and FP64 edge4. Test rotating/hash-selected sampling rather than fixed periodic phases on bursty and correlated streams. Predeclare familywise error tolerances (rather than only pooled means) and pinned-core repeated cost gates. Profile a fused SIMD update and gather accumulator, actual peak RSS, and memory traffic. Include fixed half-rate and exact-fast baselines; do not assume their effects compose. Separate independent migration-matched calibration, retaining infeasible attempts. No changes to DataGoblin pretraining before target-host and native-layer qualification.
