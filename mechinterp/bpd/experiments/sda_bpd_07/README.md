# SDA-BPD-07: native packed read and sparse online update

**Development only.** Stacked on #201. CPU pilot on a synthetic linear operator family. No native BPD model, language-model integration, GPU, paid inference, or confirmation release.

## Reproduction

Linux, Python 3.11+, NumPy, GCC, OpenMP, LP64 OpenBLAS development headers and library:

```sh
g++ -std=c++17 -O3 -march=native -fopenmp -fPIC -shared native.cpp -lopenblas -o native.so
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python bench.py > receipt.json
```

The actual run linked SciPy-distributed prefixed OpenBLAS 0.3.30 via `-DSCIPY_BLAS /path/to/libscipy_openblas-*.so -Wl,-rpath,/path/to/scipy.libs` instead of `-lopenblas`. GCC 14.2.0, NumPy 2.3.5, Linux 6.18.57, virtualized AMD EPYC 9V74, five visible CPUs and four-CPU cgroup quota. Standard unprefixed OpenBLAS build path was not independently executed. `python bench.py read` and `python bench.py online` run the subcampaigns. Research C ABI expects valid contiguous buffers, d divisible by b, valid uint16 route permutation and nonaliasing buffers. No input validation for an untrusted caller.

Both tested source files were frozen locally before scoring and subsequently committed and fetched back through GitHub; exact Git blob matches: native e7ff4a57180bd12336a465602df9f107efe65eef, driver 1dc8e2e31a02cc4ef5e4c5612f97c0bcf1edc797. NATIVE_RECEIPT.json is a compact rounded transcription of the measured results, including all 36 warm timing medians, parity values, RSS observations, cold proxy times, seven-arm regime means and 64 paired primary root effects. Full 49,812,569-byte JSON receipt and root-aggregate summary are provided separately in the user artifact; they are not fully committed to this branch. Raw receipt SHA-256 e73d6db65b8fdcbb8fb240cedae7c6a57dccf81f23538d4f571652fe9dca14fa; aggregate summary SHA-256 4a11b5c8fc59e4cc9d5c95ab4ea60afb42cb2f87d67d7ac48fcb400a917df2b1. Full receipt contains 2,293,760 online write losses and 143,360 clean test losses, not independent statistical observations. Independent CI/target-host replay pending.

## Native read and resource results

FP64 block4 plus rank2, shuffled route, dense materialization of precisely the same operator. C++ packed read uses direct block loops and SIMD rank dot/add; OpenBLAS GEMV for batch1, GEMM for larger batches. Both paths cross a ctypes boundary per batch. Dimensions 32,64,128,256,512,1024; batches 1,8,64; one or four threads. Five alternating-order hot-loop timing repeats following warmup; no CPU affinity or independent host repetitions. Batch-level latency, not per-item latency. Max absolute parity error 3.33e-16 across all 36 cells. At d32 dense is faster in the batch1 regime, with FFI/dispatch overhead significant. Four-thread results variable, notably slow packed d1024 batch8; preserve all regressions. No extrapolation to native GPU or transformer end-to-end latency.

| d | Packed single-thread batch1 us | Dense single-thread batch1 us | Dense/packed |
|---:|---:|---:|---:|
|32|1.4104|.6592|.47|
|64|1.4829|1.0620|.72|
|128|1.5230|2.0890|1.37|
|256|1.9121|6.1402|3.21|
|512|2.6133|27.2710|10.44|
|1024|4.0745|117.9164|28.94|

At d1024 batch8, single-thread 31.96 vs 1485.86 us; four-thread 2016.19 vs 1274.10 us. Batch64 single-thread 195.07 vs 3738.67 us. Cold proxy reads 64 MiB sequentially before each single-thread call, cache eviction not hardware verified: d256 medians 19.65 vs 51.51 us; d1024 21.36 vs 343.26 us.

State payload for d, b=4, r=2: 66*d bytes (8*d*(b+2r) + 2*d indices) vs 8*d^2 dense. Isolated fresh child-process RSS, 32 touched allocations per child:

| d | Packed RSS increase bytes | Dense RSS increase bytes | Packed payload | Dense payload |
|---:|---:|---:|---:|---:|
|256|667648|16752640|540672|16777216|
|1024|2691072|268615680|2162688|268435456|

At d1024 this is about 100x smaller incremental RSS, not a 100x smaller entire process. Before/after total RSS for packed 100405248/103096320 bytes; dense 100388864/369004544 bytes. Interpreter and native library baseline included in totals; process RSS is noisy and allocation/allocator dependent. Peak RSS fields in full receipt may inherit prior high-water accounting at child launch; use current RSS deltas above. No claim of measured model-level memory.

## Sparse online update

For y = Bx + U(V^T x), e = target-y, z = V^T x, g = U^T e. The update on half squared loss is B += a*mask(e x^T), U += a*e z^T, V += a*x g^T, with a=lr/max(1, joint gradient norm). Both factor gradients use old U,V; no dense matrix, allocation or optimizer-moment buffer in the native packed update. Rank-major U/V storage transposes the usual matrix notation. Caller supplies d+2r FP64 scratch values. The NumPy independent gradient smoke at d8 agrees with parameter update to 1.11e-16 and loss to 4.44e-16. This is one full-step smoke, not exhaustive derivative or memory safety verification.

Fresh 64 generator roots, five nested regimes, seven arms, d64, 1024 writes and 64 clean unseen queries per arm-regime. All weights zero initially except randomly normalized V (otherwise both factor gradients vanish). LR .8, clip joint gradient to norm1. Ten percent label replacement probability. Identical ordered samples and clean query keys across arms. Dense and block learners use same clipped SGD convention; no hyperparameter search. Block routes supplied from original teacher generator for structured cases; random-route negative control; frozen-V random-feature negative control, both equal persistent payload. Moving regime changes teacher and route after 512 writes; learner route frozen. Dense teacher matrices and arrays of all observations are generator/harness-only; train_packed processes each observation sequentially and does not construct a dense matrix. No claim of streaming input buffers or dense-free route discovery in harness. Rank2-only reference uses Python/NumPy, with unused block allocation in wrapper; logical factor payload only, timing not comparable to native. Main descriptive contrast hybrid vs equal-word block8 pooled across regimes.

| Regime | Dense | Block4 | Block8 | Hybrid | Frozen V | Random route | Rank2 only |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | .07324 | .01563 | .02072 | .01621 | .01807 | .66786 | .92836 |
| Rank2 | .07589 | .63090 | .60589 | .08891 | .61630 | .40869 | .52246 |
| Overlap | .07773 | .47864 | .46142 | .43388 | .46984 | .67979 | .93975 |
| Permutation | .07403 | .96346 | .91758 | .94397 | .94345 | .94600 | .98110 |
| Moving | .06832 | .87643 | .84275 | .40464 | .86231 | .40369 | .51214 |
| Mean | .07384 | .59301 | .56967 | .37752 | .58199 | .62121 | .77676 |

Mean paired raw block8-hybrid reduction .19215049 (33.73% relative), root SD .01984601, 64/64 positive pooled roots; rank-two family reduction 85.33%. Post-hoc bounded score difference 1/(1+NMSE) diagnostic .09500227, root SD .00881180; no new confirmatory endpoint. Hybrid mean update time .72751 ms per 1024 observations vs block8 1.01889 and dense 1.02200 ms at d64, single-thread native. This is measured train-loop time only, not end-to-end training; no batch update scaling d>64 measured. Both hybrid and block8 state 4224 bytes, block4 2176, dense 32768. Hybrid workspace 544 bytes (d+2r doubles), block8/dense 512. The random route control establishes that known structure matters on these generated tasks; the frozen V result supports a trainable correction on these synthetic teachers, but neither is a calibrated physical sham. Dense dominates on general permutation and overlapping/moving geometries; the hybrid does not supply a general substitute. The moving regime improvement is due to rank adaptation while route remains frozen, not learned geometry tracking.

## Scientific gate

REDESIGN_OR_PILOT_ONLY. No valid physically matched sham calibration or separate sealed confirmation cohort. Upstream EvalMath strict planner was not executed: its required matched-sham inputs are unavailable and retrospective negative controls must not be misrepresented as shams. All reported results development, not native model causal evidence. No authorization to access prior protected BPD cohorts.

## Next SDA-BPD-08: dense-free geometry discovery

Use a streaming bounded neighbor sketch to discover routing without d^2 calibration. Estimate signed coordinate influence from write residual/key products, with a fixed, charged candidate degree and randomized exploration. Maintain bounded per-coordinate candidate edges and derive disjoint capacity-constrained groups, frozen per interval. When regrouping, transport only the intersection of old and new supported weights, track discarded squared energy, and preserve or relearn low-rank factors. Compare known-route upper diagnostic, fixed random, fixed learned from a past-only prefix, sketch-adaptive, block8 and dense. Charge sketch and migration buffers, routing metadata and update/read costs. Include changing partitions, low-rank/global tails, unstructured teachers, anisotropic inputs, noisy observations and a limited calibration window. Use physically matched routing perturbations and fresh independent roots; predeclare continuous loss and meaningful cost/effect thresholds before scoring; no confirmation release. Add FP32 native kernels and benchmark single thread vs pinned threads with hardware provenance. Test online update at d64..1024 separately from read parity and target-device qualification. Keep DataGoblin pretrain unchanged.
