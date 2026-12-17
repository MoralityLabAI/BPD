# LDT-COMP-29: native verification economics

Executed C++20 CPU engineering pilot following LDT28, on synthetic finite truth-function workloads. No pretrained model execution, native neural mechanistic intervention, GPU result or confirmation release. All ten preceding workflows passed before this campaign. The existing LDT18 REDESIGN_OR_PILOT_ONLY and BPD confirmation seals remain unchanged.

## Native contract and implementation

The finite objective is weighted unanimous output coverage minus the costs of deterministic single-variable queries in a uniform independent Boolean version space. Each workload contains 24 output functions, with multiplicities and output complement equivalence. Query costs 1–3 vary per request. Use all partial-assignment cube states through horizon four: 1,697 states for m=8 and 4,521 for m=10. The independent producer computes coverage by explicit assignment enumeration, then exact Bellman upper values and a feasible optimal policy. The checker evaluates semantic coverage, verifies every state's stop inequality and every legal query's upper-value inequality, then verifies realized feasible lower value equals the root upper bound. Each timed pass is followed by exact coverage-vector comparison and root-value equality against the independent producer. Negative fixtures modify the root upper value, which must be rejected.

Compare six arms:
- scalar direct: grouped exact function constancy checks over 64-bit words;
- AVX2 direct: grouped constancy with 256-bit tests and early exit;
- byte: exact full-mask LRU with byte coverage columns and AVX2 weighted accumulation;
- packed: exact full-mask LRU with packed coverage columns and bitplane addition/decode;
- support_cold: exact support detection, direct AVX2 for support larger than four, otherwise enumerate minimal unanimous cubes and lift into full cube topology; no persistent facts;
- guard: consult packed full-column cache, use small-support antichain compiler and pattern cache, or direct AVX2 on first dense sighting and full bitmap on a later sighting. The guard reserves 75% of payload for full columns and 25% for patterns. Dense seen history is cleared at 128 entries. All cache lookups compare the complete normalized mask; no hash-only acceptance. Pattern keys are exact normalized reduced truth table and support dimension, within fixed-horizon checker. Current certificate polarity is outside cache payload.

C++ source supports the explicitly tested m=8,10 and horizon=4. Arrays and AVX2 loads are dimension-specific. This is not a hardened untrusted proof parser or generic arbitrary-size library; proof arithmetic uses int and generated values have bounded magnitudes.

## Measurement protocol and custody

AMD EPYC 9V74 virtualized x86-64 CPU, GCC 14.2.0. Three generator roots per kind/dimension, 16 requests per stream, five repeated trials. Five kinds: recurring sparse and recurring dense (48-function bank, 92% bank draw); fresh sparse (incidental equivalences possible); unique dense random masks; mixed sparse/dense. Exact same events/proofs for each arm and both cache conditions. Deterministically shuffle arm order per trial. CPU affinity to one core for runs; explicit current-turn 8 KiB reproduction uses taskset -c 0. Some generator seeds are shared across kinds because seed construction includes string length; roots and trials are not independent neural model roots or independent cross-kind statistical samples.

Cold starts an empty checker and times init + all 16 coverage/check calls + teardown. Warm creates a checker, primes using the same 16-request stream and then times the repeated stream; warm table excludes priming/init/teardown. Two-pass amortized metric includes all those costs divided by 32. Per-request times are session elapsed-call averages, not individual-request p99s. Report median of each root's five trial means, then median across three roots. Receipt retains root medians and range, and raw CSVs retain every trial. Timed checker includes construction on cache misses, history, lookup and proof checking; independent reference-vector comparison occurs after timed calls. Proof production, fixture generation, topology construction, CPU initialization, and reference validation outside timed calls excluded. These are checker-lifecycle measurements, not whole pipeline inference times. No GPU, real model or network cost.

Original 64 KiB full CSV recovered; incomplete snapshots excluded. A complete 8 KiB rerun was executed outside the export directory, exit 0, stderr reported coverage_checks=134308800 proof_checks=43200. The two accepted archives have 1800 rows each, no duplicate configurations or missing fields. Coverage and proof-check counts in receipt derive from the full matrices and the code's warm-pass behavior, matching recovered 8 KiB stderr. The 64 KiB stdout contains all successful trials; separate stderr not retained in this handoff. 268617600 coverage comparisons and 86400 proof checks across the two accepted runs, including priming, no observed disagreement. Intermediate exports may be partial despite exit logs; they were not combined with accepted timing data.

## Results

Median microseconds per checked proof for m=10, cold, 64 KiB payload:

| Checker | Recurring sparse | Fresh sparse | Recurring dense | Unique dense | Mixed |
|---|---:|---:|---:|---:|---:|
| Scalar | 614.97 | 761.22 | 388.90 | 469.12 | 640.17 |
| AVX2 | 314.99 | 394.70 | 237.84 | 282.34 | 339.21 |
| Byte | 253.76 | 357.91 | 204.42 | 262.59 | 309.64 |
| Packed | 99.35 | 311.33 | 67.35 | 251.46 | 292.60 |
| Support cold | 74.39 | 78.45 | 227.53 | 278.40 | 178.78 |
| Guard | 43.71 | 77.66 | 102.64 | 276.59 | 182.13 |

Guard/AVX2 ratio ~7.2x recurring sparse; packed/AVX2 ~3.53x recurring dense. Warm packed recurring dense 19.01 us (AVX2 238.02 us, ~12.5x); its proof traversal 15.66 us. Priming excluded from warm. Two-pass including priming packed recurring dense 45.85 us versus AVX2 238.02 us. On fresh sparse and mixed, support_cold is a strong baseline; the guard does not universally beat it. Unique dense modest packed advantage in this measurement despite zero hits; do not attribute that difference to cache reuse. The native direct baseline is already vectorized with early exit. No claim against every possible SIMD, transposed-mask or specialized verifier.

At 8 KiB, m=10 cold guard 66.84 us recurring sparse and 75.52 fresh sparse; packed 191.98 recurring dense and 240.08 unique dense; support_cold 183.82 mixed. 64 KiB packed materially improves recurring dense cache performance. Smaller cache and timing variation can change relative arm ordering. All m=8 results and both capacities, cold/warm/prime-inclusive metrics retained in receipt; no post-selected arm omitted.

## Memory and caveats

Capacity refers to logical full-function mask + coverage payload and pattern payload, not full heap. The PMR tracking resource counts actual bytes requested by the cache's list, maps, sets and resident cached vectors, including cache metadata and dense history. Report peak and live requested bytes; these exclude allocator bookkeeping, untracked temporary vectors, planes, proof arrays, topology and process RSS. Guard's peak payload bound is the sum of separate full/pattern maxima, not necessarily simultaneous. Actual cache allocation may exceed nominal payload cap (e.g. 64 KiB packed, m=10 unique dense median requested peak 83.24 KiB). Dense history can add 20 KiB requested memory even when no full column is stored. Do not infer zero process memory from a zero tracked-cache value.

The original synthetic development panel used one virtualized CPU host; see the supplemental cross-host replication below. No statistical uncertainty claim beyond root ranges. Different workloads have different best implementations. Sparse compiler depends on exact small support and a supplied finite Boolean function contract. Native model integration, measured end-to-end peak RSS and real learned mechanism discovery remain outstanding. No new causal mechanistic preflight clearance; this is an engineering benchmark with exact finite semantics, not a physical BPD intervention.

## Reproduction

Build with GCC 14.2 or compatible C++20 AVX2 toolchain on an AVX2-capable x86-64 host:

    g++ -O3 -std=c++20 -march=native -Wall -Wextra bench.cpp -o bench
    taskset -c 0 ./bench 5 3 16 8192 > native_8k_new.csv
    taskset -c 0 ./bench 5 3 16 65536 > native_64k_new.csv

Choose an allowed CPU instead of 0 when CPU affinity differs. Use a temporary output directory and export after process exits; do not overwrite the archived runs. Timings are observations and are not expected to replay bitwise. The source file's SHA-256 is 141115b61c40ea9c17a58c6b87c0b25b413291bee3db16496dd6f4c1b89368b6. Git blob 55866aa5c4510ab7cb7e6c0bf7a7e20166a46569 verified against the executed native source.

    node verify.mjs

This verifies archived CSV and source identities, validates the exact factorial timing matrix and accounting invariants, and recomputes the full numeric summary. CI separately compiles and executes a correctness smoke test (one trial, one root, four requests, 8192 payload bytes). It checks 120 timing rows and stdout/stderr correctness counts of 2238480 coverage comparisons and 720 proofs; no latency thresholds. Timing data themselves remain archival measurements.


## Supplemental cross-host replication

The original two complete EPYC timing matrices above remain archived as native_8k.csv and native_64k.csv, with receipt.json and verify.mjs unchanged. A separate Intel Xeon Platinum 8573C x86-64 host was exposed by the execution environment during the continuation. GCC Debian 14.2.0-19, five visible logical CPUs, logical CPU 0 affinity. The exact same source blob was compiled with:

    g++ -std=c++20 -O3 -mavx2 -Wall -Wextra bench.cpp -o bench

Both capacities were rerun with five trials, three roots per kind, 16 requests per pass, and cold/primed arms. Each run completed with exit zero and stderr coverage_checks=134308800 proof_checks=43200. Initial partial Intel exports are excluded; successful runs were written in a temporary directory and copied only after exit. The new receipts are receipts/xeon_8k.csv and receipts/xeon_64k.csv. receipts/epyc_64k.csv is a byte-identical copy of native_64k.csv, not a separate execution. The supplemental manifest.json, summarize.py and summary.json independently pin/check the three supplemental CSVs and reproduce their complete numeric summaries. Taken together with the original receipt, there are four distinct complete native timing matrices (7,200 rows, 537,235,200 coverage comparisons and 172,800 proof checks, including priming). Earlier counts are derived from completed rows and the source loop; both new run counts match retained process logs. The original hardware descriptor is prior-run metadata, not re-queried on the Intel host.

Intel cold-start, m=10, 64 KiB (microseconds per proof, median of root medians):

| Checker | Recurring sparse | Fresh sparse | Recurring dense | Unique dense | Mixed |
|---|---:|---:|---:|---:|---:|
| Scalar | 882.65 | 1006.38 | 512.55 | 590.97 | 862.18 |
| AVX2 | 484.05 | 545.09 | 284.35 | 363.06 | 481.80 |
| Byte | 377.08 | 491.75 | 240.78 | 330.98 | 413.13 |
| Packed | 138.42 | 426.30 | 82.17 | 327.17 | 405.24 |
| Support cold | 94.55 | 98.75 | 318.74 | 381.17 | 254.23 |
| Guard | 54.49 | 94.73 | 137.00 | 410.70 | 252.09 |

The qualitative sparse-recurring speedup is reproduced: guard vs AVX2 ~8.9x here, ~7.2x on the original host. The guard loses against AVX2 on unique dense. Packed wins recurring dense. Mixed and fresh-sparse favor support compilation. Absolute hardware comparison is confounded by host load, clocks and possible build configuration differences; neither CPU's absolute superiority is claimed.

At 64 KiB on Intel, sparse recurring guard cold/primed/two-pass-amortized latencies are 54.49/39.50/44.56 us; dense recurring packed 82.17/17.09/51.29 us. At 8 KiB the dense recurring packed primed latency is 249.45 us. Priming and capacity matter. At 10 variables, Intel 64 KiB dense recurring packed peak logical payload/tracked allocator requested bytes are 57,072/74,488; 64 KiB sparse recurring guard 48,850/65,192; 8 KiB mixed guard 5,698/29,208. Requested-byte tracking excludes non-PMR allocations, allocator overhead, topology, proof and workspace vectors, so this is not peak RSS. A zero tracked allocation count does not imply zero memory.

Additional replay (stdlib Python):

    python3 summarize.py --check

The checkout workflow runs both original and supplemental archived-summary validators, then an AVX2 reference-checked native smoke. No timing thresholds. No new mechanistic confirmation, trained model execution, or end-to-end inference speed claim.
