# LDT-COMP-30: adaptive native verification

Executed native CPU engineering pilot following LDT29, on synthetic finite Boolean proof workloads. No pretrained model execution, native neural causal intervention, confirmation release, or end-to-end inference result. Existing REDESIGN_OR_PILOT_ONLY and sealed BPD confirmation cohorts remain unchanged.

## Verification contract and provenance

The exact LDT29 verifier, source git blob 55866aa5c4510ab7cb7e6c0bf7a7e20166a46569, is included in adaptive.cpp with its original main renamed. Uniform independent Boolean completion variables, nonempty partial-assignment cubes, horizon four, 24 functions per request with multiplicities, deterministic single-coordinate queries costing 1–3. Use m=10, 4521 cube states. Every selected implementation produces the same exact coverage vector. Independently generated Bellman proofs are checked for every legal query inequality and realized feasible lower value; reference coverage and root value are compared after timing. A selector can affect verification latency but cannot relax the proof obligations. The optimized small-support predicate counts active coordinates up to five and is independently compared against LDT29's full support routine for every generated input function.

## Calibration (frozen before new evaluation)

calibrate.py checks the Git blobs of the two LDT29 Intel raw archives:
- receipts/xeon_8k.csv: cf794bc820c38770ce4e7bc5b9a07d867b7d3004
- receipts/xeon_64k.csv: e92feac5c25c06b323f6b173d800317c2a539801

For m=10, each capacity, five workload classes and five implemented arms, retain median of the five trials for each of three roots and then median across roots. Cold latency includes init + verify + teardown over 16 proofs; primed latency excludes priming. calibration.json and calibration.h preserve the exact numbers. The best fixed arm on the five-class equal-weight archived cold metric is guard at both capacities. No LDT30 result enters calibration. No learned parameters fitted on this test panel.

Compare five fixed native LDT29 implementations (AVX2 direct, byte column, packed column, uncached small-support compiler, guard) and three adaptive arms:
- Light4: examine exact small-support predicate on first four functions every fourth request. If >=3 are small-support, guard; if 1–2, support_cold; otherwise packed for 64 KiB, byte for 8 KiB.
- Table4 and Table1: examine first eight functions each request, estimate sparse fraction p and exact normalized-function recurrence from a bounded 256-mask prior-observation set. Recurrence r=min(1,repeated/4); clear history at capacity. Mixture weight for mixed workload = 4p(1-p); remaining weight distributed across sparse/dense and recurring/fresh classes using p and r. Interpolate archived cold costs, with a heuristic warm adjustment for the incumbent based on age and recurrence, and add 0.25*max(cold-warm,0) for switching. Keep incumbent unless predicted improvement exceeds 5%. Table4 chooses every fourth request; Table1 every request. These are heuristic cost/residency predictions, not calibrated live hit forecasts or optimal online schedules. Current sample and previous observations only; no hidden regime label, future request or hindsight timing used in decisions.

Each switch destroys the old checker and its cache and constructs a new one. No cache reuse across representation switches. History is carried separately. The timer charges router initialization, all dispatch and history updates, cache construction/misses, switching, verification, and final teardown. Topology, fixture and independent proof production, reference audit and other common preparation excluded. Timed request path includes small component-timing instrumentation. No parallel execution.

## Executed native measurement

Intel Xeon Platinum 8573C, GCC Debian 14.2.0-19, x86_64, one pinned logical CPU (taskset -c 0). Source compiled with -std=c++20 -O3 -mavx2 -Wall -Wextra. Command ./adaptive 5 4 24. Four new generator roots per regime, five randomized arm-order trials, 24 requests per session, two logical capacities 8192 and 65536 bytes. Eight regimes: five stationary (recurring sparse, fresh sparse, recurring dense, unique dense, mixed), sparse recurring -> dense recurring halfway, dense unique -> fresh sparse halfway, alternating blocks of six sparse/dense recurring requests (independent banks per block). Same requests and proof inputs across arms and capacities. Fresh seeds independent of LDT29 calibration; repeated trials/capacities are not independent hardware/model roots. Current sample observes only functions of the request being verified. Sparse fresh may contain incidental repeated functions.

Main run exited zero:
    coverage_checks=277770240 proof_checks=61440 support_checks=18432

Raw CSV 2560 rows; every one of the 61440 complete proof checks and 277770240 independent-reference coverage comparisons passed. Exact predicate audit checked 18432 input functions. Separate one-trial, one-root, four-request smoke passed 2314752 coverage comparisons, 512 proof checks and 768 support checks. The warning-only initial compilation was cleaned before the main run. Full raw trial rows, root medians and aggregates retained.

## Results (microseconds per proof)

All-root aggregates use the arithmetic mean of each root's median across five trials, with eight equally weighted regimes and four roots each. Per-regime tables use median of root medians. Timing units are real elapsed microseconds on this host, not LDT28 operation counters. Do not treat repeated trials as independent roots.

| Arm | 8 KiB all | 64 KiB all | 64 KiB stationary | 64 KiB shift |
|---|---:|---:|---:|---:|
| AVX2 | 442.08 | 431.41 | 441.76 | 414.15 |
| Byte | 378.88 | 371.80 | 379.33 | 359.25 |
| Packed | 389.09 | 266.72 | 283.70 | 238.43 |
| Support cold | 235.49 | 226.36 | 224.77 | 229.02 |
| Guard (archive-selected fixed) | 232.10 | 185.01 | 185.84 | 183.62 |
| Light4 | 210.58 | 156.02 | 159.39 | 150.40 |
| Table4 | 213.20 | 159.93 | 161.99 | 156.51 |
| Table1 | 214.79 | 152.33 | 163.10 | 134.40 |
| Hindsight per-root best fixed | 208.69 | 163.39 | 155.03 | 177.32 |

Table1 at 64 KiB reduces all-root latency 17.7% vs calibration-selected guard, 2.83x vs AVX2. Light4 at 8 KiB reduces all-root latency 9.3% vs guard. These are descriptive best observed adaptive arms, not a capacity selector prospectively confirmed after this experiment. At 64 KiB Table1 wins all 12 shift roots vs guard, 21/32 overall; Light4 wins 23/32 overall. Hindsight per-root best fixed is min of the five measured fixed-arm medians for each root; it has privileged full-stream information but is restricted to one representation. It is not an oracle switching policy. Table1 beats it on the shift panel because dynamic dispatch can change representations, with all switch costs charged. On stationary streams the hindsight fixed comparator wins.

| 64 KiB, median per regime | Guard | Light4 | Table4 | Table1 |
|---|---:|---:|---:|---:|
| Sparse recurring | 45.60 | 50.28 | 49.45 | 53.84 |
| Sparse fresh | 96.06 | 93.98 | 100.28 | 100.40 |
| Dense recurring | 111.96 | 70.11 | 75.49 | 74.00 |
| Dense unique | 419.67 | 319.29 | 326.73 | 322.93 |
| Mixed | 243.70 | 259.74 | 256.58 | 266.25 |
| Sparse to dense | 106.45 | 73.41 | 81.70 | 77.76 |
| Dense to sparse | 267.03 | 203.69 | 211.08 | 212.30 |
| Alternating | 168.08 | 173.39 | 174.62 | 108.86 |

Some stationary workloads favor fixed guard or packed and the mixed panel penalizes all adaptive rules. Alternating phases align poorly with four-request decision intervals; Table1 adapts sooner. No significance or universal optimality claim. Retain all arms.

## Memory and accounting

Average selection cost across all 32 roots, at 8 KiB: Light4 0.209 us/proof, Table4 2.481, Table1 2.448. At 64 KiB: 0.193, 2.419, 2.431 respectively. Selector uses separate tracked PMR allocations for history; Light4 has no history map entries. The sum of separately measured peak checker and peak selector requested allocations is a conservative upper bound on simultaneous *tracked* cache+history allocation, not process RSS. Mean across roots of that sum: 8 KiB Light4 10161.25 B, Table1 27099.75 B; 64 KiB Light4 73146.75 B, Table1 92821.75 B. History may exceed the nominal payload budget because it is outside that budget. The cache payload bound stays within cap. All arms have the same logical payload budget, not the same total physical memory. Untracked ordinary vectors, topology, proof arrays, temporary workspace and allocator overhead remain outside PMR figures. No strict total memory cap claim.

## Replay and artifact custody

Node/Python-free native binary generation requires AVX2-capable x86-64 C++20 compiler. Python 3 stdlib used for calibration and receipt validation:
    python3 calibrate.py --check
    python3 summarize.py --check
    python3 verify_archive.py
    g++ -std=c++20 -O3 -mavx2 -Wall -Wextra adaptive.cpp -o adaptive
    ./adaptive 1 1 4 > /tmp/ldt30_smoke.csv
    taskset -c 0 ./adaptive 5 4 24 > /tmp/ldt30_new.csv

New timing samples are not expected to replay exactly. Archive validators check hashes, factorial completeness, accounting invariants and deterministic numeric summaries; CI compiles and runs the reference-checked smoke with no latency threshold. Source and all raw files byte-verified after publication. Manifest records executed command, compiler, CPU, exit status and check counts. Local calibration and summary reproduction pass. A file export initially hit a permissions failure; retry used the verified completed data, no failed-run measurements included. Tool-call batching limit encountered during upload; resumed and verified remaining blobs.

This is exact finite engineering with fresh synthetic evaluation, not native BPD mechanistic resolution. No physical model dose or independent model/sham cohort exists; do not use these counts as causal power. The most valuable next step is an adapter to real learned-model semantic contracts, with explicit verification cost, changed-version rejection and a measured fallback comparison.
