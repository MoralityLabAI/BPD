# KCCL-08: expandable multiplicative knowledge components

2026-12-14. CPU development pilot, registered before scoring at e3db2cf47a942dca24193e677bd85a76d5333b2c. Both registered fidelity and retention gates pass. The matched neural component intervention has a positive above-floor development signal; scientific confirmation remains blocked. Follow KCCL-07's corrected commit 47c2c84897f20c082e435983f28ef315fa53a89f. Earlier seals are unchanged.

## Scope and model

64 new independently seeded synthetic worlds/fit roots. Hidden orthogonal coordinate rotations of independent 12-dimensional entity vectors; the teacher is a linear combination of four paired products, expanding to six and returning to four. Four disjoint entity pools per side separate prior, expansion, support and query. The model uses learned left and right linear factors followed by elementwise multiplication. This multiplicative inductive bias deliberately matches the teacher's rank-one structure; the true coordinates, coefficients and products are hidden. There is no recurrent/TRM computation or BPD fit in this experiment. Six prior components (144 learned factor scalars) are trained using eight rules on 512 prior pairs, then four components (96 additional scalars) are appended at a scheduled expansion using six rules on 256 new pairs. Protected growth freezes the six original components; joint updating and prior-replay arms train all ten. Replay uses a fixed old prior head and additional old label presentations. Cold_shift trains ten factors from their original initialization using the same expansion labels, without prior training. Shift detection and automatic routing are not tested.

Per phase, four new rules per root are evaluated using frozen support-only ridge heads at six nested budgets (8,16,32,64,128,256). Each task has 128 held-out query pairs; 768 tasks total, 32,768 queries per arm/budget/phase. Old fixed heads are evaluated after expansion with appended factors explicitly zero-routed. Cold end-to-end training on 64 labels is a separate one-task-per-phase diagnostic. Structured least squares/SVD, raw observed outer-product ridge, nearest-neighbor retrieval and a privileged true-product oracle are included. The structured baselines use the known bilinear form; no native neural claim follows from the oracle. Tasks and queries are repeated measures within fitted roots.

## Results

| Arm | Initial (16 labels) | Expanded (16) | Return (16) |
|---|---:|---:|---:|
| Protected trajectory (warm before expansion) | 99.939% | 99.866% | 99.942% |
| Joint update | n/a | 99.731% | 99.789% |
| Replay | n/a | 99.850% | 99.905% |
| Cold shift training | n/a | 99.304% | 99.182% |
| Frozen old components | n/a | 74.023% | 99.969% |
| Untrained random growth | n/a | 70.709% | 99.927% |
| Matched sham 0 | n/a | 69.922% | 99.951% |
| Structured learned bank, expanded when appropriate | 99.994% | 99.994% | 100% |
| Raw bilinear ridge | 57.535% | 57.483% | 57.697% |
| Retrieval | 51.788% | 52.524% | 52.499% |

All arms at every budget, squared errors and task fidelity counts are in grid.csv; full root/task receipts in the accompanying archive. At the registered fixed 64-label budget all 768/768 protected-trajectory tasks score at least 116/128 (>=90%), passing the >=80% criterion. Descriptively, all 768 also reach that threshold at 16 labels, and 647/768 at 8. The exact structured grown bank reaches 90% on 767/768 at 8 labels and all at 16. Cold shift also reaches all 256 expanded tasks at 64, so the experiment does not show a unique acquisition advantage from prior experience versus end-to-end training on the expanded rule set. At 16 the protected versus cold-shift accuracy advantage is just 0.562 pp; the training label budgets differ. Cold end-to-end diagnostic sign accuracy at 64 labels on one new rule per phase is 72.876%, 71.875%, 73.193%. All fit losses and task results retained. No comparison across the distinct KCCL-07 and KCCL-08 root families is an experimental causal effect.

## Old-rule retention

Fixed old 64-label heads, same queries and explicitly unchanged old routes. Before expansion 32,756/32,768 correct (99.963%). Protected growth retains 32,756 correct, zero corruptions/recoveries and exactly zero maximum scalar prediction displacement. Joint updating yields 31,589 correct (96.402%; 1,176 corruptions, 9 recoveries). Replay yields 32,734 (99.896%; 28 corruptions, 6 recoveries), with an additional 393,216 prior scalar-label presentations/root. Cold shift produces 20,650 correct when using the original fixed heads. Frozen and random-growth controls and all four shams likewise preserve old predictions exactly because they leave the old route fixed. The old-head retention gate passes, but this is a structural guarantee, not evidence of learned component routing.

## Registered primary

At 16 labels on the four shifted-family tasks, protected learned new factors vs sham0 among four per-tensor coordinate permutations of the trained-minus-initial new-factor delta. Original factors and readout budget fixed. 512 query rows per root, 64 independent roots. Protected 32,724/32,768 (99.866%), sham0 22,912/32,768 (69.922%), shams1..3 22,921, 22,661, 23,022. Paired mean +29.94385 pp; all 64 roots positive; descriptive 10,000-resample root bootstrap [28.28674,31.59790] pp using seed 28008 and order indices 250 and 9750. Root SD 6.77663 pp. Mean actual new-factor delta norm 3.11734; max matched-dose discrepancy 4.11478e-8 (registered tolerance 1e-6*max(1,dose)). Stronger intact control untrained random growth scores 70.709%, frozen 74.023%; learned addition improves upon both. Shams control the insertion norm and dimension, not all possible mechanisms. Joint/replay and cold shift are strong descriptive competitors. Scientific minimum .08, target .20, resolution 1/512, alpha .05, one planned inferential comparison; all other comparisons descriptive. Root-level 95/95 sham tolerance maximum 47/512=9.17969 pp, hence calibrated floor 9.17969 pp. Approximate 80%-power resolution 11.55285 pp at 64 hypothetical future roots. Strict EvalMath exit 2, PILOT_SIGNAL_ABOVE_FLOOR, SEAL_FRESH_CONFIRMATION, BLOCKED solely for heldout_unsealed. No confirmation population generated or authorized.

## Economics and mathematical boundary

At fixed 16 labels per task the protected trajectory costs 5,632 unique prior/expansion scalar labels + 192 task labels = 5,824/root; raw bilinear ridge at 256 labels costs 3,072/root for the twelve tasks, and reaches >=90% on all. Raw is actually somewhat more accurate at that budget. The protected method reduces the marginal support budget but spends 89.58% more unique labels over this schedule, with 819,200 prior/expansion scalar-label presentations before task-head learning. Conditional sample-only break-even would occur after 24 comparable new tasks at 16 vs 256 labels with fixed prior/expansion cost; this extrapolation was not tested and does not beat the structured bank, which uses the same labeled prior/expansion data and achieves higher fidelity. No all-in compute or runtime advantage established. Persistent factor storage is 576 B before and 960 B after expansion in FP32; add readout heads, optimizer state, replay data as applicable. No actual allocator or hardware FLOP comparison.

Exact structural retention: let f_old(x) be the old feature vector, g(x) the appended feature vector, and W_old an old head. If both f_old and W_old stay fixed, then [W_old,0][f_old(x);g(x)] = W_old f_old(x) for every x. This holds irrespective of the new feature values. If a task's bilinear form has rank r, a linear combination of k rank-one learned factors has matrix rank at most k, so k>=r is necessary to represent that form exactly. The teacher and architecture in this study satisfy that favorable condition; no claim about general-purpose recurrent learning follows. The next scientific challenge is selecting which old components to reuse and which to revise at a fixed total capacity, with unknown shift boundaries and genuine shared-weight interference. Test held-out non-diagonal/product-mixture and nonlinear rules, a same-capacity six/ten-factor control, explicit low-rank structured baselines, and a preregistered sample/compute budget including pretraining. This CPU result supports that next development stage; larger TRM training and confirmation require distinct protocols.

## Reproduction and evidence

Local Python 3.13.5 / torch 2.10.0+cpu, one intra/inter-op thread per process, deterministic algorithms. 64/64 completed roots. All five independently executed replay shards reproduced the original JSON byte-for-byte. Root 0 smoke matched full run. The local full ledger audit, primary derivation, aggregate grid and strict pinned EvalMath preflight passed expected checks. The first attempted streaming exec interface was unavailable; the runs completed via synchronous commands, with no excluded root. Source and registration match preregistered Git blobs. No GPU, native 5–20M TRM, hosted CI, repo-wide suite, or confirmation run. Full per-task receipts and logs are in the accompanying hashed downloadable archive; the research branch carries source, registration, primary counts, full aggregate grid, planner and audit scripts. Direct GitHub DNS from the container failed; connector writes were used. Full raw archive publication to GitHub is blocked by lack of a binary-file bridge for the inline connector; preserve and verify the archive hash in ARCHIVE.json.

From the research directory, regenerate the five shards in the same CPU environment:

    for spec in '0 4' '4 19' '19 34' '34 49' '49 64'; do
      set -- $spec
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python gym.py --start "$1" --end "$2" --out "part_${1}_${2}.json"
    done
    python summarize.py
    python preflight.py --pilot pilot.json --strict --report --out preflight.json  # expected exit 2
    python audit_published.py

Compare regenerated shard hashes with PROVENANCE.json. Cross-host bitwise numerical portability is untested.
