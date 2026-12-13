# KCCL-04: reusable plasticity under distribution shifts

2026-12-14. Development-only. Registered primary verdict **PILOT_EFFECT_BELOW_FLOOR**. Engineering gates pass under the registered partial cost proxy; end-to-end efficiency including offline learning is not established. Follow-up to KCCL-03 6494759d5a810d25fa8a1b4f01ab62f4e17ec31f; preserve its below-floor result and all previous cohort seals.

## Design and result

64 independently seeded synthetic worlds and fitted priors. Each root fits a rank-four covariance basis in 32D from 256 separate unlabeled centroids, then observes 144 new entities, 48 per regime. Three disjoint high-variance four-dimensional subspaces rotate in the same ambient coordinates; the update algorithm receives no regime identifier. Common rolling window holds the latest 24 entities. At each evaluated arrival a shared ridge fixture constructs a common checkpoint from the full window; all arms apply one prospective new-fact write to that checkpoint. The acquisition centroid enters the geometry only after scoring. There are 9,216 arrivals, 3,840 evaluated new-fact writes, 184,320 old-alias rows and 7,680 new-alias rows per arm. These rows are repeated measurements, not independent roots. This is a streaming geometry experiment with isolated weight interventions, not an end-to-end continual learner. The full fixture cache and supplied identities/labels cannot be attributed to the compressed method as a storage saving.

The candidate uses a fixed learned prior block, adapts the block and residual trace by EWMA (beta=.92), and compresses residual covariance using rank-four spectral truncation of each rank-one update. A small Gram Jacobi eigensolve supplies the updated sketch. Write directions use Woodbury. Four random residual subspaces see the same observations and their directions are rescaled to match candidate norm and x-response. They have comparable packed storage but cheaper maintenance. The exact baseline maintains the inverse of the regularized rolling-window Gram with Sherman-Morrison add/remove, so it does not pay for repeated cubic rebuilds. The candidate's EMA is an approximation to that rolling objective; differences can come from window weighting as well as rank truncation.

| Old-fact accuracy | Stationary | Shift 1 (primary) | Shift 2 |
|---|---:|---:|---:|
| Before edit | 98.364% | 98.576% | 98.612% |
| Adaptive residual | 95.464% | 96.056% | 95.245% |
| Matched random 0 | 95.047% | 89.214% | 90.965% |
| Matched random 1 | 94.963% | 89.255% | 90.932% |
| Matched random 2 | 94.987% | 89.187% | 90.991% |
| Matched random 3 | 95.000% | 89.129% | 91.028% |
| Raw random 0 | 94.973% | 90.523% | 90.705% |
| Static prior | 94.984% | 89.867% | 89.442% |
| Adaptive prior only | 94.971% | 90.499% | 90.728% |
| Exact rolling inverse | 97.333% | 97.677% | 97.706% |
| Delta | 87.465% | 90.210% | 90.073% |

Primary denominator 73,728 rows across 64 roots (1,152/root). Candidate 70,820 correct vs matched sham 0 65,776. Root mean difference +6.84136 pp, 64/64 positive roots, root SD 1.405996 pp. Descriptive 10,000-resample root bootstrap (Python random.Random(27004), sorted indices 250 and 9750) [6.4996,7.1927] pp. Rootwise maximum of three sham contrasts vs sham 0: 2.95139 pp, 95/95 tolerance order statistic 64. Scientific minimum 8 pp and measurement resolution 1/1152 yield an 8 pp gate. One registered inferential contrast, alpha .05, target 20 pp, 64 hypothetical confirmation roots, approximate resolvable effect 8.4924 pp. Strict EvalMath exit 2, statistical gate BLOCKED: pilot below floor and confirmation unsealed. No confirmation authorized. All roots and arms retained. Directional development evidence, with the interval below the registered minimum; no equivalence or population refutation claim.

First-shift before edit 72,678 correct. Adaptive residual corrupts 2,061/72,678 (2.836%) and recovers 203/1,050 (19.333%); equal-dose random 0 corrupts 7,188/72,678 (9.890%) and recovers 286/1,050 (27.238%). Candidate improvement comes from lower corruption, not improved recovery. Mean candidate/sham dose 1.62668. All arms attain 100% new-alias accuracy on this easy synthetic readout, hence that endpoint cannot distinguish their acquisition fidelity. Maximum delivered dose difference 1.466e-14, current-key response error 2.218e-14, rolling inverse audit residual 7.106e-14. Mean fitted prior overlap with generator regime-0 axes 99.1019%. Residual sketch energy in current generator axes: .1527% stationary, 92.1826% first shift, 91.8425% second shift. These oracle-axis measurements are diagnostics, not inputs to the learner. Mean true rolling-window objective ratios in first shift: candidate 1.611x, matched random 0 4.831x, static 4.230x, adaptive prior only 3.859x, exact 1.000x. The quadratic and classification outcomes are separate endpoints.

## Engineering budget

Packed float64 geometry estimates, excluding common head (128 floats), integer metadata, transient workspace, and full-cache evaluation fixture. Count geometry maintenance and direction kernels, with selected special functions separate; some scalar bookkeeping and memory traffic are omitted. This is an instrumented cost proxy, not runtime, hardware FLOPs, or a matched all-in compute budget. Candidate uses B, G, trace, S; initialization copy of G0/trace0 can be released. Exact baseline retains dense P and the outgoing centroid ring.

| Geometry | Bytes | Counted arithmetic, 64 roots |
|---|---:|---:|
| Adaptive residual | 2,184 | 67,822,144 |
| Matched random residual 0 | 2,312 | 19,100,928 |
| Raw random residual 0 | 2,312 | 17,131,008 |
| Static prior | 1,160 | 4,085,760 |
| Adaptive prior only | 1,160 | 10,463,232 |
| Exact rolling | 14,336 | 95,876,352 |
| Delta | 0 | 0 |

All four engineering gates pass as registered: storage 15.234% of dense exact geometry (cap 25%), counted online arithmetic 70.739% of exact (cap 100%), primary accuracy gap 1.621 pp (cap 3 pp), new-alias accuracy 100% (minimum 95%). The candidate also runs 986,928 counted special functions online, mostly Jacobi rotations; exact records zero special functions under the implemented counter. Offline prior fitting adds 50,682,368 counted arithmetic operations and 11,008 counted special functions; candidate fit+online arithmetic is 123.601% of exact online arithmetic. At a constant observed proxy cost per 144 arrivals and shared prior reused without refitting, amortization would require about 260 arrivals/root to recover the counted fit overhead. This is a conditional extrapolation, not an observed speedup or a claim of recursive improvement. Exact rolling is itself a dense implementation; symmetric storage and hardware kernels could change the budget frontier. Basis initialization cost for random residual controls and actual allocator/runtime overhead are not fully measured. Full native model training, retrieval, and end-to-end cost comparison are outstanding.

## Exact algebra: an a posteriori protection certificate

Let H be the true symmetric positive definite interference matrix, H >= lambda I for lambda>0, x a unit write vector, and J_H(v)=v^T H v with x^T v=1. Let v* minimize J_H, and let Pi=I-xx^T project to the tangent space. For any feasible v, e=v-v* is tangent and Pi H v*=0. Thus with g=Pi H v, g=(Pi H Pi)e. Restricted to x-perp, M=Pi H Pi is positive definite with smallest eigenvalue >=lambda. The exact objective gap from KCCL-03 is

J_H(v)-J_H(v*)=e^T M e=g^T M^{-1}g <= ||g||^2/lambda.

If v minimizes a sketch quadratic with positive definite H_tilde, Pi H_tilde v=0, so g=Pi(H-H_tilde)v. Consequently, given a valid operator-norm bound epsilon on H-H_tilde,

J_H(v)-J_H(v*) <= epsilon^2 ||v||^2/lambda.

This suggests an auditable fallback trigger: use the cheap write when an independently certified objective-gap bound is sufficiently small. A certificate for the actual rolling H must include cross-block terms, EMA-vs-window mismatch, truncation and numerical error; this pilot does not produce that bound. The inequality is exact algebra under the stated assumptions, not a measured accuracy or safety certificate.

## Verification and replay

Registration and source were committed before executing. Remote source executed twice in the ChatGPT V8 tool isolate, with complete JSON equality of all 64 root ledgers and summary on replay. 972,544 internal assertions each execution. Independently audited root uniqueness, fixed denominators, corruption/recovery counts, aggregate metrics, all cost totals, pilot derivation, remote Git blob IDs and SHA-256. Local CPython 3.13.5 ran exact pinned EvalMath source (Git blob bc45006d675378ab963aae42dd3270939e25e150); reconstructed pilot matched both remote Git blob and SHA-256. Strict report exit 2 archived verbatim. Container DNS resolution for raw.githubusercontent.com failed; connector used for Git writes. Standalone audit.py and Node CLI replay are provided but unrun locally for this campaign; cross-engine trig reproducibility, hosted CI, full repository test suite, native training, sealed readout and confirmation remain unrun.

Replay from this directory:
```sh
python audit.py
python audit.py --replay
python preflight.py --pilot pilot.json --strict --report
# expected strict exit 2
```

## Next decision (KCCL-05, unrun)

Stop scaling the registered below-floor accuracy contrast. Pursue cost-quality development using an independently registered comparison of streaming residual maintenance (incremental Oja, lower-frequency spectral updates, or randomized low-rank sketch) and optimized symmetric rolling precision, with fixed wall-clock/operation and persistent-byte budgets. Test long stationary intervals, recurring shifts and out-of-support shifts prospectively; compare fresh vs reused priors while counting the initial fit and maintenance. Use cumulative learning with no oracle refit and an explicit latest-value retrieval/cache baseline. Separate knowledge retention, novel rule induction and cost-to-fidelity. A 5–20M TRM/TinyLoRA native pilot requires separate local checkpoints, parity checks, a new development protocol and no sealed cohort access; this synthetic result authorizes neither native compute nor scientific confirmation.
