# KCCL-10: cumulative functional preservation at fixed capacity

2026-12-14. CPU development only. Registered protocol and source: `2a9e33b87eb1d05a9d3654e0983aad01d3eb8d1a`. Follow KCCL-09 `0fb8f2267554987b630c1310a9af80157f8d02e8`. **NO_POSITIVE_PILOT_SIGNAL** against the registered strong magnitude comparator. Numerical certificate and retention gates pass; acquisition and coverage gates fail. Earlier results and sealed cohorts unchanged.

## Design

64 independently seeded worlds, six persistent learned rank-one bilinear factors and two temporary scratch factors. The teacher is purely bilinear throughout, with hidden rotations of 12D Gaussian entities and a cumulative rule span of rank 4,6,6,8,8 across the five episodes. This separates rank pressure from KCCL-09's nonlinear overflow. Prior/support/query/prior-query entity pools are disjoint by role and reused within each role. Each episode offers four rules, 128 support pairs and 128 query pairs per rule. Prior eight rules and all accepted later heads are retained. Six-factor capacity does not bound the number of heads.

The candidate tracks each head's acquisition-time norm scale and cumulative sum of Frobenius changes caused by committed remaps. It evaluates every six-of-eight mask after fitting scratch factors on the first 96 support pairs. A proposal must satisfy a maximum per-head cumulative budget/scale of .10 and relative validation SSE <= .08 on the last 32 support pairs; final heads are fitted on all support only after the decision. When no mask passes the preservation budget, the least-violating proposal is retained for the hypothetical diagnostic but not committed. Rejection defers the whole four-rule episode, leaves the bank unchanged, and scores zero new correct. No retry or regime cue. Certified magnitude evaluates one magnitude-selected mask with the same guard and budget; unguarded magnitude always commits; frozen selectively admits tasks without changing factors. Old truth labels, old acquisition matrices and teacher matrices exist only in the evaluator. No native BPD, TRM, or nonlinear representation fit. All arms and roots retained.

## Engineering results

| Arm | Initial new accuracy | Expansion | Return | Pure rank overflow | Final return |
|---|---:|---:|---:|---:|---:|
| Certified selection | 99.911% | 35.037% | 99.756% | 1.306% | 99.619% |
| Certified magnitude | 99.911% | 22.290% | 99.805% | 0% | 99.738% |
| Unguarded magnitude | 99.911% | 93.268% | 97.574% | 84.485% | 97.189% |
| Frozen selective | 99.911% | 0% | 99.911% | 0% | 99.896% |

All denominators are 32,768 offered new queries/arm/episode; deferrals count as incorrect. There are 320 offered four-rule episodes (1,280 rules), grouped into 64 independent world/fit roots. Conditional accuracy uses only admitted episodes and must be read together with coverage.

| Arm | First three episodes admitted /192 | First three conditional accuracy | First three unconditional accuracy | All episodes admitted /320 | Final prior accuracy |
|---|---:|---:|---:|---:|---:|
| Certified selection | 152 | 98.823% | 78.235% | 217 | 99.640% |
| Certified magnitude | 143 | 99.359% | 74.002% | 207 | 99.759% |
| Unguarded magnitude | 192 | 96.918% | 96.918% | 320 | 97.035% |
| Frozen selective | 128 | 99.911% | 66.608% | 192 | 99.908% |

Initial prior accuracy is 65,476/65,536 (99.908%). At expansion certified selection admits 24/64 episodes and scores 11,481/12,288 on their new queries (93.433% conditional). It retains 65,315/65,536 prior correct (99.663%), a loss of 0.2457 pp. Unguarded magnitude admits all 64, with 63,826/65,536 prior correct (97.391%). On all previously admitted old heads at expansion (98,304 queries, same denominator across arms at this stage), certified selection corrupts 232 correct answers and recovers 16, versus 2,505 and 42 for unguarded magnitude. Later old-head denominators differ because rejected episodes have no learned head. The common initial-prior endpoint remains comparable across all arms.

During overflow, certified selection admits one episode, achieving 428/512 correct on it (83.594%); 63 are deferred. Certified magnitude and frozen defer all 64. The support guard does not guarantee 90% held-out fidelity. All 64 return episodes are admitted by every arm. Across all five episodes certified selection has 67.126% unconditional accuracy and 98.987% conditional accuracy. It is an explicitly selective learner.

Registered gates: (1) zero observed acquisition-to-current budget or pointwise sign-certificate violations on committed states, PASS; (2) prior loss <=1 pp at first expansion, PASS (0.2457 pp); (3) first-three unconditional new accuracy >=90%, FAIL (78.235%); (4) first-three episode coverage >=80%, FAIL (152/192 = 79.167%). Every rejected episode remains in all new-query denominators. No economic superiority or equivalence claim.

## Exact certificate and numerical audit

For a rule acquired at matrix M_0, write its committed sequence M_0,...,M_t. Let b_t be the sum of Frobenius norms of successive matrix changes. In exact arithmetic the triangle inequality gives ||M_t-M_0||_F <= b_t. For every observed input pair a,b, Cauchy-Schwarz implies

    |a^T(M_t-M_0)b| <= b_t ||a||_2 ||b||_2.

Thus whenever |a^T M_t b| > b_t ||a|| ||b||, the sign of the current predictor equals the sign of the acquisition-time predictor. Only a scalar cumulative bound and scalar scale per head need persist; the acquisition matrices are audit-only. This certifies sign agreement with the old predictor, not correctness relative to teacher labels. Under independent standard Gaussian a,b, E[(a^T(M_t-M_0)b)^2]=||M_t-M_0||_F^2. For heads whose acquisition norm exceeds the numerical scale floor, a relative .10 Frobenius budget bounds the population squared change relative to the acquisition function energy by .01. It does not bound sign error by .01. The bound can be conservative because cancellations between edits are ignored. The implementation uses FP64 and a small additive numerical allowance, not interval arithmetic or a rigorous floating-point enclosure.

Certified selection's maximum accumulated relative bound across all roots and episodes is 0.09366460575, maximum actual relative change 0.09366460545. The audit checks direct acquisition-to-current matrix error against each stored cumulative bound; all pass. Of 561,664 repeated old-head query rows over all episodes, 525,324 (93.530%) satisfy the pointwise sign certificate, with zero observed violations; 560,614 (99.813%) actually agree with their acquisition predictions. Actual agreement includes uncertified queries and is not a guarantee for them. Unguarded magnitude reaches max cumulative ratio .9366346521. All four arms' pointwise certificates are checked, including the ungated arm's larger accumulated error. The 22,680 source assertions count these checks, prediction parity and retention accounting, not independent observations.

### Pure rank obstruction

For independent Gaussian inputs the Frobenius metric is the population squared function metric. Let A be the matrix of vectorized true teacher masks for all offered rules, each normalized to unit Frobenius norm, including prior tasks. Every shared six-dimensional bilinear feature span S has sum of squared residuals ||(I-P_S)A||_F^2 >= sum of squared singular values of A beyond six (Eckart-Young/Ky Fan). Divide by the number of teacher masks for the mean relative squared-error lower bound. This bound even allows general bilinear components; the actual learner uses rank-one components selected from a restricted candidate bank.

| Episode | Cumulative teacher rank (all roots) | Mean ideal relative MSE floor |
|---|---:|---:|
| Initial | 4 | numerical zero |
| Expansion | 6 | numerical zero |
| Return | 6 | numerical zero |
| Overflow | 8 | 2.42157% |
| Final return | 8 | 2.13223% |

At overflow, the lower bound exceeds 1% on 61/64 roots (min .58094%, max 4.47915%). Hence on those roots no six-dimensional span can represent every normalized offered teacher function to squared error <=1%. This is a teacher-level idealized obstruction. It is not a proof of infeasibility for the actual online guard, which uses acquired predictor matrices, selectively accepted heads, and support-only validation on new tasks. Even rank-six teacher feasibility does not guarantee that a subset of the eight learned rank-one factors passes the cumulative budget. No nonlinear mismatch is needed for this overflow.

## Registered equal-mask-dose diagnostic

At episode 1 all 64 certified trajectories trigger. On each common expanded bank, score candidate, magnitude, and four independent uniform six-of-eight masks, including proposals that the actual guarded trajectory defers. Same scratch state, support fit, old remapping, and two deleted components (squared binary gate displacement 2). Equal mask cardinality is not equal parameter or function displacement. The primary is candidate minus magnitude, not the random sham. The common old endpoint is the initial eight rules (1,024 queries/root); new endpoint 512 queries/root. Balanced accuracy = (old correct + 2*new correct)/2048; 64 independent roots, 131,072 weighted denominator. Random-mask shams calibrate deletion-null variation rather than replicates of the deterministic magnitude policy.

| Proposal | Old prior correct /65,536 | New correct /32,768 | Balanced accuracy |
|---|---:|---:|---:|
| Certified selector | 65,190 | 28,639 | 93.43567% |
| Magnitude | 63,826 | 30,562 | 95.32928% |
| Sham 0 | 57,857 | 27,690 | 86.39297% |
| Sham 1 | 58,525 | 27,596 | 86.75919% |
| Sham 2 | 57,358 | 27,477 | 85.68726% |
| Sham 3 | 58,159 | 27,448 | 86.25412% |

Primary mean -1.89362 pp, 6 positive/18 tied/40 negative roots, root SD 2.21452 pp, descriptive percentile root bootstrap [-2.44598,-1.36871] pp (10,000 draws, seed 30100, indices 250/9750). Candidate versus random sham0 +7.04269 pp is descriptive; it does not establish superiority over magnitude. The root maximum absolute sham variation (95/95 order-statistic tolerance) is 23.33984 pp; scientific minimum 8 pp, target 20 pp, resolution 1/2048, alpha .05, one registered comparison. The observed effect is negative and target below sham floor. Pinned EvalMath strict exit 2: NO_POSITIVE_PILOT_SIGNAL, statistical gate BLOCKED. Reasons: heldout_unsealed, target_below_mechanistic_variation_floor, pilot_effect_not_above_mechanistic_variation_floor, confirmation_underpowered. Approximate resolvable effect at 64 future roots 24.11537 pp; no valid power projection for the target. No confirmation authorized. All readouts exposed development only. Preserve the negative result.

## Resource accounting and next decision

Per root 2,048 distinct prior scalar labels, 196,608 prior label presentations, and 2,560 offered stream labels regardless of deferrals. Each triggered scratch fit presents 32,768 scalar labels including repeated support examples. Certified selection and certified magnitude each fit scratch in 128 of 320 episodes across 64 roots; unguarded magnitude 130, frozen zero. Certified evaluates 3,584 candidate masks, certified magnitude 128, unguarded magnitude 130 (diagnostic controls reuse candidates and common proposals; the candidate also calculates the magnitude control separately, not counted as an additional deployed search mask). A persistent factor bank uses 1,152 packed FP64 bytes; each accepted head uses 48 coefficient bytes +16 bytes for scale/bound +4 bytes for rule ID. Mean final persistent bytes 2,618.25 certified; 2,575.75 certified magnitude; 3,056 ungated magnitude; 2,512 frozen. The two scratch factors use 384 transient bytes. Workspace, metadata, optimizer, audit fixtures and actual allocator use excluded; no measured wall time or end-to-end FLOP advantage asserted. Head counts differ by admitted episodes, and lower memory from deferral is not superior service.

The next development question is whether joint subspace compression or a small explicit overflow store can improve the preservation/service frontier at the same total bytes. Compare against certified magnitude, allow per-rule admission rather than rejecting all four together, and register a fixed service target including abstentions. A full-mask SVD projection provides an unrestricted linear-span ceiling; its dense storage must be charged, and rank-one bank restrictions kept separate. Do not scale the failed selection contrast or proceed to confirmation. Neural TRM/BPD transfer remains untested.

## Reproduction and verification

Python 3.13.5, PyTorch 2.10.0+cpu, single intra/inter-op thread per process, deterministic algorithms; no GPU. All 64 completed roots and all five independent replay shards are byte-identical. 22,680 source assertions and 21,784 independent ledger checks pass. Exact upstream preflight.py blob `bc45006d675378ab963aae42dd3270939e25e150` used. Strict report exit 2 is the intended blocked result. No hosted CI, repository-wide suite, cross-host portability, native-model or confirmation runs.

The first aggregation audit failed with KeyError 'guard': the registered receipt records trigger flag and proposal validation ratio but omits pre-growth guard magnitude for triggered proposals. Preserve the initial auditor; corrected audit checks guard/trigger agreement only where the proposal is unchanged, and checks trigger/proposal-count, decision and all denominators on every root. No source, thresholds, raw receipt, or learning run changed. Independent numeric reconstruction of the pre-growth guard for triggered arms was not performed. This limits independent audit of the trigger itself; all deterministic source replays match.

From this directory run the five registered ranges with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`:

    for spec in '0 4' '4 19' '19 34' '34 49' '49 64'; do
      set -- $spec
      python gym.py --start "$1" --end "$2" --out "part_${1}_${2}.json"
    done
    python summarize.py
    python preflight.py --pilot pilot.json --strict --report --out preflight.json

Compare hashes in PROVENANCE.json. Archive includes original and replay receipts/logs, source, failed and corrected auditor, summary, pilot, and planner. See ARCHIVE.json for publication and integrity status.
