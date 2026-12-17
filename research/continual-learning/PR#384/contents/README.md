# KCCL-06: Transferable compositional rules

2026-12-14. Development only. Registered economic gates PASS; matched symbolic representation diagnostic PILOT_SIGNAL_ABOVE_FLOOR. Strict statistical gate BLOCKED because confirmation is unsealed. Follow-up to KCCL-05 dbaa9c3c13011e3275a11f668280914339e343ac. All prior negative results and cohort seals remain unchanged.

## Experiment

64 independent synthetic world/fit roots. The generator supplies a known bilinear feature map x=a tensor b over GF(2), with nonzero 8-bit entities and 64-bit rule masks. The learner receives examples and rule IDs, not the masks or family coefficients. Each root learns a bank from 16 prior rules, then acquires 48 new rules across initial rank-eight family, expansion to rank twelve, and return to the original family. Return revises eight previously named slots and adds eight. Train/support/query left and right entity partitions are disjoint by construction. Query labels never control stopping. Each task provides up to 128 support pairs and exactly 64 unseen-entity query pairs. 3,072 tasks and 196,608 immediate query rows per arm, grouped by root. Separate rule IDs are supplied, so retained masks are structural storage, not a test of neural catastrophic forgetting.

Cold incremental full GF(2) elimination is a strong domain-specific exact baseline. Fixed/adaptive learners project examples onto a learned span, solve until reduced rank is full, then consume 12 further support labels as a guard. A contradiction or rank/guard exhaustion triggers full elimination, replaying acquired support without double-counting labels. Adaptive learner appends independent certified full-rank fallback masks; no regime flag. Materialized masks are stored separately; inference performs a parity operation with the learned mask. This is a symbolic functional learner; no native BPD/TRM training or neural weight-causal evidence.

## All-in economics

| Arm | Correct/196608 | Acquisition labels | Including prior fit | Counted fit+learn+immediate-query word ops | Final packed bytes/world |
|---|---:|---:|---:|---:|---:|
| Cold exact | 196608 | 201972 | 201972 | 16716097 | 320 |
| Fixed bank | 196573 | 111483 | 178870 | 16247391 | 392 |
| Adaptive bank | 196573 | 84554 | 151941 | 15647098 | 428 |
| Nearest Hamming, 8 | 98479 | 24576 | 24576 | 77780944 | 2880 |
| Nearest Hamming, 128 | 98326 | 393216 | 393216 | 1243488476 | 46080 |

Adaptive uses 24.7713% fewer labeled examples and 6.3950% fewer counted word operations than cold exact, including 67,387 prior labels and 4,697,474 fitting ops. Query accuracy 99.982198%, loss 0.017802 pp, within the registered 1 pp margin. All three economic gates pass. This comparison charges the bank for its extra 16 prior tasks even though the cold arm is charged only for the 48 new tasks. These are counted logical operations of the registered algorithm, excluding data construction, allocation, branches, indexing, memory traffic and diagnostic rereads. No device speed or all-in native compute claim. The Hamming cost counter retains the original loop's 1+2*distance logical operations even after equivalent SWAR implementation; it is not a measured optimized runtime comparison. Memory estimates exclude workspace, runtime objects and implicit dense IDs. Retrieval is nearest Hamming on the supplied feature, not an exhaustive retrieval-plus-reasoning baseline.

| Labels/new rule (acquisition only) | Initial | Expanded | Return |
|---|---:|---:|---:|
| Cold exact | 65.719 | 65.759 | 65.761 |
| Fixed bank | 21.591 | 65.715 | 21.564 |
| Adaptive bank | 21.591 | 35.461 | 25.521 |

All 1,024 prior masks were exactly identified at full rank; all 64 fitted banks reach rank eight and all adaptive banks reach rank twelve. Adaptive triggers 256 fallbacks (four per world); fixed triggers 1,023. The adaptive bank's expanded span incurs extra label cost after return to the small family. Both guarded learners have one incorrect guard accept (root 6, phase 1, task 2), scoring 29/64 on immediate queries, hence 3,071/3,072 exact new masks. Cold obtains all 3,072 exactly. Preserve this failure: a 12-example guard is probabilistic and cannot certify full-space membership. At the two retention boundaries, cold 163,840/163,840; both banks 163,805/163,840. The loss is an earlier wrong acquisition replayed in an unchanged slot, not corruption by later learning. All old tasks have structural independent slots.

## Functional matched representation intervention

At exactly eight support labels without guard or fallback, the learned rank-eight bank is compared to four coordinate-permuted banks. Equal rank, row-wise binary Hamming norm and pairwise Hamming distances; equal Frobenius insertion norm from zero. Same exposure, rule fitting and query readout. This matches symbolic insertion dose and capacity, not native weight displacement.

Learned 53,515/65,536 (81.6574%); sham0 32,725/65,536 (49.9344%). Other shams 32,827, 32,671, 32,924. Paired root mean +31.7230 pp, 64/64 positive roots, root SD 7.0385 pp. Descriptive root percentile bootstrap (10,000 replicates, Python random.Random(27006), sorted indices 250 and 9750) [30.0217, 33.4274] pp. 95/95 upper sham tolerance 71/1024 = 6.9336 pp, scientific floor 8 pp, resolution 1/1024, one registered comparison, alpha .05, target .20. Pinned EvalMath strict exit 2; SEAL_FRESH_CONFIRMATION / BLOCKED, sole recorded reason heldout_unsealed. No confirmation population generated or authorized. Positive signal belongs to the symbolic representation contrast only.

## Exact mathematics and its scope

Let B be a learned r-row basis of a rule family in GF(2)^d, and w=B^T c. Each example x,y yields one equation (Bx)^T c=y. Full rank of the projected design certifies a unique coefficient and mask within the family. With rank q<r the consistent solution set contains 2^(r-q) coefficients, and no deterministic exact learner can identify every member from these labels alone. Under a uniform prior on coefficients and fixed design, the posterior over those solutions is uniform. A rank-r reusable bank can reduce the sufficient independent-equation count from d to r. The theorem presupposes the correct family and supplied feature map; it does not guarantee recovery outside the family.

For a nonzero difference matrix M over GF(2), rank s, and fresh independent uniform a,b over the full 8-bit vector spaces, P(a^T M b=1)=(1-2^-s)/2. Condition on b: M b vanishes with probability 2^-s, otherwise half of a produce 1. Consequently a fixed wrong candidate passes g independent full-uniform guard pairs with probability at most (3/4)^g. The implemented guard samples distinct pairs from restricted nonzero entity pools and is conditional on prior support; that bound is not asserted for this actual generator. The observed false accept motivates a certified or calibrated open-family guard.

## Verification and next decision

Local Node v22.16.0 executed all 64 roots with 979,830 assertions. Original registered all-root attempt timed out; root-zero full receipt exactly matched optimized equivalent Hamming kernel. Remote-source V8 execution archived eight shards, all exact Git blob SHA matches against local outputs. Remote ledger audit passed 11,904 checks. Local Python 3.13.5 audit, complete eight-shard Node replay, and pinned preflight reproduced expected outputs. Strict exit 2 is intentional. Hosted CI, full repo suite, native training and scientific confirmation unrun. Earlier seals intact.

Replay from this folder:

    python audit.py --replay

Next: freeze a fresh independently generated symbolic confirmation population only with separate approval. Develop a separate native neural acquisition protocol with no supplied bilinear feature map, including a held-out rule family, unknown latent entity encodings, budget-matched cold/reused neural controls, structured exact solver and retrieval-plus-reasoning baseline. Test whether a small recurrent model learns reusable structure, and whether accumulated training lowers marginal acquisition cost after all training, inference, storage and guard expenditure. Do not conflate this algebraic success with compactRSI or continuous neural learning. No GPU or hosted compute authorization granted here.
