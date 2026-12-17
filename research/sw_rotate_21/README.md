# SW-ROTATE-21 | Unknown recurring transition structure

**REDESIGN_OR_PILOT_ONLY.** Positive synthetic transition-learning effect over fixed models; no neural training or confirmation. Parent SW-20 f8cdc6daad12e3d5fdeb19e3544c037888f16be1. Registered source frozen at 1e250892b02f6150989496874bd5c94fb699c0e4, before generation. All raw shards archived at 4a45488b4f6fcefdfc51ad5723e480d8a501de96. Initial registration attempt stopped before branch creation or generation because upstream EvalMath changed; the actual frozen protocol pins the newly fetched source.

## Model and method

Same 26-bit parity law, 32 hidden contexts, 128 signed codes, theta=.75, lambda=.80. Each family has a fixed unknown cyclic shift chosen uniformly from 1,3,5,7,9,11,13,15. Context transition A_m(i,j)=s*1[j=i]+(.95-s)*1[j=(i+m) mod 32]+.05/32 with public s=.25 or .50. Episode signed code redrawn conditional on context; physical bit noise public. Forty episodes, first twelve burn-in. Each episode has eight adaptive parity queries, each using 16 fresh physical rows. All main arms share batches and hidden path; B1/B2 independently resample tapes on the same context/code path. Every controller receives 320 real queries and 5,120 rows per root, no switch flags or hidden labels.

B stores the full normalized joint posterior over model and current context; each model's row propagates through its own sparse transition. For episode likelihood L_c, evidence E_c=(1-lambda)/32+lambda*L_c multiplies the joint. P discards model/context correlations after each episode by replacing the joint with the product of the two marginals. D uses dense row-mean Dirichlet pseudo-counts and posterior-weighted adjacent-state pair increments with no retrospective smoothing. A averages the candidate transition matrices, U uses s*identity+(1-s)*uniform, O knows shift but filters context, K knows current context. All acquire by posterior variance and use their own signed Bayes readout. B is exact filtering conditional on its own observations and supplied family law, not globally optimal sequential acquisition. O and K are privileged achievable references. All expected rewards integrate signed code under the true-context posterior of each arm's own observed trace; only evaluator and K use true context. Different acquisition histories are not common-posterior regret comparisons.

## Results

| Controller | Dev expected % | Cal expected % | Dev exact code % | Final shift MAP dev % | Final shift MAP cal % |
|---|---:|---:|---:|---:|---:|
| B | 72.9907 | 71.0945 | 61.4955 | 95.3125 | 93.7500 |
| P | 72.1289 | 69.6696 | 59.2076 | 89.0625 | 84.3750 |
| D | 66.9555 | 64.2524 | 45.9821 | n/a | n/a |
| A | 67.4767 | 64.6499 | 46.9308 | n/a | n/a |
| U | 63.3260 | 62.6218 | 35.7143 | n/a | n/a |
| O | 73.6809 | 72.9265 | 63.2812 | n/a | n/a |
| K | 80.8775 | 80.9912 | 82.4777 | n/a | n/a |
| B1 | 72.7758 | 71.0675 | 61.1607 | 90.6250 | 96.8750 |
| B2 | 73.2550 | 71.0884 | 62.4442 | 95.3125 | 95.3125 |

The exact bank learns the shift: final correct model 61/64 dev and 60/64 cal, average true model mass at episode 40 92.8718% dev and 91.4183% cal. P correct model 57/64 dev and 54/64 cal. Mean block model identification for B over episodes 1..10, 11..20, 21..30, 31..40: 51.2500, 86.0937, 92.8125, 95.3125%. P: 48.7500, 76.2500, 82.8125, 87.9688%. Retaining model-context correlations improves identification more than terminal reward. B exceeds U by 9.6647 pp dev and 8.4727 pp cal, A by 5.5140/6.4446 pp, D by 6.0352/6.8421 pp. D itself underperforms A by 0.5212/0.3976 pp. The known-transition gap O-B is 0.6902/1.8320 pp. K-B is 7.8868/9.8967 pp, an achievable privileged reference rather than attainable neural headroom.

| Registered contrast | Dev mean pp | Cal mean pp | Dev wins/ties/losses |
|---|---:|---:|---:|
| B-P | 0.8618 | 1.4249 | 26/19/19 |
| B-D | 6.0352 | 6.8421 | 55/0/9 |
| B-A | 5.5140 | 6.4446 | 57/0/7 |
| B-U | 9.6647 | 8.4727 | 60/0/4 |
| B-O | -0.6902 | -1.8320 | 15/23/26 |
| B-K | -7.8868 | -9.8967 | 8/0/56 |
| P-A | 4.6522 | 5.0197 | 58/0/6 |
| D-A | -0.5212 | -0.3976 | 30/0/34 |

Primary B-P +0.8618 pp dev (26 wins/19 ties/19 losses), +1.4249 pp cal (37/7/20). On actual change episodes (1,144 dev), B expected reward 73.1063%, U 60.2766%, fixed pooled A 66.4908%; change-episode subset is descriptive, not independent root inference. Model mixture average row TV is 0.061867 B, 0.098826 P, 0.499083 D, 0.503125 A. This is TV of model-marginal transition mixtures, not conditional predictive TV given current context. B average joint MI 0.063338 nats; P MI 0.027368 is measured before projection. No formal equivalence claim. All arms, strata and bins retained.

## Work

B/P effective state 256 vs 40 components; P implemented expanded, so no measured storage or latency reduction. B/P count 1,024 transition/update terms per scored episode, D 2,048, A 1,024, U 64, O 96. Counts exclude model-marginal sums, dense row normalization, projection, variance acquisition, evaluation, allocations and other overhead; not FLOPs or wall-clock measurements. D has 1,024 row pseudo-counts. Dense D is deliberately untied and has a more general model family; the exact bank has privileged structural prior over eight shifts. Its advantage over D does not establish advantage over all possible online transition learners.

## Gate

64 development and 64 separate calibration families plus 8 audit; independent unit procedural family, 28 scored episodes per family, within-family episodes repeated. Eight comparisons executed. Development/readout exposed, independence unaudited, no sealed confirmation. Two physical-tape resampling shams B1-B/B2-B per root retain hidden path and dose; these quantify repeatability and do not constitute native causal perturbations. Science .08, target .15, resolution .000001 in probability units. Dev maximum sham 17.7594702 pp, separate cal maximum 20.5876235 pp; rank-64 nominal 95/95 conditional on independence. Effective floor 20.5876235 pp; primary mean below science and sham floors. Approximate resolvable effect 22.2810424 pp at hypothetical n64; required n undefined because target below floor. Current pinned upstream planner source blob bc45006d675378ab963aae42dd3270939e25e150, locally reconstructed byte-identically in Python 3.13.5. SHA256 source 9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602; pilot 4017df225b605e7ca1bddcdbaa94a31aef553980813c8adc8c05127db5629ef3; output 8091b40095221344cd2ca480217002b0d83d139e55061dc320b5064e40cabe5b. Strict exit 2, legacy decision REDESIGN_OR_PILOT_ONLY; new verdict AUDIT_PROVENANCE, allocation null, confirmation_authorized false. No neural training or confirmation.

## Verification

136 roots, 5,440 episodes, 391,680 policy-specific query records, 48,960 independent action score checks and oracle bounds, 640 independent B/P dense bank episode replays on eight audit roots. Audit generator checks: 14,325 distinct physical counts, 368,640 direct likelihood coordinates, 319,488 sparse/dense bank transition coordinates, 40,960 posterior marginal coordinates, 12,800 projection coordinates, 312 Dirichlet increments. All passed. Independent scoring uses supplied likelihood model; not an independent implementation of every controller choice or physical noise convolution. All 17 raw shards fetched, hash checked and losslessly decoded/re-encoded. Three shards fully regenerated byte-identically (dev_0, cal_0, audit; 24 roots); remaining 14 full regenerations unverified. Separate half-cohort analysis receipts aggregate with merge.cjs. Standalone Node, independent host and hosted CI unverified; no GPU spend. Source uses float64, not a formal certificate.

## Next decision

The bank closes much of the known-transition gap with a small roster, while the remaining current-context gap concerns inference and acquisition. Test a compositional transition family whose full model bank is combinatorial: e.g. independent unknown local shifts by group plus a shared group transition. Register exact small-model enumeration, structured posterior-weighted transition learning, bounded particle or beam filtering, and known-model reference. Compare compute and conditional reward under matched physical evidence, and isolate model-prior advantage from learned transition adaptation. First audit root and split provenance and predeclare a defensible sham contract. Train only with meaningful headroom over the strongest feasible structured analytical baseline or a separate measurable compute-amortization target and fixed regret. Preserve this gate and all earlier failures.
