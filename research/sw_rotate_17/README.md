# SW-ROTATE-17 | Cross-episode shared latent prior

**REDESIGN_OR_PILOT_ONLY.** Parent SW-16 b67fb09cb389926833d19bf426f87f2cdddfee24. Registration and runner frozen at 27c3041b16cbcb945b9a6f6b5790cc440424a240. CPU-only development, no learned model, protected roots or confirmation.

## Exact inference and context recovery

Each family has a hidden favored cell z among 32. Each episode independently draws a signed latent code from p(c|z)=(1-lambda)/32+lambda*1[c=z], with public strength .55 or .80 and independent signs. Physical parity observations retain SW-16's theta=.75 and public bit-noise rate. The acquisition policy always resets to the uniform signed prior; the memory intervention changes only the final interpretation of common counts. History has 12 episodes x16 queries, 16 physical rows per query; target has 8 episodes x8 queries. Each setting uses one of h4/b8, h12/b4, h12/b8. Two independent same-context history tapes supply matched-dose repeatability controls. No labels or target-to-target memory in unprivileged inference.

If L_c is the sum of normalized signed likelihoods for cell c, context evidence is E_z=(1-lambda)/32+lambda*L_z (up to a common factor). Exact hierarchical inference stores 32 weights and updates w_z proportional to w_z*E_z. Predictive cell law is (1-lambda)/32+lambda*w_c. F projects to product of group/core marginals after each update; M plugs in the posterior mode; E is eight regularized soft-EM iterations using a flexible categorical prior. U resets; X rotates w by one group and one core; S1/S2 are exact B on independent histories; O knows context. The B filter maximizes population expected reward under the supplied model conditional on observed history and target counts. For evaluation conditional on the hidden z, B may score lower than F on an individual family. The expected score integrates target hidden code under the true-context posterior, using z in the evaluator and O only. Shared model and generator are known, not learned.

| History episodes | B dev context MAP % | F dev context MAP % | B cal context MAP % | F cal context MAP % |
|---:|---:|---:|---:|---:|
|4|73.43750|75.00000|67.18750|62.50000|
|12|92.18750|87.50000|82.81250|78.12500|

At h12, B dev mean true-context mass 86.07724%, F 84.78173%. B cal mass 80.03831%, F 78.10106%.

## Registered target reward, 12 history episodes and 8 target queries

| Arm | Dev conditional expected % | Cal conditional expected % | Dev realized % | Dev exact-B posterior regret pp |
|---|---:|---:|---:|---:|
| B | 60.56779 | 58.15391 | 60.83984 | 0.00000 |
| F | 60.61418 | 58.15680 | 60.98633 | 0.00077 |
| M | 60.54349 | 58.12390 | 60.91309 | 0.00395 |
| E | 60.55811 | 58.11989 | 60.83984 | 0.05374 |
| U | 60.10054 | 57.33990 | 60.25391 | 0.44117 |
| X | 60.08705 | 57.31171 | 60.25391 | 0.45474 |
| S1 | 60.65779 | 58.12786 | 61.05957 | 0.02965 |
| S2 | 60.54318 | 58.15883 | 60.91309 | 0.05533 |
| O | 60.65779 | 58.15945 | 61.05957 | 0.02956 |

Primary B-F mean conditional reward -0.04640 pp, cal -0.00289 pp. B-U 0.46725 pp. Known-context O-B only 0.09000 pp. F's mean Bayes regret 0.00077 pp under B's posterior. This is analytical headroom on shared reset acquisition, not an equivalence result or a bound for prior-conditioned acquisition.

| Registered contrast | Mean pp | wins/ties/losses (1e-12 tolerance) |
|---|---:|---:|
| 12/8 B-F | -0.04640 | 0/62/2 |
| 12/8 B-M | 0.02430 | 1/62/1 |
| 12/8 B-E | 0.00968 | 16/46/2 |
| 12/8 B-U | 0.46725 | 10/52/2 |
| 12/8 B-X | 0.48073 | 16/46/2 |
| 4/8 B-F | 0.00019 | 2/62/0 |
| 12/4 B-F | 0.00000 | 0/64/0 |
| 12/8 B-O | -0.09000 | 0/62/2 |

Both strength strata (32 dev roots each), all three noise strata, all arm actions and rewards at every registered setting in summary.json and raw shards. At lambda .55, B-F -0.09227 pp; at .80 -0.00052 pp. These are descriptive subsets, not independent tests. No comparison selection.

B memory update 384 context likelihood terms for 12 histories, F same plus 384 factorization cell terms, E 3072 responsibilities. F's effective marginal representation has 12 components vs B 32, but the implementation expands the product vector. These counters exclude common likelihood extraction, normalization, readout and allocation; no end-to-end speed or energy claim. Exact B is already inexpensive.

## Gate and evidence

Independent unit shared-context procedural family, independence unaudited. 64 development +64 separate calibration +8 exact numerical audit roots, repeated targets/arms/prefixes within each family. Primary h12/b8 B-F; all eight planned contrasts completed. Dose matched in physical evidence and query count; X is wrong-context memory geometry control, S1/S2 matched resampling shams, neither a physically matched neural perturbation. Readout exposed, no sealed confirmation. Science floor 8 pp, target 15 pp, measurement resolution 0.000001 in probability units, effects rounded 1e-9 for rational planner input. Max dev sham 5.7432136 pp, independent cal max 1.9235447 pp; max-rank 64 nominal 95/95 coverage conditional on independence. Effective planner floor 8 pp. Approximate resolvable effect 8.1649722 pp at hypothetical n64, theoretical planning requirement 8 roots; not readiness. Negative pilot effect, unsealed readout and unverified independence cause strict exit 2.

Exact EvalMath source blob 0ff062f76f5534d9f18425f986ae3e750397f50c and pilot blob e735857246f802049838d524a8e0f774a3715780 reconstructed byte-identically in local Python 3.13.5. Output blob 0082b1f8fbf50736acd8bd4ecdec205341050057, SHA256 3381aedb46dd9bd3655f52554a13f2d8b257c231741d455fecf65efb7683c662. Strict command executed with exit 2. No training or confirmation.

## Audit and replay

Eight audit roots: 81,920 physical parity-row checks, 45,056 direct signed likelihood coordinate checks, 768 direct context/reversed-order checks, 9,216 direct evidence checks, 24,576 direct predictive mixture checks, 1,728 conditional optimality comparisons. All passed. No independent physical noise convolution check. Independent score audit uses direct likelihood products and enumerated 128-action Bayes expected score, covers 136 roots, 5,984 episodes, 87,040 query records, 29,376 action codes, 14,688 aggregate score fields, 408 context masses. It recomputes rewards for every recorded action and Bayes regret but is not a separate implementation of all nine controller choices. All nine raw shard files regenerated in connector V8 and matched remote Git blob IDs; summaries, pilot and independent score receipt recomputed. SHA256SUMS locks all source and receipts. Standalone Node replay, cross-host and hosted CI remain unverified. Float64 finite-domain analysis, not formal certificate or native-model claim.

Replay: node verify.cjs; node verify.cjs --replay; python preflight.py --pilot pilot.json --strict --out /tmp/sw17_preflight.json (exit 2); cmp /tmp/sw17_preflight.json PREFLIGHT.json.

## Next decision

Register SW-ROTATE-18 prior-conditioned active acquisition on fresh roots. Compare reset variance vs predictive-prior variance, with both reset and history-aware terminal readouts on each observation policy (2x2 factorial). Include oracle known-context acquisition, wrong-context acquisition, and strong exact one-step reward/variance hybrid. Use same real query budget; integrate conditional expected value and report gain over the best analytical controller and how much of prior recovery translates into targeted sampling. The history is shared but remains frozen during target episodes; optional later test can update it online. Train only if a new gate shows meaningful achievable headroom or a separate compute-amortization objective at acceptable regret. This pilot gives no reason to train recurrent adapters under the supplied exact mixture law.
