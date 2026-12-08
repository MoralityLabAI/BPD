# SW-ROTATE-18 | Memory-conditioned active acquisition

**REDESIGN_OR_PILOT_ONLY; positive structural acquisition effect, no neural training.** Parent SW-17 27c2870b9cda3587c50110d90479195d89943637. Registration/source frozen at 3d8080549071f5cac17ce98df82faed647047b3b before generation; SW-17 source blob 35f61656dc56ea68b2c9f51d199a9281a89929b9 reused for physical history and prior inference. CPU synthetic development only.

## Registered outcomes

| Arm | Dev 4-query expected % | Dev 8-query expected % | Cal 8-query expected % | Dev exact code recovery % | Dev favored-cell support query fraction % |
|---|---:|---:|---:|---:|---:|
| UU | 52.8338 | 61.6688 | 58.7311 | 31.0547 | 8.5693 |
| UB | 52.8774 | 62.2468 | 59.0816 | 33.3984 | 8.5693 |
| BU | 72.6895 | 74.9831 | 73.1597 | 66.6016 | 54.4922 |
| BB | 72.6900 | 75.0024 | 73.3344 | 66.6016 | 54.4922 |
| FF | 72.5245 | 74.9414 | 72.9544 | 66.6016 | 54.2725 |
| OO | 75.4066 | 77.4961 | 76.5162 | 73.0469 | 60.0098 |
| XB | 50.9605 | 57.5595 | 54.7332 | 19.3359 | 4.1504 |
| HB | 72.6900 | 75.1618 | 73.6664 | 67.1875 | 50.9277 |
| ZU | 52.8338 | 62.1843 | 59.3945 | 32.4219 | 7.4707 |
| S1S1 | 74.5953 | 76.9383 | 73.2222 | 71.8750 | 58.8379 |
| S2S2 | 73.5515 | 75.6515 | 75.5418 | 68.1641 | 55.9570 |

U is reset uniform; B exact hierarchical prior; F factorized prior; O known context; X rotated context acquisition with B readout; H memory variance then exact final query; Z reset variance then exact final query; S1/S2 alternative same-context history tapes. Acquisition and terminal decoder are independently assigned. Eight target episodes per family, shared physical batches across policies, 16 samples per real count. Prior is frozen at 12 history episodes. All prefixes come from the same eight-round run. History costs 192 parity queries per tape, shared across target episodes; extra history tapes used only for shams. Four vs eight target queries is a target-dose comparison, not end-to-end sample efficiency. No claim of global optimality for OO.

Primary BB-UB is +12.7556 pp dev and +14.2528 pp cal with a fixed memory-aware decoder. Factorial interaction -0.5587 pp dev. Memory readout at reset acquisition UB-UU +0.5780 pp, memory acquisition with reset readout BU-UU +13.3142 pp. Full acquisition and readout lift BB-UU +13.3336 pp. Factorized FF nearly matches exact BB (+0.0610 pp exact advantage dev, +0.37995 pp cal). Rotated acquisition with the correct B readout loses 17.4429 pp dev vs BB. HB final-round exact reward adds only 0.1594 pp dev over BB. OO gains 2.4937 pp vs BB dev, 3.1819 pp cal, an achievable privileged comparator, not global headroom. Four B queries score 72.69% vs 62.25% for eight U queries with the same memory readout. On dev eight-query targets, BB exact code recovery 66.60% vs UB 33.40%; favored-cell support queries 54.49% vs 8.57%. Favored-group counts include both group bridges and group supports (80.35% vs 51.25%).

| Registered contrast | Dev mean pp | Cal mean pp | Dev wins/ties/losses |
|---|---:|---:|---:|
| BB-UB | 12.7556 | 14.2528 | 52/0/12 |
| BB-UU | 13.3336 | 14.6032 | 53/0/11 |
| BU-UU | 13.3142 | 14.4286 | 53/0/11 |
| UB-UU | 0.5780 | 0.3505 | 14/50/0 |
| interaction | -0.5587 | -0.1758 | 5/43/16 |
| BB-FF | 0.0610 | 0.3800 | 17/32/15 |
| HB-BB | 0.1594 | 0.3320 | 30/8/26 |
| BB-XB | 17.4429 | 18.6012 | 61/0/3 |
| HB-ZU | 12.9775 | 14.2719 | 53/0/11 |
| BB-OO | -2.4937 | -3.1819 | 18/22/24 |

Strength strata (32 dev each): BB-UB 7.7447 pp at lambda=.55, 17.7665 pp at .80. Noise strata (25/24/15 dev roots): BB-UB 9.5799, 18.4509, 8.9359 pp at e=0,1/16,1/8. Dev exact context MAP 89.06%, cal 82.81%; factorized same MAP fractions, distinct probability mass. All strata descriptive. Conditional score integrates over signed latent code given the true-context prior and each arm's own acquired trace. True context is evaluator-only except for O. It is valid for population expectation under the generator and policy; the differing trace posteriors do not give a paired same-posterior regret bound. Oracle readout bounds apply within a trace only. Realized rewards saved separately.

## Resolution gate and post-run diagnostics

Unit shared-context procedural family. 64 dev and 64 separate calibration families; eight numerical audit families. No confirmation roots. Ten registered comparisons, all executed. Within-family targets, query prefixes, histories and arms are repeated observations. No independence or sealed readout audit. Equal real target query dose, with history held fixed for the 2x2. X shifts the context geometry; resampled history S1/S2 shams have equal history and target dose, but are not physically matched interventions on a neural model. Target science floor 8 pp, planning target 15 pp, resolution 0.000001 in probability units. Development maximum absolute sham 26.5410831 pp; separate calibration max 29.7050092 pp. Rank-64 maximum nominal 95/95 coverage assumes independent families. Effective variation floor 29.7050 pp; mean 12.7556 pp does not clear it. Approximate resolvable effect 35.1678 pp at hypothetical n64; target below floor, required sample size undefined.

Exact pinned EvalMath source and pilot locally reconstructed byte-identically (Git blobs 0ff062f76f5534d9f18425f986ae3e750397f50c and b3ab58041d39bad480325753ac7daf5250c47330), executed in Python 3.13.5 with --strict exit 2. Output SHA256 e5e841c60b0b808c888554b90b7c44d731779988c571e2980f44ea1e265d5bcc. The separate post-run descriptive sign tests and percentile bootstrap intervals in diagnostics.json use family-level resampling and Holm across all 10 contrasts per cohort. Primary dev 95% percentile interval [9.8551, 15.6924] pp, two-sided sign p=4.5666107004454105e-7, Holm p=0.0000027399664202672463; cal [11.6150, 16.9373] pp, Holm p=8.126117064400501e-11. These diagnostic probabilities are conditional on unaudited independence and are selection-exposed; they do not override the gate. No model training or confirmation.

## Work and audit

Variance acquisition performs the same number of candidates and affected-cell terms regardless of starting prior; H and Z add one-step outcome enumeration at the last round. Work counters exclude common history acquisition/likelihood extraction, evaluator and controller overhead. Inherited prior helper also computes unused EM and MAP values; no measured latency or memory savings claim for F. Effective context representation for F is 12 marginal components rather than 32 joint weights, expanded in implementation.

Eight audit roots: 73,728 history physical parity row checks, 36,864 direct history likelihood coordinates, 256 context posterior checks, 4,608 independent target count checks, 147,456 direct target likelihood coordinates, 1,088 direct one-step reward comparisons, 1,408 same-trace oracle bounds. Independent score audit: 136 roots, 5,984 physical episodes, 156,672 history and policy-specific target query records, 23,936 action codes, 17,952 aggregate score fields, 23,936 direct oracle bounds. Counts include repeated policy traces and shared prefixes. Replay and score audits reuse the supplied likelihood model; no independent physical noise-convolution proof or independent implementation of every policy choice. All 9 raw shards replayed in connector V8 and matched remote Git blob IDs; aggregate/pilot and score checks repeated. Manifest locks all archived source and receipts. Standalone Node, independent host and hosted CI not run. No GPU spend, protected data or learned model.

Replay: node verify.cjs; node verify.cjs --replay; python preflight.py --pilot pilot.json --strict --out /tmp/sw18_preflight.json (exit 2); cmp /tmp/sw18_preflight.json PREFLIGHT.json.

## Next decision

Prior-conditioned acquisition is a useful structural effect. Exact hierarchical inference and factorized filtering already achieve almost the same reward, so a recurrent adapter on the known static law lacks demonstrated reward headroom. Register SW-ROTATE-19 with hidden regime drift and episodic context switches, including exact HMM/BOCPD or finite transition model and fixed forgetting baselines, a frozen active query policy, and matched history shams. First use paired integrated conditional reward and an aggregate-null coverage contract justified prospectively; avoid weakening the present max-root gate retrospectively. Quantify adaptation delay after changes and attainable headroom over the strongest feasible analytical baseline. A compute-amortization study needs a separate predeclared regret bound, actual operation/latency measurements and fresh fit/readout split.
