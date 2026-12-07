# SW-ROTATE-14 | Restricted spectral acquisition

**REDESIGN_OR_PILOT_ONLY.** CPU synthetic development. No confirmation or trained recurrent policy. Parent SW-ROTATE-13 at 1f934479d3e8b66fb1dc9e5fb0e9e44023ed033a. Registration 2eb33dc7949e5221c6418958638825638b19ff27; frozen runner 6d64af042ab037327e79a53abbed515d6821e924.

## Observation model

A public roster defines G endpoint pairs and K three-bit cores. The planted fourth-order parities share a core and have distinct endpoint bits. There are GK equally probable cells and 4GK signed hypotheses. The XOR bridge is the degree-two endpoint pair. Known theta=3/4; public independent physical bit-flip rate e in {0,1/16,1/8}. Expected observed parity is theta*(1-2e)^4 times the planted sign on either support and theta^2*(1-2e)^2 times the sign product on the planted bridge. Other roster queries have zero mean. Small d26 G4 K8 (68 queries); large d48 G8 K12 (200 queries).

Each round supplies one binomial count from 16 fresh physical samples; a repeated query uses new samples. Each policy sees only its own queried count and shares the underlying batches with other policies for pairing. This is an active-sampling problem with a supplied prior, not unknown-prior learning or fixed-data sparse sketching. All terminal decisions maximize posterior expected clean prediction reward: .5 + theta/4 times the signed match sum. Privileged reference .875; wrong cell .5. Reward increments 3/16; registration uses the conservative 1/16 exact grid.

## Registered development outcomes

64 fresh roots per size, 64 separate calibration roots per size. Same 16-query/256-sample ceiling at final prefix; 4/8-query prefixes retained in receipts. All 8 contrasts executed; all 8 policies retained. D fixed structured order, U uniform random queries with replacement, V exact-posterior variance of conditional mean, I exact one-step count mutual information, R exact expected terminal reward after one query, I1/I2 I with random score-tie orders, X bridge-evidence ablation during I acquisition only, genuine count retained for final decoder. All share exact posterior model.

| Policy | Small 16-query reward | Large 16-query reward | Large exact signed code |
|---|---:|---:|---:|
| D | 57.03125% | 51.171875% | 3.125% |
| U | 55.859375% | 50.5859375% | 1.5625% |
| V | 72.265625% | 60.546875% | 28.125% |
| I | 72.265625% | 60.546875% | 28.125% |
| R | 64.0625% | 55.2734375% | 14.0625% |
| I1 | 72.265625% | 61.1328125% | 29.6875% |
| I2 | 73.4375% | 62.3046875% | 32.8125% |
| X | 51.7578125% | 50.0000% | 0% |

Primary large16 R-I -5.2734375 pp (3 wins, 49 ties, 12 losses). I-V 0 pp (64 ties), I-D +9.375 pp (16 wins, 48 ties), I-U +9.9609375 pp (17 wins, 47 ties), I-X +10.546875 pp (18 wins, 46 ties). Large8 R-I -1.7578125 pp; small16 R-I -8.203125 pp; small8 R-I -3.515625 pp. Calibration I and V both 65.8203125% at large16 and 72.265625% at small16; R 54.1015625% and 57.03125%. Fixed ordering is lexicographic, not an optimized nonadaptive schedule. No formal equivalence claim.

Large16 V visits 3200 candidates and evaluates 18432 affected-hypothesis terms, with zero binomial outcome terms; I adds 54400 outcome terms; R has 331776 affected-hypothesis terms and 307200 unaffected-cell tests. These are algorithmic counters, not runtime/FLOP equality. X computes an extra null parity count when querying a bridge on the same physical batch and maintains a second posterior; its acquisition receives one replacement statistic, and its terminal readout receives the real one. Thus I-X is a targeted evidence-ablation intervention, not an equal total-operation comparison or an intervention on a learned model. I averages 10.6875 bridge queries at large16; R 2.140625; X 15.671875. Repeated bridge observations can resolve group and sign product, supporting subsequent core queries.

## Exact structural audits

8 separate audit roots, d12 G2 K2. 2048 independent count checks, 3072 posterior coordinate comparisons to direct likelihood-product replay, 80 roster Fourier moment checks across 32768 enumerated physical states, and normalization/positivity. The finite noisy law uses the analytic noise expansion; this is not an independent physical bit-flip convolution. All binomial vectors and posterior normalizations checked by the runner.

Exhaustive two-query policy tree on the tiny public roster at each noise value: 170 first-query outcome nodes and 28900 second-query leaves per noise setting. One-step reward greediness attains the horizon-two optimum at all three noise values within numerical tolerance. Prior expected reward at e=0,1/16,1/8 is respectively 0.6344602229926664, 0.6034769268869477, 0.5655290324415515 (I: 0.6062654681741938, 0.5440742257287986, 0.5091781076462079). This finite short-horizon result does not imply optimality at 16 rounds. All roots and trajectories saved. A two-step audit is exact enumeration in float64, not a formal certificate.

## Gate and reproducibility

Unit is a procedural active-sampling family, generator independence unaudited. 128 development, 128 calibration, 8 audit families; 64 primary roots; 8 registered contrasts. Within-root rounds, arms and budgets are repeated measures. Primary R-I observed -0.052734375, science floor 0.08, measurement resolution 1/16, target 0.15. Two I acquisition tie-order shams per primary root; 64 separate large calibration roots supply max absolute sham 0.375, also observed in development. 95/95 maximum-rank order-statistic floor is conditional on independence. The null varies tie ordering rather than physical evidence. The evidence ablation is separate. Strict preflight exit 2, REDESIGN_OR_PILOT_ONLY, approximate resolvable effect 0.453265750598343, required sample size undefined because target below floor. No sealed readout, confirmation or model training. Evidence class: finite structural enumeration and development-only active acquisition effects.

Pinned EvalMath preflight source blob 0ff062f76f5534d9f18425f986ae3e750397f50c and pilot blob 07741c0dc3210e337380c6ee7e9ac0783aa71483 were reconstructed byte-identically in local Python 3.13.5; strict exit 2 and output hash verified. Frozen JS runner replayed repeatedly in connector V8. All 21 initial remote blob IDs recomputed from replayed receipt/source bytes; SHA256SUMS locks the full bundle. Standalone Node replay, cross-host replay and hosted CI not yet executed/verified here.

Replay:
- node run.cjs > /tmp/sw_rotate_14_replay.json
- node verify.cjs
- python preflight.py --pilot pilot.json --out /tmp/sw_rotate_14_preflight.json --strict (expected exit 2)
- cmp /tmp/sw_rotate_14_preflight.json PREFLIGHT.json

## Next decision

SW-ROTATE-15 should target multi-step value-of-information planning under exact analytical baselines. Register horizon-aware acquisition and a strong posterior-variance policy; compare group-first versus support-first using bounded beam/planning rollouts, and use exact finite horizon in small rosters. Include a nonadaptive schedule optimized on separate development families and a robust tie-randomized comparator. Test whether a recurrent policy can amortize controller work at equal query dose only after finding a meaningful achievable advantage on fresh roots. Current R has negative primary effect and no training gate is met.
