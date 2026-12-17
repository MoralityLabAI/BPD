# SW-ROTATE-16 | Exact-tail acquisition

**REDESIGN_OR_PILOT_ONLY.** Parent SW-15 d14d226470d561026ba6447a18a8531821c518fc and independent symmetry audit db8405af94222e0cd416d195c7b8543a6186f492. Registration and runner frozen at 97ffa7eeee43060d8a8025435e5ba6787fbcf98d. Separate branch from any concurrent SW-16 work. CPU-only synthetic development, no neural fits or protected cohorts.

## Realized clean reward

| Policy | tiny dev (%) | small dev (%) | tiny cal (%) | small cal (%) |
|---|---:|---:|---:|---:|
| V | 76.9531 | 72.2656 | 83.3984 | 74.0234 |
| T1 | 78.1250 | 72.8516 | 83.9844 | 74.0234 |
| T2 | 78.1250 | 72.8516 | 83.9844 | 73.4375 |
| T3 | 76.9531 | n/a | 82.2266 | n/a |
| R | 72.8516 | 65.2344 | 74.6094 | 61.1328 |
| L | 79.8828 | n/a | 78.7109 | n/a |
| S1 | 77.5391 | 71.0938 | 83.3984 | 75.1953 |
| S2 | 76.9531 | 72.8516 | 82.8125 | 72.8516 |

Tiny 12 bits, 8 real queries of 16 fresh samples; small 26 bits, 16 queries. 64 dev and 64 calibration roots per size. All arms share physical batches per root; only acquired counts are exposed. V is variance greedy; T1/T2/T3 switch at final one/two/three queries to exact Bellman planning, R immediate reward throughout, L short Monte Carlo planning as in SW-15 with 8 rounds and eight scenarios (tiny only), S1/S2 randomized final-query tie-order T1. Exact signed recovery is separately in summary.json. No large 48-bit arm and no full-horizon optimum.

| Registered contrast | Mean pp | wins/ties/losses |
|---|---:|---:|
| tiny T3-T1 | -1.1719 | 2/58/4 |
| tiny T3-V | 0.0000 | 4/56/4 |
| tiny T3-T2 | -1.1719 | 1/60/3 |
| tiny T3-L | -2.9297 | 3/53/8 |
| tiny T1-V | 1.1719 | 2/62/0 |
| small T2-T1 | 0.0000 | 1/62/1 |
| small T2-V | 0.5859 | 2/61/1 |
| small T1-V | 0.5859 | 2/61/1 |

Primary tiny T3-T1 -1.171875 pp, calibration -1.7578125 pp. Small T2-T1 0 pp, calibration -0.5859375 pp. These are sampled development effects, not evidence of policy equivalence.

## Conditional expected terminal reward

At identical reachable V prefix posteriors (five real queries tiny, fourteen small), enumerate all possible future counts. The normalized optimal tail expectation uses exact finite Bellman recursion and query-orbit symmetry, no Monte Carlo pruning. V and T1 continuations integrated over the same likelihood tree. A tiny numeric tolerance can choose a nearly tied action in actual traces; oracle values use exact float64 max. L first-action regret evaluates its sampled first query under optimal continuation, not the full L policy regret. All strata are recorded in summary.json.

| Cohort | Optimal % | V % | T1 % | Optimal-T1 pp | V first regret pp | L first regret pp |
|---|---:|---:|---:|---:|---:|---:|
| dev tiny | 80.2507 | 79.8411 | 80.0378 | 0.2129 | 0.0837 | 0.1753 |
| dev small | 74.3279 | 74.0030 | 74.2219 | 0.1059 | 0.1059 | n/a |
| cal tiny | 79.1637 | 78.5303 | 78.8857 | 0.2781 | 0.1399 | 0.2977 |
| cal small | 72.7979 | 72.5895 | 72.7448 | 0.0531 | 0.0531 | n/a |

Tiny dev expected gain T3-T1 0.2128684 pp, calibration 0.27807599 pp. Small dev 0.1059499 pp, calibration 0.0530825 pp. This is oracle headroom conditional on shared prefix, not headroom for planning the earlier acquisition rounds. It explains why finite realized effects fluctuate. At 12.5% noise tiny dev optimal-T1 0.3392193 pp; all conditional strata descriptive, no extra independent units. Mean first-action regret of L on matched tiny dev posteriors 0.175304 pp versus V 0.083681 pp; both have tiny regret, and this does not identify the mechanism behind SW-15's 48-bit rollout loss.

## Work

Tiny dev T1 77.02 candidate visits, 237.27 affected-cell terms, 128 posterior entry multiplications; T3 105603.83 visits, 2252259.31 affected-cell terms, 223937.25 posterior entry multiplications (real and hypothetical). L 2488.75 visits, 358.875 simulated outcomes. Small T1 1036 visits, T2 5598.31. Counters cover policy selection, not separate diagnostic evaluation; per-query costs differ. Precomputation, orbit set construction, allocations, normalization and terminal scoring are not fully charged. No end-to-end wall-clock/FLOP/energy comparison. Same real query count.

## Gate

Independent unit procedural active-sampling family; independence unaudited. 128 development and 128 separate calibration, plus 8 audit roots; primary n64; 1856 scored terminal arm outcomes and 20992 real query records across all cohorts, not independent units. Eight registered primary/secondary contrasts executed. The algorithmic intervention changes the acquisition controller at the same physical evidence dose. Two final-query tie-order shams per primary family, not a physical neural causal sham. Science floor 8 pp, target 15 pp, grid 1/16 conservative (actual reward increments 3/16). Development maximum sham 37.5 pp, separate calibration maximum 75 pp, rank-64 maximum floor nominal 95/95 conditional on independence. Strong tie sensitivity invalidates a neural mechanism advancement claim. Exposed readout. Exact upstream EvalMath source and pilot reconstructed locally, git blob verified (0ff062f76f5534d9f18425f986ae3e750397f50c and 6ae1ddf575c11ad1e409d057aaae167053ff54d8), Python 3.13.5 strict exit 2. Output blob d74fdfd4037376d4d64e468a96f06fcd7bc058a5. Resolution estimate 80.1459921 pp at hypothetical n64, required roots undefined because target below floor. No confirmation or training.

## Verification and limitations

Numerical audit: 512 direct physical counts, 1024 posterior coordinates from direct likelihood products, 5120 direct one-step and 5120 orbit reward checks, 8 full unrestricted two-step comparisons at reached posteriors. Exact finite computations are float64, not formal certificates. Generated clean parity constraints checked for every physical row. No independent bit-flip convolution audit. All 17 raw shard files regenerated and matched remote Git blob IDs in connector V8; all summary and pilot fields recomputed. Separate terminal reward/trace audit checked 1856 terminal outcomes and 20992 query records. All source/receipts and verifier SHA-256 locked. One attempt fetching all receipt shards individually exceeded connector call limit; replaced by regeneration and Git object comparison. Standalone Node replay, cross-host replay, hosted CI not yet executed/verified. No wall-clock or model causal claim.

Replay from this directory: node verify.cjs (manifest/aggregates); node verify.cjs --replay (all shards, CPU-intensive); python preflight.py --pilot pilot.json --out /tmp/sw16_preflight.json --strict (expected exit 2); cmp /tmp/sw16_preflight.json PREFLIGHT.json.

## Next decision

Pause exact-tail neural distillation on this roster. The large controller cost is spent recovering a tiny expected improvement. If studying amortization, compare a selective exact-tail trigger or a compact analytical controller on fresh roots using a compute-vs-conditional-reward objective (predeclare an acceptable regret margin). For a reward-advancement study, change the environment to shared but unknown structured priors across tasks, hidden reliability or latent context, benchmark a conjugate/empirical Bayes or bounded analytic policy first, and use integrated expected reward to reduce label sampling noise. No claim that any of these designs will clear a new gate.
