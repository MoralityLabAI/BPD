# SW-ROTATE-15 independent exact planning audit

**FINITE_DOMAIN_ONLY; REDESIGN_OR_PILOT_ONLY for learning.** This is a sidecar to the concurrent SW-15 rollout, based on frozen parent 14e2a405acd9d52f9145f5ef12657140328d0da4. Source/protocol frozen at 92e64d4a28b4d491369e982d4a35f1af1c86136d, initial receipt 276bb369e6cdde13679ba84fc0ffb9f61e892c09. No changes to the main SW-15 branch.

## Method

An unnormalized posterior p over signed cells carries the probability of the count history. For cell c define m_c(p) as the sum of absolute signed coordinate masses, and M(p)=max_c m_c(p). A terminal normalized state's expected reward is .5+theta*M(p)/4. For a query q and count k, p' = p times the conditional likelihood vector for k. The homogeneous Bellman recursion W_0(p)=M(p), W_h(p)=max_q sum_k W_(h-1)(p') gives prior expected reward .5+theta*W_h(prior)/4. Exact finite count enumeration uses float64. No Monte Carlo, branch probability truncation or fitted policy. One-step computation uses sparse affected-cell updates and the largest unaffected cell mass.

The supplied likelihoods and reward are invariant under independent group permutations, core/cell permutations within a group, and swapping the two support sides within any cell (with associated signs). The bridge sign product remains invariant. History fixes each previously queried group and support cell and the observed side labels. Thus all untouched groups are interchangeable; in each retained group all untouched cells and their two sides are interchangeable. A representative per orbit suffices by induction on the Bellman horizon. This is symmetry of the restricted observation law; physical core permutations need not induce arbitrary bit permutations. Greedy policies use the smallest query ID in each orbit and lexicographic tolerance; R applies 1e-12 to normalized signed mass rather than the scaled reward, a minor tolerance difference from the parent runner. No claimed equivalence to the parent's full rollout trajectories.

## Three-query expected rewards (percent)

| Groups x cores | Noise | Optimal | V | R | Optimal minus V (pp) |
|---|---:|---:|---:|---:|---:|
| 2x2 | 0.0000% | 76.9254 | 73.4342 | 71.8386 | 3.4911 |
| 2x2 | 6.2500% | 68.9992 | 66.0983 | 65.3940 | 2.9009 |
| 2x2 | 12.5000% | 60.2531 | 54.3524 | 58.3965 | 5.9006 |
| 4x8 | 0.0000% | 53.3657 | 51.9240 | 52.7298 | 1.4416 |
| 4x8 | 6.2500% | 52.3749 | 50.6413 | 51.9243 | 1.7337 |
| 4x8 | 12.5000% | 51.2816 | 50.0355 | 51.0496 | 1.2461 |
| 8x12 | 0.0000% | 51.1219 | 50.4296 | 50.9099 | 0.6923 |
| 8x12 | 6.2500% | 50.7916 | 50.0989 | 50.6414 | 0.6927 |
| 8x12 | 12.5000% | 50.4272 | 50.0014 | 50.3499 | 0.4258 |

Across all nine prior/roster combinations, support first is optimal for horizons 1 and 2; bridge first for horizon 3. Tiny horizon 4 also selects bridge first at every noise value. Maximum optimal-minus-V gap across all evaluated horizons is 6.5208 pp; large-roster horizon-three gap is at most 0.6927 pp. Thus the short-horizon exact oracle offers limited reward headroom at large size. Tiny horizon 4, noise 1/8: optimal 63.2620%, V 58.2740%, R 60.5405%. All large-roster horizon-three initial V queries are optimal with optimal continuation; the residual gap arises later. The exact audit does not bound 16-query policy regret.

For the large horizon-three optimum, the runner visits 2,924 noninitial planning nodes and evaluates 19,822 representative actions rather than 584,800 candidate visits if all 200 actions were visited on those same nodes (29.50x local action-count compression). This is not a measured end-to-end speedup or a count of the full unreduced tree; it excludes the two root actions. All horizons, first-action values, and deterministic counters are recorded in result.json.

## Verification and gate

6,672 optimized-versus-direct one-step reward checks, 6,672 orbit reward and 6,672 orbit variance checks, 30 uncompressed tiny horizon-two first-action checks. Optimal value monotonicity, oracle ceiling and greedy lower-bound assertions passed for all 30 roster/noise/horizon rows. Frozen source was fetched from GitHub and executed twice in the connector V8 environment; full JSON replay byte-identical. SHA-256 manifest generated using ASCII-only SHA-256 with known-answer test (abc). Standalone Node, independent host and hosted CI have not run. No GPU spend, data access, or protected cohort.

Unit: exact finite prior and count-history tree, zero sampled independent development units, no sampled cases, no physical intervention on a model. Primary descriptive quantity: optimal-minus-V expected reward at large horizon 3, query dose 3 x 16 physical samples, all noise settings. Nine roster/noise combinations, 30 horizon rows; deterministic numerical checks rather than inference tests. Science floor inherited 8 pp; no empirical sham or confidence interval/power because there is no sampled root contrast. Upstream EvalMath skill read; root-effect preflight is inapplicable to this exact-domain sidecar and no new empirical preflight or confirmation is claimed. Readout is fully exposed. Preserve SW-15's own registered empirical gates and shams. No model fitting authorized by this result.

## Next decision

Use the orbit-reduced exact tail for the final 1-3 real queries in a separate registered analytical controller. Compare against V, R and the frozen SW-15 rollout with equal physical samples, include matched work counters and fresh dev/calibration seeds, run upstream EvalMath strict preflight on independent effects and shams. Before training, require meaningful gain above the calibrated floor or a separate compute-amortization objective with matched reward. Do not infer recurrence necessity from finite-horizon planning.

Replay on Node: `node audit.cjs > replay.json && cmp replay.json result.json && sha256sum -c SHA256SUMS`. The same environment generated and replayed both V8 receipts; the command is supplied for independent reproduction.
