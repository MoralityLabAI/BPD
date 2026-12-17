# SW-ROTATE-20 | Active change detection with context information gain

**REDESIGN_OR_PILOT_ONLY.** Parent SW-19 adeaf303cf5fa084f6d7e4151e2ea193b0c136bc. Source and protocol frozen before data at e079b373b15cb695ac95bfc28aa5362c6dbfc9e6. All 17 raw shards archived at 401b6e31922b2db9d96c0855c5158defd6eed3ae. CPU synthetic development only; no model fits or sealed confirmation.

## Experiment

Same 26-bit parity law and 32 possible hidden contexts as SW-19, 24 episodes per family, first 8 burn-in; public redraw probability 1/8 or 1/4, lambda=.80, public physical noise. Eight real queries per episode, 16 fresh samples per query. Each controller receives 192 queries across a family. All unprivileged arms use the same exact HMM transition and context/code likelihood model, with their own acquired evidence. Main arms share physical batches; H1/H2 resample physical tapes at the same context/code path. The prior and signed-code posterior are updated from actual counts. The context information objective is I(Z;Y | trace), computed over all 17 possible count outcomes with exact conditional binomial mixtures. The early two-query shortlist is four bridges plus the top two supports by each of variance and expected immediate terminal reward; the union has at most eight candidates. M adds 4 times immediate expected reward improvement in nats-equivalent units. The fixed shortlist, two exploration rounds and coefficient were registered before generation. H/I/M/G use exact expected immediate reward at the last query; V uses variance throughout, R uses immediate reward throughout, O knows context and uses variance. No multi-step acquisition optimization or learned adapter. All readouts maximize expected clean signed reward under their own posterior. Conditional scoring integrates the target code under true-context likelihood and each arm's own trace; this is not a common-posterior upper bound across different acquisition policies. O is a privileged achievable reference, not the global optimum.

## Results

| Arm | Dev expected reward % | Cal expected reward % | Dev exact signed code % | Switches detected dev | Mean capped delay dev |
|---|---:|---:|---:|---:|---:|
| V | 66.8180 | 69.0510 | 45.0195 | 81/178 | 2.7022 |
| H | 66.6603 | 69.0990 | 45.2148 | 64/178 | 2.9551 |
| I | 66.5153 | 68.3700 | 44.6289 | 70/178 | 2.9213 |
| M | 65.9061 | 68.7855 | 42.4805 | 66/178 | 2.9382 |
| G | 66.1121 | 69.6034 | 42.9688 | 61/178 | 3.0506 |
| R | 63.2259 | 63.8008 | 35.3516 | 55/178 | 3.1461 |
| O | 80.3985 | 80.9198 | 81.7383 | 178/178 | 0.0000 |
| H1 | 67.6078 | 69.3657 | 47.5586 | 70/178 | 2.8764 |
| H2 | 66.8763 | 68.6719 | 45.4102 | 66/178 | 2.8371 |

| Registered contrast | Dev mean pp | Cal mean pp | Dev wins/ties/losses |
|---|---:|---:|---:|
| M-H | -0.7542 | -0.3135 | 29/1/34 |
| M-V | -0.9119 | -0.2655 | 27/0/37 |
| M-I | -0.6092 | 0.4154 | 29/0/35 |
| M-R | 2.6802 | 4.9846 | 44/0/20 |
| M-G | -0.2060 | -0.8179 | 31/0/33 |
| M-O | -14.4924 | -12.1344 | 3/0/61 |
| H-V | -0.1577 | 0.0480 | 33/1/30 |
| I-H | -0.1450 | -0.7289 | 36/0/28 |

Primary M-H -0.7542 pp dev, -0.3135 pp cal. Early pure information I-H -0.1450 pp dev, -0.7289 pp cal. Final exact query H-V -0.1577 pp dev, +0.0480 pp cal. M-R is positive, but variance remains a stronger baseline. The 14.49 pp O-M development gap reflects privileged knowledge and cannot be interpreted as attainable headroom for a learner. V pre-episode MAP accuracy 42.68%, M 38.38%; V detects 81/178 scored switches vs I 70/178 and M 66/178. Censor undetected episodes at next actual switch or sequence end; the mean capped delay is not an uncensored mean or survival estimate. Offset reward curves and hazard/noise strata are descriptive with within-family dependence and changing regime survival. M averages 6,748.47 context-conditioned count-outcome terms plus 3,678.89 other outcome terms per episode, versus H zero context-conditioned terms and 1,156 other outcome terms. Counters omit implementation overhead and are not measured latency/FLOPs. No measured compute-amortization claim.

## Gate

Independent unit dynamic-context procedural family, 64 dev, 64 calibration, 8 audit families, 16 scored episodes per family. Eight planned comparisons all executed; no sealed readout or audited generator independence. Two matched H physical-tape resampling shams per root preserve the context/code path and dose; the shams are repeatability controls, not a native-model causal intervention. Science floor 8 pp, target 15 pp, measurement resolution 0.000001 probability units. Development maximum absolute sham 22.1748639 pp; separate calibration maximum 20.3237933 pp (rounded 1e-9 probability units). Effective variation floor 22.1748639 pp; rank-64 upper order statistic nominal 95/95 conditional on independence. Primary is negative, below floor; target also below floor. Approximate resolvable effect 25.01498026 pp at hypothetical n64; required n undefined. Exact upstream EvalMath preflight locally executed in Python 3.13.5: source SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494, pilot SHA-256 75c0010947eafdfb0477de26e00e27e273a28baa01f3abd619926840d4d271c4, strict exit 2, output SHA-256 f43e3143626cad7e312cbeb1299a2d4533cff891ed77d0ea4119dec4a4f2b651. The local input bytes matched fetched remote hashes. No training or confirmation.

## Verification

All 136 roots independently score-audited using direct likelihood products, enumerated signed terminal action oracle, HMM pre/post context mass/MAP, and physical count reconstruction on audit roots. 3,264 episodes, 235,008 policy-specific query records, 29,376 action scores and oracle bounds, 58,752 HMM mass checks. Eight audit roots: 8,662 distinct physical count checks, 221,184 signed likelihood checks, 55,296 context evidence terms, 49,152 dense transition comparisons, 98 direct dense-joint MI comparisons, 544 direct one-step reward comparisons. All passed. Audit independence means a separate calculation under the supplied likelihood model; it does not certify all acquisition choices or physical noise convolution. All 17 raw files fetched and losslessly decoded/re-encoded, SHA-256 hashed. Complete source regeneration matched dev_0, cal_0 and audit (24 roots); full regeneration of remaining 14 shards unverified. One whole-cohort audit timed out; split into four half-cohort analysis receipts plus audit receipt. The merge uses root sufficient statistics and per-episode offset rows in original order; delay summaries derived by the registered runner. Hosted CI, standalone Node replay and independent-host reproduction remain unverified. All cohorts are exposed development/calibration, no protected data. See verify.cjs, SHA256SUMS and reproducible receipts.

## Next decision

Stop pursuing an unconditional two-query information bonus under the known uniform-redraw regime. The context gap motivates a different task: structured recurring regimes with an unknown transition law, learned online from unlabeled physical observations. Compare known-law oracle, exact small transition-model bank, posterior-weighted Dirichlet transition learning, and fixed uniform-redraw HMM under matched budgets. Register a causal contrast on predictive acquisition after recurrent transitions, including matched shams and posterior action-regret diagnostics. Neural distillation only after a meaningful reward gap over the strongest feasible analytical method or a separate compute-amortization contract with measured resource savings and bounded regret. No post-hoc alteration of this gate.
