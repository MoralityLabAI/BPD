# SW-ROTATE-19 | Dynamic specialization under hidden regime drift

**REDESIGN_OR_PILOT_ONLY.** Parent SW-18 da666455beffce29b9b0f12e7b708fbc8db883a2; registration and runner frozen at 7b6a4d5ab295259bc56152879f7ef71d89a7f43c; lossless archive protocol frozen before generation at abf480f3cf3c2e114eeb42f8c620e939374bc5da. CPU development-only synthetic parity benchmark.

24 episodes per family, first 8 burn-in. 8 parity queries per episode and 16 fresh physical samples per query. Hidden context persists with public hazard rho=1/8 or 1/4 (uniform redraw can return same context), lambda=.80. Episode codes redrawn; all main controllers share physical samples, shams resample physical tapes conditional on identical hidden paths and episode codes. Every controller gets 192 queries per family. No hidden context exposed except privileged O and evaluator. Context state updated online from each controller's own observations. Conditional expected terminal reward integrates latent signed code given true context and that arm's trace. This evaluator is not a common-posterior bound between different acquisitions.

## Outcomes

| Controller | Dev reward % | Cal reward % | Dev pre-episode context MAP % | Dev switches detected | Mean capped delay |
|---|---:|---:|---:|---:|---:|
| H | 67.9972 | 67.2027 | 44.7266 | 76/190 | 2.4316 |
| F | 67.0759 | 67.8781 | 39.8438 | 76/190 | 2.5684 |
| D85 | 66.2298 | 66.3201 | 37.8906 | 61/190 | 2.6684 |
| D50 | 66.7835 | 66.4572 | 39.2578 | 75/190 | 2.4842 |
| W4 | 67.0119 | 65.5676 | 40.5273 | 60/190 | 2.6316 |
| C | 65.8770 | 64.2302 | 34.3750 | 80/190 | 2.3842 |
| S | 63.8590 | 64.3085 | 28.1250 | 37/190 | 3.1474 |
| U | 59.6137 | 58.9110 | 3.0273 | 7/190 | 3.6895 |
| O | 80.7376 | 80.1343 | 100.0000 | 190/190 | 0.0000 |
| H1 | 67.2797 | 66.4942 | 41.8945 | 70/190 | 2.5053 |
| H2 | 66.7586 | 66.9862 | 39.4531 | 72/190 | 2.5947 |

H exact HMM under known transition law, F projected factorized HMM, D85/D50 power forgetting, W4 sliding window, C likelihood-ratio reset, S static memory, U uniform reset, O known context, H1/H2 matched resampling. Exact filter is exact conditional on its acquired data, not globally optimal policy. Primary H-D85 1.7674 pp dev and 0.8826 pp cal. H-U 8.3835 pp dev, H-S 4.1382 pp. H-F reverses sign in calibration. Known-context acquisition remains 12.7404 pp ahead of H in development and 12.9316 pp in calibration, a privileged achievable comparator rather than a global optimum.

| Registered contrast | Dev mean pp | Cal mean pp | Dev wins/ties/losses |
|---|---:|---:|---:|
| H-D85 | 1.7674 | 0.8826 | 35/0/29 |
| H-D50 | 1.2137 | 0.7455 | 36/0/28 |
| H-W4 | 0.9853 | 1.6351 | 39/0/25 |
| H-C | 2.1203 | 2.9725 | 41/0/23 |
| H-S | 4.1382 | 2.8941 | 46/0/18 |
| H-F | 0.9213 | -0.6754 | 34/1/29 |
| H-U | 8.3835 | 8.2917 | 55/0/9 |
| H-O | -12.7404 | -12.9316 | 3/0/61 |

H detects the true context MAP before the next switch or sequence end in 76/190 scored development events (82/177 calibration); D85 61/190 (59/177); S 37/190 (28/177). Mean delay caps undetected events at observed regime duration; no independent survival analysis or inference on uncensored events. The C reset rule achieves 80/190 detections, with lower mean reward. At offsets 0/1/2/3 after a switch H dev reward is 56.7562/63.7505/68.0087/69.5701%, counts 190/160/124/103; changing composition and survival mean this is a descriptive recovery curve. All per-arm values, noise/hazard strata, realized rewards, and delay events retained. No winner selection after scoring.

## Gate

Unit: procedural dynamic-context family. 64 development, 64 independent calibration in design, 8 audit, 16 scored episodes per family; 8 planned and executed comparisons. Generator independence unaudited, exposed development readout, no sealed confirmation. Two same-context/same-code fresh-tape shams per family. These controls match physical observation dose and hidden path; they do not constitute native-model perturbations. Separate cal max sham 20.9076882 pp, dev max 24.6857744 pp, effective max-rank floor 24.6857744 pp. Rank-64 95/95 tolerance conditional on independence. Science floor 8 pp, target 15 pp, resolution .000001, root effects rounded to 1e-9. Primary gain 1.7674 pp, below science and sham floors. Approximate resolvable effect at hypothetical n64 27.6465 pp; required roots undefined because target below floor. Upstream EvalMath source git blob 0ff062f76f5534d9f18425f986ae3e750397f50c and pilot SHA256 35dbf7d0f6a8f796d8a4e9dd74742b2a1a76b6b102f5742d9605ff8f114fd4ad reconstructed byte-identically in local Python 3.13.5; strict exit 2 and output SHA256 1b52ccf103da4343f5dd8cbe29957ae7ef19c59abb8ce03b84fa3451d3560135 verified. No training or confirmation.

## Audit and replay

All 17 positional raw shards losslessly decoded and re-encoded, SHA256 hashed from remote bytes. Full deterministic regeneration matched 3/17 shards (dev_0, cal_0, audit), representing 24 roots. Remaining 14 full regenerations unverified: combined all-root replay/aggregation timed out, so switched to cohort-sized independent archived-score audits. All 136 roots covered by independent score reconstruction, 3,264 episodes, 287,232 policy-specific query records, 35,904 actions and oracle bounds, 16,456 aggregate score fields, 313,344 reconstructed HMM coordinates (recorded pre/post true mass and MAP verified), 4,202 policy-specific delay records. Eight audit roots: 8,397 distinct direct physical counts, 270,336 likelihood coordinates, 67,584 context evidence terms, 24,576 dense transition comparisons, 2,112 oracle bounds. Counts include repeated policies/episodes. Independent scoring shares the physical likelihood model, does not independently implement every action-selection controller. Work counters omit shared implementation overhead and no measured latency or memory savings. Standalone Node replay, independent-host reproduction and hosted CI not yet run. No protected roots or neural weights.

Run node verify.cjs for hashes and aggregate/score reconstruction; node verify.cjs --replay for full regeneration (CPU intensive); python preflight.py --pilot pilot.json --strict --out /tmp/sw19_preflight.json (exit 2); cmp /tmp/sw19_preflight.json PREFLIGHT.json. The wrapper is supplied for reproduction; its standalone execution remains unverified.

## Next decision

SW-ROTATE-20 should isolate information acquisition after a suspected change. Use known-law HMM memory as a common baseline and compare variance queries with context-change information gain, mixture-aware one-step reward and bounded lookahead. Track detection and reward jointly. The 12.74 pp privileged gap motivates better exploration after changes; it does not establish attainable neural improvement. Consider a prospectively justified aggregate-null contract separately, preserving the current failed max-root gate. Do not train a recurrent adapter merely to reproduce cheap exact filtering. Require useful same-information headroom over the strongest analytical acquisition or a separately registered compute objective.
