# PF-BPD-01 Stage 1 development results

The native parity gate passed. The registered development comparison finished on all 128 Sudoku roots at ranks 4, 8, and 16. Rank-4 backward credit solved 123/128 boards and shuffled site credit solved 121/128, a paired gain of **1.56 percentage points** (95% root bootstrap interval 0 to 3.91 points, exact McNemar p = 0.50). Both discordant outcomes favored credit. The observed gain was below the registered 5-point minimum. Strict EvalMath returned **REDESIGN_OR_PILOT_ONLY**. No confirmation roots were generated, and all sealed splits were preserved.

## Why native Stage 1 failed

PyTorch 2.15 supplied the fused CPU flash-attention forward operation and its VJP, but no JVP. The earlier implementation switched to math attention for differentiation. That changed the primal model and broke the frozen parity ceilings on a fresh validation input. The replacement preserves the fused native primal and computes the analytical attention tangent separately. The native VJP is unchanged. All three fresh engineering seeds passed the separately committed recovery freeze with exact states and logits. Across these seeds, the largest relative finite-difference error at the two required step sizes was 0.00428, and the largest normalized adjoint discrepancy was 8.42e-10.

The first assigned rank-4 run failed its dose check. The float32 reduction reported 2.000102 for the delivered norm, while a float64 remeasurement gave 2.000019. Subsequent arms used float64 norm reductions for normalization and certification, with model operations and edits in float32. That original failure remains in the assigned denominator. The two rank-16 timeouts also remain assigned failures.

## Registered comparisons

Counts are exact boards solved out of 128 assigned at each rank. Failed shared bundles and their unavailable extra-depth controls contribute zero success in the intention-to-treat analysis. All 32 secondary credit contrasts had Holm-adjusted p = 1.00.

| Arm | Rank 4 | Rank 8 | Rank 16 |
| --- | ---: | ---: | ---: |
| Backward local credit | 123 | 124 | 122 |
| Shuffled site credit | 121 | 123 | 121 |
| Entropy | 122 | 124 | 122 |
| Displacement | 123 | 124 | 122 |
| Diagonal uncertainty | 121 | 123 | 121 |
| Covariance sketch | 122 | 123 | 121 |
| Random site | 122 | 124 | 121 |
| Sign reversed | 121 | 122 | 119 |
| Shuffled direction | 121 | 122 | 121 |
| Random direction | 120 | 124 | 121 |
| Zero edit | 121 | 122 | 120 |
| Fixed depth | 121 | 122 | 120 |
| Compute-matched extra depth | 127 | 128 | 126 |

At rank 4 the backward-directed edit increased the mean top-two margin by 0.574 logits on certified runs, compared with a linearized prediction of 1.029 logits. It recovered a mean of 0.299 cells and corrupted 0.039 cells per certified board. Compared with either the fixed-depth baseline or shuffled-credit intervention, it repaired two exact boards. The compute-matched extra-depth arm solved four boards that credit missed, with no discordance in the reverse direction. Its mean depth was 15.92 at rank 4 and its mean measured cost was 0.278 seconds below the matched budget. These are development outcomes under the registered dose and depth. The paired results provide limited evidence for reliable causal repair through selecting a state-edit site.

## Sensitivity and wrong boards

The tests measure the effect of state perturbations under a specified signed-Hadamard sketch. At rank 4, mean covariance trace rose from 1.00 at site 1 to 3.03 at site 2, with 0.108 mean trace discarded by truncation. Mean delayed local score sensitivity at site 1 was 5.88, compared with 4.60e-6 for its current readout. Site 2 showed 0.00122 delayed and 4.98e-6 current sensitivity. The site-1 delayed mean is sensitive to high-gradient roots. The credit selector had mean signed two-site agreement of 0.921 with the observed score-change ranking on certified rank-4 roots (95% root bootstrap 0.858 to 0.984).

**Zero stable wrong boards with low sensitivity were observed** at any rank. In fact, none of the measured wrong depth-3 boards repeated the same wrong board at depth 2. The later-depth persistence check therefore had no eligible cases. This is a finite-depth observation about this population, with limited headroom from the strong baseline. It says nothing about asymptotic attractors. The rank-4 development AUROC for detecting a wrong board was 0.986 for sensitivity and 1.000 for entropy on certified cases with just six wrong boards. No probability model was fitted and uncertainty calibration was unmeasured.

## Resources, power, and receipts

Workers used four CPU threads, the frozen FP32 checkpoint, and verified Windows 6 GiB process and job caps. The 25-second wall deadline covered the whole shared root/rank comparison bundle. The extra-depth control had its own 25-second deadline. The largest peak process commit among completed workers was 1.135 GiB. The longest admitted worker was 24.484 seconds. The two rank-16 timeout envelopes include process teardown just after the deadline.

| Rank | Certified shared and extra runs each | Median shared wall time | JVP directions | VJPs | Shared primal transitions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 127/128 | 14.01 s | 508 | 254 | 3,764 |
| 8 | 128/128 | 15.38 s | 1,024 | 256 | 3,756 |
| 16 | 126/128 | 18.80 s | 2,016 | 252 | 3,688 |

All delivered nonzero edits admitted to analysis matched the registered joint state L2 norm 2 within 2.77e-6, against a tolerance of 1e-4. Replays matched the full native states. The missing or failed assignments prevent full-cohort numerical certification. Resource accounting and matched extra-depth costs are in the per-root receipts and analysis.

Strict EvalMath used 127 certified independent rank-4 pairs. The observed sham maximum was 1 on two boards and 0 on the other 125. The 95%/95% upper sham quantile was 0 and the registered minimum practical effect set the 5-point floor. At the cap of 1,024 confirmation boards, the approximation gives a resolvable effect of 6.09 points. The 5-point target equals the floor and the observed development effect falls below it. The numerical certification gate also failed on the complete assigned cohort. The development evaluation is complete and no confirmation configuration was selected.

- [ANALYSIS.json](ANALYSIS.json) contains all paired results, all arm intervals, sensitivity and localization statistics, and the per-receipt SHA-256 values.
- [RAW_RECEIPTS.jsonl.gz](RAW_RECEIPTS.jsonl.gz) contains all 768 original receipt payloads. Each row includes the filename, SHA-256 and the original UTF-8 text.
- [EVALMATH_INPUT.json](EVALMATH_INPUT.json), [EVALMATH_PREFLIGHT.json](EVALMATH_PREFLIGHT.json), and [FINALIZATION_PROVENANCE.json](FINALIZATION_PROVENANCE.json) identify the matched shams, registered effect, strict decision, and pinned EvalMath revision.
