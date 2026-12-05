# TRN-03 semantic transport results

[CI run 47522416329](https://github.com/MoralityLabAI/BPD/actions/runs/47522416329), source 3c0be903918cb3d1a63c3424e6c8a55088a4bd10, artifact 15933253987. [Machine-readable results](SEMANTIC_RESULTS.json). All four source-commit workflows succeeded. One CPU-trained, 16-dimensional shared-attention model, 2,434 parameters after wrapping, 600 AdamW updates on 128 training contexts. Eight SVD-initialized TiedComponentLinear factors preserve the trained query weight via the residual. This is not a behavioral BPD training result, a language model result or an Inkling lens result.

## Competence and finite transport

Clean relation accuracy: teacher training 512/512, discovery 32/32, calibration 16/16, fresh evaluation 32/32. Both directions of the opposite-parity donor pairing are correct. The clean SAE and raw-state probes each score 16/16 on calibration. SAE normalized reconstruction MSE .005414, 56.25% of features inactive on calibration. Sign agreement of SAE-decoded and native head effects is 65.625% in each discovery arm. Root-balanced selector, nine rank-one candidates, no evaluation-based tuning. Discovery source dose .05; recipient residual dose .10. All 96 source panels and 32 donor panels eligible. 1,424 native trace/selection forwards, excluding teacher optimization and competence checks.

## Native donor intervention, fresh development contexts

16 independent generator contexts nested in one checkpoint, two opposite donor directions per context. All rank-one projections and full-donor reference share actual L2 .10. Zero sham verifies engineering parity. Primary contrast is joint-component minus equally supervised joint-random-source. Positive entries shift probability toward the donor relation, which is opposite the recipient's correct answer. This is counterfactual control, not a gain in clean task accuracy.

| Arm | Donor probability gain (pp) | Correct-to-donor flips |
|---|---:|---:|
| SAE probe | +0.044176 | 0/32 |
| Joint component | +0.037717 | 0/32 |
| Joint random source | +0.037045 | 0/32 |
| Random-source response energy | +0.029233 | 0/32 |
| Native component cross-moment | +0.026784 | 0/32 |
| Raw probe | +0.025601 | 0/32 |
| Full donor reference | +0.012898 | 0/32 |
| Zero sham | 0 | 0/32 |
| Component response energy | -0.010070 | 0/32 |
| Random residual 1 | -0.025812 | 0/32 |
| Random residual 0 | -0.031026 | 0/32 |

Primary difference +0.00067245 pp; eight positive and eight negative context-root contrasts. The SAE probe descriptively leads. The joint component direction does not resolve a meaningful improvement over the strong random-source semantic comparator. EvalMath returns REDESIGN_OR_PILOT_ONLY: effect below the 5 pp scientific floor, sham 95/95 envelope unavailable at 16 roots, no sealed confirmation cohort. The illustrative 64-world power estimate is not approval.

## Posthoc scale and geometry audit

The absolute cosine between joint-component and joint-random-source directions is .983367. The two methods yield nearly aligned axes under this fixture. The delivered .10 dose is 1.37–3.05% of recipient residual norm (mean 2.05%), compared with a mean 9.43 L2 donor displacement. Clean recipient logit margin averages 3.1823; joint-component edits improve donor logit margin by .009806, joint-random-source .009639, SAE-only .011488. All figures are exposed-data diagnostics. They cannot justify retrospective dose tuning or extrapolating to a flip threshold.

## Independent archive replay

Archive digest ce08405b938e90a3a6c1bea6e93d49f3f868563b89bd856b5adb7fbea4758d02, 149 members. Offline arithmetic audit verified 8,847 checks with zero mismatches, including 143 member hashes, source panel deltas and all 384 derived rows, 352 target edit/sham arms, projection supports, split identity, root means, exact flips and the preflight input. Max delivered-vector error 2.74108e-7 at the residual site; min/max delivered active dose .0999998204/.1000001076. No native forward rerun or factor refit in this independent replay. The original CI artifact retains all raw traces and the checkpoint.

## Next design

Calibrate a prespecified radius-normalized dose ladder and donor-logit margin on new development roots; charge dose-selection exposure, require full-state restoration, and test a frozen dose/selector on fresh roots. Include raw/SAE directions, same-semantic-supervision random-source transport, and exact factor identity. Add a harder belief/planning grammar where the two relation clues affect the optimal action, before attempting more than a pilot. Pretrained Inky must demonstrate source/target parity, clean competence, actual delivered dose, and native task effects. Competition readout remains a separate comparison of frozen same-activation candidates against the ordinary coda/logit blend. No old protected cohort opened; no new contest entry.
