# Paired native heads localize BPD damage without improving repair

**Clean/damaged output pairs improved component localization from 73.2% to 95.3% of the known inverse weight's squared Frobenius norm.** This did not improve the registered behavioral endpoint. Paired and task-gradient selection with WeMM/Theta both recovered **16 of 33** damaged clean decisions. The paired selector corrupted **17** surviving clean decisions versus **14** for task-gradient selection. The equal-checkpoint paired-minus-task effect was **−0.39 percentage points** of originally correct decisions retained, using all 768 cases as the combined denominator. [Protocol](GSF_LOCALIZATION_PROTOCOL.md) · [Per-root and per-arm metrics](gsf_localization_metrics.json)

## Component localization

| Selector | Lesioned components selected / 32 possible across eight roots | Mean squared inverse weight in selected components | Leading lesions | Mixed lesions |
|---|---:|---:|---:|---:|
| Task gradient | 21/32 | 73.2% | 64.3% | 82.2% |
| Matched clean/damaged output pairs | 28/32 | 95.3% | 100.0% | 90.7% |
| Clean-reference rotation A | 24/32 | 86.8% | 95.4% | 78.2% |
| Clean-reference rotation B | 26/32 | 91.3% | 90.6% | 92.0% |
| Privileged lesion support | 32/32 | 100.0% | 100.0% | 100.0% |

The paired rank-eight mask captured all four components on all four leading-spectrum lesions, and two or three components on the mixed lesions. Selection used clean/native and damaged fit logits. The inverse weights were used afterward to score localization, and the privileged control alone received the actual support for mask selection. Rotation B exceeded paired selection on the four mixed lesions. The intact-pair improvement is descriptive on this small, tiered cohort. [Independent geometry audit](gsf_localization_audit.json)

## Matched-dose behavioral repair

| Arm | Overall correct / 768 | Originally correct retained / 591 | Recovered lesion errors / 33 | Corrupted surviving clean decisions |
|---|---:|---:|---:|---:|
| Clean | 591 | 591 | 33 | 0 |
| Lesion | 591 | 558 | 0 | 0 |
| Exact inverse | 591 | 591 | 33 | 0 |
| Shared initial proposal | 576 | 546 | 3 | 15 |
| WeMM/Theta, task mask | 589 | 560 | 16 | 14 |
| WeMM/Theta, paired mask | 579 | 557 | 16 | 17 |
| WeMM/Theta, rotation A mask | 574 | 547 | 14 | 25 |
| WeMM/Theta, rotation B mask | 579 | 554 | 14 | 18 |
| Direct gradient, paired mask | 583 | 555 | 17 | 20 |
| Qwen/Theta, paired mask | 584 | 561 | 18 | 15 |
| Wrong-key WeMM/Theta, paired mask | 578 | 553 | 16 | 21 |
| Direct gradient, known support | 589 | 562 | 16 | 12 |

The lesion broke 33 originally correct decisions and made 33 originally wrong decisions correct. Its overall accuracy therefore stayed flat. Giving the direct gradient the full lesion support reduced corruption but still left 17 lesion-induced errors unrepaired. The best matched recovery count was **18/33** with the paired Qwen arm. The exact same-dose inverse restored all 33. Better localization alone left a substantial gap between the task-gradient update and the available recovery.

Paired selection improved retention on two checkpoints, reduced it on two, and tied on four with the registered WeMM feedback. Individual differences in retained decisions were `+3, −5, 0, 0, 0, +2, 0, −3`. Strict EvalMath returned `NO_POSITIVE_PILOT_SIGNAL` and exited 2. The observed rank-matched sham spread reached **3.125 percentage points** on one root. Eight roots do not establish a 95/95 sham bound, and there is no confirmation cohort. [Paired preflight inputs](gsf_localization_preflight_input.json) · [Strict preflight](gsf_localization_preflight.json)

## Verification and resources

- The eight new checkpoints and both prefix and lesion registries reproduced byte for byte from the registered CPU recipe. The procedure used **3,328** new unique prefixes and excluded **7,376** historical and prior-study prefixes. All eight target roots completed. [Training replay](gsf_localization_training_replay.json)
- The audit checked **8,448** matched state writes and **192** proposal weight updates. Maximum relative state chord and radius errors were **7.11 × 10⁻⁸** and **2.74 × 10⁻⁸**. Earlier and untouched logits were bitwise equal to the native trace. BPD and dense equivalents agreed on full-head decisions with a maximum logit discrepancy of **1.05 × 10⁻⁴**. The exact inverse reproduced the clean logits within **1.91 × 10⁻⁶**.
- CPU training took **14.61 s**. The full CPU feedback run took **276.27 s** and peaked at **1.27 GiB** sampled RSS. It reused the verified WeMM and Qwen vectors, with no new GPU allocation. All 19 family tests passed. [Replay commands](GSF_LOCALIZATION_REPLAY.md)

The stronger remaining contrast is in the feedback objective. This run used the clean head to choose components, then used task labels alone to choose the update. Putting the clean/damaged discrepancy inside the update objective on the same mask would test whether it can restore clean decisions at the delivered dose.
