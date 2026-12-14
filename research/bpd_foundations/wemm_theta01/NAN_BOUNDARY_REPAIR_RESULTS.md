# Matched repair at the pretrained Nanbeige first-loop boundary

The frozen direct lesion at the first recurrent boundary broke 10 of 82 originally correct answers on 96 fresh prompts. Unrestricted direct clean-head feedback in the 32-row value-projection window recovered all 10 with zero new errors. The exact state inverse also recovered all 10 and restored the complete native vocabulary head bit for bit. WeMM–Theta in the eight selected BPD components recovered two and corrupted one, compared with one recovery and one corruption for the same-mask direct gradient. The registered difference was one prompt, or +1.04 percentage points. Strict EvalMath returned `PILOT_EFFECT_BELOW_FLOOR` with verdict `TARGET_BELOW_EFFECT_FLOOR` on this one-checkpoint development cohort. [Registered protocol](NAN_BOUNDARY_REPAIR_PROTOCOL.md) · [Independent audit](nan_boundary_repair_audit.json) · [Strict EvalMath](nan_boundary_repair_preflight.json)

## Fresh-prompt behavior

The frozen lesion came from the separate fit-only component calibration. It used V rows 864–895 and a state chord of 24% of the clean radius. Each repair used the actual lesion chord at the normalized first-visit boundary and ran the full native second visit. Fit used 48 other prompts and three fixed-dose updates from a shared starting proposal. The original 144 native pilot prompts and the 24- and 32-case calibration cohorts were excluded. Conditional A/B and exact full-vocabulary first-token accuracy were equal in each development arm. [Machine-readable fit and development results](nan_boundary_repair_metrics.json)

| Arm | Correct / 96 | Recovered / 10 | New errors | Mean A/B KL from clean |
| --- | ---: | ---: | ---: | ---: |
| Unedited | 82 | — | — | 0 |
| Lesion | 75 | 0 | 0 | 0.10409 |
| Exact state inverse | 82 | 10 | 0 | 0 |
| Shared starting proposal | 75 | 1 | 1 | 0.09716 |
| WeMM–Theta, masked clean feedback | 76 | 2 | 1 | 0.09560 |
| Direct, same mask and clean feedback | 75 | 1 | 1 | 0.10371 |
| Native Qwen–Theta, same mask | 76 | 2 | 1 | 0.10900 |
| Wrong-key WeMM–Theta, same mask | 77 | 3 | 1 | 0.09719 |
| WeMM–Theta, masked task feedback | 77 | 3 | 1 | 0.09621 |
| WeMM–Theta, rotated clean teacher A | 75 | 1 | 1 | 0.09896 |
| WeMM–Theta, rotated clean teacher B | 77 | 3 | 1 | 0.10082 |
| Direct, unrestricted in the window | 82 | 10 | 0 | 0.00189 |
| WeMM–Theta, unrestricted by BPD in the window | 76 | 1 | 0 | 0.07404 |

All 10 originally correct answers broken by the lesion were odd-parity prompts whose true answer was A. The lesion also turned three originally wrong answers into correct ones. Every masked repair arm corrupted the same parity prompt. The primary comparison differed on one favorable prompt and no unfavorable prompts. The wrong-key and task-only controls and one rotated teacher each recovered three cases. The two rotations differed on two prompts. These outcomes leave the semantic contribution of the correct WeMM key unresolved at the tested dose and locus.

## Geometry of recovery

On the 10 broken prompts, the learned unrestricted direct correction had mean cosine 0.743 with the known clean-state inverse. Unrestricted WeMM–Theta had mean cosine 0.186, and masked WeMM–Theta and same-mask direct feedback averaged −0.0088 and −0.0075. The unrestricted direct arm restored an average 2.55 logits of truth-signed A/B margin on these cases. The exact inverse restored 2.65 logits. The corresponding means for unrestricted WeMM–Theta and masked WeMM–Theta were 0.325 and 0.075. This localizes a large gap to the directions available to the feedback rules in the selected window under the matched dose. Generalization across pretrained models remains open.

## Checks and resources

The independent audit recomputed 1,728 matched state writes and 27 weight steps from the saved bundle. The maximum relative state chord and radius errors were 0.666% and 0.133%. The largest relative weight-dose error was 1.01e-7. Native unedited continuations and the state inverse passed bitwise full-head parity, and the differentiable fit replay passed bitwise A/B parity. The worker ran for 135.5 seconds, with 149.1 seconds under supervision, and peaked at 9,304 MiB device-wide VRAM, 1.92 GiB host RSS, and 62.41°C. Three earlier attempts stopped before the first fit arm completed and before development scoring. The admission, checkpointing, and projection corrections are recorded in the protocol and attempt receipt. [Replay commands](NAN_NATIVE_FEEDBACK_REPLAY.md) · [Attempt and resource receipts](nan_boundary_repair_attempts.json)
