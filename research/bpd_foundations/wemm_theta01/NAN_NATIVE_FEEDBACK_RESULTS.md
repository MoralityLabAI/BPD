# BPD clean feedback on pretrained Nanbeige4.3-3B

The WeMM-conditioned Theta feedback loop transferred numerically to the original pretrained two-visit model on an RTX 5080 Laptop GPU. On 96 new arithmetic prompts, the final-visit lesion broke zero of the 72 originally correct forced A/B decisions. Clean feedback kept the A/B distribution closer to the unedited model than task feedback did. The lesion alone stayed closer still, and the experiment had zero behavioral recovery headroom.

## Final-visit repair

Weight feedback used 48 fit prompts and three fixed-dose steps. The Theta encoder kept native Qwen LAPE, and the decoder used the original Qwen embedding, ridge-aligned WeMM, or aligned WeMM from a same-shape wrong key. WeMM's metadata embedding had cosine 0.882 with native Qwen for the edited value projection and 0.814 for the wrong key. The eight frozen Theta directions acted on four value-projection rows in physical layer 21 on its second visit. Each intervention used a state chord of 3% of the clean-state radius, with the repair arms matched against the lesion and its exact inverse.

| Intervention | Conditional A/B accuracy | Mean KL from clean A/B |
| --- | ---: | ---: |
| Unedited | 72/96 | 0 |
| Lesion alone | 72/96 | 0.00001847 |
| Exact state inverse | 72/96 | < 0.00000001 |
| Starting proposal | 72/96 | 0.00070601 |
| WeMM Theta, clean feedback | 72/96 | 0.00002263 |
| WeMM Theta, task feedback | 72/96 | 0.00234624 |
| WeMM Theta, rotated teachers | 72/96 each | 0.00047486, 0.00047664 |
| Direct gradient, clean feedback | 72/96 | 0.00029394 |
| Direct gradient, task feedback | 72/96 | 0.00382878 |
| Native Qwen Theta, clean feedback | 72/96 | 0.00003261 |
| Wrong-key WeMM Theta, clean feedback | 72/96 | 0.00002762 |

The conditional result was 48/48 for comparison and 24/48 for parity in every arm. The native model's top vocabulary token was a newline on all 96 raw prompts. Only the two rotated-teacher arms had any exact top-token answers, one each. The smallest clean-correct A/B margin was 0.44314, while the largest absolute lesion-induced margin shift across the roster was 0.03977. The registered retained-decision effect and observed sham were both zero. Strict EvalMath returned `NO_POSITIVE_PILOT_SIGNAL`, and the protocol designated no confirmation cohort. [Protocol](NAN_NATIVE_FEEDBACK_PROTOCOL.md) · [Metrics](nan_native_feedback_metrics.json) · [Independent audit](nan_native_feedback_audit.json) · [EvalMath](nan_native_feedback_preflight.json)

The native BF16 head and its explicit replay matched bit for bit. The differentiable FP32 tail agreed with native BF16 on every A/B decision across the 144 fit and development prompts, with a maximum full-vocabulary logit difference of 0.19614. The FP32 known inverse restored the full head within 3.82e-6. The independent audit recomputed 1,056 matched writes, with maximum relative chord and radius errors of 1.41e-7 and 1.93e-8. The worker ran in 58.4 s and peaked at 4,336 MiB sampled device memory and 48.75°C. [Replay](NAN_NATIVE_FEEDBACK_REPLAY.md) · [Resource receipt](nan_native_feedback_resource.json)

## First-visit boundary calibration

A disjoint 24-prompt fit-only roster used the checkpoint's native non-thinking chat template. Under that format, 20/24 exact full-vocabulary first-token predictions and 20/24 conditional A/B decisions were correct at baseline. The first run stopped without scoring after a tokenizer guard expected the isolated answer IDs. Tokenizer-only inspection found that every full prompt admitted exact A and B continuations with contextual IDs 152378 and 152400. The corrected replay kept the same prompts and scored both native visits, applying a lesion between them and replaying the full second visit. The unedited continuation matched every BF16 head logit bit for bit. [Fit-only protocol](NAN_BOUNDARY_CALIBRATION_PROTOCOL.md) · [Attempt records](nan_boundary_calibration_attempts.json)

| Chord / native state radius | Correct A/B | Originally correct broken | Median absolute margin shift | Largest absolute margin shift |
| ---: | ---: | ---: | ---: | ---: |
| 3% | 20/24 | 0 | 0.1250 | 0.50 |
| 12% | 20/24 | 0 | 0.2500 | 0.75 |
| 24% | 20/24 | 0 | 0.5000 | 1.50 |
| 36% | 20/24 | 0 | 0.5625 | 1.75 |

Full-vocabulary accuracy was 20/24 at every dose. The 36% dose reduced one originally correct A/B margin to a BF16 tie, and the answer stayed correct under the registered argmax rule. The independent audit verified all 96 writes. Maximum relative chord error was 1.52% and maximum radius error was 0.139%. The worker took 89.0 s and peaked at 2,186 MiB sampled device memory and 46.72°C. None of the four doses reached the registered eligibility floor of three broken choices. The remaining mechanistic question is which first-visit components carry answer-relevant state across the second visit. The four chosen V rows did not provide a behavioral repair assay under this intervention. [Metrics](nan_boundary_calibration_metrics.json) · [Independent audit](nan_boundary_calibration_audit.json)
