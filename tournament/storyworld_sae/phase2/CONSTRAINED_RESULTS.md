# TRN-06: constrained shared loop translator results

[Implementation CI](https://github.com/MoralityLabAI/BPD/actions/runs/47530332211), source 58e7b0739d2f3b85b91b50035a9b3995afe99cc2, artifact 15937008060. All four implementation workflows succeeded. [Machine-readable receipt](CONSTRAINED_RESULTS.json) retains all aggregate results and the independent audit summary. The first attempt (run 47529644199) stopped at native label/monitor roster validation before lens training. The retry normalized integral IDs and tested the independent native label and monitor sets; no evaluation outcome informed the correction.

## Experiment identity

Reused the exact TRN05 structured teacher checkpoint (SHA256 07ad765cba0d016b7144ab5551b30d651832ff155cf88e95ba808e6a80dcb633), without teacher refit. SVD-initialized native query factors, three post-loop residual visits, 13 native token IDs. One structured chain grammar; the withheld graph is a variable renaming already known to the teacher. Fresh map, label-train, clean-evaluation, and causal-effect-evaluation roots are disjoint from one another and from earlier TRN05 root IDs. Training maps use 24 labeled roots plus incremental 8/32 lens-label roots. All fixed-span arms have rank four. The 13 arms, two seeds, two budgets and 240 updates per fit produce 52 fits and 12,480 optimizer steps. Every entrant has exactly 2,587 trainable parameters; constrained width 43, dense width 29. The width difference is a declared architecture confound. The norm/unembedding is unchanged.

Actual centered native final-action logits supervise the auxiliary effect prediction. Native source dose .05 L2. 96 discovery panels, 384 signed map rows, 1,056 capture/selection forwards; 48 fresh causal-evaluation panels, 192 signed rows, 528 forwards. All eligible. Max sham displacement zero. Discovery native effect RMS 0.013923983677817012, fresh effect RMS 0.011570089230903881. Native probability/logit parity and delivered-dose checks passed. Source maps use the actual finite centered logit effects and the intermediate-token semantic labels from the training bank. Neither a donor activation nor an oracle target enters the deployed readout. Clean-supervised map is strengthened to a label cross-moment; physical output spans are orthonormal and Procrustes-aligned without changing their projectors.

## Clean intermediate readout accuracy (%)

Each group has 24 fresh generator contexts, 96 prompts, three visits and two seeds. Repeated measurements are nested within each root. Exact top-one full-vocabulary intermediate-token accuracy:

| Arm | Seen +8 | Seen +32 | Withheld +8 | Withheld +32 |
|---|---:|---:|---:|---:|
| plain | 16.8403 | 16.3194 | 14.9306 | 16.8403 |
| clean_supervised | 23.4375 | 26.0417 | 25.1736 | 27.4306 |
| sae | 17.0139 | 19.7917 | 18.4028 | 19.6181 |
| bpd_native | 13.3681 | 18.5764 | 12.8472 | 17.8819 |
| joint_bpd | 11.9792 | 15.1042 | 11.1111 | 12.6736 |
| joint_random_source | 19.2708 | 22.2222 | 18.5764 | 22.3958 |
| joint_no_descriptor | 12.5000 | 15.2778 | 12.8472 | 12.5000 |
| joint_shuffled | 11.4583 | 15.4514 | 10.9375 | 12.6736 |
| random_0 | 11.9792 | 11.2847 | 11.6319 | 13.5417 |
| random_1 | 7.1181 | 6.9444 | 7.6389 | 6.5972 |
| plain_dense | 58.3333 | 77.2569 | 65.2778 | 73.2639 |
| joint_bpd_dense | 56.4236 | 76.9097 | 63.3681 | 73.4375 |
| joint_random_source_dense | 57.6389 | 75.5208 | 63.1944 | 74.6528 |

Prespecified low-budget withheld-graph joint-component minus equally supervised joint-random-source contrast: -7.465278 pp, 2 positive / 19 negative / 3 tied roots. At +32 the difference is -9.722222 pp. The dense counterparts score 63.3681% vs 63.1944% at +8, and 73.4375% vs 74.6528% at +32. Plain dense is 65.2778% / 73.2639%. The fixed span is a severe bottleneck for this native intermediate readout under the tested rank, correction radius and optimization budget. The result does not certify impossibility for the span at every radius or optimizer, or superiority of a particular alternative architecture on native language models. Dense and constrained have different output geometries and widths; matching parameter count alone cannot isolate the cause.

## Fresh native effect prediction

Held-out root-weighted auxiliary centered-logit prediction relative squared error. Zero predictor = 1. Each entry contains values for the three physical visits.

| Arm | +8 | +32 |
|---|---|---|
| plain | 0.8854 / 0.8984 / 0.9329 | 0.8932 / 0.8941 / 0.9345 |
| clean_supervised | 0.8678 / 0.9006 / 0.9311 | 0.8676 / 0.8722 / 0.9028 |
| sae | 0.9229 / 0.9156 / 0.9369 | 0.8491 / 0.8691 / 0.9131 |
| bpd_native | 0.8372 / 0.8436 / 0.9005 | 0.8214 / 0.8306 / 0.8962 |
| joint_bpd | 0.9102 / 0.8831 / 0.9217 | 0.8721 / 0.8715 / 0.9227 |
| joint_random_source | 0.8830 / 0.8872 / 0.9252 | 0.8988 / 0.9049 / 0.9360 |
| joint_no_descriptor | 0.9066 / 0.8887 / 0.9234 | 0.8638 / 0.8792 / 0.9246 |
| joint_shuffled | 0.9072 / 0.8921 / 0.9195 | 0.8688 / 0.8713 / 0.9186 |
| random_0 | 0.8467 / 0.8597 / 0.9035 | 0.8407 / 0.8786 / 0.9177 |
| random_1 | 0.8640 / 0.8841 / 0.9151 | 0.8609 / 0.8897 / 0.9134 |
| plain_dense | 0.9356 / 0.9504 / 0.9689 | 0.9487 / 0.9628 / 0.9754 |
| joint_bpd_dense | 0.9360 / 0.9416 / 0.9596 | 0.9488 / 0.9615 / 0.9727 |
| joint_random_source_dense | 0.9308 / 0.9390 / 0.9640 | 0.9480 / 0.9549 / 0.9711 |

The joint constrained BPD lens at +32 achieves .8721/.8715/.9227; the native-component-only map achieves .8214/.8306/.8962. The former has 7.7–12.8% lower MSE than zero at the three visits; the latter achieves 10.4–17.9% reductions. These auxiliary measurements are small predictive gains on a separate native-response bank. They do not constitute correct intermediate-token translation, verified task recovery, or a BPD-specific causal mechanism.

## Replay and decision

Independent CPU functional replay: archive SHA256 9ab20c2e6b5b39e5f75039778a6252e6fdcce91c8bd8b7c68525002efd4ffe1b, 386 members, 377 verified member hashes, 16,863 checks, zero mismatches. Replayed 144 raw source panels, 1,520 teacher batch-forward or suffix calls, 29,952 saved token readouts and 29,952 auxiliary effect readouts. Max absolute replay logit error 5.126e-6; max auxiliary effect replay error 7.975e-8; actual constrained relative off-span leakage at most 3.410e-7. The audit reconstructs the structured oracle and observable hashes, checks all frozen map buffers and model weights, delivered edits, root scores, and preflight inputs. It does not rerun optimization.

EvalMath decision: REDESIGN_OR_PILOT_ONLY. Observed root effect below the registered positive 5 pp floor. No calibrated 95/95 sham envelope and no sealed confirmation cohort; no historical protected cohort accessed. Fresh causal effect bank has only 12 roots. Native Inky and official competition scores remain unmeasured.

## Architectural implication and next development experiment

Separate the *observation* coordinates from the *actuation* coordinates. Use the transported atlas as an input feature or a prior on a small gate, and learn a different rank-constrained output basis for translating the hidden state into native vocabulary directions. The strong difference between fixed and dense outputs suggests that an important part of the readout correction lives outside the measured response span. This remains a hypothesis about the cause, because optimization and width also differ.

Register a new matched rank/parameter comparison of learned output bases: common clean-supervised output basis with atlas vs random-source vs no atlas input, and a learnable low-rank output matrix with atlas input vs matched controls. Orthogonalization or norm constraints should apply to the learned output map, with the basis frozen after train. Preserve the same native logit-effect auxiliary supervision, exact intermediate label budget, and separate fresh roots for fitting and evaluation. The exposed TRN06 scores must not select per-case or per-root output behavior. A posthoc label-aware span-reachability test could diagnose geometric constraints separately from training, but must remain evaluator-only. Stop expanding the structured sweep if the new readout does not surpass the plain trained baseline; prioritize the already-loaded native Inky handoff on fresh public development data. No new official submission.
