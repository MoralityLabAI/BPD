# BPD Cyborg: recurrent program replacement and the EvalMath audit

**December 22, 2026 · Retrospective note on BPD #436.** No new model runs, changes to the registered gates, or changes to the archived evidence.

## Where the idea comes from

We take the Cyborg name and executable-replacement test from Michael Ivanitskiy, Nathan Hu, and Lee Sharkey’s [*Cyborg Language Models*](https://miv.name/clm-website/) (December 2026). Their Gemma 3 270M pilot replaced early transformer blocks with executable feature programs and a learned map. [BPD-Cyborg](https://github.com/MoralityLabAI/BPD/blob/d02a4a3d86b925e88168e59e073092e4202b703d/research/bpd-cyborg-01/PROTOCOL.md) asks a narrower question about recurrence: can the same finite-state program take over a recurrent visit when its reader and writer are calibrated to the model’s hidden-state coordinates? The native update is bypassed at the replaced visit. Downstream behavior, wrong-rule controls, and displacement-matched shams matter more than latent similarity alone.

## What held up

[The frozen confirmation report](https://github.com/MoralityLabAI/BPD/blob/1609386fdd5fa607957306858a5eb8247603437b/research/bpd-cyborg-scale-conf-01/RESULTS.md) covers two controlled, tied, exact-integer models of the same cyclic task, with 64 independently trained model roots per regime. The shared program and population artifacts were frozen before confirmation; the registered model-specific interface calibration still used its allowed unlabeled inputs.

| Regime | Deepest visit, shared → calibrated | Simultaneous replacement | Registered outcome |
| --- | ---: | ---: | --- |
| A2, three visits | 49.66% → 94.68% (+45.02 pp; root-bootstrap interval +34.81 to +55.32 pp) | 99.61% with two of three visits replaced | SC1–SC5 passed |
| A3, five visits | 77.34% → 99.56% (+22.22 pp) | 99.61% with four of five visits replaced | SC1–SC4 passed; frozen CPU timing gate SC5 failed |

These are behavior-preservation scores in the controlled setting, not evidence of transfer to a pretrained language model. The non-abelian development arm was not in this confirmation. The separate Aleph scope-binding experiments are not part of this result.

## Why strict EvalMath returned 2

1. **Planner versus confirmation.** The [pinned preflight wrapper](https://github.com/MoralityLabAI/BPD/blob/1609386fdd5fa607957306858a5eb8247603437b/research/bpd-cyborg-scale-conf-01/run_preflight.py) truthfully sets `pilot_from_development_only=false` when reading confirmation outcomes. The development-only planner therefore returns `AUDIT_PROVENANCE` / `development_pilot_unverified`. That is not a post-run verdict on the registered contrasts, and the [strict receipt](https://github.com/MoralityLabAI/BPD/blob/1609386fdd5fa607957306858a5eb8247603437b/research/bpd-cyborg-scale-conf-01/results/preflight/receipt.json) remains unchanged.
2. **The power estimate answers a different question.** The input is already paired at the independent model-root level. With target gain 15 pp and a 10 pp floor, the planner budgets for a 5 pp gap above the floor, not a test against zero. The development estimates were 764 roots for A2 and 544 for A3; the same calculation on the A3 confirmation inputs returned 798, a retrospective diagnostic, not prospective power. A2’s actual deepest-visit receipt reported no finite estimate under the observed sham floor.
3. **One sham set the tail bound.** At 64 roots the specified 95%/95% upper order-statistic bound uses the sample maximum. A matched-dose derangement on A2 seed 3135 scored 22/32 (68.75%); the next-highest root was 9.38%, and the mean of root-wise maximum shams was 1.27%. Keep the outlier visible. A sham’s absolute success rate and the calibrated-minus-shared paired gain answer different questions; applying the former as a universal floor obscures the latter.

## Implication for future EvalMath reports

Keep prospective power planning and post-run confirmation scoring in separate modes. Freeze the estimand, independent unit, minimum effect, multiplicity family and sham statistic before readout. On confirmation receipts, report paired gain over the shared interface, paired causal contrasts against wrong rules and matched shams, and absolute worst-root sham behavior separately. If a claim requires the effect to exceed a positive margin, test that margin directly; a significant sign test against zero plus a point estimate above the margin does not establish that claim by itself. Do not retrofit these choices into #436.

**Evidence boundary:** A2 stays banked as evidence for this tied toy regime. Do not buy a rerun to make the preflight exit green. [Preregistered protocol](https://github.com/MoralityLabAI/BPD/blob/1609386fdd5fa607957306858a5eb8247603437b/research/bpd-cyborg-scale-conf-01/PROTOCOL.md) · [Root-level analysis](https://github.com/MoralityLabAI/BPD/blob/1609386fdd5fa607957306858a5eb8247603437b/research/bpd-cyborg-scale-conf-01/results/ANALYSIS.json) · [Frozen strict receipt](https://github.com/MoralityLabAI/BPD/blob/1609386fdd5fa607957306858a5eb8247603437b/research/bpd-cyborg-scale-conf-01/results/preflight/receipt.json).
