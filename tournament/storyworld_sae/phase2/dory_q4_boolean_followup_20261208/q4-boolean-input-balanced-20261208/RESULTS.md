# Input-balanced Boolean readout pilot

Sixteen new local four-bit library classes were generated after the earlier 20-root panel revealed a 77.5% copy-initial-bit shortcut. Each root contains one start for each combination of initial bit and oracle final bit, presented in both A/B orders. Copying the initial bit is exactly 50% correct within every root. Eight roots trained the readouts; four were development roots, and four were reserved for a gated fresh check.

## Vocabulary-facing development comparison

| Arm | Conditional A/B accuracy | Both orders correct | Semantic consistency |
| --- | ---: | ---: | ---: |
| Two-logit | 97/192 (50.5%) | 5/96 (5.2%) | 9/96 (9.4%) |
| Two-logit sham | 96/192 (50.0%) | 1/96 (1.0%) | 2/96 (2.1%) |
| Random projection | 94/192 (49.0%) | 6/96 (6.2%) | 14/96 (14.6%) |
| Random projection sham | 92/192 (47.9%) | 2/96 (2.1%) | 8/96 (8.3%) |
| PCA projection | 99/192 (51.6%) | 5/96 (5.2%) | 7/96 (7.3%) |
| PCA projection sham | 98/192 (51.0%) | 6/96 (6.2%) | 10/96 (10.4%) |
| PCA + correct swap | 97/192 (50.5%) | 3/96 (3.1%) | 5/96 (5.2%) |
| PCA + correct swap sham | 93/192 (48.4%) | 6/96 (6.2%) | 15/96 (15.6%) |
| PCA + wrong relation | 103/192 (53.6%) | 8/96 (8.3%) | 9/96 (9.4%) |
| PCA + wrong relation sham | 96/192 (50.0%) | 1/96 (1.0%) | 2/96 (2.1%) |
| Raw final head | 102/192 (53.1%) | 18/96 (18.8%) | 30/96 (31.2%) |
| Unmodified same-site head | 96/192 (50.0%) | 0/96 (0.0%) | 0/96 (0.0%) |
| Copy initial bit | 96/192 (50.0%) | 48/96 (50.0%) | 96/96 (100.0%) |

The development denominators repeat six sites within each of four roots. Consistency counts a consistently wrong answer as consistent. Full-vocabulary losses used a Q8_K reconstruction checked against native logits on three prior training states, with bounded residuals; no straight-through gradient was used.

| Candidate | Accuracy gap vs sham | Both-order gap vs sham | Roots with positive accuracy gap | Eligible |
| --- | ---: | ---: | ---: | --- |
| PCA + correct swap | +2.1 pp | -3.1 pp | 2/4 | No |
| PCA projection | +0.5 pp | -1.0 pp | 1/4 | No |
| Random projection | +1.0 pp | +4.2 pp | 2/4 | No |
| Two-logit | +0.5 pp | +4.2 pp | 2/4 | No |

**No candidate met the predeclared engineering gate.** The four reserved roots were not captured under this plan. This outcome does not prove that a better readout is impossible.

## Auxiliary semantic diagnostic

These classifiers predict the bit using one activation and/or prompt and receive the option mapping; they are not vocabulary-facing lens writes.

| Input | Accuracy | Both orders correct | Semantic consistency |
| --- | ---: | ---: | ---: |
| Activation | 99/192 (51.6%) | 31/96 (32.3%) | 59/96 (61.5%) |
| Activation sham | 105/192 (54.7%) | 36/96 (37.5%) | 63/96 (65.6%) |
| Prompt | 108/192 (56.2%) | 54/96 (56.2%) | 96/96 (100.0%) |
| Prompt sham | 96/192 (50.0%) | 48/96 (50.0%) | 96/96 (100.0%) |
| Activation + prompt | 100/192 (52.1%) | 31/96 (32.3%) | 58/96 (60.4%) |
| Activation + prompt sham | 107/192 (55.7%) | 37/96 (38.5%) | 63/96 (65.6%) |
| Raw final head | 102/192 (53.1%) | 18/96 (18.8%) | 30/96 (31.2%) |
| Copy initial bit | 96/192 (50.0%) | 48/96 (50.0%) | 96/96 (100.0%) |

## Limits and custody

All source cases, full truth tables and local canonical disjointness passed independent checks; the capture reader repeatability check, prior-state head parity, score audit and selection audit passed. No new selected-residual native gate was run because no arm qualified. The semantic diagnostic score and checkpoint reconciliation passed. These are teacher-forced Q4 readouts, not free-generation, model-weight, BF16 or causal results. The task grammar is narrow; four development or fresh roots cannot calibrate a sham tail or support a robust cross-gym-transfer claim. The prior straight-through gradient gate remains failed.

Large captures, checkpoints, full native logits and supervisor logs remain at `D:\Codex\q4-boolean-input-balanced-20261208`. [Case protocol](PLAN.md) · [Readout protocol](READOUT_PLAN.md) · [Case audit](case-audit.json) · [Readout audit](readout-audit.json) · [Diagnostic audit](diagnostic-audit.json)
