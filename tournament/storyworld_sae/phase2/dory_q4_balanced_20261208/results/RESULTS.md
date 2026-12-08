# Balanced Q4 Boolean + AGN-02 pilot

Development-only observational readout on Dory Q4_K_M. Eight training and four development roots per family, four balanced prompt variants per root, and six repeated graph sites. Two prompt variants swap A/B positions. Roots—not prompt variants or sites—are the aggregation unit. The development split is selection-exposed after this report.

| Family | Raw head | Majority | Shared | Shared sham | Separate | Separate sham | Prompt only | Prompt sham |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Boolean-4bit | 50.0% | 50.0% | 53.1% | 54.2% | 58.3% | 53.1% | 43.8% | 50.0% |
| AGN-02 | 100.0% | 50.0% | 91.7% | 42.7% | 91.7% | 42.7% | 50.0% | 50.0% |

These are conditional A/B scores, not full-vocabulary free-generation accuracy. The raw-head baseline is the final prompt output head, repeated across sites; classifiers read captured intermediate activations and site. The prompt-only model is a hashed unigram/bigram baseline. Shared and separate probes have approximately matched total parameter counts. Shams flip all labels on half the training roots in each family; training and evaluation examples are otherwise matched.

| Family | Shared option-order consistency | Shared both orders correct |
| --- | ---: | ---: |
| Boolean-4bit | 27.1% | 16.7% |
| AGN-02 | 91.7% | 87.5% |

Consistency is the fraction of paired option orders with the same semantic prediction. A consistent wrong answer still counts as consistent.

## Q4 vocabulary-facing residual lens

- Unmodified same-site head, post-hoc: 50.0% equal-root A/B accuracy; family scores: Boolean-4bit 50.0%, AGN-02 50.0%.
- forward: 51.6% equal-root A/B accuracy; family scores: Boolean-4bit 50.0%, AGN-02 53.1%.
- sham: 52.1% equal-root A/B accuracy; family scores: Boolean-4bit 50.0%, AGN-02 54.2%.
- Maximum development residual norm: 0.182539 (bound 0.2).

## Cross-family adaptation

| Source → target | Target only | Source true labels | Source shuffled labels |
| --- | ---: | ---: | ---: |
| Boolean-4bit → AGN-02 | 91.7% | 89.6% | 92.7% |
| AGN-02 → Boolean-4bit | 50.0% | 51.0% | 53.1% |

Each target arm uses four target support roots and the same target update budget. Source-pretrained arms use eight source roots and additional source updates; the source-sham arm matches that extra training budget. These are few-shot, selection-exposed development comparisons, not zero-shot transfer.

## Validation and limits

- The exact Boolean interpreter and AGN-02 oracle audited 24 roots and 96 prompts; the Boolean audit found 0 shared train/development library classes under the declared symmetries. Earlier exposed AGN state pairs were excluded.
- The CPU-native reader passed exact repeatability on a preregistered prompt. Native full-vocabulary head parity passed on three training-site states; the post-hoc selected-token baseline also matched those native logits. A separate synthetic integration fixture checked all eight readout arms, option-order accounting and both transfer directions. Result reconciliation verified splits, labels, sham balance, checkpoint hashes and Q4 residual bounds.
- Only four development roots per family are available. Their shared templates and overlapping training context limit generalization; there is no causal or BF16-transfer claim. The previous EvalMath preflight returned pilot-only, with no calibrated sham tail or confirmatory power.
- The failed CPU straight-through head-gradient gate remains in force. Direct classifier gradients do not pass through the Q4 model or head.

Cases, native captures, checkpoints, detailed score rows and supervisor receipts are stored in `D:\Codex\q4-balanced-boolean-agn02-20261208`. [Frozen plan](PLAN.md) · [Prior-data preflight](prior-preflight-result.json)
