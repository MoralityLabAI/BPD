# Staged semantic decoder and bounded Q4 head write

A frozen semantic classifier predicts a bit from one captured activation and/or the prompt. The known option mapping converts its prediction to A or B; a fixed bounded head-ray endpoint is then written into that state. This is a post-hoc diagnostic with explicit option mapping, not a finite-difference-trained lens or a causal intervention through the rest of the model.

| Probe | Training accuracy on fit labels | Development conditional A/B accuracy | Development full-vocabulary top-1 | Development both orders correct |
| --- | ---: | ---: | ---: | ---: |
| Activation | 384/384 (100.0%) | 99/192 (51.6%) | 99/192 (51.6%) | 31/96 (32.3%) |
| Activation sham | 384/384 (100.0%) | 105/192 (54.7%) | 103/192 (53.6%) | 36/96 (37.5%) |
| Prompt | 300/384 (78.1%) | 108/192 (56.2%) | 107/192 (55.7%) | 54/96 (56.2%) |
| Prompt sham | 288/384 (75.0%) | 96/192 (50.0%) | 94/192 (49.0%) | 48/96 (50.0%) |
| Activation + prompt | 384/384 (100.0%) | 100/192 (52.1%) | 100/192 (52.1%) | 31/96 (32.3%) |
| Activation + prompt sham | 384/384 (100.0%) | 107/192 (55.7%) | 105/192 (54.7%) | 37/96 (38.5%) |

The staged activation classifier and its sham both fit their respective training labels perfectly, while the true-label arm did not beat its sham on development. The conditional head prediction matched the probe’s desired A/B letter on every captured state for all six arms; full-vocabulary top-1 is reported separately above. This shows the tested routing can fit the captured training examples, not that it generalizes or adds information beyond the prompt.

The score audit passed; all 1152 development probe predictions matched the previous diagnostic. The 18 staged checks reused the native receipts for both endpoints on three fixed training states; maximum full-vocabulary logit error was 6.68e-06, and the largest displacement was 0.200000. This gate does not cover every state.

Training has eight roots and development has four. Sites and option variants repeat within roots; these are teacher-forced Q4 results, with no BF16, pretraining-disjoint or cross-gym claim. The four reserved fresh roots remain uncaptured and the prior no-selection decision is unchanged.

Full score rows and supervisor logs remain at `D:\Codex\q4-boolean-staged-head-20261208`. [Protocol](PLAN.md) · [Score audit](result-audit.json)
