# Matched-feature supervised fit diagnostic

A linear A/B classifier was trained on the same 17 features used by each vocabulary-facing lens. Its loss was differentiated only through the classifier, not the Q4 head or model. The 256-step checkpoint uses the original paired-sample schedule; the 2,048-step checkpoint uses eight times as many updates. An update to this direct classifier does not have the same computational cost or objective as a full-vocabulary finite-difference update.

| Features | Updates | Training accuracy on fit labels | Development accuracy | Development both orders correct |
| --- | ---: | ---: | ---: | ---: |
| Two-logit | 256 | 192/384 (50.0%) | 96/192 (50.0%) | 0/96 (0.0%) |
| Two-logit | 2,048 | 195/384 (50.8%) | 101/192 (52.6%) | 14/96 (14.6%) |
| Two-logit sham | 256 | 193/384 (50.3%) | 97/192 (50.5%) | 1/96 (1.0%) |
| Two-logit sham | 2,048 | 194/384 (50.5%) | 98/192 (51.0%) | 11/96 (11.5%) |
| Random projection | 256 | 194/384 (50.5%) | 101/192 (52.6%) | 22/96 (22.9%) |
| Random projection | 2,048 | 210/384 (54.7%) | 100/192 (52.1%) | 23/96 (24.0%) |
| Random projection sham | 256 | 208/384 (54.2%) | 86/192 (44.8%) | 9/96 (9.4%) |
| Random projection sham | 2,048 | 205/384 (53.4%) | 83/192 (43.2%) | 18/96 (18.8%) |
| PCA projection | 256 | 198/384 (51.6%) | 96/192 (50.0%) | 26/96 (27.1%) |
| PCA projection | 2,048 | 207/384 (53.9%) | 97/192 (50.5%) | 27/96 (28.1%) |
| PCA projection sham | 256 | 194/384 (50.5%) | 99/192 (51.6%) | 36/96 (37.5%) |
| PCA projection sham | 2,048 | 202/384 (52.6%) | 109/192 (56.8%) | 37/96 (38.5%) |

The supervised linear probes remain close to chance on their fit labels under these settings, including the longer budget. Together with the successful full-activation staged training fit, this points to a possible compact-feature or linear-readout bottleneck in addition to optimizer behavior. It does not prove the 17 features cannot be fitted by another model, loss, scale or optimizer.

The label, sham, score and checkpoint audit passed. Independent replay reproduced 6,912 predictions from 12 frozen checkpoints and verified the original schedule prefix. Training includes eight roots and development includes four; sites and answer orders repeat within roots. This post-hoc Q4 diagnostic is not a vocabulary-head intervention or a BF16, causal or cross-gym result. The reserved fresh roots were not captured.

Checkpoints and supervisor logs remain at `D:\Codex\q4-boolean-feature-fit-20261208`. [Protocol](PLAN.md) · [Score audit](result-audit.json) · [Checkpoint replay](replay-audit.json)
