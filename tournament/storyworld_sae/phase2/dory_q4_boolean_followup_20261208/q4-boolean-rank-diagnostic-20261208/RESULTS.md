# Boolean projection-rank diagnostic

A 16-unit nonlinear A/B classifier was trained on training-only PCA or random projections, full normalized activations, or prompt text. Each input arm used the same padded network shape, paired sample schedule, update budget and matched root-label sham. This is an observational classifier, not a vocabulary-facing lens or a Q4-head gradient.

| Input | Labels | Training accuracy on fit labels | Development accuracy | Development both orders correct |
| --- | --- | ---: | ---: | ---: |
| PCA 8 | true | 197/384 (51.3%) | 103/192 (53.6%) | 27/96 (28.1%) |
| PCA 8 | sham | 203/384 (52.9%) | 99/192 (51.6%) | 21/96 (21.9%) |
| PCA 32 | true | 238/384 (62.0%) | 87/192 (45.3%) | 21/96 (21.9%) |
| PCA 32 | sham | 221/384 (57.6%) | 83/192 (43.2%) | 17/96 (17.7%) |
| PCA 128 | true | 381/384 (99.2%) | 94/192 (49.0%) | 15/96 (15.6%) |
| PCA 128 | sham | 382/384 (99.5%) | 104/192 (54.2%) | 19/96 (19.8%) |
| Random 8 | true | 217/384 (56.5%) | 102/192 (53.1%) | 23/96 (24.0%) |
| Random 8 | sham | 200/384 (52.1%) | 93/192 (48.4%) | 14/96 (14.6%) |
| Random 32 | true | 257/384 (66.9%) | 93/192 (48.4%) | 12/96 (12.5%) |
| Random 32 | sham | 234/384 (60.9%) | 92/192 (47.9%) | 15/96 (15.6%) |
| Random 128 | true | 381/384 (99.2%) | 99/192 (51.6%) | 18/96 (18.8%) |
| Random 128 | sham | 376/384 (97.9%) | 95/192 (49.5%) | 19/96 (19.8%) |
| Full activation | true | 384/384 (100.0%) | 91/192 (47.4%) | 22/96 (22.9%) |
| Full activation | sham | 384/384 (100.0%) | 107/192 (55.7%) | 21/96 (21.9%) |
| Prompt only | true | 192/384 (50.0%) | 96/192 (50.0%) | 48/96 (50.0%) |
| Prompt only | sham | 192/384 (50.0%) | 96/192 (50.0%) | 48/96 (50.0%) |

The 128-dimensional true and sham classifiers both fit nearly all training labels, while their development results stayed near chance and did not establish a robust advantage over sham. This is consistent with higher capacity fitting the small training set, including shuffled root labels; it does not identify a generalizable lens or prove a causal mechanism.

The score audit passed. Independent replay recomputed the PCA and random bases from training roots and reproduced 9,216 predictions from 16 frozen checkpoints; maximum normalization error was 0. Eight roots trained the classifiers and four were development roots; repeated sites and answer orders are not independent. The 512-update, 16-pair classifier budget differs from the original finite-difference lens budget.

All roots were already inspected, the panel is small and template-sharing, and one sham per arm cannot calibrate a sham tail. No fresh roots, Q4 model gradients, BF16 transfer or cross-gym transfer were tested here.

Checkpoints and supervisor logs remain at `D:\Codex\q4-boolean-rank-diagnostic-20261208`. [Protocol](PLAN.md) · [Score audit](result-audit.json) · [Checkpoint replay](replay-audit.json)
