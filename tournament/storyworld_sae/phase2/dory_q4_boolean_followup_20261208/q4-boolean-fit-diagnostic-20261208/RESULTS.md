# Frozen Boolean lens fit diagnostic

All ten input-balanced vocabulary-facing lenses were replayed without further training. Training fit accuracy uses each arm’s actual training labels; sham labels are deliberately flipped on four registered training roots. Development accuracy always uses the original oracle labels.

| Arm | Training accuracy on fit labels | Training accuracy on original labels | Development accuracy on original labels |
| --- | ---: | ---: | ---: |
| Two-logit | 188/384 (49.0%) | 188/384 (49.0%) | 97/192 (50.5%) |
| Two-logit sham | 190/384 (49.5%) | 190/384 (49.5%) | 96/192 (50.0%) |
| Random projection | 195/384 (50.8%) | 195/384 (50.8%) | 94/192 (49.0%) |
| Random projection sham | 191/384 (49.7%) | 191/384 (49.7%) | 92/192 (47.9%) |
| PCA projection | 190/384 (49.5%) | 190/384 (49.5%) | 99/192 (51.6%) |
| PCA projection sham | 194/384 (50.5%) | 188/384 (49.0%) | 98/192 (51.0%) |
| PCA + correct swap | 195/384 (50.8%) | 195/384 (50.8%) | 97/192 (50.5%) |
| PCA + correct swap sham | 188/384 (49.0%) | 196/384 (51.0%) | 93/192 (48.4%) |
| PCA + wrong relation | 191/384 (49.7%) | 191/384 (49.7%) | 103/192 (53.6%) |
| PCA + wrong relation sham | 197/384 (51.3%) | 193/384 (50.3%) | 96/192 (50.0%) |

The fitted models stayed near chance on their own training labels. Together with the separate label-informed endpoint test, this suggests a fitting or readout bottleneck in this experiment; it does not establish which component caused it or exclude a better optimization method.

The 1,920 development decisions matched the previously audited full-head results, and score, label, sham-mapping and bound audits passed. The native head gate checked nine zero/endpoint vectors on three training states; it did not check every fitted residual. Training has eight roots and development has four, with repeated sites and option orders. This Q4 teacher-forced diagnostic is not a causal, BF16, or cross-gym result. Reserved fresh roots remain uncaptured.

The full fit rows and run logs remain at `D:\Codex\q4-boolean-fit-diagnostic-20261208`. [Protocol](PLAN.md) · [Score audit](result-audit.json)
