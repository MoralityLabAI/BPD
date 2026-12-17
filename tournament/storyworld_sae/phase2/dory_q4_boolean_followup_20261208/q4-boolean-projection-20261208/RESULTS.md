# Boolean projection and option-order pilot

The first pass used the existing balanced Q4 captures: eight training and four previously exposed development roots per family, with four prompt variants and six repeated sites per root. These old development outcomes were used to select an arm and are exploratory.

| Arm | Boolean A/B accuracy | Boolean both orders correct | Boolean order consistency | AGN A/B accuracy |
| --- | ---: | ---: | ---: | ---: |
| PCA forward | 46.9% | 6.2% | 18.7% | 64.6% |
| PCA forward sham | 47.9% | 4.2% | 12.5% | 68.8% |
| PCA swap consistency | 45.8% | 4.2% | 16.7% | 69.8% |
| PCA swap sham | 49.0% | 2.1% | 6.2% | 65.6% |
| PCA wrong pairing | 46.9% | 2.1% | 10.4% | 65.6% |
| Random projection | 51.0% | 4.2% | 6.2% | 49.0% |
| Random projection sham | 50.0% | 0.0% | 0.0% | 46.9% |

The predeclared rule selected **Random projection** against **Random projection sham**. Its Boolean gap on the old four-root development set was 1/96 repeated-site decisions; this is selection-exposed, not a statistically independent finding.

## Fresh Boolean roots

The frozen selected arm and its matched sham were evaluated on eight new local four-bit library classes, with two balanced starts and both answer orders per root. All six graph sites are repeated observations. Library disjointness is relative to the earlier 12 local four-bit classes under the declared symmetries; model-pretraining exposure is unknown.

| Arm | Conditional A/B accuracy | Both orders correct | Semantic order consistency | Full-vocabulary top-1 |
| --- | ---: | ---: | ---: | ---: |
| Raw final head | 59.4% | 25.0% | 31.2% | 59.4% |
| Unmodified same-site head | 50.0% | 0.0% | 0.0% | 0.0% |
| Selected lens | 51.0% | 3.1% | 4.2% | 51.0% |
| Matched sham | 50.0% | 1.0% | 2.1% | 50.0% |

Selected minus sham: +1.0% equal-root accuracy; 3 roots positive, 2 negative and 3 tied. This fresh check has eight roots and is not a confirmatory causal test.

## Validation and limits

- Case and library-separation audits passed. The first-pass audit reconciled seven arms, checkpoints, the predeclared selection rule and training-only normalization. The fresh score audit reconciled all four arm rosters, labels, option pairs and bounds.
- Native CPU Q8_K full-vocabulary replay passed for six actual selected/sham residual vectors on three fixed training states: maximum logit error 6.68e-06. The fresh CPU reader repeatability check passed.
- The first-pass worker and supervisor exited successfully, but the outer wrapper returned an error because its shell file was edited while running. That failure and the independent audit are retained. No protected final set was opened.
- Four old Boolean development roots selected the candidate; the eight fresh roots are a small adaptive development check. Conditional A/B and full-vocabulary top-1 scores use teacher-forced prompts, not free generation; they do not prove model competence, mechanism or BF16 transfer. The earlier straight-through gradient gate remains failed.

Large captures, head logits, checkpoints and supervisor logs remain at `D:\Codex\q4-boolean-projection-20261208`. [Frozen plan](PLAN.md) · [First-pass audit](firstpass-audit.json) · [Fresh score audit](fresh-result-audit.json) · [D: inventory](D-evidence-inventory.json)
