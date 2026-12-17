# Raw Boolean head: controlled difficulty ladder

The same eight literal four-bit programs were evaluated at one, two and three prefix operations. Each depth uses the same two starts per program, differing only in bit 0, and both A/B answer orders. Each operation changes the queried bit expression. The programs may be equivalent under bit renaming; the eight are not independent library classes.

| Operations | Conditional A/B correct | Both orders correct | Semantic order consistency | Full-vocabulary top-1 correct |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 16/32 (50.0%) | 6/16 (37.5%) | 12/16 (75.0%) | 16/32 (50.0%) |
| 2 | 15/32 (46.9%) | 5/16 (31.2%) | 11/16 (68.8%) | 15/32 (46.9%) |
| 3 | 16/32 (50.0%) | 4/16 (25.0%) | 8/16 (50.0%) | 16/32 (50.0%) |

Each answer-order pair consists of two prompts for the same program and start. Accuracy denominators are 32 prompts per depth; the pair metrics use 16 pairs. The two starts and answer orders are not independent programs.

| Matched depth contrast | Mean accuracy difference | Programs higher / lower / tied |
| --- | ---: | ---: |
| 2 minus 1 | -3.1 percentage points | 1 / 2 / 5 |
| 3 minus 2 | +3.1 percentage points | 3 / 1 / 4 |
| 3 minus 1 | +0.0 percentage points | 2 / 2 / 4 |

As an exploratory sensitivity check, changing only the initial bit 0 reverses the correct semantic answer. The model left its semantic prediction unchanged in 14/16 matched program/order comparisons at one operation, 13/16 at two, and 12/16 at three. These comparisons reuse the same eight programs and are not independent samples.

| Literal program | 1 operation | 2 operations | 3 operations |
| --- | ---: | ---: | ---: |
| ladder-00 | 50.0% | 50.0% | 50.0% |
| ladder-01 | 50.0% | 50.0% | 50.0% |
| ladder-02 | 50.0% | 25.0% | 50.0% |
| ladder-03 | 50.0% | 75.0% | 25.0% |
| ladder-04 | 50.0% | 50.0% | 75.0% |
| ladder-05 | 50.0% | 50.0% | 75.0% |
| ladder-06 | 50.0% | 25.0% | 25.0% |
| ladder-07 | 50.0% | 50.0% | 50.0% |

For context only, the earlier separate fresh-library three-operation set had raw final-head conditional A/B accuracy 59.4% and both-orders-correct 25.0%. Its libraries, operations and starts differ, so this is not a matched depth contrast.

The case oracle, fixed roster and score audit passed; native reader repeatability passed. Scores use teacher-forced next-token readouts, not free generation. The ladder covers a constrained subset of programs and does not establish model-wide competence, BF16 transfer, mechanism or a reliable cross-gym effect. No lens was fitted using these cases.

Full native receipts, logs and the pinned execution evidence remain at `D:\Codex\q4-boolean-difficulty-20261208`. [Protocol](PLAN.md) · [Case audit](case-audit.json) · [Score audit](result-audit.json)
