# Balanced training-root diversity diagnostic

The same 16-unit A/B classifier was trained with either eight input-balanced roots or those eight plus nine earlier captured roots. The additional roots were stratified by whether copying the initial bit was always right, always wrong, or half right on their sampled cases. Root-uniform weighting makes that baseline 50% for both true and sham labels in both training pools; the older roots are not individually balanced.

| Input | 8-root true / sham | 17-root true / sham | 17 minus 8 true | 8-root both orders: true / sham | 17-root both orders: true / sham |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA 8 | 50.0% / 49.5% | 47.9% / 52.6% | -2.1 pp | 28.1% / 27.1% | 26.0% / 27.1% |
| PCA 32 | 50.0% / 43.7% | 41.1% / 57.8% | -8.9 pp | 24.0% / 14.6% | 16.7% / 31.2% |
| PCA 128 | 51.6% / 52.6% | 41.1% / 54.7% | -10.4 pp | 18.8% / 17.7% | 18.8% / 26.0% |
| Random 8 | 53.1% / 56.2% | 53.1% / 50.0% | +0.0 pp | 24.0% / 28.1% | 27.1% / 19.8% |
| Random 32 | 53.6% / 50.0% | 46.4% / 44.3% | -7.3 pp | 27.1% / 21.9% | 24.0% / 17.7% |
| Random 128 | 59.4% / 50.5% | 53.1% / 55.7% | -6.2 pp | 32.3% / 16.7% | 27.1% / 27.1% |
| Full activation | 47.4% / 54.7% | 46.4% / 66.1% | -1.0 pp | 25.0% / 22.9% | 22.9% / 39.6% |
| Prompt only | 50.0% / 50.0% | 46.9% / 50.0% | -3.1 pp | 31.2% / 50.0% | 12.5% / 43.8% |

Each development score averages four previously inspected roots, with six repeated sites and both answer orders. The two training pools use the same number of updates and network shape, but sample different examples and use separately fitted training-only projections; this is a matched-budget comparison rather than a matched-example or causal experiment. One sham per arm does not calibrate a sham tail.

| Input | Change in true-minus-sham development gap (17 minus 8) |
| --- | ---: |
| PCA 8 | -5.2 pp |
| PCA 32 | -22.9 pp |
| PCA 128 | -12.5 pp |
| Random 8 | +6.3 pp |
| Random 32 | -1.6 pp |
| Random 128 | -11.5 pp |
| Full activation | -12.5 pp |
| Prompt only | -3.1 pp |

The pool and score audits passed. Independent replay recomputed both root-weighted training-only PCA/random bases and reproduced all 21,888 score rows from 32 checkpoints. No Q4-model or head gradient was used. Four held-out roots, repeated sites, shared templates and prior exposure limit the conclusion; no arm was selected and no reserved fresh root was captured.

Checkpoints and supervisor logs remain at `D:\Codex\q4-boolean-root-diversity-20261208`. [Protocol](PLAN.md) · [Pool audit](pool-audit.json) · [Score audit](result-audit.json) · [Checkpoint replay](replay-audit.json)
