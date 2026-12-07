# Fixed-roster cross-fit readout

Post-hoc exploratory readout, 18 fixed global answer tokens, no per-example target masking; the roster contains choices irrelevant to some families. Previously exposed roots; not a sealed final test. Folds 0–2 used GPU, folds 3–4 CPU; backend and fold are confounded.

Completed folds: 5/5; roots: 45/45. CPU selected-head replay: max absolute error 1.43e-06.

| Family | Roots | Raw | Forward | Paired consistency |
| --- | ---: | ---: | ---: | ---: |
| AGN-01 paired decisions | 2 | 33.3% | 79.2% | 79.2% |
| AGN-02 | 5 | 0.0% | 86.7% | 88.3% |
| BSAR-05 | 6 | 33.3% | 100.0% | 100.0% |
| DataGoblin LDT array sorter | 4 | 25.0% | 0.0% | 0.0% |
| Hypergame research taste | 5 | 23.3% | 50.0% | 50.0% |
| SGRT history | 6 | 5.6% | 11.1% | 8.3% |
| Tinker Gym | 6 | 0.0% | 30.6% | 30.6% |
| gsm8k | 6 | 23.6% | 56.9% | 58.3% |
| rlt_revision | 5 | 33.3% | 46.7% | 50.0% |

Equal-root average across all folds: raw 18.3%, forward 50.4%, paired consistency 50.7%.

Family counts are small, some selected actions have ties, and six repeated sites are not independent examples. This fixed-roster score is not a free-generation or causal measure.
