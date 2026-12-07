# Exploratory root-disjoint multi-gym readout

Post-selection exploratory cross-validation on previously exposed roots. Folds 0–2 use CUDA and folds 3–4 use CPU, so backend and fold are confounded. Tinker and Hypergame selected actions can have ties. Six sites are not independent.

| Family | Roots | Raw | Forward | Paired consistency |
| --- | ---: | ---: | ---: | ---: |
| AGN-01 paired decisions | 2 | 0.0% | 79.2% | 79.2% |
| AGN-02 | 5 | 0.0% | 86.7% | 88.3% |
| BSAR-05 | 6 | 0.0% | 100.0% | 100.0% |
| DataGoblin LDT array sorter | 4 | 4.2% | 0.0% | 0.0% |
| Hypergame research taste | 5 | 0.0% | 50.0% | 50.0% |
| SGRT history | 6 | 0.0% | 11.1% | 8.3% |
| Tinker Gym | 6 | 0.0% | 30.6% | 30.6% |
| gsm8k | 6 | 0.0% | 56.9% | 58.3% |
| rlt_revision | 5 | 0.0% | 46.7% | 50.0% |

Overall equal-root averages: raw 0.4%, forward 50.4%, paired consistency 50.7%.

Exploratory 5-fold after seeing these roots and earlier fits; bootstrap resamples roots and is descriptive, not a confirmatory interval. The score is full-vocabulary top-1 on the selected-action letter; a raw zero can reflect output-format mismatch rather than absent action knowledge. It does not establish conditional-choice accuracy. Small family samples and tied valid actions limit interpretation.
