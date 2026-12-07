# Held-out target label coverage

Post-hoc descriptive label-support audit of previously exposed roots. A target unit is a distinct root/target token, with repeated sites collapsed. Training labels from other families do not imply transferable semantics. The cross-fit uses mixed CPU and CUDA backends; this is not a sealed test.

| Family | Roots | Root/target units | Unseen in family training | Unseen in all training |
| --- | ---: | ---: | ---: | ---: |
| AGN-01 paired decisions | 2 | 4 | 0 | 0 |
| AGN-02 | 5 | 10 | 0 | 0 |
| BSAR-05 | 6 | 6 | 0 | 0 |
| DataGoblin LDT array sorter | 4 | 4 | 2 | 0 |
| Hypergame research taste | 5 | 5 | 2 | 1 |
| SGRT history | 6 | 6 | 2 | 1 |
| Tinker Gym | 6 | 6 | 2 | 2 |
| gsm8k | 6 | 12 | 0 | 0 |
| rlt_revision | 5 | 10 | 0 | 0 |

Total: 63 root/target units across 45 roots; 8 unseen in their family’s training data and 4 unseen anywhere in the fold’s training data.

The forward lens scored 62.4% averaged over 55 seen target units and 0.0% over 8 unseen target units. These are unit-weighted site averages, not the equal-root overall score. Support, family, fold and difficulty differ, so this comparison cannot identify a cause.

This counts token identities, not semantic labels; the same token can mean different things across gyms. Repeated activation sites are not independent examples. Tied valid actions and the fixed global roster remain limitations.
