# TRMP-GYM-13A/B: nonlinear SAT scheduling and complete fallback

CPU Python 3.13.5, NumPy 2.3.5, Numba 0.65.1, system libz3 4.13.3.0. Both committed source blobs match the locally executed files. Full formulas, successful assignments, timings, rejected-generator counts and raw receipts are in the downloadable chat archive; receipt_sat_repository.json records compact evidence and raw SHA256s.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python sat_scheduler.py --count 8 --dev-count 4
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python sat_hybrid.py
```

## 13A: 512-flip search
Generate random distinct 3-CNF clauses with three distinct variables and independent random signs; filter by Z3 satisfiability and discard its witness before local search. SAT-conditioned random formulas, not general SAT/UNSAT. Eight generator roots, three strata (48/4.1,80/4.2,120/4.25 variables/density), eight accepted formulas per stratum/root: 192 SAT cases from 277 attempts, 85 UNSAT rejections. Three development roots, 36 accepted 24/40/60-variable formulas. Choose noise .15/.35/.55 independently per policy by development solves, residual, lower noise. Ridge model uses 4608 overlapping development trajectory rows and 24-flip future best-score gain plus certificate bonus. Local search chooses random unsatisfied clauses, flips the minimum net violated-clause variable with probability 1-noise, random clause variable otherwise. Static 1/2/4/8 trajectories divide 512 flips. Adaptive four-candidate policies warm up 16 flips per candidate then allocate eight-flip blocks. Same initial assignments and per-trajectory random streams within formula/cap. Early success stops search. All successful witnesses independently checked. Count parity checks 864 incremental flips, 36 Z3/exhaustive cases, one explicit UNSAT example. JIT smoke excluded from main CPU timing. Eight evaluation roots, nested formulas; exploratory.

| Policy | Tuned solve rate | Common noise .35 |
|---|---:|---:|
| Static1 | 34.38% | 34.38% |
| Static2 | 32.29% | 33.33% |
| Static4 | 29.17% | 29.17% |
| Static8 | 26.04% | 26.56% |
| Random4 | 26.56% | 27.08% |
| Greedy4 | 33.33% | 31.77% |
| UCB4 | 27.60% | 27.08% |
| Learned4 | 20.83% | 23.96% |

Greedy vs tuned static1 -1.04pp, 3/8 root wins. No learned scheduling advantage. Z3 accepted/solved all 192, 7.707ms mean call including serialization/context creation but excluding context deletion. Local policy times .714–.778ms/formula including encoding, RNG, verification. 864 tuning trials; 1536 tuned and 1536 common-noise result rows, with duplicate executions reused where noise already .35. Main CPU 5.691s excluding smoke/JIT.

## 13B: scaling, dev-calibrated CPU and hybrid
Separate same-stratum development set of 36 formulas, eight fresh evaluation roots and 192 SAT formulas (281 attempts, 89 UNSAT rejections). Freeze noise and learned weights from 13A. Caps 128/512/2048/8192; five policies. 720 development and 3840 fresh policy-cap rows. 

| Policy | 128 | 512 | 2048 | 8192 |
|---|---:|---:|---:|---:|
| Static1 | 14.58% | 33.33% | 56.25% | 73.44% |
| Static2 | 6.25% | 30.73% | 61.98% | 86.46% |
| Static4 | 7.29% | 27.60% | 54.17% | 80.73% |
| Greedy4 | 6.25% | 31.25% | 63.54% | 85.94% |
| Learned4 | 1.56% | 21.88% | 53.65% | 82.81% |

Learned controller remains weaker; best static and greedy depend on budget. CPU calibration sets stratum budgets to development mean static1/2048 times .939/1.127/1.374ms; choose cap maximizing dev solves under each mean budget, fallback cheapest if none feasible. Test calibrated means are unequal: static1 1.071ms/56.25%, static2 .814ms/52.60%, static4 .881ms/45.83%, greedy .731ms/38.02%, learned .754ms/31.77%. Coarse grid/timing variance cause underuse. This is not strict matched CPU.

Hybrid: development selects a prepass policy/cap minimizing mean measured local search plus exact fallback cost on failure, compared with no prepass. Selected static1/greedy4/static4 by size, all 8192 flips at grid boundary. Return only verified SAT assignment, otherwise use Z3 SAT tactic (check-sat-using sat). Standalone comparison and fallback use same SMT-LIB interface, include full context lifecycle, serialization, model extraction and verification. Fresh direct solver 192/192 at 10.244ms mean. Hybrid 192/192 at 4.046ms mean; 162 local certificates, 30 fallbacks. Prepass counts 63/57/42 of 64 per stratum. Mean ratio 2.53x; all eight roots lower hybrid mean. Empirical p95 (floor(.95*N) order statistic): direct 15.783ms, hybrid 19.151ms. This is a single-run timing comparison; hybrid ran after direct and other local policies, so order/cache bias possible. Generator filtered UNSAT, no claim about mixed SAT/UNSAT workload. Context and text API overhead may inflate the exact baseline versus an optimized native persistent solver. Full fallback cost and independent certificate checks included; no learned BPD/TRMP claim. Failure of local search never certifies UNSAT.

## Disposition
Main-run CPU 5.691+12.513=18.204s excluding compilation/smoke; peak RSS 307268KiB. Independent Python replay verifies all 2963 successful archived assignment records, including repeated common-noise entries. Six development roots, sixteen fresh evaluation roots, 384 SAT-conditioned formulas, nested within roots. Repeated exploratory selection, multiple comparisons, no prospective power/decision gate. Reserved 610000..610063 and ARG-03-N seal untouched. REDESIGN_OR_PILOT_ONLY for learned scheduling. The hybrid mean-time finding merits independent replication with alternating execution order, persistent/native SAT interface, repeated timing and harder SAT/UNSAT mixture. Compare adaptive fallback stopping to static caps on total CPU and tail latency; distinguish fast certificate retrieval from complete UNSAT proof. Native BPD integration and upstream TRMP remain open.
