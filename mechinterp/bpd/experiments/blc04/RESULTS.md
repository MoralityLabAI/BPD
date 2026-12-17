# BLC-04: decision-relative pointer-chase distillation (development)

64 fresh independent data/initialization roots in one shared structural task family, 384 CPU student fits, 32,768 train pairs, 16,384 evaluation pairs and 16,384 IID graph draws. 49,152 matched edit pairs passed exact answer-change/invariance and squared one-hot displacement=2 assertions. No external checkpoints, paid inference, or sealed data. Registration and source frozen before execution. All six arms and roots retained. Torch 2.10.0+cpu, NumPy 2.3.5.

| Arm | Early IID exact | Visit 3 IID | Early causal both correct | Early nuisance both correct |
|---|---:|---:|---:|---:|
| kd | 51.7609% | 51.7334% | 14.1907% | 39.4653% |
| weighted_endpoint | 51.8158% | 51.7639% | 14.1785% | 39.4897% |
| uniform_delta | 52.0905% | 51.9836% | 14.1968% | 39.7278% |
| decision_delta | 52.1118% | 52.0447% | 14.3555% | 39.7583% |
| sham1 | 52.0264% | 52.0569% | 14.2029% | 39.7156% |
| sham2 | 52.1545% | 52.1606% | 14.3127% | 39.7034% |

Primary decision-delta minus rootwise better endpoint arm +0.1220703pp, 35 wins/7 ties/22 losses; root SD 0.617142pp. Post-exposure root bootstrap (10,000 replicates, seed 1941) 95% interval [-0.03052,+0.27466]pp. Decision vs uniform contrast +0.02136pp; no credible relevance-specific advantage. Causal pair response MSE: KD 1.61341, decision 1.60111; nuisance pair MSE KD .0861461, decision .0920968. Decision predicts a change for 29.7668% of causal and 29.3945% of nuisance edits, despite exact ground truth 100%/0%. Base-to-edit recovery/corruption 19.92798%/22.78442% (all edits, averaged visits 1 and 2). These are descriptive input-pair diagnostics, not hidden-state intervention evidence. See full roots and summary in downloadable run archive.

Pinned EvalMath strict exit 2: REDESIGN_OR_PILOT_ONLY. 95/95 upper sham quantile 1.5625pp (64th order statistic of 64); scientific floor 8pp; nominal 64-root resolution 8.21612pp, planning only. Heldout unsealed and primary effect below floor. No confirmation or equivalence claim. All data from this run exposed. Source pin: https://github.com/MoralityLabAI/EvalMath/blob/3c9afc089d4e3ef57b876d19952a270fe44944dc/skills/evalmath-mechinterp-power/scripts/preflight.py (blob 0ff062f76f5534d9f18425f986ae3e750397f50c).

## Post-exposure structural audit
Ignoring the first map and start, the modal destination of the second map is a Bayes-optimal predictor conditional on that map: the reached intermediate node is uniform. Exhaustive enumeration of all 4^4 second maps gives expected accuracy 17/32=53.125%; on the same 16,384 IID draws it scores 53.7598%, better than every student. Full pointer solver is 100% (structural ceiling). This does not identify the learned shortcut, but establishes that task competence is unproven. Independently sampled finite-domain draws are not disjoint: 44/16,384 IID draws and 83/32,768 edit endpoint draws overlap exact training inputs, counting occurrences. Shared base repetition also reduces the number of unique inputs. Audit regenerates data and verifies all root-level primary/sham integer arithmetic, not independent retraining. Existing results unchanged; audit was added after exposure.

## Next stage: BLC-05 (proposal, unexecuted)
Use uniformly random permutation layers (constant final-map output histogram), explicitly disjoint graph hashes and depth/family transfer splits. Establish strong endpoint-trained task competence above all shortcut baselines before comparing objectives. Add verifier-supplied intermediate pointers as retrospective supervision, with information-matched explicit trace-label and endpoint controls, equal data/steps, and matched sham. Test state interchange on reachable vs off-path entries, corruption and recovery, depth extrapolation and early exact accuracy. Preregister teacher/solver competence and model-fidelity gates; use a new development population and independently calibrated shams, keep confirmation sealed. No native transformer transfer claim.

Reproduce in fresh directory: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py`; `python audit.py`; `python preflight.py --pilot pilot.json --strict --out preflight_result.json` (expected exit 2). No hosted CI claim.
