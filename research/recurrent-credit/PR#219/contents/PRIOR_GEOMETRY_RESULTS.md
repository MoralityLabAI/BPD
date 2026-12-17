# TRMP-GYM-10A–C: source-prior geometry, pooled target information and a zero-extra-gradient prior

Executed on CPU PyTorch 2.10.0+cpu, Python 3.13.5, one thread. Exact source Git blobs verified against local files. Full raw JSONs and source dependencies in downloadable archive; compact root-level receipts here.

```sh
python prior_geometry.py --field 2 --roots 8 > receipt_geometry_gf2.json
python prior_geometry.py --field 3 --roots 8 > receipt_geometry_gf3.json
python feature_prior.py > receipt_feature.json
```

## 10A/B design
Independent anchored GF(2)/GF(3) models inherited from 08/09; engineered parity or categorical factor messages, learned recurrent aggregation. Eight base updates, independently generated source and target minibatches. Each root has eight target datasets (four mixed arity, four ternary); 48 independently verified 26-variable systems per target at depth 10. Four rank-two updates to the shared message matrix, norm .40 (GF2) or .80 (GF3), alpha=.50, frozen from prior exploratory tuning; no new tuning. GF3 dose remains at old grid boundary. All update norms and rank bounds asserted; exact elimination and equation certificates inherited from original modules.

One 12-graph pairwise source minibatch; pooled target comparator uses one 12-graph minibatch (six mixed, six ternary) from independent calibration streams, one or two graphs from each of eight streams. Both computed at initial checkpoint. Four target gradients per target plus one reusable prior call, 33 calls across eight targets. Equal-total comparator has one supplemental target gradient averaged into one update; target/update index varies with seed (update rotation is correlated with target index, not fully factorial). Target-only, random, shuffled-source and source-only controls included. All four update slots preserved; source-only uses one gradient total but four repeated stale edits, a cheap diagnostic rather than a same-access control.

For normalized current gradient g and prior p, raw-angle null p' = c*g + sqrt(1-c^2)*z where c=<g,p>, z is normalized Gaussian projection into g-perpendicular. It preserves prior norm and cosine before rank truncation; actual truncated update cosine need not match. Post-SVD gauge null: given G=U S V^T and normalized source-guided rank-two direction D, take random diagonal signs J and D'=(U J U^T) D (V J V^T). Then G is invariant under the inverse action; <G,D'>=<G,D>, singular values, rank and norm of D preserved. This is a restricted null (diagonal in gradient SVD coordinates unchanged), not an isotropic draw over all matching rank-two updates. Each null uses source geometry at its own evolving checkpoint, so same-state matching does not imply identical geometry along different trajectories. Both diagnostic arms receive and charge one source gradient. Mean gauge perturbation Frobenius norm .4403 in GF2, .1249 in GF3, thus weaker displacement in GF3. Across fields 512 raw-angle and 512 gauge cases; max angle discrepancy 2.38e-7 (raw), 9.13e-7 (gauge), max spectrum discrepancy 1.073e-6. Checks are arithmetic cases, not independent experimental observations.

## Results: exact whole-system solves
| Mode | GF2 3500000–3500007 | GF3 3600000–3600007 |
|---|---:|---:|
| Target | 15.14% | 34.08% |
| Equal total target | 15.85% | 34.11% |
| Source | 33.40% | 32.39% |
| Pooled target | 22.75% | 32.29% |
| Shuffled | 3.48% | 2.67% |
| Random | 14.68% | 26.89% |
| Raw angle null | 16.73% | 34.77% |
| SVD gauge null | 19.79% | 33.66% |
| Early two source updates | 17.48% | 34.15% |
| Late two source updates | 30.24% | 32.03% |
| Source only | 8.72% | 28.55% |

GF2 source vs equal total +17.55 pp (8/8), pooled +10.64 pp (6/8), raw angle +16.67 pp (8/8), gauge +13.61 pp (8/8). This supports useful directional structure conditional on this engineered architecture and task, not native BPD or general transfer. Late-only retains most improvement; source-only fails as a full repair replacement. GF3 source loses to equal-total target -1.73 pp (3/8 wins); pooled nearly identical, angular null better. Mean source/pool cosine .818 vs .982 respectively, observational, not causal explanation. No claim of equivalence. GF2 mean charged ms/target source 12.272, pooled 12.332, equal target 12.051; GF3 22.968, 23.053, 21.939. Source prep incl source generation/verification/gradient, shared across eight targets. Shuffled arm reuses source batch and omits original generation cost; random construction included. Common model/data preparation, evaluation excluded. Actual script calculates all priors for research; charged time represents arm-specific accounting. One timed run, no equal-time study.

## 10C: architecture-derived parity prior
Eight new GF2 roots 3700000–3700007; same frozen norm/mix. Signed feature columns 0..5 and anchor sign 9; unsigned 6,7,8,10,11. Under global sign inversion with correspondingly transformed constraint RHS, signed message features reverse. Partition source gradient columns. Analytic rank-one prior is negative outer product of unit classifier readout and normalized vector with ones on the six signed message features (no anchor). Under a local linearization of the hidden update and readout, descent on this prior increases signed-message gain. Nonlinear saturation, recurrent effects and current weights can change the actual response. Mean-only, orthogonal random readout and randomized feature-sign priors give controls. Analytic prior needs zero additional source gradients; setup still computes source priors for comparison, with per-arm preparation accounted separately. Random head is orthogonal to the original head; random feature signs force at least one + and one -. Neither is angle-matched to source. All arms same rank bound, four edits, norm .40. Pooled/source/equal-total 33 calls; analytic 32. Source gradients use a frozen checkpoint.

| Mode | Exact solves |
|---|---:|
| Target | 13.90% |
| Equal total target | 13.77% |
| Source | 26.43% |
| Pooled target | 25.33% |
| Signed-feature source | 25.75% |
| Unsigned-feature source | 7.81% |
| Analytic six-feature | 23.83% |
| Analytic mean | 20.87% |
| Random-head analytic | 13.96% |
| Random-sign feature analytic | 18.98% |
| Late analytic | 21.88% |

Analytic six-feature +10.06 pp vs equal-total target (8/8 roots), -2.60 pp vs source (3/8 wins). Signed-only retains most source advantage; unsigned-only poor. Mean 85.36% of source squared Frobenius energy in signed columns; analytic-source cosine .7153, mean-only .4091, pooled-analytic .4902. These diagnostics and targeted controls suggest the architecture's existing signed-feature/readout structure can account for a substantial fraction of the prior benefit. They do not establish that only this mechanism contributes or that the analytic policy is equivalent to learned source. Pooled target reaches 25.33% and beats source on 4/8 roots in this stage, reducing strength of the earlier pooled contrast. Analytic 14.089ms vs equal-target 13.567ms, source 13.908ms; costs include rank diagnostics and, conservatively, the shared construction of all feature priors for each such arm. No runtime advantage measured.

## Disposition
24 independent experimental roots, 2112 target-policy evaluations (3 stages x 8 roots x 8 targets x 11 arms); 50.03008 process CPU seconds, max RSS 327468 KiB. 33 arm conditions across stages, exploratory repeated comparisons; nested targets and graphs not independent. No native BPDTrainer or TRMP reproduction, no equal-CPU confirmation, no high-confidence sham-tail calibration or prospective power gate. GF3 full eight-root rerun completed. Reserved 610000..610063 and ARG-03-N seal untouched. REDESIGN_OR_PILOT_ONLY. Next: preregister analytic signed prior against pooled/target and source; vary gain/alpha and phase on separate development roots, measure actual per-pass signed-message amplification and saturation; test fresh architectures without engineered signed feature channels, parity symmetry interventions, and harder independently generated constraint systems. Match compute including source construction and use whole-system verification. Do not attribute this effect to learned BPD components without actual native intervention.
