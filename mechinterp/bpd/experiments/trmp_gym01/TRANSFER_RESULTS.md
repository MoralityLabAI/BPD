# TRMP-GYM-07A/B: transferred dictionaries, stale gradients, dose tuning and signed-coordinate alignment

Executed CPU PyTorch 2.10.0+cpu, Python 3.13.5, SciPy 1.17.0, one thread. Source blob hashes for transfer.py and dose_control.py match executed files. Compact root totals, source costs and raw receipt hashes are in receipt_transfer_compact.json; full raw JSONs and dependencies are supplied in the chat archive.

```sh
python transfer.py --roots 8 --seed 2500000 > receipt_transfer.json
python dose_control.py --roots 8 --tune-roots 4 > receipt_dose.json
```

## Protocol
400-parameter pointer-walk model, eight base updates. Fit source rank-two coalition dictionary once on permutation graphs: 32 source development episodes, independent query batches and 24 atoms. Also construct an initial dictionary, rotated fitted dictionary, random dictionary, and 24 rank-one atoms from source gradient SVDs. Mean source gradient uses 32 independent permutation batches at original source weights; blend uses .75 normalized target gradient + .25 normalized source mean, then normalized rank-two SVD. Source information is not free. Source training and evaluation task labels independent. Four targets per root: random successor mapping or a long tail entering a short cycle, each at original checkpoint and after four further permutation-training updates. Target repair depth six, 18 nodes; evaluate 128 new 32-node graphs at depth ten. Python pointer walks independently verify every target label. No claim of new semantic task family: topology shift in same pointer-walk objective. Four targets nested within base root, not independent roots. Max message-matrix drift Frobenius .3652.

Each active arm makes 16 edits, same norm .055 in 07A. K=1,4,16 calls to truncated training gradient at evenly spaced update indices; reuse each chosen direction between calls. K=0 source-only prior/coalition and noop. Check rank bound and unit norm at each direction selection; repeated identical directions preserve bound for individual edits, cumulative rank may grow. Full-gradient arm refers to unrestricted matrix rank, not full-horizon differentiation (all target gradients have four retained rounds). Source-only arms use no target training gradients; no test labels enter edits. Gauge diagnostics use extra target gradients solely for audit, not selection. No fallback observed. Time includes repair and recorded source construction once per four targets; common base training, checkpoint drift, target generation/evaluation, calibration for the separate gauge experiment and test auditing excluded. Single timed runs; not equal total CPU.

## 07A: 8 roots 2500000..2500007
| Arm | K=1 node acc | K=4 | K=16 |
|---|---:|---:|---:|
| SVD2 | 47.92% | 70.34% | 82.75% |
| Unrestricted | 47.84% | 72.44% | 84.24% |
| Initial | 58.94% | 66.99% | 69.45% |
| Fitted | 56.28% | 71.38% | 76.44% |
| Rotated | 53.91% | 65.59% | 66.10% |
| Random | 49.31% | 56.70% | 57.20% |
| Source gradient atoms | 53.36% | 68.12% | 70.46% |
| Source gradient blend | 49.01% | 72.68% | 80.91% |

K=0 noop 47.85%, source SVD 52.98%, source coalition 54.56%; graph solve fractions 2.12%, 3.10%, 4.39%. K=1 fitted vs SVD2 +8.35 pp (7/8); initial vs SVD2 +11.02 pp (8/8), suggesting stale-update scale confound. K=4 blend vs SVD2 +2.34 pp (8/8), exact graph 15.31% vs 10.50%. K=16 fitted loses -6.31 pp. Source costs: fitted 273.21ms, initial .352ms, source mean 42.42ms, source gradient atoms 43.12ms. At K=4, charged per-target fitted 74.21ms vs SVD2 5.41ms, blend 15.99ms. Source fit costs are not recouped by observed per-target repair latency; report source overhead and repeated-use accounting, not matched CPU.

## Signed hidden-coordinate gauge positive control
A signed permutation P preserves elementwise tanh equivariance. Transform hidden-to-hidden weights PWP^T, encoder Pe and head HP^T. Verify max output error 4.77e-7 and corresponding gradient error 2.98e-8. Estimate signed permutation via Hungarian assignment maximizing absolute cross-correlation of paired source and drifted target recurrent states on 16 source-family calibration graphs, no labels used by estimator. Exact recovery 12/12 coordinates for each of eight roots. Mean 1.013ms alignment+transport including calibration generation, two forward traces and assignment. Compare K=4 tail target after drift:
| Arm | Node acc | Exact graph |
|---|---:|---:|
| Unaligned | 72.36% | 8.79% |
| Estimated transport | 80.83% | 9.77% |
| Oracle transport | 80.83% | 9.77% |
| Direct SVD2 | 76.40% | 3.52% |

This tests engineered signed permutation plus small checkpoint drift, not arbitrary cross-model latent alignment or rotation; tanh is not equivariant to general orthogonal bases. Exact estimated/oracle match on all eight roots. No separate timing-matched alignment arms; source fit cost excluded from alignment-only ms.

## 07B: tune edit sizes independently
Four development roots 2600000..2600003, 4 candidate norms .005/.015/.03/.055 for each of 5 policies and K=1/4. Choose smallest mean depth-ten development loss; freeze selections and run fresh 8 roots 2700000..2700007. Depth-ten development evaluation is permitted tuning access and separate from fresh roots. This is access-matched, unequal dose for K=1, not proof of causal mediation across different root sets. For K=1 all selected .03 except initial .055. K=4 all select .055 (search boundary, wider tuning needed). 
| Arm | K=1 node | K=4 node | K=4 exact | K=4 charged ms |
|---|---:|---:|---:|---:|
| SVD2 | 64.85% | 77.69% | 19.70% | 5.15 |
| Unrestricted | 65.67% | 80.51% | 24.66% | 5.07 |
| Initial | 62.97% | 71.59% | 12.18% | 5.64 |
| Fitted | 64.94% | 78.89% | 20.43% | 75.70 |
| Source prior | 63.08% | 79.69% | 28.25% | 15.09 |

Fitted K=1 vs SVD2 +.09pp (3/8), K=4 +1.21pp (5/8). Source blend K=4 +2.01pp (6/8), exact +8.55pp over SVD2, while unrestricted wins node accuracy and source prior wins exact graph on aggregate. Need exact-graph root-paired primary endpoint, source sample-count/shuffled-prior controls, tune prior mixing and block norm on development only, compare equal target-gradient calls AND cost, including source cost, rather than claiming a learned decomposition. Stale gradients reused for 16/4/1 edits may overshoot; strong baseline should also compare block-normalized trust-region updates and independent validation under a charged query budget.

## EvalMath decision
REDESIGN_OR_PILOT_ONLY. 8 main roots, 4 tune roots, 8 fresh roots, smoke 2499000 excluded. Nested targets and nodes are not independent. Main stage 27 policy-access conditions plus 4 gauge arms; tuning 40 configs, 10 fresh conditions. Exploratory threshold and sham-tail power unresolved. No confirmatory or native BPD/TRMP claim; reserve 610000..610063 and ARG-03-N seal untouched. Main-run CPU 28.485s excluding smoke, peak RSS 355724 KiB. Next: cheap reusable source gradient prior versus target-only trust-region and randomized/source-label-shuffled controls on harder genuinely different constraint families (XOR consistency, multi-relation composition), budget-matched and whole-instance verified. Source dictionary is not currently justified at this scale.
