# TRMP-GYM-04A–C: matched rank-one repair on colored pointer walks

Executed independent CPU PyTorch fixture, not a native TRMP reproduction or a full BPDTrainer decomposition. Repository BPD interface inspected: pinned components.py and config.py at 25c31aa0dfc2f1a6525de11fea47d299bc221ecc. Local runtime cannot resolve github.com, so native imports were not tested. The optional --native path initializes the real TiedComponentLinear factors and checks a single ComponentIntervention against a direct matrix edit, but still uses the simplified fit objective below. Do not label these results native BPD.

Run at repo root:
```sh
python mechinterp/bpd/experiments/trmp_gym01/component_repair.py
python mechinterp/bpd/experiments/trmp_gym01/component_repair_early.py
python mechinterp/bpd/experiments/trmp_gym01/component_gauge.py
# Optional, untested in local execution:
python -m mechinterp.bpd.experiments.trmp_gym01.component_gauge --native
```
All committed source blob hashes match the executed files. Full raw receipts supplied separately as archive; hashes and root-level correct counts in receipt_component_compact.json. CPU torch 2.10.0+cpu, one thread, peak process RSS ~318 MiB. No GPU. The three campaigns consumed ~8.42 process CPU seconds excluding startup.

## Method
Random successor permutations and four colored node classes. Independent Python pointer walk checks every supervised target, node and depth. 400-parameter recurrent model, 12-wide state, shared message and self maps, supervised at depths 1–4 on 12-node graphs. Fit the 24 rank-one factors of the frozen shared message map with trajectory-wide masked-subset distillation, matrix fidelity and balancing regularizer, 40 Adam steps. Independent fit batches. Clean residual reconstruction is exact by algebra; the learned low-rank sum itself has nonzero residual. Simplified fit lacks native BPD causal-importance network, pass-mean nulls, adversarial minimality and full trainer. Repair uses separate 18-node graphs at depth 6, fixed four-step BPTT, 16 steps affecting only the message matrix. Final test on fresh 24-node graphs at depth 8, 128 graphs/root, all nodes evaluated. Model initialization and data split seeds differ across stages; 8 roots per stage. In a permutation graph, short cycles are legitimate, so depth is number of steps, not necessarily distinct nodes visited. The exact specialized solver is a structural ceiling.

Each non-noop arm sees the same repair minibatches and uses a Frobenius norm .055 parameter edit per step. Rank-one banks normalized before selection; assertions verify norm and rank. Each dictionary chooses the maximum absolute gradient projection with descent sign. Random-component control chooses a random learned atom, retaining descent sign; two independent random banks use 24 candidates. SVD has 12 candidates, a limitation corrected by comparing the 24-candidate initialized and rotated banks in C. Rank-one gradient oracle uses current top singular vectors of gradient. Full gradient uses same parameter-norm dose, unrestricted rank. Noop has no edit. The accumulated net displacement is not matched; activation-level dose and time are not matched. Full-gradient and rank-one-gradient controls compute the same training gradient; none sees test labels before evaluation. Bank construction, fit, base pretraining, graph generation and evaluation are excluded from repair-loop timing. Factor fit overhead ~55–59ms/root, compared with ~17–19ms repair loop. Ordinary full gradient is cheaper here.

## A: 64-step base ceiling
All arms reached 100% node and whole-graph accuracy. No error-repair claim. Learned factors lower loss from .02581 to .01565, random bank losses .01617 and .01587; unrestricted gradient .01256. Retain the ceiling as a negative control.

## B: 8-step deliberately undertrained base
| Arm | OOD node acc | NLL |
|---|---:|---:|
| Noop | 47.76% | 1.2420 |
| Fitted factors | 65.84% | .9037 |
| Random bank A | 53.35% | 1.1182 |
| Random bank B | 54.91% | 1.1169 |
| SVD | 64.06% | .9043 |
| Random fitted atom | 61.15% | 1.1275 |
| Gradient rank-one | 65.47% | .8263 |
| Full gradient | 77.78% | .7121 |

Factor bank vs random A +12.49 pp (7/8), random B +10.93 pp (5/8); vs SVD +1.77 pp (4/8, 1 tie), gradient rank-one +.36 pp (4/8), full gradient -11.94 pp. Whole-graph exact solve fraction for fitted factors .098%, full gradient 2.93%. Node accuracy is not equivalent to verified whole-graph solves.

## C: reconstruction-preserving gauge control
Fresh 8-step roots. Let V' = VQ and U' = Q^T U for an orthogonal component-space Q. The reconstructed matrix is unchanged before atom normalization; max measured absolute error 3.58e-7 across 8 roots. Subsequent normalized atoms define distinct rank-one edit menus, not a rotation invariant intervention. Both fitted and rotated dictionaries contain 24 candidates. Also retain the 24-atom initialization before behavior fitting.

| Arm | OOD node acc | NLL |
|---|---:|---:|
| Noop | 54.05% | 1.1873 |
| Fitted factors | 63.45% | .8684 |
| Initial factors | 64.38% | .8585 |
| Rotated fitted basis | 60.45% | .9884 |
| Random A | 55.95% | 1.0595 |
| Random B | 59.42% | 1.0412 |
| SVD | 64.38% | .8585 |
| Random fitted atom | 56.01% | 1.0852 |
| Gradient rank-one | 70.28% | .7950 |
| Full gradient | 88.71% | .6464 |

Fitted vs rotated +3.00 pp (6/8); vs initial -0.92 pp (1/8, 2 ties); vs gradient rank-one -6.82 pp (2/8, 1 tie); vs unrestricted gradient -25.26 pp (0/8). Whole-graph exact solves: fitted 0%, rank-one gradient 3.61%, unrestricted 35.16%. Initialized/SVD results nearly identical. This isolates useful weight-aware dictionary structure as a plausible explanation; evidence does not establish added value of behavioral factor fitting. Single gauge per root; multiple gauge nulls and activation-dose-matched controls needed.

## Gate and next work
Independent unit = teacher/data/initialization root, n=8 per stage, 3072 node-level observations per root nested in 128 graphs. Exploratory stage changes were driven by observed ceiling and initial controls. A/B 8 arms; C 10 arms; no prospective significance claim. Prior 2pp floor only a design reference. Sham variation and statistical resolution unresolved. Native-wrapper path pending, no BPD component-identity claim, no same-CPU comparison, no external corpus promotion. Confirmation 610000..610063 untouched; ARG-03-N sealed data untouched. REDESIGN_OR_PILOT_ONLY.

Prioritize a learned-component **selection** advantage over equal-candidate SVD-initialized and gauge-preserving banks and rank-one gradient, with the same rank, dose, per-pass write magnitude, cumulative movement and CPU budget. Optimize BPD decomposition for causal repair targets using independent development episodes, freeze before testing, and include whole-graph exact repair rather than node accuracy alone. If an exact task baseline and a cheap gradient update dominate, preserve the negative result.
