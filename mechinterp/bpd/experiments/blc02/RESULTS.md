# BLC-02 development receipt, 2026-12-04

CPU only; 16 independent synthetic teacher/student roots; 112 arm fits; 4,096 held-out-within-root examples (98,304 bit/visit observations per arm); no confirmation data, model weights, or native transformers. Seven fixed arms, equal minibatches and initializations; standardized rank-4 auxiliary heads. Teacher Jacobians are privileged training data. Student test receives only input. See REGISTRATION.md for the fixed protocol.

| Arm | Early bit accuracy | Equal-dose finite nullspace MSE | Corrupted bits |
|---|---:|---:|---:|
| task_only | 82.8023% | n/a | n/a |
| forward | 83.0282% | .01503308 | 502 |
| backward | 83.0953% | .00353422 | 236 |
| joint | 82.6945% | .00407192 | 242 |
| rrr | 82.6619% | .00630857 | 331 |
| sham1 | 82.8837% | .01463247 | 508 |
| sham2 | 82.6742% | .01474473 | 497 |

Primary joint-minus-RRR +0.032552 percentage points, 7 positive/9 negative roots; root SD .75457 pp. EvalMath strict exit 2: REDESIGN_OR_PILOT_ONLY; observed worst sham 1.33464 pp, 95/95 upper sham floor unavailable (16 < 59 roots); mean effect below 8pp minimum; heldout unsealed. Hypothetical 64-root resolution estimate 8.26425pp is conditional planning only; no confirmation release. No inference of equivalence. All seven arms, six visits, and 16 roots included in pilot.json and summary.json. No model or hyperparameter selection. Training task is terminal sign prediction at fixed visits; no real adaptive halting. Eight-dimensional student is a tied tanh RNN, not a transformer.

Finite intervention at teacher visit 2: rank-4 feature nullspace projected Gaussian, raw L2 dose .25; 16,384 answer bits per arm; all recoveries zero by construction; max dose error 8.33e-17, max feature change 3.89e-16. Audit: 98,304 scalar centered-difference checks, max error 8.196e-10; full-head clean replay error zero. No statistical or confirmation claim for secondary diagnostic. The joint method's lower damage than random is descriptive, and backward-only has the lowest mean MSE and corrupt count. These are analytic teacher features, not a learned student-causal discovery.

## Geometry correction and next objective

Write W=E_h[C(h)^T C(h)], where C is the derivative of the terminal observable. For a fixed orthogonal rank-r projector Q, isotropic displacement of exact norm d in ker Q independent of the state has covariance d^2(I-Q)/(H-r). The expected squared first-order output change is d^2 tr((I-Q) W)/(H-r). The top eigenvectors of W minimize this quantity. This is the appropriate first-order objective for the registered raw L2 nullspace intervention. The covariance-weighted operator P^(1/2) W P^(1/2) instead optimizes a whitened reachable-perturbation objective when the relevant gradient and perturbation distribution factorize or W is fixed. In nonlinear dynamics the expectation of products need not equal the product of expectations. Finite perturbations can depart from the first-order approximation. No strict temporal compaction follows from BLC-01 conservation.

BLC-03 proposal: direct distillation of finite counterfactual response rather than auxiliary spectral coordinates. In the shared input space, compare teacher/student output differences on matched perturbation pairs, using identical base examples, extra teacher query count, training steps and evaluation information. Include ordinary paired output KD (same two teacher outputs) as the information-matched control, as well as task-only and shuffled directional response labels. Difference-loss adds reweighting when both endpoint labels are already present; any advantage must exceed this strong baseline. Measure early exact-answer accuracy and counterfactual error on independently generated directions, with physically matched sham controls and at least 59 independent sham roots before confirmation. No confirmation authorization.

## Reproduce

Python 3, torch 2.10.0+cpu, numpy 2.3.5. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py`, then `python audit.py`, and `python preflight.py --pilot pilot.json --strict --out preflight_result.json` (expected strict exit 2). EvalMath pin: https://github.com/MoralityLabAI/EvalMath/blob/3c9afc089d4e3ef57b876d19952a270fe44944dc/skills/evalmath-mechinterp-power/scripts/preflight.py ; source from BLC-01 receipt. Frozen source hashes in FROZEN_SHA256.txt. No hosted CI run claimed.
