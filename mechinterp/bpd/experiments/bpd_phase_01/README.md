# BPD-PHASE-01

Synthetic CPU development pilot inspired by Wei, Zampetakis and Sous, arXiv:2611.38278 (2026). This is an adaptation, not a reproduction of the authors' five datasets. Source: https://arxiv.org/abs/2611.38278 and https://jwei302.github.io/extrapolation/.

## Replay

Python 3.11+ with NumPy, SciPy and scikit-learn. The exact certificate and offline audit use the standard library alone. From this directory:

```sh
python -m pip install -r requirements.txt
python run.py
python exact_bound.py
python audit.py
```

The archived run used the versions in `receipts.json`. `protocol.json` was written before model execution; this was an unsealed development run. `run.log`, `time.log`, `receipts.json`, `exact_certificates.json` and `audit.log` preserve the observed outcomes. SHA256SUMS authenticates bundle integrity, not external provenance. A rerun can vary numerically by platform. The six-test audit expects the archived outcomes (including the RFF miss), rather than enforcing that every future stochastic refit reproduce the same count.

## A. Synthetic physics

Eight independently generated parameter sets with critical point in [-0.045,0.045], quartic Landau potential and a smooth temperature-dependent offset. Training region T in [0.15,0.95]; held-out T in [-0.85,-0.05]; m in [-1.5,1.5]. Train 384 uniformly sampled points with Gaussian observation noise, score against noiseless functions via 30x30 Gauss-Legendre product quadrature. All methods see the same samples per seed. Fit degree-four total-degree Legendre regression, fixed random Fourier features with intercept, fixed-kernel GP, and a tanh MLP. No hyperparameter search. The degree-four class exactly contains the truth; RFF does not. Critical point uses a single upward curvature crossing at m=0, a local proxy for symmetry-breaking; the predicted global grid minimum is evaluated separately. This distinction matters for asymmetric predictions. No ranking across physics or neural architectures is established.

The polynomial localized 8/8 critical points within absolute tolerance 0.05; GP 2/8; RFF 2/8; MLP 1/8. The MLP had the lowest median target-energy MSE, the polynomial the lowest order parameter RMSE. One RFF residual violated its feature-space amplification bound by a factor of 1.3234. This is a class-misspecification example, not a failure of the generalized Rayleigh-quotient theorem.

## B. Certificates

For features phi, let B=E_P[phi phi^T], A=E_Q[phi phi^T]. If B is positive definite and residual r=w^T phi, then MSE_Q <= gamma MSE_P when gamma B-A is positive semidefinite. The floating proposal computes the squared largest singular value of the target design after whitening the weighted source design, and returns the worst-case witness. A conditioning guard abstains for source design condition >1e8. No target labels enter the proposal. RFF quadrature and the SVD are numerical, with no certified roundoff/quadrature margin. The fit includes an intercept and the RFF residual does not generally lie in the span; the RFF results are diagnostic only. The arbitrary exact-class residual and worst-case witness checks passed for 16/16 fitted feature maps.

`exact_bound.py` independently constructs rational continuous-uniform monomial moments over source-normalized rectangles and checks strict positive definiteness of gamma B-A by exact Schur complements. The integer upper 644171 (numerical proposal 644170.0898425743) passed on the main physical geometry; all eight gap-specific upper bounds also passed. All positive rational pivots are archived. A positive pivot sequence proves this matrix inequality by LDL elimination in rational arithmetic. This is a Python exact-arithmetic check, not a Lean theorem or a verified implementation. It controls mean-square energy residual, not critical-point error. Exact uniform-domain integration for polynomial moments differs from numerical quadrature of RFF functions.

Distance experiment holds source width and target fixed, varies the gap, and estimates numerical gamma. Log-log slopes use log(1+gap/width) and are descriptive over eight gaps, not asymptotic exponents or fitted empirical-error scaling. RFF uses one frozen feature seed for the sweep.

## C. Paired reasoning control

64 training roots and 64 fresh test roots per seed (512 of each overall). Each root is a random permutation chain of length 12-48. Shallow budgets 20-60% of known length; deep budgets 80-140%. The open world traverses to completion, the blocked world stops at floor(0.75 L). All observable shallow progress and success are identical across worlds. Given the privileged chain length, linear regression on shallow normalized progress recovers the open-world threshold perfectly; a constant direct success classifier has 1/3 open-world accuracy. The same structural model generates 2/3 blocked-world false positives. Across equally weighted hidden worlds the Bayes classification error for this observable input is 1/3. This is an identifiability control, not evidence that a transformer has learned a useful progress signal. An input feature exposing the hidden gate would invalidate the indistinguishability assumption.

## D. Next stage: BPD-PHASE-02 frozen activations

Suggested integration path: `mechinterp/bpd/experiments/bpd_phase_01/`. Do not merge the synthetic results into model-level evidence. Run an independent stage on frozen traces from pointer chase, Boolean repair and Sudoku before including Lean proofs. Use root-disjoint fit/development/confirmation splits, fix root selection before readout, and count independent roots rather than loop states. Register an observable shallow progress target (e.g. number of verified correct state transitions, residual to a checkable constraint, or a separately frozen probe). Reject progress features that expose future outcomes or oracle-only hidden state. Compare a constant/empirical baseline, direct outcome predictor, polynomial/RFF surrogates, BPD subspace and dense/random subspaces with matched dimensions. Include paired hidden-gate, shuffled and delayed-transition controls. Measure future solve probability, critical depth error including abstention, progress RMSE, calibration, certificate coverage where admissible, and intervention harm on already-correct roots. Record true target-region feature availability and distinguish pre-inference features from features extracted only after deep execution. Charge feature collection, SVD, and fallback to runtime. Use group-wise split resampling and independent fit seeds; require fresh confirmation roots before any advancement. The user has not supplied frozen activations or authorized a remote write in this turn; no actual model checkpoint, Lean or EvalMath invocation occurred. Local verdict: SYNTHETIC_PILOT_ONLY.
