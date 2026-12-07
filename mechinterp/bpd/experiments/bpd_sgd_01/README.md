# BPD-SGD-01: stochastic parameter dynamics

Source: Francis Bach, [Asymptotic analyses of stochastic gradient descent](https://francisbach.com/asymptotic-analyses-of-sgd/), 2026-12-06. Evidence class: SYNTHETIC_ONLY. No sealed data accessed. No native checkpoint loaded.

## CPU replay

Python 3.13.5, NumPy 2.3.5 used for the first local replay. From this directory run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python gym.py > receipt.json`. Exit status 0 requires all eight gates. The gates were chosen for a constructed pilot, not an independently registered confirmatory study. Seed 20261207, 16384 replicas. Local elapsed 1.53 s, peak RSS 189752 KiB (measurement, not a hard limit). Source SHA-256 b6a01dc9d402f4c72d6a90fa5b8a09677930e4183473bf58193ff9b1652b834a. Source blob ac47bc664902c3f0b46ce2152acd031a35096064.

## Equations and scope

For positive-definite symmetric H and iid additive gradient noise Q/batch, A=I-lr H. Discrete stationary covariance V solves V=A V A^T+lr^2 Q/batch. Leading SDE covariance C solves H C+C H=lr Q/batch. In the eigenbasis of H, V_ij=(lr^2 Q'_ij/batch)/(1-a_i a_j); no commutation assumption. Finite-time covariance starts at zero and follows the discrete recurrence. The code compares independent replicas with this finite-time target. It also checks a random orthonormal 2D projection, not learned BPD factors.

For a weighted stratified estimator sum_l w_l mean(g_l), projected trace variance is sum_l w_l^2 v_l/n_l. The greedy allocation chooses the largest marginal decrement w_l^2 v_l/[n_l(n_l+1)] until the equal-cost integer budget is exhausted. The synthetic lane weights [0.25,0.35,0.20,0.15,0.05] approximate the custom/general/proofs/procedural/repair proportions. The lane variances and means are constructed. Token costs, correlations, and gradient drift require separate tests. Fit allocation on separate calibration minibatches, freeze it before evaluation; report expected-gradient parity and variance in a held-out cohort.

For fixed random weight offset dtheta with covariance V, dh_(r+1)=J_r dh_r+K_r dtheta, S_(r+1)=J_r S_r+K_r and cov(dh_r)=S_r V S_r^T from fixed initial state. Fresh offsets have F_(r+1)=J_r F_r J_r^T+K_r V K_r^T. Cross-visit covariance is essential for shared weights. The fixture uses a linear stable nonnormal recurrence; shared variance can also cancel in other fixtures. No universal variance ordering is claimed.

## Native continuation

See [continuation results and reproduction commands](RESULTS.md) for the
bounded development run, failed gates, and compute allocation decision.

## Registered native continuation protocol

Stage C: locate and pin existing 7M Sudoku TRM checkpoint, BPD factors, physical weight sites, actual optimizer state if available, and native zero-hook parity receipts. Never access ARG-03-N sealed test. Start from fresh synthetic boards and a disjoint development cohort; log root IDs and content hashes. CPU FP32, one process, one BLAS/torch thread, externally enforced 6 GiB process-tree limit and 25 s per native worker (split work into separate bounded workers if needed). Fail closed on missing provenance, parity, or memory enforcement. Use float64 for the tiny covariance algebra.

Stage D: collect per-example projected gradients for fixed physical parameters. For factor matrix U with nonorthogonal columns, QR/SVD orthonormalize in the physical Frobenius metric, document rank/truncation and basis map. Stream mean/covariance via Welford; never materialize full parameter covariance or Hessian. Use HVPs to estimate projected curvature. Check symmetry, PSD of covariance, stability of the projected optimizer dynamics and residual leakage ||(I-PP^T)HP||; report leakage and expand subspace if required. Compare full-factor, shuffled-factor and rank-matched random orthonormal controls. A projected Lyapunov model is only exact for a closed subspace. Compare predicted covariance against independent short restart trajectories at matched continuous horizon and actual finite learning rates. No reuse of training roots for assessment. Separate fit and assessment seeds.

AdamW: log beta1/beta2, epsilon, decay, step index and moment state. First use a frozen preconditioner and augmented state (parameter and momentum), compute stationary covariance via discrete Lyapunov only if stable. Then compare against native changing moment state; linearize the joint optimizer update or report model failure. A checkpoint with no optimizer state permits a fresh controlled continuation only; do not infer historical covariance. SGD theory does not validate AdamW.

Stage E: pin Goblin lane manifest and a checkpoint if available. Use paired token-budget batches, target objective weighting and calibrated allocation with per-lane costs. Compare IID mixture, proportional, equal and covariance-aware strata. Independent held-out estimate of mean and covariance; separately check train loss, proof and repair behavior. Keep baseline sampling in place until objective parity and predictive value pass.

Stage F: instrument shared-parameter JVPs, propagate S or its low-rank action across visits 2/4/6/8/12; compare paired finite perturbations against shared and resampled covariance models. Test multiple amplitude scales for linearity and include cancellation, expanding and nonnormal cases. Record delivered physical norm, activation covariance, logit covariance, per-visit parity and runtime. For perturbation directions drawn once per root, preserve them across recurrent visits. Separate fresh-noise control. Report covariance errors and predictive intervals; no label-derived direction construction on assessment roots.

Stage G/H: freeze native intervention and direction ranking on development roots; compare covariance-aware selection to magnitude, curvature, shuffled BPD, random rank/norm matched edits, and no-op at equal forward budgets. Primary endpoint paired correct repair per independent root, with harms on originally correct roots and matched delivery recorded. Secondary uncertainty calibration on error labels, with root-level held-out Brier/log loss and reliability; uncertainty alone is not evidence of causal repair. Use root-level paired bootstrap or exact paired test, stratify by task family, record all fit seeds and control multiplicity. Run EvalMath power preflight using observed discordances and between-fit variance. If no validated EvalMath interface is available, record a proposed allocation recommendation separately rather than inventing an official verdict. Candidate recommendations: ADD_FRESH_ROOTS when root variance dominates, ADD_FIT_SEEDS for fit variance, RESAMPLE_SPLITS for split sensitivity, REDESIGN_INTERVENTION for delivery or negative control failure, READY_FOR_CONFIRMATION only when frozen gates and power pass. No sealed confirmation without explicit authorization.

Deliver per-root receipts, provenance, source hashes, resource accounting, tests, failure reasons and a draft PR. No native or confirmation claim from this synthetic pilot.
