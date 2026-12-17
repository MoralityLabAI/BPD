# HCM-BPD-01: projected trajectory irreversibility

Status: synthetic engineering pilot; native causal benchmark not run. Inspired by Rancati, Welling and Locatello, [Hamiltonian Causal Models, arXiv:2606.04822v2](https://arxiv.org/abs/2606.04822v2), revision 2026-11-29. The abstract and revision were verified; the full HTML text was inaccessible during preparation. Do not import their thermodynamic identification theorem into TRMs without checking the precise hypotheses.

## Replay

From the repository root with Python and NumPy:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python Manifold/gym/hcm_bpd01/gym.py

The script exits nonzero on a failed check. receipt.json records the local run with NumPy 2.3.5 (single BLAS thread, 0.83 s elapsed, max process RSS 97680 KiB). GNU time measures this process, not a hard process-tree memory cap. The 2048-draw fit and separate 2048-draw evaluation for the Gaussian log ratio form a seeded engineering fixture. Its reported Monte Carlo standard error is conditional on fitted densities, not a full confidence interval. All thresholds are engineering checks selected for this fixture; no statistical confirmation claim.

## Three distinct targets

1. Arrow: KL(P_path || reversed P_path), using stationary even-coordinate AR(1) as the exact reference. For a driven native process explicitly register the reverse protocol, initialization, clock handling and parity of coordinates before measuring; a raw reversed record is only a sequence-order diagnostic.
2. Intervention effect: KL(P_path under intervention || P_path under baseline). This is a statistical path-law discrepancy, not thermodynamic entropy production.
3. Direct conditional response: one-visit effect under a delivered state edit with fixed pre-state. In the linear Gaussian fixture the conditional KL per squared dose equals A_ij^2/(2 Q_ii). Two-step response includes mediated influence. This is a positive control equivalent to squared Jacobian entries in the linear case, not evidence of superiority.

The fixture includes an exactly reversible stationary null, a nonreversible multivariate directed chain, a scalar projection that hides irreversibility, an endpoint-matched pulse, and a mediated edge that appears only at two visits. The pulse is constructed analytically using the known transition, not a learned repair policy.

## Native execution protocol (pending)

Use a new development cohort; preserve every existing sealed split. Begin with the locally cached hash-verified 7M Sudoku TRM from LT-07 (BPD commit 7ee624416f8a2cf6a93a30ea56bcde94f6be5d2c, Manifold/gym/looptrace07_native/README.md). Reuse the existing native loader and watchdog rather than inventing a new checkpoint adapter. Check exact checkpoint hash, frozen BPD factors, hook path, model mode, dtype, seed, logical visit mapping, ACT clock and unedited parity. Use coupled recurrent state including both high and low states, and condition on input and visit. Native data absent from this initial bundle.

Stage N0: exposed boards only. FP32 zero-hook full-logit parity; measure requested and delivered vector for every intervention, enforce <=1% relative-L2 delivery error. Verify signed directions, pulse/persistent semantics, JVP/VJP against centered finite differences, and elapsed/RSS receipts. Reuse 25 s per arm and 6 GiB process-tree sampled RSS watchdog, or enforce hard cgroup/Job Object cap where possible and record which. Fail closed if missing evidence. BF16 failure in LT-07 makes FP32 the default. No GPU or QPU.

Stage N1: independently generated fresh roots, separate projection-fit, estimator-fit and dev evaluation splits by root (never by visit); no paired trajectories cross folds. Start with exposed engineering roots then a prospective development cohort of up to 128 roots after resource/parity gates. Define matched transition noise in the projected/full state with predeclared nonzero dose grid and fixed seeds; verify zero-noise behavioral reference separately. For paired interventions share random innovations to reduce response variance; for path-law density estimation use independent root/seed groups. Report dependence on noise level, projection dimension, window length, ridge and density model. Fit whitening only on train. Do not treat a deterministic or singular path law as finite-KL merely by adding numerical ridge. If noise changes the task substantially, label the estimator a noisy-surrogate diagnostic. Do not assign thermodynamic units.

Stage N2: compare A displacement, B signed finite difference/JVP, C time-direction classifier, D projected held-out Gaussian log ratio, E response of D to signed +/- perturbations, F D plus an uncertainty feature if calibrated. Measure E via central first difference and centered second difference, with a prespecified absolute score for ranking; a symmetric KL response can have zero first derivative even at a real edge. Report both derivatives, do not pick the favorable one after inspecting outcomes. Raw reversal classifier must control clock, start/end distributions, projection and schedule; include reversed order, time shuffle, reversible/nonstationary-null controls. Estimate control-vs-baseline path discrepancy separately. BPD subspaces can overlap, so projected response is not a physical parameter-space edge; register the orthogonalized basis, retained rank and reconstruction error. Distinguish immediate controlled effect from longer-horizon predictive response.

Stage N3: freeze metric, fit parameters and sign/dose selection before independently measuring intervention responses on dev. Compare rank correlation and precision at fixed edge budget against signed JVP, displacement, random directions, shuffled credit, visit-matched shams and dose/norm-matched BPD controls. Wrong-attractor label defined by frozen task success and repeated incorrect-state/logit pattern, never by the candidate score. Evaluate rescue vs sham, new breakage, paired net solve rate and token/visit cost at identical intervention budget. Compare with simple direct signed steering. Stratify by root and fit seed; use paired root bootstrap with full refits where feasible. Include effect-based EvalMath preflight with independent development outcomes and matched shams before interpreting performance or planning confirmation. Report power/compute verdicts only if implemented in the pinned EvalMath revision. Never open confirmation without explicit authorization and successful preflight; proposed 128 confirmation roots are a budget placeholder, not a power calculation.

Stage N4: optional coupled-state Jacobian diagnostics. Use implicit JVP/VJP for symmetric (J+J^T)/2, skew (J-J^T)/2, and symmetric part of J-I for a residual-flow proxy. Signed Hadamard probes must use matched seeded projections and fixed metric. For the discrete map, contraction is governed by singular values of J and products across visits, not the sign of its symmetric part. Validate with normal/nonnormal linear fixtures and report finite-horizon amplification, not physical energy dissipation.

## Required output

Save immutable configuration, seed/root manifest, input/checkpoint/factor hashes, exact Git commit, resource receipts, independent fit/evaluation diagnostics, full per-root paired outcomes and delivery records, null and counterexample results, and the pinned EvalMath preflight. An unsuccessful gate is a deliverable: retain raw failure evidence, halt downstream stages, and state exactly what remains.

No model inference, factor fitting, causal repair, GPU work, confirmation access or native HCM identification claim was made in this bundle.
