# CURV-01 — exact escort curvature and higher-order structure

CPU-only Stage A pilot for BPD, motivated by Morales, Marchal & Shimazaki,
[Curved geometry of collective neural activity across the mouse brain](https://arxiv.org/abs/2611.38947v1)
(2026), equations 1–5 and the efficient score in Supplementary Note 5; see also
[Aguilera et al. (2025)](https://doi.org/10.1038/s41467-025-61475-w).
This is an independent exact-enumeration implementation of the statistical mechanism,
not a reproduction of the biological data or deformed TAP inverse.

## Run

```bash
python -m pip install numpy scipy
OPENBLAS_NUM_THREADS=1 python Curvature/gym.py --self-test
OPENBLAS_NUM_THREADS=1 python Curvature/gym.py > curv01_results.json
```

The self-tests cover exact recovery at off-grid negative and positive gamma,
the flat limit, weighted score orthogonality, moment matching, positive support,
and 3- and 6-bit parity counterexamples. Run without -O so assertions are enabled.

## Model and identification

Binary coordinates x in {0,1}^n; F contains first- and second-order monomials.
Fix beta=1, q=F theta (zero intercept), and original paper curvature gamma.
Fit **escort probabilities**, log weights = (1-gamma) log1p(gamma q)/gamma,
with the continuous limit q at zero. Enforce 1+gamma q>0 everywhere.
The original gamma is reported; intensive gamma-prime=n gamma.
Do not compare different encodings, temperatures or feature dimensions without
calibration.

The first- and second-order moments are matched by damped Newton at each
gamma. At zero curvature the efficient escort score is the residual of
-q^2/2 after weighted projection onto the intercept and F; the extra escort
term -q disappears under projection. Estimate gamma locally by
E_train[s_perp]/E_flat[s_perp^2]. Profile the same residual statistic on
a fixed grid [-0.06,0.04], bracket and solve a unique observed sign crossing
with Brent. Grid search is finite and does not certify global uniqueness.
Abstain to flat on insufficient numerical information, multiple discovered
roots or lack of a feasible bracket. Numerical floor 1e-10 is not a statistical
confidence threshold. Exact oracle probabilities enter evaluation only,
except in the explicitly labelled exact-recovery arm.

## Pilot, post hoc development evidence

Six features, 64 states, 21 pairwise parameters, 22 curved parameters,
41 cubic parameters. Four coupling seeds (103,107,211,223), two coupling
SDs (0.08,0.30), three planted original gammas (-0.043,0,0.023), with
the same pairwise moments across gamma within each world.
24 exact cases plus 24 sampled cases; each sampled fit has 32,768 train and
32,768 test observations. RNG streams are paired across regimes within each
seed; four independent world roots, not 24 independent replicates.
Comparators: independent Bernoulli, flat pairwise maxent, explicit cubic
maxent. Higher-order moment RMSE, count cumulant and KL recorded separately.

Local run: NumPy 2.3.5, SciPy 1.17.0, single BLAS thread, 3.00 s wall,
123656 KiB peak RSS. Self-tests passed.

| Metric | Exact | Sampled |
|---|---:|---:|
| Profile unique root | 24/24 | 19/24 |
| Profile MAE conditional on root | 5.55e-12 | 0.0134814 |
| One-shot MAE | 0.00074343 | 0.0261169 |
| Pairwise mean NLL (nats) | 4.00961526 | 4.01126667 |
| Curved mean NLL (incl fallback) | 4.00960587 | 4.01126086 |
| Cubic mean NLL | 4.00960784 | 4.01167477 |
| Independent mean NLL | 4.07690307 | 4.07788379 |
| Curved improves NLL | 16/24 | 11/24 |
| Pairwise mean oracle KL | 9.38771e-6 | 4.62266e-4 |
| Curved mean oracle KL | approx 0 (roundoff) | 4.57468e-4 |

Max moment error 2.32e-13. Median flat efficient information 0.0188742.
Local Fisher SE at 32768 independent samples: median 0.04023. Approximate
median sample budget for 95% half-width 0.01 near zero: 2.04e6 independent
samples. This is an optimistic local information calculation, not a calibrated
interval. The mean sampled held-out NLL gain is 5.81e-6 nats, with a negative
mean for one of the four roots. No superiority, halting or neural mechanism claim.
Parity tests demonstrate score blindness even with perfectly matched moments;
they do not prove the entire curved family is globally incapable of every
parity-like distribution.

## Prospective next stage

Freeze new world seeds and effect floors before fitting them. Cross population
sizes 4/6/8/10, sample budgets, field sparsity, heterogeneous and mixed-sign
couplings, null and parity/off-family worlds, blockwise curvature. Evaluate
root coverage, false discoveries, interval coverage, sign error, held-out NLL
and high-order prediction by independent world root. Include model-mismatch
diagnostics, feature-coordinate changes, and pairwise-preserving controls.
Benchmark finite-difference scores and a separate exact KL profile as checks.
Gate large samples on a preflight information/power calculation.

For future BPD activation replay, freeze feature map and thresholds on train
roots, hold out prompts/boards/structural families, keep recurrent steps
within roots, and compare same-pass trajectories against depth, entropy,
state-delta, confidence, pairwise and matched-sham controls. Estimate effective
sample size with root-level bootstrap; never treat tokens, neuron triplets,
or recurrent passes as independent roots. Require held-out next-loop utility
prediction and a compute-matched intervention before promoting a controller.
Keep all existing ARG-03-N sealed-test restrictions. No model traces, GPU,
LLM rollouts or deformed mean-field/TAP implementation in Stage A.
