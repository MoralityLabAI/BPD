# CTC-01 development-only CPU pilot

Reference: Aaronson and Watrous, *Closed Timelike Curves Make Quantum and Classical Computing Equivalent*, arXiv:0808.2669 (2008), especially §§3, 4.3, 5. https://arxiv.org/pdf/0808.2669

## Reproduce

Python 3.11+ with NumPy and SciPy (original versions are in results.json).

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ctc01.py --output results.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python learned.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v
```

`results.json` contains all 96 explicit graph cases (24 seed/size roots, each with four related family variants), eight analytical rare-event cases, seven independent-product cases, and six coupled cases. `learned_results.json` contains 108 independently seeded sampled parity fits, each evaluated at three nested budgets (324 rows). All are development pilot cases; no confirmation cohort is created or unsealed. These are finite mathematical simulations, not model-causal evidence. No model weights, GPU, API, or QPU required. All recorded runtime values are single-host exploratory timings, with operator construction charged for numerical solvers; generator, score computation and output vector construction for exact orbit traversal are excluded. No end-to-end speedup claim. Graph representation is explicit O(N); no claim of polynomial time in log N.

## Graph results

Pass: nonnegative (tolerance 1e-8), mass within 1e-6 of unity, readout absolute error <= 1e-3, stationary L1 residual <= 1e-7. These checks do not certify distance to a particular stationary distribution in general. Initial-basin readout and universal recurrent consensus are separate tasks; the 24 disagree cases are valid initial-basin tests but are undefined for universal CTC readout. Independent construction oracle checked against exact orbit and reverse indegree pruning. Direct Abel z=1e-6/N; GMRES restart 16, eight restart cycles; Anderson/DIIS memory 5, 128 iterations; Cesaro 256 steps.

| Method | Pass/96 | Readout-only pass | Median us |
|---|---:|---:|---:|
| exact orbit | 96 | 96 | 20.30 |
| direct Abel | 96 | 96 | 450.02 |
| Cesaro | 0 | 1 | 1151.57 |
| GMRES | 24 | 69 | 11363.70 |
| Anderson | 40 | 40 | 5698.91 |

GMRES stationary residual passed all 96, but only 24 valid distributions. Reverse-prune certified 72 agreement cases and abstained on 24 conflicting cases. Direct Abel max readout error 5.313e-7. No implicit numerical solver beat exact orbit on both observed accuracy and time here.

For deterministic graph distance-to-cycle h and maximum D, h^T(I-P)mu=mu(transient). Therefore mu(transient)<=D||mu-Pmu||_1/2 for normalized probability mu. Sharp on uniform transient chain. Rare stochastic absorption replaces D with max expected hitting time, which can diverge. For eps=2^-40, all-wrong delta distribution residual=2eps=1.819e-12. Analytical Abel at z=1e-6 gives correct mass 9.095e-7; 95% absorption requires 3,293,842,468,475 steps (analytical, not executed).

## Compact observables

Product chain parity from independent equilibrium marginals is exact to 2.78e-16 through 16 bits; larger sizes only factor calculation and analytic storage accounting. Rate and bias parameters chosen to avoid a trivial half-parity limit. Local stationarity checks are explicit for k<=16. Shared reset control preserves all marginals at 1/2 but introduces correlations; independent parity prediction .5 is wrong by >.36. For even k and symmetric flip rate a, reset c, parity sign phi satisfies P^T phi=(1-c)(1-2a)^k phi+c, so stationary parity mean is c/[1-(1-c)(1-2a)^k]. Explicit coupled iteration checked k<=12.

Sampled observable closure estimates the two parity flip rates from balanced independent sign-conditioned transitions and solves their 2-state equilibrium. True generator parameters are withheld from the estimator, though the parity feature and sampling access are supplied. This is an oracle-feature pilot, not feature discovery or model training. Pass is absolute probability error <=.02. At the smallest reset rate the 262144-transition budget passes only 14/36 cases, illustrating the sampling cost of small spectral gaps. Nested budgets are repeated measures of the same root; do not treat all 324 rows as independent.

## Proposed CTC-02 for BPD/LoopScope

1. Generate disjoint finite pointer/Boolean-world roots with exact readout and all-cycle consensus checks. Add coupled observables and rare transition controls. Freeze generator and budgets before evaluating.
2. Compare analytic cycle/graph and factor baselines; learn candidate observable dictionary B from training-only traces. Fit one-step closure P^T B≈BK; hold out roots, observables and deeper structures. Measure sup or certified closure error and conditioning, not only mean squared residual. Include matched random-feature controls, equal information budgets and all failed fits. Count data acquisition, training, solver time and memory.
3. Inkling-2-Mini API-only stage: same input, bounded tokens, forward CoT vs BPD vs observable hints vs sham hints with exact solver checking. This cannot establish native activation closure. Native LoopScope stage uses authorized local checkpoints/activations only; run repository's EvalMath preflight on independent development-unit effects and matched sham variation before any model-causal claim, then preserve sealed confirmation roots.
4. Reject progress claims if the learned method loses to graph or analytical observable baseline at matched resources. Separate oracle-feature and discovered-feature results, end-to-end runtime and exact certificates.

Scope: standalone local development pilot; no repository or model state changed. The learned experiment used simulated transitions rather than a transformer. No native mechinterp preflight was run because there is no intervention or model-causal effect in this pilot.
