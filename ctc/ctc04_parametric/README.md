# CTC-04: parametric equilibrium learning and circuit-aware symbolic certification

Standalone synthetic CPU development pilot following CTC-01/02/03. Inspired by Aaronson and Watrous (2008), https://arxiv.org/pdf/0808.2669. The experiments address ordinary sampled transition systems. No physical closed timelike curves or complexity-class equivalence in ordinary computation is claimed.

## Reproduce
Python 3.11+, NumPy 2.3.5, SciPy 1.17.0, PyTorch 2.10.0 CPU (versions observed on this host). From this directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
python experiment.py new_results.json
python symbolic_audit.py
python replay_check.py
```

`initial_results.json` is the original run; `replay.json` is the same-host repeat, after exposing already-fitted witness coefficients to the separate auditor. All 48 non-timing rows exactly reproduced. `symbolic_results.json` is the structured-world circuit-aware audit. `tests.txt` records 5/5 tests. SHA256SUMS covers sources, protocol, raw data and receipts. The symbolic audit was an exploratory follow-up chosen after the primary pilot; it reuses the 24 structured roots and must not be treated as independent confirmation.

## Primary result
24 independently generated roots, with 48 paired views. All methods receive shared training data of 20,480 logical transition samples per root. Forward simulation uses an independent matched budget. Evaluation of learned witnesses uses 4,096 extra independent uniform-source transitions. The oracle is analytic and hidden from the actual solver; the privileged hidden basis baseline is explicitly labeled. Logical simulator calls are not external model API calls. All roots included, no tuning on a separate confirmation set.

| Arm | Structured passes/24 | Scrambled passes/24 | Structured median absolute error |
|---|---:|---:|---:|
| Forward | 19 | 19 | .00695 |
| Sparse Walsh | 16 | 1 | .00927 |
| Privileged hidden basis | 14 | 14 | .01088 |
| Neural MLP | 3 | 1 | .09272 |
| Frozen MLP | 3 | 2 | .18349 |
| Task only | 2 | 2 | .18456 |

A pass is a valid probability with absolute error <= .02. Forward results are repeated across paired encodings because task and latent dynamics are identical, so there are 24 forward outcomes, not 48 independent observations. Sparse Walsh recovers all hidden masks in 22/24 structured roots. At 20 bits, its 568-byte witness compresses a full FP64 state-vector representation by 14,769x. This is stored witness size, not working memory or runtime; it excludes the generator, temporary feature arrays and samples. The MLP's witness occupies 3,992 bytes at 20 bits. Median Walsh fit plus sampled validation time is 42.0 ms on structured views versus 10.4 ms for forward simulation, excluding separate sample acquisition, encoding and privileged exact audit. Timing is host-specific. Median shared sampling and encoding are 6.0 and 17.8 ms. Forward simulation samples and computes during its measured time. Exact audit for 12-bit worlds uses all 4096 states and includes encoding, so it is not an inference-time cost of the sample-only solver.

Sample residuals are diagnostic: a mean or RMS on uniformly sampled transitions cannot certify the supremum of the conditional expected residual. Even privileged hidden bases have noisy fit coefficients. Median inverse norms for privileged bases are 2.65, 18.99, 163.07 by increasing mixing difficulty. This is a conditioning warning, not a demonstrated causal mechanism in a neural model.

## Circuit-aware symbolic audit
For canonical Walsh feature chi_m, the known invertible GF(2) canonical-to-latent map supplies its latent parity mask n. On the latent channel, P chi_n = (1-c)(1-2a)^popcount(n) chi_pull(n) + c chi_n(reset). Therefore the Poisson residual g-Pg-f+q is a sparse Walsh polynomial. Its support spans a subspace of rank d over GF(2). All 2^d values of the independent parities are achievable; enumerate those assignments, rather than all 2^k states. This computes the exact mathematical supremum with FP64 coefficient/evaluation rounding, not a formally interval-certified numerical bound. The oracle-reconstruction tests check agreement at 1e-10 or better. The compressed audit matched the original exhaustive audits on all 12 structured 12-bit roots. In 12-bit worlds rank 6–7 requires 64–128 assignments; in 20-bit worlds rank 7–8 requires 128–256. 20-bit median symbolic audit time .55 ms. Seven of 24 structured roots pass the <= .05 audit threshold (4/12 small and 3/12 large). None of the slow roots pass. The auditor has privileged circuit access; a black-box model API cannot supply this exact certificate without further assumptions. The method is exponential in residual support rank, which may grow with problem difficulty.

## Next research direction
CTC-05: expose a small executable transition circuit for certification while hiding its latent basis from the solver. Compare sparse polynomial observable discovery and multiplicative neural encoders against matched forward and symbolic baselines. Test on nonlinear Boolean and pointer worlds; use fresh disjoint roots and retain all failures. For slow mixing, estimate shared circuit parameters from independent transitions and measure the inverse norm, rather than relying on subspace recovery as a proxy for output accuracy. Explicitly count fit, verification, rejected cases, and fallback rollout. Only after a positive synthetic development result consider an Inkling-2-Mini API pilot. Native model-causal tests require the repository's independent preflight and authorization for protected cohorts. This bundle modifies no repository and does not consume API credits.
