# HC-BPD-03D: subspace-qualified transport

Executed on CPU, Python 3.13.5, NumPy 2.3.5, BLAS/OMP threads=1. Source commit 63c2b2a9153dac3db9871264fe24aadcb7c40236; verified Git blob db0c93edcf4e84fcdf3bd95b1a6782887c8a6b1a matches executed local bytes. Source SHA256 2fa65b22b9797251d4b8f7bf95315229554aa5d792c85c61080290fc3e04690f; results.json SHA256 0cfaf9c1e9148802b14ddec4ddd19b2acdae0a009a0fed2d68e87b7e06dfccc5.

Reproduce:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python subspace_transport.py > results.json
```

## Design
Six-dimensional known input subspace in a 32-dimensional state. Estimate an ambient-output restricted odd map from signed writes at dose .05; estimate the quadratic even response with ridge (.015) and truncate the coefficient matrix to output ranks 0,1,2,3. These are prediction ranks, not identifications of actual physical axes. Fit directions start with a complete orthonormal frame and then random directions. The 12-direction quadratic fit is underidentified (21 symmetric coefficients per output), so its ridge solution is a prior. Select smallest rank within .007 of the best RMS error on 24 separate tuning directions/doses. Compare all ranks and adaptive choice on 24 distinct final directions/doses, at horizons 1,2,4. Report mean across worlds of within-world RMS normalized by initial write norm, with full ambient prediction error. Each predicted recurrent step discards the previously predicted hidden component. Fit and gate observations have small isotropic noise; two-step gate and final trajectories are exact in simulator.

128 disjoint seed roots each for ordinary calibration, ordinary test, unseen three-axis mixtures, larger leakage, small leakage with strong hidden feedback/amplification, and cubic dynamics: 768 systems. Budgets 12,24,48 reuse these roots. Gate compares separate calibrated .975 quantiles of one-step residual, ambient leakage, and optionally two-step rollout error; no joint 95% or conditional error guarantee. Risk event is four-step RMS > .15, selected as an engineering target before the run. Gate probes are distinct from tuning and final probes. At 48 directions the fit requires 96 signed state transitions, tuning 24 one-step calls, gate 24 one-step plus 24 two-step trajectories (equivalently 48 additional transitions if not sharing prefix). Final evaluation adds 24 four-step trajectories. These are simulated calls, not native runtime measurements.

## Results
Ordinary held-out mean four-step error:

| Fit directions | Linear | Rank 1 | Rank 2 | Adaptive |
|---:|---:|---:|---:|---:|
| 12 | .21203 | .14227 | .12817 | .13323 |
| 24 | .21194 | .08938 | .03915 | .03854 |
| 48 | .21189 | .07974 | .01520 | .01496 |

At 48 directions, adaptive selected rank one in 69 ordinary test systems and rank two in 59. For all 128 three-axis systems it selected rank three; mean four-step error .05222 vs .20237 for fixed rank two. Nonetheless seven high-error three-axis systems pass the closure gate.

48-direction gate thresholds: one-step residual .02740005; leakage .04124030; two-step error .02617241.

| Panel | High-error worlds | One-step gate accepted | High-error accepted | Closure gate accepted | High-error accepted |
|---|---:|---:|---:|---:|---:|
| Ordinary | 0 | 125 | 0 | 123 | 0 |
| Three-axis | 8 | 123 | 7 | 123 | 7 |
| Large leakage | 28 | 8 | 0 | 7 | 0 |
| Hidden feedback | 101 | 126 | 99 | 33 | 11 |
| Cubic | 68 | 0 | 0 | 0 | 0 |

Hidden feedback is the critical failure: one-step measurements of the restricted map and leakage are insufficient. A two-step check sharply reduces false acceptance but still accepts 11 high-error systems. At lower budgets the noisier fitted map widens the thresholds, producing substantially more false acceptances; at 12 directions 110/114 high-error feedback systems pass closure. Cubic dynamics can explode over four steps at larger doses, yielding heavy-tailed errors (mean ~2.17 million normalized units); this is an intentional out-of-family stress panel, not a model of language-model state magnitude. All cubic worlds are rejected at 48 directions, including those below the risk threshold. Raw means should not be interpreted as typical cubic errors.

## Exact non-identifiability witness
Let input subspace U=span(e1). A=[[.8,0],[.1,0]], B=[[.8,2],[.1,2]]. A and B agree on every input in U, including the full ambient one-step output. For input e1, both output (.8,.1). After two steps A gives (.64,.08), B gives (.84,.28); after four A gives (.4096,.0512), B gives (2.2736,1.4112). Neither one-step restriction nor its exact leakage identifies future behavior when U is not invariant. This is a deterministic algebraic counterexample, independent of the synthetic sampling.

For block linear transport J=[[A,B],[L,C]], a projected state x evolves with hidden feedback terms B C^k L. The one-step probe identifies A,L but cannot determine B,C. In particular the first hidden correction at two steps is BL. Zero leakage gives invariance for a linear map; small leakage by itself supplies no uniform multistep bound without additional control on hidden growth and return. For nonlinear maps an analogous bound needs a tube-local leakage and Lipschitz or incremental stability bound, or direct trajectory qualification. Polar factors of PJP alone miss this memory.

## Disposition
The reduced-rank predictor passes a synthetic prediction sanity check at 48 directions on the ordinary panel. No gate is qualified to certify arbitrary shifted dynamics or safe adaptive stopping. The analyst authored the generator and estimator; seeds are disjoint but not externally sealed. The dimension, doses, ranks, regularizer, cutoff and gates are choices, not power-optimized. The experiment has no native model, SAE, or parameter-level result.

03E: expand the basis with observed leakage directions (block Krylov/Kalman-style reachable subspace), qualify full ambient and behavioral trajectory errors on disjoint fresh directions and multi-horizon roots, compare fixed and adaptive basis at equal total transition budget. Test delayed feedback adversaries whose first two readouts agree; retain this panel as development only. Derive bounds with independently stated assumptions and explicitly abstain when closure remains unqualified. Native reader receipt adaptation and HC-BPD-01 sealed replication remain outstanding. No changes to their gates.
