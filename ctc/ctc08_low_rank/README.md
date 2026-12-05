# CTC-08: certified nonlinear subspace discovery and amortized equilibrium solving

Development-only CPU synthetic algorithm study. Three independent seed domains, 36 worlds each (108 roots total); dimensions 64/128, nonlinear ranks 1/3/6, contraction gaps .1/.01/.001. In CTC-08b/c, each root has 48 inputs on a known 4-dimensional input subspace. Repeated inputs within a root are not independent worlds.

## Reproduction

Requires Python 3 and NumPy. Run in this directory with single-threaded BLAS:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiment.py results.json
python experiment.py replay.json
python amortized.py amortized_results.json
python amortized.py amortized_replay.json
python stress.py stress_results.json
python stress.py stress_replay.json
python verify.py
```

Raw receipts and replays ship in the separate local ZIP (ctc08_verified_cpu.zip); RECEIPT.json contains aggregate costs and non-timing digests. The original per-root summary and full raw receipts are in the ZIP rather than tracked here. The source was isolated after discovering a conflicting local amortized runner; the isolated scripts reproduced the reported call counts and all non-timing records on a second execution.

## Results

CTC-08: Anderson certified 36/36 at 305 total calls, versus discovered nonlinear subspace 36/36 at 2762 calls and privileged subspace 36/36 at 1898 calls. Learned rank recovered on 36/36. Linear adjoint and random controls each certified zero; forward iteration certified 15/36. Single-query discovery is expensive.

CTC-08b: 1728 inputs, all six arms certified every answer. Total calls including setup: cold Anderson 14106, warm 14777, linear cache 2731, nonlinear cache 3631, random cache 4363, dense inverse 5191. Nonlinear discovery does not improve the online costs here. Mean cost break-even by fourth input (linear cache) and eighth input (nonlinear cache).

CTC-08c: 1728 inputs, all arms certified. Linearized J preserves the known input subspace while nonlinear residuals leave it. Total calls including setup: cold Anderson 14131, warm 14722, linear cache 11925, learned nonlinear cache 7738, random cache 13290, dense 10030. Learned nonlinear and dense have 6574 online F calls each and 158 Anderson fallbacks each; the linear cache has 804 fallbacks. Median learned cache 5620 bytes vs dense 163840 bytes. On radius-6 worlds, learned nonlinear averages 6.917 calls vs linear 12.05 and cold Anderson 9.822. Radius-1 worlds favor the linear cache. The stress construction is a post-08b diagnostic, not prospective confirmation.

The full-state residual check uses a supplied global contraction bound L and certifies |w^T(x-x*)| <= ||F(x)-x||/(1-L) for unit w in exact arithmetic. CTC-08 single-query reduced certification additionally uses privileged structural auditing of U and gamma. All 20,952 arm outcomes (216 + 2*10,368) have covered oracle errors and exact non-timing replay. Five audit tests pass. A 1e-9 FP64 numerical margin is used, not a rigorous interval-arithmetic proof. Oracle computation is outside solver budget. Calls count F and JVP together as a proxy, with unequal actual cost. Timings depend on host/BLAS. Cache byte counts describe allocated Q and inverse arrays, not complete memory use. Random control uses the same discovery rank, overhead and column cap, not necessarily the same final Krylov dimension. Neither the input subspace nor contraction bound is learned here. No GPU/API use or native transformer mechanism claim.

## Next development gate

CTC-09 should replace oracle input span and supplied contraction bound with data-derived proposals and independently validated local certificates. Compare a cached linear baseline, curvature residual probes and ordinary Anderson with cost including discovery, calibration, verification and fallback. Use disjoint operator roots and report uncertainty at the root level. Real transformer activation and intervention access is required for a native mechanism claim.
