# CTC-06 / 06b: rare-event equilibrium certificates

Standalone synthetic development study following CTC-05. The motivating source is Aaronson and Watrous, arXiv:0808.2669. Protocols and exact numeric receipts are included. Python, NumPy and SciPy; CPU only.

## Results
36 independent worlds (12 fast, 12 medium, 12 slow), fresh seed domain 2026120507. Two encodings per root, all 72 ordered dictionaries recovered without supplied dimension. Root-level counts, paired encodings and budget prefixes are repeated measurements. All 432 original intervals and 216 postprocessed joint intervals covered the oracle. The 95% simultaneous guarantee is per root conditional on the verified model/interface; this observed coverage does not itself establish a universal guarantee.

| Charged calls | Passive strict | Paired strict | Audited pool strict | Independent forward strict | Joint pooled/hetero midpoint strict |
|---:|---:|---:|---:|---:|---:|
|22528|2/36|3/36|7/36|0/36|16/36|
|262144|12/36|20/36|20/36|12/36|30/36|
|1048576|24/36|24/36|32/36|12/36|33/36|

Strict = whole interval within .02 of the point estimate. Slow worlds: pooled strict 0,0,8/12; joint midpoint 0,6,9/12; joint unchanged estimate 0,5,8/12. At 262144 calls the joint median slow interval width is 4.11pp vs 7.02pp original. At the smallest budget pooled point accuracy is 34/36 vs midpoint 31/36, so use the original estimate when point prediction is the goal, and distinguish midpoint certificate coverage. Median joint audit time for both arms is approximately 15.7ms on the original run, excluding acquisition and discovery. No end-to-end speedup established.

## Why the paired interface works
Common random numbers applied to complementary latent inputs give equal active outputs exactly on reset events and complementary outputs otherwise. The paired method sees the outputs and can identify the reset indicator, the conditional flip counts, and reset-state marginal counts. Pooling requires an external guarantee of independent homogeneous flips, used on 24 matched roots; remaining 12 use individual rates. These assumptions are more restrictive than passive sampling. After the ordered dictionary is verified against the circuit, the runner simulates the projected observable process directly (exact distribution for this model) instead of evaluating the full encoded transition for every rate sample. Two calls are charged per paired observation. The independent forward reference uses oracle c to choose terminal depth and draws exact terminal binomial counts rather than executing each path; charged calls are hypothetical reference costs, not runtime measurements. The circuit-aware exact solver is cheaper when its parameters are already available.

Joint audit: for each c subinterval, and a subinterval if shared a, use the pointwise extrema of c*rho+(1-c)*(a+(1-2*a)*x). The extrema are monotone contractions under the model. Compose around the cycle and bisect the lower and upper fixed points. All feasible parameters lie in some subbox. The audit reuses the same CP boxes; there is no fresh inference sample. It is post hoc and not an independent confirmation. FP64 with padding, not machine-checked directed rounding. No native transformer training/intervention, EvalMath preflight, APIs, repo push, or fallback integration.

## Next experiment: CTC-07
Build deterministic observable closure from task-conditioned RLT trajectories. For a fixed input, interventions on hidden state (with a matched sham and matched physical displacement) test whether proposed observables are causally sufficient. Fit on development roots, reserve new structures, measure predicted task recovery and corruption, condition number, certificate abstention, actual forward-pass and feature computation costs. An approximate closure over sampled states requires a support or reachable-set assumption; do not infer a global certificate from sample accuracy. Compare adaptive halting, direct forward, implicit solve, and exact reduced solve when available. A new EvalMath preflight is required for native causal claims.

## Reproduce
Run from this directory:
```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py replay.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python joint.py joint_replay.json
python replay_check.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_pilot
sha256sum -c SHA256SUMS
```
Six tests passed. 108 original and 108 joint non-timing rows reproduced exactly on the same host. Cross-host replay remains untested.
