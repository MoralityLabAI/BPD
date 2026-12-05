# CTC-05 and CTC-05b: shared transition inference / sequential observable discovery

Two standalone CPU development pilots following CTC-01 through CTC-04, inspired by Aaronson and Watrous (arXiv:0808.2669) and the stationary Poisson witness inequality. See frozen PROTOCOL.md and FOLLOWUP_PROTOCOL.md. NumPy only, no model weights or APIs. Each experiment uses 36 independent synthetic roots (12/20 bits, 3 mixing regimes, 6 seeds) and two paired encodings. The 72 rows are not 72 independent observations. The follow-up uses seed domain 2026120506, after observing CTC-05. No protected or confirmation cohorts.

## Results
CTC-05: horizon dictionary recovery 31/36 linear and 0/36 quadratic for linear-only Walsh, 31/36 each for expanded quadratic library. Expanded independent fit 53/72 accurate within .02, 12/72 strictly certified; pooled 49/72, 10/72; OLS 44/72, 4/72; homogeneous-reset EM 46/72, 18/72. Forward 58/72. Median EM error .0058; independent .0101. Privileged dictionary EM 54/72 accurate, 24/72 certified. On stress cases the homogeneous reset fit had 0/24 strict certs.

CTC-05b: horizon expanded recovery 62/72; sequential recovery 72/72. Original mixture with horizon 46/72 accurate, 20/72 strict certificate; original with sequential 52/72, 26/72; adaptive mixture with sequential 62/72, 32/72; forward 58/72. Adaptive mixture stress accuracy 16/24 vs 6/24 for original sequential; strict stress certs 10/24 vs zero. Slow mixing: sequential adaptive 16/24 accurate vs forward 10/24, but zero strict certs. All encodings paired; root-level gain in accuracy is two roots vs forward. The adaptive model selects 2 reset components on 22/24 stress cases and 1 on all 48 matched cases. Median end-to-end adaptive sequential time (sample generation, encoding, discovery, feature build, selected fit and audit) 161.65 ms vs forward 5.41 ms. Privileged exact reduced solve .072 ms excluding generator construction. Original follow-up mixture timing includes computation of other models before extracting the mixture. Sequential reads 10240 transitions while runner generates 22528. Computational acceleration is unestablished.

## Mathematical certificate
For g(s)=v^T phi(s), f=(1-phi_0)/2, (I-K)^T v=-e_0/2 and q=.5+v^T b. The oracle residual in the exact latent basis is r(s)=q-.5-v^T b_true + (v-K_true^T v+.5 e_0)^T phi(s). Independent latent signs allow exact-in-real-arithmetic sup norm as absolute constant plus L1 coefficient norm. Auditor abstains unless full ordered dictionary matches. FP64 arithmetic only, no interval rounding or generic circuit verification. The circuit auditor sees true parameters and structure; direct circuit solve is substantially cheaper than learning on these fixtures. D is supplied, dictionary is drawn from the designed library, and the reset model is a specific family. This is not native mechanistic evidence or a general nonlinear encoding result.

## Reproduction
With Python and NumPy installed, from this directory:
```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiment.py replay.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python followup.py followup_replay.json
python replay_check.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v test_pilot
sha256sum -c SHA256SUMS
```
144 non-timing paired rows reproduced exactly on same host. Six tests passed. Cross-host numeric reproducibility not tested. Costs for certified forward baseline are analytical sufficient budgets, not executed simulations; no fallback integration or repo push.

## Next: CTC-06
Replace supplied d with closure detection, score candidate pullbacks under new algebra families, and compare constrained multi-reset estimators against a likelihood-based confidence set with uniform Poisson residual bound over parameters. For deterministic RLTs, fit task-conditioned observable pullbacks on held-out roots; require genuinely matched causal sham controls and EvalMath preflight before native claims. Compare exact reduced direct solver, forward, learned witness and hybrid; include sample acquisition, verification, abstention and fallback. Do not consume prior sealed confirmation cohorts.
