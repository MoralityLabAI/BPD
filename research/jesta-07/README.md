# JESTA-07: recurrent belief correction and time-varying operator transport

2026-12-14. Development only; MoralityLabAI/BPD research/jesta-07. Parent 5690f616c824eaadadfcd124e14328ce244a3f72. Protocol 87d370c8d8e9389921b60bb3b22efe973c220720 and observer source hash committed before scoring at 336c8bbedc178b81c8d3a920a65218343b2024ff. CPU only, no external weights, spend or protected data. The downstream memory implementation was written after observing the primary observer result; that lane is exploratory and independently reported.

## Observer result: negative for neural correction

64 independent dynamics-template/sensor/fit roots, 256 training worlds and 128 disjoint development worlds. Each world has four recurring modes, 12 episodes of 16 transitions. At most two of eight sensor channels are visible; nominal blackout eight steps per episode, shifted blackout twelve, sensor-logit noise doubles from .08 to .16. Root-specific sensor matrix remains fixed: shift is visibility/noise/nuisance, not a new renderer matrix. The known atanh preprocessing maps tanh observations to linear measurements except clipping. Dynamics template is shared within root across training and development, mode-specific perturbations are new. Physical labels fit the frozen linear transition/sensor matrices and covariance. 192 fitted residual MLPs (516 parameters each, three objective variants per root), paired initializations, 24 optimizer steps per fit, contiguous 16-step cold-start chunks. The state-only and predictive arms use state labels, predictive adds future visible-sensor loss. Sensor-only uses current/future sensor loss for the residual MLP, with a supervised frozen backbone. No observation-only end-to-end JEPA claim. KF covariance remains calculated under the frozen linear model even with residual mean corrections. Learned residuals are bounded componentwise by .25; the comparison uses actual recurrent trajectory displacement. Cues enter the downstream memory lane only. Analytic five-frame ridge uses masks, nuisance, previous actions and sensor logits; privileged filter has true mode transition and sensor parameters. After excluding 16 initial state estimates, 177 estimates per root, condition and arm; 203,904 scored state estimates across 9 arms and 2 conditions.

| Observer | Nominal state MSE | Shifted state MSE | Shifted blackout MSE | Shifted bounded loss |
|---|---:|---:|---:|---:|
| Zero | .693812 | .719574 | .714502 | .866674 |
| Five-frame ridge | .233749 | .276410 | .288585 | .745282 |
| Frozen KF | .121897 | .174719 | .200066 | .647306 |
| State-only residual | .121927 | .174521 | .199770 | .647467 |
| Predictive residual | .121928 | .174502 | .199723 | .647435 |
| Sensor-only residual | .121986 | .174904 | .200127 | .648465 |
| Sham0 | .122677 | .175691 | .201166 | .648458 |
| Sham1 | .122542 | .175871 | .201383 | .648643 |
| Privileged mode-aware KF | .007292 | .009325 | .009800 | .146583 |

Primary shifted bounded-loss contrast KF minus predictive residual: -0.0001295753, 28/64 wins, descriptive root bootstrap 95% [-.00112715,.00090654]. Raw shifted MSE improves .124%, too small to warrant scale-up. All eight registered comparisons (positive favors predictive):

| Comparator | Mean bounded gain | Wins/64 | 95% root bootstrap |
|---|---:|---:|---|
| Shifted KF | -.000130 | 28 | [-.001127,.000907] |
| Nominal KF | -.000337 | 26 | [-.001278,.000648] |
| Shifted ridge | .097846 | 64 | [.091766,.104076] |
| Shifted state-only | .000031 | 33 | [-.000163,.000220] |
| Shifted sensor-only | .001029 | 36 | [-.000278,.002277] |
| Shifted output sham mean | .001115 | 32 | [.000044,.002269] |
| Shifted zero | .219238 | 64 | [.209954,.228774] |
| Shifted privileged KF | -.500852 | 0 | [-.512490,-.488790] |

The comparison against KF is decisive for the allocation decision at this recipe and effect floor. Each sham is a random direction at the norm of predictive-minus-KF displacement, applied only to the output of the frozen KF, without recurrent feedback; it is a dose-matched output control, not a matched nonlinear recurrent trajectory. Rootwise maximum absolute two-sham difference .0067946916 (95/95 tolerance rank64), scientific minimum .02, target .08. Observed mean nonpositive. Pinned EvalMath strict exit 2, NO_POSITIVE_PILOT_SIGNAL, BLOCKED; hypothetical 128-root resolution .021336 and eight-root planning minimum; no confirmation population sealed or opened. All data development-exposed. No equivalence claim. The larger privileged improvement suggests mode identification and transition adaptation as the next mechanism, rather than increasing residual MLP size.

## Time-varying gauge transport

Separate exploratory engineering lane, using frozen predictive-observer beliefs in physical-state coordinates. The 7x4 normalized LMS operator and 8-slot cache of episode ridge operators consume observations (next belief after forecast) rather than privileged targets. Four correction projections per returning episode, 32 per root, same keys/caches/gain .85 across soft and two shuffled association arms. 128 next-state forecasts per root, four arms, three coordinate conditions = 98,304 forecast evaluations; 32 early per root. Cue-based pooling shared between coordinate conditions; all-step and early physical MSE differ from observer state-estimation MSE.

| Gauge / arm | Early MSE | All-step MSE | Early bounded loss |
|---|---:|---:|---:|
| Canonical TTT | .140840 | .187805 | .626498 |
| Canonical soft recall | .136435 | .186703 | .617658 |
| Canonical shuffled0 | .145171 | .188888 | .629830 |
| Canonical shuffled1 | .144572 | .188738 | .628895 |
| Metric-transported soft | .136435 | .186703 | .617658 |
| Naive Euclidean soft | .146951 | .248276 | .630696 |
| Naive Euclidean TTT | .249581 | .273933 | .717994 |

Association effect +.0117048 on bounded early loss (53/64 positive), raw MSE reduction 3.13% vs TTT; descriptive secondary lane only, no separate calibrated mechanistic claim or confirmation. Memory does not alter observer feedback in this experiment.

At episode boundary j, f'=fP_j, z'=zQ_j. Existing W and every cached M transport using relative maps U=P_(j-1)^(-1)P_j and V=Q_(j-1)^(-1)Q_j: W'=U^(-1)WV, M'=U^(-1)MV. Transport G'=P_j^T G_0 P_j and H'=Q_j^T H_0 Q_j. The metric norm sqrt(tr(H^(-1)W^T G W)) is invariant. Ridge, normalized LMS, clipping and radius projection commute with transport. Convert the next observed belief to the current gauge before updating; store episode data in its own gauge and rebase at the next boundary. Decoder applies Q_j^(-1); raw cue keys unchanged. 768 episode gauges including initialization, each with state singular values .25,.63,1.6,4. All 32,768 paired forecast vectors and all root summaries compared, maximum physical forecast discrepancy 5.52891066263328e-13 and summary discrepancy 2.098321516541546e-14. Bound .25 preserved (max .25000000000000644), radius max 2.140788. Naive identity metric reintroduced at each change: forecast discrepancy up to 2.734942, delivered update max 13.134172, because radial clipping after rebasing may move an already out-of-ball state by more than the update limit. This is a designed negative control, not a stable comparison of matched optimizers. Gauge maps are externally supplied exact linear changes, not learned or inferred; observer and its neural residual are not transported. No changing nonlinear encoder, learned SSM, or full JESTA integration.

## Reproduce

Use Python 3.13.5, NumPy 2.3.5, torch 2.10.0+cpu; Linux x86_64, single thread. Full observer and memory receipts reproduced byte-identically in a second CPU process. Checks: disjoint seeds, causal observation-suffix mutation, same-state replay, sham norm, finite covariance diagonals, all-forecast time-varying gauge parity, memory replay, quota and canonical/transport update/radius bounds. Compact audit passed (5,504 rounded metrics, exact pilot, transported summaries). Hosted CI/cross-host/GPU not run. Exact hashes in MANIFEST.json. Committed roots.b64 is zlib-compressed base64, little-endian int16, shape 64x86, divided by 10000. Observer group order nominal,shift; sorted arms; columns bounded MSE, raw MSE, blackout raw MSE. Memory groups canonical,naive; sorted arms; columns early bounded, all bounded, early MSE, all MSE. Transported summaries agree within 1e-8. Full-precision receipts and stream hashes in downloadable replay bundle; can regenerate from committed source. No external artifact storage claimed.

```
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py > receipt.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python memory.py > memory.json
python verify_compact.py
python /path/to/pinned/preflight.py --pilot pilot.json --strict --report --out preflight_replay.json
```

Pinned planner: MoralityLabAI/EvalMath commit 814bc8f4bdac895f13c2811a204ba711503b8516 skills/evalmath-mechinterp-power/scripts/preflight.py; expected exit 2. Check SHA-256 against manifest. run.py generates beliefs.npz needed by memory.py. No confirmation authorization.

## JESTA-08 design

The frozen filter has access to a fitted average transition, and the privileged filter's mode-specific transition nearly eliminates the error. Move episodic operator memory inside the recurrent belief transition. Compare cue-keyed ridge/RLS, mixture-of-experts, innovation likelihood, switching Kalman/IMM and same-budget neural association. Use a probabilistic mixture belief over modes and uncertainty; for partial observations avoid fitting noisy beliefs as exact state targets (errors-in-variables). Compare posterior-weighted sufficient statistics and lag-one state cross-covariance updates against ordinary LMS. Build a native learned innovation/transition ablation with same parameters and optimizer effort. Predeclare causally matched cache/update interventions and independent development calibration; new renderer matrices require calibration or explicit identifiability tests. Carry gauge transport into filter mean/covariance and sufficient statistics, then test ill-conditioning. No larger training or sealed readout authorized on the current negative pilot.
