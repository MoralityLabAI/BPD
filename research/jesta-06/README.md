# JESTA-06: metric-aware episodic recall with nuisance-rich causal observations

Development-only, 2026-12-14. Protocol/source lock 8e11d8e463d3e9f5e29c3dec45dd684c5f8554db, stacked on JESTA-05 83d525fc8d46a4cd4a8f8faddc3e16282cdd5795. CPU, synthetic worlds, no protected cohorts, downloaded checkpoints or external compute spend.

## Experiment and results

64 independent renderers, four disjoint fit worlds and one development world per root. Alternating six of twelve nonlinear mixed-state sensor channels visible; Gaussian nuisance, sensor noise, two causal frames and previous action yield 41 coordinates. Two paired codecs compress to 4 latents (1,328 trainable parameters each), forty AdamW steps, 128 fits. Both use physical labels for supervised reconstruction, EMA reconstruction and covariance objective. Predictive arm adds latent AND physical prediction through differentiable episodic ridge retrieval; recon-only removes both. No pure observation-only JEPA claim. Frozen encoder, one-frame history and fixed cue latch; no learned SSM or gate.

Runtime 7x4 operators, 24 cache entries plus 8D keys (864 key/value floats excluding metadata), same state, same four projections per returning episode (96 per root), blend .85. 576 scored steps per root and arm, 96 early; 7 configurations x 6 arms = 1,548,288 arm scores including exact duplicate metric-gauge and zero controls. Encoder, decoder, metric operations, cache pooling and writes cost extra. No equal-latency or new-renderer transfer claim.

| Arm | Early physical MSE | All-step physical MSE | Early bounded loss |
|---|---:|---:|---:|
| Predictive codec TTT | .575316 | .477278 | .830586 |
| Predictive shuffled mean | .554899 | .473875 | .823662 |
| Predictive soft | .381525 | .444980 | .768085 |
| Predictive nearest | .391833 | .446698 | .769463 |
| Recon-only soft | .351732 | .426514 | .749575 |
| Supervised linear soft | .199822 | .328295 | .577869 |
| Random nonlinear soft | .489324 | .504890 | .805107 |
| Privileged state soft | .150446 | .295301 | .414466 |
| Zero | .500627 | .510606 | .806916 |
| Transported metric soft | .381525 | .444980 | .768085 |
| Naive Euclidean gauge soft | .380536 | .514801 | .767694 |

Primary association contrast +.055577 bounded early loss, 62/64 positive, descriptive root bootstrap 95% [.049527,.061705]. Raw early MSE reduction 33.68% vs TTT, 31.24% vs shuffled. All nine registered contrasts (positive favors predictive soft), exposed descriptive unadjusted intervals:

| Comparator | Mean | Positive roots | 95% root bootstrap |
|---|---:|---:|---|
| Shuffled mean | +.055577 | 62 | [.049527,.061705] |
| TTT | +.062501 | 64 | [.056909,.068093] |
| Nearest | +.001378 | 45 | [-.000123,.002754] |
| Recon-only | -.018510 | 7 | [-.023287,-.014333] |
| Supervised linear | -.190216 | 0 | [-.208370,-.172565] |
| Random | +.037022 | 60 | [.031401,.042814] |
| Privileged | -.353619 | 0 | [-.385928,-.321231] |
| Naive gauge | -.000391 | 31 | [-.000944,.000153] |
| Zero | +.038831 | 61 | [.033130,.044557] |

Supervised linear encoder wins all 64 bounded-loss roots. It uses the same physical labels and operator/cache size; parameter count and fit compute differ (164 linear coefficients vs 1,328). Recon-only also improves mean MSE. Mean effective covariance rank 3.865857 predictive vs 3.890811 recon; static reconstruction MSE .340245 vs .294141. Post hoc static state estimation: supervised linear .101711, random .500851, zero .511089. State-estimation quality remains limiting; optimization and inductive bias may both matter. No hyperparameter search, stronger later neural fit or observation-only representation evaluated.

## Gauge transport

For f'=fP, z'=zQ, transport G'=P^T G P and H'=Q^T H Q. Ridge M'=P^-1 M Q, and normalized LMS increments preserve the relation. Metric norm sqrt(tr(H^-1 M^T G M)) is invariant, so clipping, bounded updates and mixtures commute with the gauge. Train-only metrics are second moments plus .1I in original coordinates, transported as tensors; Q singular values .25,.63,1.6,4, action coordinates unchanged, decoder composes Q^-1.

Across 64 transforms, recorded forecast prefix (192..200) and every root/arm aggregate exactly agree. The naive identity metric changes prefix physical prediction by up to 2.095677; all-step mean MSE increases .444980 to .514801. Early mean MSE is essentially unchanged. Exact prefix/aggregate parity is an engineering witness, not a general accuracy advantage or all-step bitwise forecast proof. Canonical identity baseline and repeated online re-gauging were not tested.

## Gate and replay

Independent unit renderer+fit+disjoint development world. Scientific minimum .02; matched shuffle0/shuffle1 95/95 sham floor .0421646523; target .15. Mean .055577 exceeds effective floor. Strict EvalMath exit 2, SEAL_FRESH_CONFIRMATION, BLOCKED (heldout unsealed). Observed gain below target. Approximate planning resolution .050283 at hypothetical 128 roots, minimum 8 roots under planner assumptions. No confirmation or native scale-up authorization.

Two independent CPU executions byte-identical full receipt. Target mutation at step 200 preserves prefix through 200; fixed-state replay, metric parity, disjoint seeds, quota/update bounds and compact all-arm root audit passed. Maximum delivered metric update .2500000000000001. Hosted CI, cross-host replay and GPU not run. Source lock predates scoring. Full receipt includes fit histories, hashes and root outcomes; full precision receipt in separate replay archive and SHA-256 locked in manifest.

Remote compact receipt is int16 at 1e-4 precision, 64x76, zlib then base64. Groups jepa,recon,linear,random,privileged,gauge_euclidean; per group early bounded and early raw for ttt,soft,nearest,shuffle0,shuffle1, then all-step TTT bounded/raw. Four zero metrics at end. Other all-step scores reconstruct via TTT + (early-arm - early-TTT)/6. Gauge metric duplicates jepa. Exact primary and sham values in pilot.json.

Replay:
```
PYTHONPATH=../jesta-04 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python run.py > receipt.json
python verify_compact.py
PYTHONPATH=../jesta-04 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python readout_audit.py > readout_audit.json
sha256sum receipt.json readout_audit.json
python /path/to/pinned/preflight.py --pilot pilot.json --strict --report --out preflight_replay.json
```
Expected strict exit 2. Different numerical hosts may change hashes.

## JESTA-07 proposed boundary

Freeze a strong causal estimator, then test learned innovation corrections and recurrent belief state at matched fitting and runtime budgets. Compare matched objective ablations and fixed linear/RLS estimator; include held-out renderer variation and an observation-only lane, stronger partial observability requiring history, separate estimation and prediction losses. Audit time-varying gauge transport of metric, cache and adaptation state including ill-conditioned maps. New prospective native contrast and shams before scaling. No confirmation release.
