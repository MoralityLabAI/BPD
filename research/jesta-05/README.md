# JESTA-05: learned latent operator recall

Development only, 2026-12-14. MoralityLabAI/BPD branch research/jesta-05, stacked on JESTA-04. Protocol and initial source hash committed before execution at ba251c04ac0d607851dad00fec1f8d479e76cabd. First execution failed during initialization because torch.Generator.manual_seed rejected a numpy integer. The original source and traceback are retained; the single repair casts seed to int. The repaired source was hashed locally before the next run (not committed until after the run); no objective, data, arm or threshold changed. CPU only, no protected cohorts, external data, pretrained weights, GPU or spend.

## 1. Learned episodic operator memory

The bridge learns a compact 4-dimensional encoder, EMA target and decoder (440 trainable / 660 total parameters per codec; independent fitted parameters per root, not one shared 64-root fit). It differentiates through ridge solves on the first cycle of episodes and predicts the second cycle using soft retrieval by noisy onset cue. Encoder/decoder are frozen inside the evaluation rollout; after each observed episode we store a 7x4 operator mapping the current latent and action to the target latent. A fixed cue latch and a normalized LMS fast adapter handle temporal context and continual plasticity. During the first four steps of a returning episode, blend the retrieved operator with the current fast weights at gain .85; retrieval never overwrites persistent W. This intentionally isolates the trainable representation/operator bridge from the full JESTA-03 SSM and Transformer. Cue keys and routing are fixed, not learned; this is not a trained SSM or full language model.

64 independent model-fit roots, paired whitening and variance/covariance fits, same initialization and eight unique training worlds per root, two fresh development worlds per root. 512 unique training worlds, 128 dev worlds; each of two objectives trained 48 steps with alternating four-world batches. 128 trained codecs total; untrained same-init and raw-coordinate baselines. Training includes 196,608 unique transitions per objective, repeated across steps (9,437,184 processed transitions summed over both objectives). Each evaluation arm has 128 x 576 = 73,728 forecast scores and 12,288 early-return scores, 24 arms including repeated zero baselines (1,769,472 scores). The statistical unit is the independent fit+dev pair, not the world within a fit or token. No tuning after readout.

| Codec and retrieval | Early bounded loss | Early physical MSE | All physical MSE |
|---|---:|---:|---:|
| Untrained, soft | .809529 | .509265 | .517418 |
| Zero predictor | .808600 | .504242 | .510470 |
| Variance/covariance, soft | .617498 | .226757 | .327033 |
| Whitened, TTT | .836692 | .646461 | .409477 |
| Whitened, shuffle mean | .821635 | .606348 | .402791 |
| Whitened, soft | .614372 | .220969 | .338562 |
| Whitened, nearest | .590759 | .240776 | .341863 |
| Physical coordinates, TTT | .846618 | .730692 | .393421 |
| Physical coordinates, soft | .425104 | .148129 | .296327 |
| Physical coordinates, nearest | .348704 | .178877 | .301452 |

Correct learned operator retrieval lowers early raw MSE by 65.82% versus same-codec TTT and 63.56% versus shuffled associations. The primary bounded-loss contrast is +0.207263, positive in all 64 independent roots, descriptive root-bootstrap 95% interval [.195298,.218766]. Exact per-root outputs for all 24 arms and both objective histories are in the compressed full-precision receipt. Correct and shuffled share keys, operators, queries, causal history, cache capacity, gain and projection count; only value/key association changes. Their actual correction displacements are not norm matched, so the effect establishes retrieval-association usefulness under this intervention, not a generic equal-norm causal claim. Each retrieval arm uses 96 projections per world; FIFO holds 24 x (8+28)=864 scalar key/value entries excluding metadata. Same raw/latent cache size and ridge dimensions; learned representation adds compute and weights, no measured FLOP or latency parity. Hard nearest can use a single read instead of dense pooling. Fixed cue-first schedule; no learned routing conclusion.

The strongest control remains explicit physical-coordinate keyed ridge regression. Its soft retrieval beats whitened soft in every root on bounded early loss (mean gap .189268); learned soft has 49.17% higher early raw MSE. The generator supplies a sufficient 4D physical state and linear regime dynamics, so raw ridge is a specialized structural baseline; its superiority cannot be generalized to high-dimensional partially observed tasks. Whitening improves representation diagnostics more clearly than it improves forecasts.

| Latent diagnostic, averaged over fit roots | Untrained | Variance/covariance | Whitened | Physical coordinate |
|---|---:|---:|---:|---:|
| Online effective rank (max 4) | 2.6223 | 3.2750 | 3.5637 | 3.8476 |
| EMA target effective rank | 2.6222 | 3.1019 | 3.3669 | 3.8475 |
| Online mean coordinate std | .2407 | .7056 | .8311 | .7116 |
| Online minimum covariance eigenvalue | .00798 | .15124 | .31969 | .34000 |
| Reconstruction MSE | .52164 | .07490 | .06648 | 0 |

The paired whitening-vs-variance early bounded effect is +.003126 (32 wins, 32 losses; descriptive interval [-.004663,.011164]); no meaningful whitening superiority on prediction established. Full covariance regularization helps spectral coverage; nonlinear coordinate change, limited decoder training, EMA/online mismatch and coordinate-dependent ridge/LMS can each affect transition closure. These are hypotheses, not identified causal explanations. The last native model's rank 2.02 and this model's rank 3.56 are from different protocols and dimensions; the paired result above is the interpretable comparison.

## 2. EvalMath

Pinned original planner from MoralityLabAI/EvalMath commit 814bc8f4bdac895f13c2811a204ba711503b8516. Strict CLI exit 2. 64 independent fit roots; max absolute shuffle0-shuffle1 = .0453359101 (rank 64, 95/95 tolerance under independence); effective scientific floor .0453359101. Primary mean .2072626573 exceeds this floor. New prespecified .25 target is above it, and hypothetical 128-root resolution is .06069753; mean observed effect is below .25 target (which is a planning target, not a pass threshold). Planner verdict SEAL_FRESH_CONFIRMATION, gate BLOCKED, reason heldout_unsealed. No held-out cohort generated or accessed. Eight planned comparisons retained; descriptive intervals, no confirmatory inference. Sham repeatability is variation of shuffled associations, not an exact sample from the primary null. No authorization for confirmation follows.

## 3. Metric-aware operator transport (post hoc finite witness)

Let row features and output targets change coordinates by invertible P,Q, so F'=FP, Y'=YQ. For SPD feature metric G, solve (F^T F + lambda G) M = F^T Y. Under G'=P^T G P the exact solution is M'=P^{-1} M Q. Proof: multiply the original normal equation on the left by P^T and right by Q; uniqueness follows from SPD regularization. Thus F'M'=FMQ. Attention mixtures are equivariant if their scalar weights remain the same. The normalized update Delta M=eta G^{-1} f^T e/(epsilon+f G^{-1} f^T) transforms identically. To retain this property when clipping, use the squared metric norm tr(H^{-1} Delta M^T G Delta M), with output metric H'=Q^T H Q; the trace is invariant by cyclicity. Norm-based projection of M then commutes with the transformation as well. These identities hold for fixed invertible linear coordinate changes, fixed keys/weights, and positive definite G,H; mutable nonlinear encoders and changing features are outside the proof.

Post hoc gauge_audit.py tests 64 independent pairs of invertible linear transforms (singular values .25..4) and 1,536 normalized clipped updates, including radius projection. Worst prediction discrepancy: metric-aware ridge 1.33e-13; LMS 1.65e-13. Untransported identity ridge under the same transform: mean maximum discrepancy .123366. This is an algebraic/numerical witness; the metric-aware rule is not used in the preceding learned model experiment and no performance claim follows from it.

## 4. Replay and next design

Python 3.13.5, torch 2.10.0+cpu, NumPy 2.3.5, one CPU/BLAS thread, deterministic torch algorithms. Local full replay byte-identical. Evaluation rerun at fixed weights, target-mutation prefix invariance, disjoint seeds and update/aggregate quota checks passed. The mutation is to target arrays only (inputs remain fixed), not a simulated change in the environment. Batched update checks are delivered-step Frobenius bounds. Training checks finite parameter gradients; support/query separation by construction. No hosted CI, cross-hardware replay, full-scale neural training or GPU run. Source and exact receipt hashes in MANIFEST.json; gzip has deterministic mtime zero. Full root results and histories, not just rounded aggregates, archived.

From this directory (Python environment above; inherited JESTA-04 generator in ../jesta-04):

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=../jesta-04 python bridge.py > replay.json
    gzip -dc receipt.json.gz > receipt.json
    cmp receipt.json replay.json
    OPENBLAS_NUM_THREADS=1 python gauge_audit.py > gauge_replay.json
    cmp gauge_audit.json gauge_replay.json
    python preflight.py --pilot pilot.json --strict --report --out preflight_replay.json

The last command uses pinned EvalMath script (included in archive; exact hash in MANIFEST). Exit 2 expected. Cross-machine floating point may change exact replay bytes.

JESTA-06 should introduce a genuine representation need: nuisance-rich observations (random nonlinear rendering, irrelevant dimensions and partial observability), underlying recurring dynamics, and held-out renderer families. Compare equal-storage keyed raw features, random projections, learned codec, invertible/gauge-aware linear codec, and state reconstruction oracle. Train action-conditioned predictive sufficiency, and test whether metric-covariant ridge/LMS closes the gap without introducing an oracle. Measure physical and latent losses, cue corruption, returns after long delays, effective rank, transition closure and total compute. Test raw regression and learned memory under equal information and capacity before running 8.7M-parameter full JESTA. Confirmation requires separately authorized sealed roots; the current result is developmental.
