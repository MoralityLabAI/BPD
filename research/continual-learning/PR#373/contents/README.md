# KCCL-02: learned addresses and continual revision

2026-12-12. Development only. Follow-up to [KCCL-01](https://github.com/MoralityLabAI/BPD/tree/106171d6f348d52625b64a3d3ffc6b9f6f3d62d0/research/kccl01). KCCL-01's sham floor prevented resolution. This new protocol averages 24 independently presented revision cases within each of 64 new world/encoder roots. No old roots or sealed data used.

## What is learned

A random unknown 16-dimensional subspace generates 40-dimensional noisy observations. The encoder learns from 256 paired views of separate pretraining entities, using orthogonal iteration on a symmetric cross-view covariance. It is frozen before the continual-learning stream. The encoder receives paired-view membership; the updater receives entity identity for routing. The query receives only the held-out view. No entity fact labels train the encoder. Mean generator-subspace overlap is 98.3532% for the learned encoder versus 39.9561% for the same initialization without fitting (random rank ratio 16/40 = 40%). This overlap is an observational diagnostic measured with generator knowledge, not a native neural causal result.

Four acquisition views give each new entity a cached latent centroid. A linear readout W stores category labels. For a newly observed unit view x and other entity centroids z_j, set A=sum_j z_j z_j^T and v=(A+0.15I)^(-1)x/[x^T(A+0.15I)^(-1)x]. Apply W'=W+(e_y-Wx)v^T. This minimizes v^T(A+0.15I)v under x^T v=1 by the Lagrange multiplier equations, so it minimizes squared changes on cached other-key responses with an L2 write-direction penalty for the fixed residual. The guarantee is exact on x only; regularization and noisy query views permit interference on other entities. The method uses an address cache at update time and no label retrieval at inference. It is an analytical regularized geometry baseline, not learned BPD decomposition.

## Registered primary result

All candidates start from the same ridge checkpoint on eight entities. 24 isolated revisions/root, each with 4 held-out paraphrase views for each of the other 7 entities; 43,008 repeated query rows across 64 roots. Sham arms use randomized directions matched in delivered Frobenius dose and revised-key response. Four arms; sham 0 is fixed primary comparator. No outcome exclusions.

| Measure | Count | Rate |
|---|---:|---:|
| Before edit: old facts correct | 42,168/43,008 | 98.047% |
| Protected old facts correct | 41,850/43,008 | 97.307% |
| Matched sham 0 old facts correct | 31,619/43,008 | 73.519% |
| Sham 1 | 31,862/43,008 | 74.084% |
| Sham 2 | 31,728/43,008 | 73.772% |
| Sham 3 | 31,749/43,008 | 73.821% |
| Previously correct facts corrupted (protected) | 601/42,168 | 1.425% |
| Previously correct facts corrupted (sham 0) | 10,826/42,168 | 25.674% |
| Previously incorrect facts recovered (protected) | 283/840 | 33.690% |
| Previously incorrect facts recovered (sham 0) | 277/840 | 32.976% |

Mean Frobenius dose 1.95084. Max dose discrepancy 1.333e-15, max current-key delivery residual 1.635e-15. KCCL-02 is chiefly an interference prevention result; recovery counts are separately reported. There are 64 independent seeded model/world units, not 43,008. All 64 protected-minus-sham0 root differences are positive; this is an exposed development observation.

Mean paired gain +23.7886 pp, root SD 4.6484 pp. Max rootwise sham contrast (95/95 tolerance order statistic 64) 8.3333 pp, exceeding the scientific minimum 8 pp; the resulting variation floor is 8.3333 pp. One planned comparison, target 20 pp, alpha .05, 64 planned future roots, approximate resolvable effect 9.9612 pp. The normal approximation's minimum five roots is not a recommendation to reduce a planned confirmation cohort. Strict EvalMath report: SEAL_FRESH_CONFIRMATION, PILOT_SIGNAL_ABOVE_FLOOR, statistical gate BLOCKED because heldout_unsealed. No confirmation cohort defined, no release authorized. Root-aggregate shams average across 24 revisions; this is a different estimand from KCCL-01's single-edit contrast. Do not directly compare floors as if identical measurements.

## Descriptive 49,152-event stream

64 roots, 768 revision events each, plus initial acquisition and 16 new-entity writes/root. Same stream and held-out query schedule for all arms. Active entity counts 8,16,24; latent rank 16. Fact accuracy at repeated snapshots:

| Arm | 8 entities | 16 entities | 24 entities |
|---|---:|---:|---:|
| Learned + projected | 79.694% | 64.136% | 54.354% |
| Learned + naive delta | 53.287% | 44.327% | 39.922% |
| Random + projected | 53.546% | 43.768% | 38.350% |
| Random + naive delta | 48.175% | 40.608% | 36.765% |
| Learned + nearest-centroid retrieval | 100% | 100% | 99.973% |
| Random + nearest-centroid retrieval | 96.204% | 93.669% | 90.737% |
| Learned + full ridge refit from cached labels | 97.861% | 82.481% | 71.768% |

Denominators per phase: 32,768, 65,536, 98,304. A changing supplied rule table composes pairs of predicted categories into actions. Learned+projected pair accuracy 73.547%, 55.139%, 47.205%; learned retrieval 8192/8192, 8192/8192, 8184/8192. No entity-pair action labels fit the readout. Rule table is explicit and changed by fixture; rule acquisition is not tested. Pair scores partly depend on fact accuracy and the random nonbijective rule, so report descriptively.

All methods receive the same labels on episode arrival. Retrieval/refit use the shared latest-label ledger as their explicit cache (no unseen future label access in active slices); they are structural memory-rich baselines. Projected writers use entity centroids only when writing; naive writers do not use old centroids. Delta and projected long-stream updates differ in norm. No matched FLOP or total memory budget, no measured timing comparison. Accounting at 24 entities in an ideal packed float64 representation: encoder 640 floats (5120 B), fact head 64 floats (512 B), address cache 384 floats (3072 B), label cache 24 integers for retrieval/refit, and shared rule table 16 integers. Runtime JS allocations not measured. No claim that weights alone outperform retrieval. The drop across phases conflates accumulated revisions, increasing entity count, noisy writes and rank pressure; it cannot isolate a pure capacity effect. The exact rank condition would require independent keys for each exact one-hot readout, which is sufficient, not necessary for categorical classification.

## Next decision

KCCL-03 should examine write-direction selection under a learned encoder and matched cache/compute budget. First freeze a fresh synthetic confirmation protocol if seeking a confirmation label for KCCL-02; obtain explicit release approval before running. Separately build a native 5–20M parameter TRM with alias disjointness and causal post-edit readouts. Compare strong analytical projected geometry, replay, matched random geometry, retrieval, and learned BPD component routing. Track correct-answer corruption/recovery and new-fact acquisition, held-out query response, full displacement, and bytes for any episodic state or saved basis. Separate rank sweeps from stream length with fixed per-root exposure and independently fitted seeds. Evaluate compression versus retrieval at fixed memory, not just accuracy. Do not assume the synthetic result predicts TRM performance.

## Replay

```sh
node gym.js > replay.json
node verify.js
python preflight.py --pilot pilot.json --strict --report --out replay_preflight.json
# expected exit 2: unsealed confirmation
cmp replay_preflight.json preflight.json
```

Executed twice in ChatGPT V8 tool isolate, including replay of source fetched at the development commit; all 37,888 source assertions passed on each run and complete JSON was exactly equal. Root IDs, seed uniqueness, per-phase denominators, corruption/recovery accounting and pilot derivation independently audited in the isolate. EvalMath executed locally in CPython 3.13.5 with a byte-identical upstream source and reconstructed pilot verified against the remote git blob. Standalone Node verifier, hosted CI, full repo suite, GPU/native training and confirmation unrun. Network DNS from container to raw.githubusercontent.com failed; remote source/receipts committed via GitHub connector. Cross-engine floating-point portability untested.
