# KCCL-03A–C: can reusable write geometry compress continual learning?

2026-12-14. **PILOT_EFFECT_BELOW_FLOOR.** Development-only synthetic covariance learning with an exact linear-algebra witness. Follow-up to KCCL-02 (bdef7996046ce971d5f682a862e461abb1a86f6d), whose confirmation remains unsealed. New roots and a different latent generator; do not compare its effect directly with the earlier study. No native BPD, TRM, TinyLoRA or YaRN experiment performed.

## Mathematical result

For a unit write address x, let H = lambda I + sum_j z_j z_j^T for old addresses z_j. Define J(v)=v^T H v subject to x^T v=1. The optimal direction v* = H^-1 x/(x^T H^-1 x). For every feasible v,

J(v)-J(v*) = (v-v*)^T H (v-v*).

Proof: Hv* is proportional to x, so the cross term in the expansion of J vanishes. Thus the objective gap is exactly an H-weighted squared approximation error. This is a real-arithmetic identity under lambda>0, independent of the development statistics.

A reusable rank-k row-orthonormal basis B stores projected addresses B z_j. Let G=sum_j (B z_j)(B z_j)^T, m be the number of old unit addresses, and rho=(m-tr G)/(d-k). Approximate H by H_tilde = B^T (G+lambda I_k) B + (rho+lambda)(I-B^T B). To apply its inverse, solve the k-dimensional block for Bx and scale the complement by 1/(rho+lambda). Normalize the resulting direction to x^T v=1. The approximation preserves covariance inside the learned subspace and average residual variance; it discards cross terms and residual anisotropy.

A conditional bound: if aH <= H_tilde <= bH in Loewner order for 0<a<=b, minimization of the approximate quadratic gives J(v_tilde) <= (b/a) J(v*). Proof: aJ(v_tilde) <= v_tilde^T H_tilde v_tilde <= v*^T H_tilde v* <= bJ(v*). The spectral constants were not measured in this pilot. Neither a small mean objective gap nor this bound alone guarantees correct labels under held-out aliases.

## Experiment

64 independently seeded world/basis roots, each with 256 distinct unlabeled training centroids in d=16 and a learned rank-four basis, then new contexts at 8,16,24 entities. The generator supplies persistent rotated anisotropy and noisy observations; fit by orthogonal iteration, so this is a learned covariance sketch and not a fitted BPD decomposition. Mean top-subspace overlap 99.2384%; this diagnostic uses oracle generator axes only for scoring.

At each size, 16 isolated revisions from a common ridge checkpoint. Total 3,072 revision cases, 184,320 repeated old-query rows per arm plus 12,288 target-alias rows. There is no cumulative stream, so duration is held fixed while entity count changes; contexts differ and baseline quality declines. At size 24 the fixed schedule only edits the first 16 entities, as registered. All candidate writes deliver the identical current-key target. Four sham arms use independently sampled fixed random rank-four bases, scaled in the tangent to the unit write vector to match the learned update norm. Same basis and address-cache size for candidate and random controls, with the candidate's norm supplied to matched controls.

Primary contrast: learned block minus matched random block 0 at size 16, 960 old-query rows per root. Other comparisons are descriptive. No outcome exclusions or adaptive reruns.

| Old-fact accuracy | 8 entities | 16 entities | 24 entities |
|---|---:|---:|---:|
| Before edit | 99.805% | 93.750% | 82.798% |
| Learned block | 97.869% | 89.129% | 77.140% |
| Matched random 0 | 94.308% | 84.149% | 72.745% |
| Matched random 1 | 94.521% | 84.224% | 72.529% |
| Matched random 2 | 94.224% | 84.097% | 72.670% |
| Matched random 3 | 94.134% | 84.232% | 72.555% |
| Raw random block | 93.635% | 84.036% | 72.531% |
| Static learned prior | 96.603% | 88.304% | 76.591% |
| Current diagonal | 94.224% | 84.038% | 72.547% |
| Full exact solve | 99.599% | 92.342% | 79.782% |
| Delta | 92.076% | 82.650% | 71.271% |

At size 16, primary gain +4.9805 pp, 64/64 positive root contrasts; root SD 1.7784 pp. Descriptive 10,000-resample root bootstrap (Python random.Random(27003), sorted replicates indices 250 and 9750) interval [4.5459,5.4199] pp. From the rootwise maximum differences among three matched-sham contrasts against sham 0, the 95/95 upper tolerance bound is 5.625 pp (order statistic 64). Scientific minimum 8 pp, measurement resolution 1/960, resulting floor 8 pp. One planned inferential comparison, alpha .05, target 20 pp, 64 planned future confirmation roots, approximate resolvable effect 8.6228 pp. Preflight strict exit 2, PILOT_EFFECT_BELOW_FLOOR, BLOCKED; heldout_unsealed and pilot_effect_not_above_mechanistic_variation_floor. No confirmation is authorized. Preserve all roots and stop scaling this contrast. The descriptive interval is fully below the registered 8 pp minimum; it does not establish equivalence.

### Primary corruption/recovery and delivery

At size 16, 57,600 of 61,440 old queries were correct before editing. Learned block corrupted 3,709/57,600 (6.439%) and recovered 870/3,840 (22.656%); matched sham 0 corrupted 6,868/57,600 (11.924%) and recovered 969/3,840 (25.234%). Full solve corrupted 1,694/57,600 (2.941%) and recovered 829/3,840. Learned block target-alias accuracy 4,005/4,096 (97.778%), matched sham 0 4,016/4,096 (98.047%), full solve 3,998/4,096 (97.607%). Lower corruption accounts for the primary net gain; recovery is not improved. Mean learned/sham Frobenius dose 1.7276168. Max across all size/revision cases: dose discrepancy 1.799e-14, response error 2.486e-14, objective-gap identity discrepancy 3.908e-14. All full solve gaps nonnegative at reported precision. Exact current-key delivery does not mean perfect alias generalization.

### Compression economics

At n=16 and k=4, packed persistent geometry for learned adaptive block is 64 basis coefficients + 64 projected centroid coefficients = 128 floats (1024 B float64). Full solve with full centroids stores 256 floats (2048 B). Static learned prior stores 64 basis + 16 block coefficients = 80 floats (640 B). Common head, unit-count/identity indexing and other runtime storage excluded; all variants have the common ridge initialization, which uses full centroids. The static prior's full geometry is acquired offline. Full-rank solver workspace can be reused or updated, so do not assume fresh solves are the optimal engineering implementation.

Rebuilding the covariance and solve from cached projected coordinates costs O(n k^2 + k^3 + dk) versus O(n d^2 + d^3) for the full rebuild; common head updates and offline basis fitting excluded. These are algorithmic accounting, not measured throughput or all-in FLOPs. With an incremental covariance accumulator, add/remove costs O(k^2) versus O(d^2), and a rank-one full inverse update can avoid cubic solves, so the correct future comparator is an optimized cached precision implementation.

Mean true regularized objective relative to the exact optimum at n=16: learned block 1.7087x, matched sham 0 3.0815x, static learned prior 1.9092x, full 1.0x. Despite the better quadratic objective, learned adaptive block gains only 0.825 pp over the cheaper static prior in old-fact accuracy (descriptive and unmatched dose). Full solve retains 3.213 pp more than the learned block at its own larger dose. The result suggests a reusable covariance prior captures much of the improvement; there is no demonstrated benefit from a learned BPD component router or improvement in learning efficiency over time.

## Verification

Source committed before execution. V8 isolate produced the complete receipt. Local Node v22.16.0 independently replayed the exact same source; output matched the remote Git blob byte for byte (23c67f76edfd6e0da7e030d3d8ccdb60fe1488b1). 228,608 assertions per run. CPython 3.13.5 executed the byte-identical upstream EvalMath planner on the remote-matching pilot; output is archived. Local hash, root ledger, aggregate counts, corruption/recovery, pilot derivation and complete Node/Python replay passed. SHA-256 in PROVENANCE.json. Container DNS failed for raw.githubusercontent.com, so source and pilot were reconstructed locally and checked against remote Git blob IDs; Git writes use connector. Hosted CI, full repository suite, native models and confirmation unrun.

Replay:
```sh
python audit.py --replay
# KCCL03_HASH_LEDGER_AND_REPLAY_PASS
python preflight.py --pilot pilot.json --strict --report
# expected exit 2
```

## Next decision: KCCL-04

Do not scale the weak learned-vs-random rank-four contrast. For a new development-only protocol, test distribution shifts where a static covariance prior becomes stale and dynamic low-rank residual corrections earn their maintenance cost. Fix total bytes and all-in update operations, include a streaming exact precision baseline using Sherman-Morrison or Cholesky rank updates and a static prior, plus matched-dose random residual components. Separate initialization, persistent cache, update, retrieval and readout costs; count all state. Require independently sampled regimes, fresh entities, equal event counts and causal retention/new-label scoring. Register a scientifically motivated accuracy-versus-cost outcome before running. A separate native 5–20M TRM/TinyLoRA pilot should first establish acquisition fidelity and parameter-component interventions; this toy geometry cannot authorize GPU or confirmation. For compactRSI, measure cost of learning new transferable rules on a fixed difficulty schedule, separately from retaining labels.
