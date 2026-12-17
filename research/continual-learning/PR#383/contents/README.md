# KCCL-05: does learned geometry accelerate cumulative learning?

2026-12-14. Development-only. **Economic gate FAILED; registered scientific contrast PILOT_EFFECT_BELOW_FLOOR.** This is useful negative evidence. Follow-up to KCCL-04 cec03252ce560a8eb0e8455598a7a649146c0f71, whose prior gates and data status stay unchanged. No sealed or native-model training.

## Cumulative experiment

64 fresh seeded world/fit roots, latent dimension 24, 16 live entities, 4 consecutive regimes (0,1,0,2) of 48 arrivals each. 128 separate unlabeled prior observations per warm model. No external regime cue. Each arrival adds a new entity with an independent random category, one centroid acquired from four noisy views, and two held-out aliases. Total 12,288 arrivals, 89,088 repeated active-old queries, 24,576 new queries, 5,632 most-recently-expired queries per arm. Entity keys/labels are available to all arms for acquisition and rolling removal; the rolling cache is counted. This task measures bounded recent-fact storage and adaptation, not unbounded accumulation or induction of new transferable rules.

All learning heads advance cumulatively from their own previous weights. No common ridge checkpoint refit. The exact primal uses rank-one inverse AND head updates; the exact dual uses inverse principal-submatrix removal and Schur complement addition, with incremental coefficient updates. Strict CG arms solve the true regularized rolling-window system to residual <=1e-8, followed by the same head-update algebra. Loose CG targets .05. Oja estimates an adaptive rank-four basis and diagonal preconditioner; cold and warm start from identical random basis, warm uses pretraining. Static prior is frozen after the same pretraining. Retrieval directly matches held-out view to cached active centroid. Query aliases are evaluation fixtures and never train an arm.

## Cost and quality, all roots

| Arm | Active-old accuracy | New accuracy | Packed persistent bytes | Counted fit+update+query arithmetic | Operations/correct new alias |
|---|---:|---:|---:|---:|---:|
| Exact primal | 94.182% | 94.950% | 8,512 | 101,662,720 | 4,357 |
| Exact dual | 94.182% | 94.950% | 5,696 | 134,670,848 | 5,771 |
| Plain CG | 94.182% | 94.950% | 3,904 | 785,226,590 | 33,650 |
| Static learned CG | 94.182% | 94.950% | 4,704 | 1,232,618,384 | 52,823 |
| Warm adaptive Oja CG | 94.182% | 94.950% | 4,704 | 1,146,077,528 | 49,114 |
| Cold adaptive Oja CG | 94.182% | 94.950% | 4,704 | 1,166,239,739 | 49,978 |
| Loose warm Oja CG | 92.859% | 93.656% | 4,704 | 409,858,250 | 17,807 |
| Latest-value retrieval | 100% | 100% | 3,136 | 90,046,464 | 3,664 |

All strict solver arms exactly match the observed classification counts, not an equivalence claim about future populations. Primal/dual held-out logit max difference 1.807e-13; strict CG max difference from primal 1.460e-7. All 23,552 solves per CG arm passed the recomputed residual check and denominator guard; zero dense fallbacks. Strict residual maxima <1e-8, loose max .04999748. This verifies the chosen numerical delivery checks; a solve residual bound does not by itself certify cumulative classification. Loose loses 1.323 pp old and 1.294 pp new relative to exact. Expired-fact performance is around chance (exact 24.130%, retrieval 23.810%); the window deliberately forgets.

The registered warm-strict economics test required <= cheaper exact all-in arithmetic and at most 1 pp loss on each active endpoint. Accuracy passes, economics fails by 11.273x the exact primal. Loose CG also fails both accuracy gates and costs 4.032x primal. Warm Oja is 1.729% cheaper than cold Oja after including fitting, yet 45.955% more expensive than plain CG. This is a small engineering proxy gain within an inferior algorithm family. Conditional warm-vs-cold break-even from average update savings is about 78 arrivals/root: extra offline fit 13,762,560 operations / observed total update savings 33,924,771 operations x 192 arrivals. That assumes stationary average rates, not measured crossing, and does not imply break-even against exact or retrieval.

Update-only arithmetic: primal 78,757,888; dual 29,616,640; plain CG 762,321,758; static CG 1,195,876,752; warm CG 1,109,335,896; cold CG 1,143,260,667; loose CG 373,116,618; retrieval zero under arithmetic counter (still inserts/deletes/allocates). Dual costs less than primal for updates but more for this query-heavy schedule, because it predicts directly from the kernel coefficients. A dual implementation caching primal weights or packed symmetric storage may shift the frontier; not tested. Primal identity setup/zero heads, runtime allocator, copies, indexing, some scalar bookkeeping, memory traffic and evaluation fixture costs excluded. Cost totals include instrumented dot/vector/matrix operations and selected arithmetic, not timing or hardware FLOPs. Sqrt counts separate (warm fit 33,280, update 542,504; exact zero under this counter). Storage includes ring centroids and uint32 labels, head/inverse/coefficients and preconditioner as appropriate, excluding transient buffers/metadata. These are packed implementation estimates rather than measured RSS. Pretraining data is separate evaluation-generated input and need not persist. No equal all-in budget or device-speed claim.

## Why preconditioning hurts here: exact rank obstruction

Let X have one column per active key, n columns in d dimensions. H=lambda I+XX^T. Let r=rank(X). The symmetric positive definite H has at most r+1 distinct eigenvalues, hence in exact arithmetic CG with zero initial iterate terminates in at most r+1 steps (the polynomial annihilating all eigenvalues, normalized to value one at zero, supplies the residual polynomial). The statement is an upper bound; finite precision can require more iterations and repeated eigenvalues fewer.

For a symmetric positive definite inverse preconditioner P=alpha I+U D U^T with rank(U)<=k and alpha>0, PCG is CG on P^(1/2) H P^(1/2). This equals lambda alpha I + lambda(P-alpha I) + P^(1/2) X X^T P^(1/2). The last two terms together have rank <= r+k, giving at most min(d,r+k+1) distinct eigenvalues. A prior with components outside the current data span can introduce additional spectral directions. If range(U) is contained in range(X), P preserves range(X) and its complement, so the rank perturbation is <=r. This restores the original upper bound but does not ensure faster convergence. Projecting into the live span or solving in dual coordinates incurs its own cost.

The observed mean iteration counts per solve align with this failure mode: plain CG 16.983, static prior 21.980, warm Oja 19.947, cold Oja 20.593, loose warm 5.909. The finite-precision result can exceed exact iteration bounds. The theorem alone does not prove the measured slowdown, but explains why indiscriminate prior preconditioning can destroy an already favorable low-rank structure. Where the rolling sample count is smaller than model dimension, dual or recursive direct methods exploit the algebra exactly. The bound is an exact mathematical derivation, not a native-model theorem.

The strict solve certificate is ||u-H^-1 x|| <= ||x-Hu||/lambda, since ||H^-1||<=1/lambda. True residual is recomputed, with an independent dense fallback if tolerance/denominator fails. Every solve met the criterion in this campaign. This certificate does not establish a bound on compounded head error, which is why the empirical parity checks remain necessary.

## Registered causal contrast

Separate diagnostic on the accumulated exact primal checkpoint before the first-shift arrivals; no oracle refit. 24 even arrivals/root, old aliases of all 16 previous entities, 768 repeated rows/root and 49,152 total. Use one-step normalized warm preconditioner direction, four independently seeded fixed random-basis directions matched in Frobenius weight displacement and new-key response. The shams receive candidate norm. Diagnostic is not the cumulative CG algorithm and its costs are excluded from the deployed budget.

| Outcome | Learned | Matched sham 0 |
|---|---:|---:|
| Old correct | 41,440/49,152 (84.310%) | 41,054/49,152 (83.525%) |
| Corruption of previously correct old facts | 5,498/46,277 (11.881%) | 5,910/46,277 (12.771%) |
| Recovery of previously wrong old facts | 661/2,875 (22.991%) | 687/2,875 (23.896%) |
| New aliases | 3,072/3,072 | 3,072/3,072 |

Before edit 94.151% old correctness. Mean paired root effect +0.785319 pp, 49 positive, 2 tied, 13 negative roots. Root SD .941227 pp; descriptive percentile bootstrap [0.557454,1.019287] pp, 10,000 replicates from Python random.Random(27005), sorted indices 250 and 9750. Sham variation 95/95 upper order statistic 64 = 2.083333 pp; scientific minimum 8 pp dominates, resolution 1/768. One planned primary comparison, alpha .05, target 20 pp, planned hypothetical 64 future roots, approximate resolvable effect 8.329616 pp. All other results descriptive; no outcome-dependent selection. Maximum matched dose error 2.310e-14 and current-key response error 2.495e-14. New aliases saturated and cannot establish differential acquisition fidelity. Primary gain stems from lower corruption with slightly lower recovery. EvalMath strict exit 2: PILOT_EFFECT_BELOW_FLOOR, BLOCKED (heldout_unsealed, pilot_effect_not_above_mechanistic_variation_floor). No confirmation population defined or authorized. Interval fully below registered minimum; no equivalence claim.

## Verification and limitations

Source/registration committed before running. First attempt failed the cumulative parity guard; the preserved engineering repair corrects a dual inverse downdate column offset (Q[0][j+1] for a sliced row) and adds diagnostic detail only. No scored results returned by failed attempt, no threshold/seed/arm change. Corrected run completed all 64 roots, 1,224,192 internal assertions across eight shards. All eight shard receipts independently reproduced byte-for-byte from fetched commit-pinned source in the ChatGPT V8 isolate. Root identities, fixed denominators, causal corruption/recovery ledger, solver bounds and aggregate costs audited in the isolate. Local CPython 3.13.5 executed exact pinned EvalMath source, reconstructed pilot Git blob and SHA-256 matched remote, and strict output hash is archived. Descriptive bootstrap executed locally. Direct git network failed DNS; GitHub connector wrote commits. Standalone Node CLI and audit.py not run locally; hosted CI, full repo tests, native BPD/TRM/TinyLoRA training and scientific confirmation unrun. Cross-engine float replay not tested.

Replay with Node and Python standard library:
```sh
python audit.py
python audit.py --replay
python preflight.py --pilot pilot.json --strict --report
# expected strict exit 2
```

## Next scientific decision

Stop scaling KCCL-05's weak one-step mechanism and costly CG preconditioner on this task. Random independent labels and high-quality centroid retrieval give an exceptionally strong lookup baseline; there is little opportunity to amortize a learned operator by discovering reusable rules. Shift the next development lane to *rule acquisition*: worlds with hidden shared compositional operators, independently generated paraphrases, changes to rules and unseen entities, common fixed query/learning budgets. Measure novel deductions without retrieval of the exact query, time/operations to a frozen target fidelity on fresh rule families, and earlier-rule interference. Compare exact structured rule learner, retrieval, fresh model, reused frozen encoder, replay, TinyLoRA, and candidate component-guided learning; include every stored byte and initial training cost. A 5–20M parameter local TRM is a reasonable native target, subject to a separate preregistration and checkpoint audit. No results here establish that compactRSI improves learning efficiency, and no native compute or confirmation is authorized.
