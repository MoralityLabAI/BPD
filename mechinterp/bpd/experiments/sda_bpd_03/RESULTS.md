# SDA-BPD-03: causal online archive admission and learned sparse routing

**Development only.** Stacked on PR #194. Both runners committed before scoring, fetched back and executed in V8. No old protected cohorts, no confirmation release, no neural BPD/LLM or GPU claims. Two distinct 64-root cohorts (128 total, not one pooled statistical unit). All 761,856 arm-query outcomes retained. CPU execution in V8; local Node/CI replay not independently performed.

## Reproduction

Node >=18, no dependencies: `node archive.mjs > archive_full.json`, `node routing.mjs > routing_full.json`. Archive source blob 8a1b50374a112cb744ea18def999af1cbc4c8e9b, routing 201a0cde40e75aff2653f43a71196c32cc6d148b. ARCHIVE_RECEIPT holds per-root sums, timing-control effects and drift histories; eight ARCHIVE_PAIRED shards preserve all success bits, query IDs/tags and selected IDs. ROUTING_RECEIPT holds all success bits, errors by root/arm, selected and true partitions and stage pairings.

Run `node make_preflight.mjs` in this directory to generate exact rational planner inputs from integer counts. Use EvalMath skills/evalmath-mechinterp-power/scripts/preflight.py, Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c. The retrieved Python source was reconstructed locally, checked with git hash-object (exact blob match), and executed with strict mode on exact rational effects from the same root aggregates. Both commands exited 2. Receipts ARCHIVE_PREFLIGHT and ROUTING_PREFLIGHT are the actual numerical outputs. No confirmation sample generated.

## Archive

64 independent root seeds; stable/abrupt/cyclic are nested. 64 initial keys, 96 overwrite events with two reads per event, 128 prior group-access observations, 16 arms. 36,864 queries per arm; 589,824 paired arm-query scores. Key pairs are deliberately near collisions; some share tags. The stable world uses a block-local signed permutation teacher; both shift worlds use global signed permutation. Cross-regime differences thus confound geometry and shift; within-regime arm contrasts share identical streams. Current target values are never used to estimate accesses. The true current popularity is only supplied to the oracle diagnostic on write. Cache candidates are retained entries plus the current write; evicted records cannot be reloaded. A known ID overwrite invalidates an existing archived value. Predictor observes tags only after reads; no answer-based feedback and no read-time cache refill. Drift features are causal snapshots before each overwrite.

Fast EMA alpha .10; slow alpha .015; lambda = clamp((TV(fast,slow)-.08)/.30,0,1). Admission uses insertion residual times a convex blend of fast frequency and uniform. Residual reserve is three of twelve slots when enabled. Strong primary control: EMA with the same reserve, no drift shrinkage. Four causal lambda-delay controls (4/8/16/32 accesses), all with the same capacity, estimator and reserve; these are timing controls, not physically dose-matched placebo nulls. The tolerance floor below describes this control family only. Common group-and-margin gate uses the observed tag and top-two cosine margin .025; .85 acceptance threshold. Ungated arm removes both restrictions at once, so individual gate components are not identified. Success is squared L2 <= .25 for unit targets; NMSE is mean squared L2.

Logical state budget: 1017 scalar slots for hybrids (128 core + 61 predictor/control + 12*69 record words), 958 for archive-only (13 records; a fourteenth would exceed the 1024-word dense budget), dense 1024. Count includes ID/group/time/tie/loss, predictor arrays, delay history and scalar allowance; actual JS object overhead, temporary sort workspace, generator and runtime excluded. No physical RAM or wall-clock equality.

| Arm | Stable success | Abrupt success | Cyclic success |
|---|---:|---:|---:|
| Dense | 50.66 | 51.87 | 50.78 |
| Residual | 49.28 | 21.16 | 22.06 |
| Uniform | 46.45 | 23.98 | 22.86 |
| Recency | 45.12 | 22.31 | 22.05 |
| Frozen | 61.82 | 30.97 | 20.98 |
| EMA | 61.74 | 37.06 | 29.25 |
| EMA reserve | 60.48 | 36.08 | 29.39 |
| Drift | 59.00 | 33.71 | 26.04 |
| Drift reserve | 57.88 | 32.52 | 25.84 |
| Drift reserve ungated | 60.92 | 38.52 | 31.90 |
| Archive only | 42.76 | 33.35 | 27.10 |
| Oracle reserve | 62.40 | 38.69 | 31.36 |
| Delay 4 | 57.87 | 32.42 | 26.24 |
| Delay 8 | 58.07 | 32.10 | 26.51 |
| Delay 16 | 58.06 | 32.19 | 26.93 |
| Delay 32 | 57.98 | 32.38 | 26.79 |

Percent success. Primary all-regime root-mean drift_reserve minus ema_reserve = -3.2389pp; 5 positive, 59 negative, 0 ties; SD 2.2651pp. Timing-control 95/95 upper tolerance bound 10.9375pp (rank 64, 1-.95^64 coverage approximately 96.25%), exceeding +8pp registered science floor. Strict planner REDESIGN_OR_PILOT_ONLY (heldout_unsealed, pilot_effect_not_above_mechanistic_variation_floor). Hypothetical 5-root power and 11.73pp resolution numbers are planning outputs only, unusable to authorize a campaign. Shrinking the fast estimator toward uniform under drift harms performance relative to trusting EMA. Residual reserve is also weak: compare reserve/no reserve rows. EMA itself substantially improves cyclic performance vs frozen. Cross-block dense and archive-only controls remain important.

Wrong-ID accepted retrieval drops from 13.64/13.26/13.79% to 5.96/5.64/4.52% under the combined group/margin gate (stable/abrupt/cyclic); the gate loses binary recall. Gate selection cost should be tied to actual downstream harm. Similar keys sometimes carry similar true values, so wrong-ID rate and task error differ. This pilot does not test stale-cache harm under a broken invalidation protocol, only overwrites with known-ID invalidation.

## Routing

Distinct 64 roots, three nested teacher regimes, 14 arms, 12,288 unseen queries per arm, 172,032 paired scores. Local and hidden teachers each use two stages of independent 2x2 rotations inside four-coordinate groups; hidden groups are randomly relabeled, both ordered pairings unknown. Unstructured teacher is a random signed permutation. Calibration training pairs 128, calibration-validation 64, fresh training 256; all observed training targets independently corrupted with probability .20. Clean evaluation keys are generated separately. Ridge map estimate (lambda .02) uses calibration pairs only. Greedy constrained matching chooses strongest remaining coordinate pair then adds two maximizing symmetric squared coupling to the pair and each other. For each learned quartet, all six ordered distinct pairings are fit on calibration pairs and selected by validation error. Final model is reset to identity and fitted to all 448 observed pairs; no validation or evaluation query enters routing before its allowed split. Validation is reused in final fitting after routing selection; final clean test is independent of that process.

Fixed, random and shuffled-label routing controls use the same final training data. Four shams permute calibration labels for routing discovery only. Dense-prefix diagnostic fits 56 of 448 pairs, equating leading final-fit pair visits to sparse two-factor fit, not total calibration/backprop/time. All sparse models use 128 trainable weights, shared 64-word explicit route allowance (192 logical words), 128 leading forward pair visits except tied-depth4 (256). Dense 1024 weights/visits. Inference compression at d32 is 8x weights/forward visits, 5.33x logical storage with routing allowance. Actual memory, latency and total training costs not measured. Candidate selection alone spends 6*8*128*16 = 98,304 leading calibration-training forward pair visits plus 49,152 validation visits, compared to 57,344 final sparse fit visits; excludes backprop, ridge solve and matching. No claim of training speedup. The unstructured oracle_product column falls back to the fixed product because that teacher has no quartet oracle; it is not a true unrestricted oracle.

| Arm | Local success | Hidden success | Unstructured success | Hidden NMSE |
|---|---:|---:|---:|---:|
| Dense | 93.97 | 94.38 | 95.78 | .13419 |
| Dense prefix | 11.57 | 9.81 | .44 | .40514 |
| Fixed block4 | 100 | 0 | 0 | .79243 |
| Random block4 | 0 | 0 | 0 | .79131 |
| Learned block4 | 100 | 100 | 11.33 | .06001 |
| Fixed product | 43.24 | 0 | 0 | .79279 |
| Learned product | 100 | 100 | 2.25 | .07034 |
| Learned groups/random product | 39.50 | 44.19 | 3.54 | .27239 |
| Learned tied depth4 | 87.16 | 89.04 | .10 | .16527 |
| Oracle product | 100 | 100 | 0 (fixed fallback) | .06258 |
| Four shuffled controls | 0 each | 0 each | 0 each | .78887-.79562 |

All 512 hidden groups recovered exactly, all 4096 clean queries per learned block4 and learned product correct at the chosen threshold. Ordered pair recovery only 68.95% hidden, 71.29% local; perfect threshold success does not certify unique recovery of the teacher factorization. Simpler learned block4 has lower NMSE than learned product at equal trainable weights. Extra tied depth hurts here. Unstructured teacher exposes limited support of a static quartet partition. The geometry result is a synthetic structural and trainability pilot for matched teacher families, not native BPD or LM evidence.

Primary hidden learned_block4 minus fixed_block4 +100pp on all 64 roots, all four sham effects zero. Strict planner REDESIGN_OR_PILOT_ONLY (heldout_unsealed); 8pp scientific floor, 0 observed sham floor. Saturated binary outcome and zero variance mean the nominal 5-root power estimate is not a reliable plan for harder domains. No confirmation inference. NMSE and continuous support errors should be primary in the next, less degenerate study. Other routing diagnostics were exposed and not prospectively confirmed.

## Follow-up: geometry before joint model

Do not integrate the proposed drift-shrinkage module into a native model on this evidence. Retain simple EMA as a baseline, test adaptive decay rates and admission costs, and introduce an explicit wrong-retrieval cost independently of binary recall. A later joint experiment requires wins against strongest separate controls.

For isotropic unit inputs E[xx^T]=I/d, any linear maps A,B satisfy E||Ax-Bx||^2=||A-B||_F^2/d. For a fixed block partition, the best block-diagonal approximation is A masked onto its permitted entries; irreducible error is the squared off-block Frobenius mass/d. For signed-permutation teachers this is exactly the fraction of output coordinates whose source lies in another block. These identities are algebraic under the stated covariance assumption, not empirically established generalization claims. They give a measurable routing objective beyond saturated accuracy.

SDA-BPD-04 proposed: sweep hidden block strength, calibration sample count, label noise, overlapping/moving partitions and global interactions. Learn sparse factor routing with multi-scale matchings, include a fixed butterfly or rearrangeable switching-network control for permutation teachers, and compare sparse-plus-low-rank or dense escape paths at explicit total budget. Use continuous held-out NMSE and off-block energy as primary, calibration overhead and routing metadata charged. Compare learned block4 to learned products (same weights) and dense (same measured total resource or explicitly separate budget). Establish causal support by ordered reachability and topology perturbation with matched physical dose; reachability alone does not imply arbitrary numerical expressivity. Freeze harder fresh development roots before any separate confirmation registration. No DataGoblin pretraining changes.
