# SDA-BPD-05: adaptive compactification, transfer across generator families

Development only. Stacked on PR #198. One fixed meta-training cohort of 64 roots and 64 distinct development evaluation roots, four new families (16 each). No scientific confirmation, native BPD/LM evidence, or change to DataGoblin pretraining.

## Reproduction and provenance

Node >=18, no dependencies: `node selector.mjs > full_receipt.json`. Source blob ed82ba381f65d2bd74ac83ffe43742e31f2d9900, frozen before scoring, fetched and run in V8. SELECTOR_RECEIPT.json contains every root's features, observed sample counts, candidate means, population errors, chosen arms, fitted 48 coefficients, four control fits, and timing receipt. Eight TRAIN/DEV_LOSSES shards preserve all 78,848 candidate-query loss values (128 roots x seven candidates x 88 validation/test examples), including 28,672 clean development test candidate-query losses. Policies reuse candidate losses, not additional independent observations. The fetched summary was recomputed from per-root metrics: zero inconsistencies in policy means, choice histograms or planner effects. Upstream EvalMath preflight.py --pilot PREFLIGHT_INPUT.json --strict is the intended replay. PLANNING_CROSSCHECK.json is an independent JS arithmetic crosscheck; strict upstream Python itself and independent Node/CI replay have not been run. Recorded execution ~20.8 seconds in the V8 execution environment, excluding commits; includes single-root timing exercise.

## Frozen protocol

Dimension 32. Training families: hidden local blocks, block+rank2, overlapping blocks, signed permutation. Development evaluation families: block+rank3, overlapping blocks+rank1, permutation+rank2, block+dense tail. Generator family held-out means distinct compositions of structures rather than arbitrary unknown domains. Each root draws calibration count from 48/96/192 and label replacement probability from .05/.20/.35. Separate calibration, 24 noisy validation samples and 64 clean test samples. All candidate parameters derive from the same ridge estimate of calibration observations. The selector receives only eight observable features: bias, normalized sample count, calibration residual, off-block4 and off-block8 energy fractions, top-four row energy retention, approximate rank2 concentration of the off-block4 residual, and normalized fitted-map energy. Teacher matrix, true corruption probability, family label and clean test loss are audit-only. Train meta ridge (.08 penalty) on training-root noisy validation bounded scores; no training or dev clean test score used in meta fitting or fixed arm selection. A 50/50 mixture of predicted and observed validation bounded scores is fixed before scoring. Feature-only, fit-energy proxy, validation-only, and training-selected fixed architecture are controls. Four shuffled training-target fits repeat the same blend and information budget. Retrospective oracle chooses minimum clean test loss within the six compact candidates; dense is a separate 1024-word diagnostic, not in oracle menu. All families equally represented. The 64 evaluation roots are fresh development, not a protected confirmation cohort.

## Results

Mean clean squared reconstruction error, target population energy normalized to one. Regret is error minus same-menu retrospective compact oracle.

| Policy | Error | Regret |
|---|---:|---:|
| Fixed overlap_rank1 | .31693386 | .04730139 |
| Fitted-map proxy | .30011293 | .03048045 |
| Feature-only meta | .29051257 | .02088009 |
| Validation only | .28098637 | .01135390 |
| Learned+validation | .27943189 | .00979942 |
| Compact oracle | .26963247 | 0 |
| Dense diagnostic | .26322918 | -.00640330 |
| Shuffled blend 0 | .28570156 | .01606908 |
| Shuffled blend 1 | .29184506 | .02221259 |
| Shuffled blend 2 | .29073329 | .02110081 |
| Shuffled blend 3 | .29581920 | .02618672 |

Relative raw error reduction blended vs fixed 11.83%, vs validation-only 0.553%. Validation-only already realizes 76.0% of the fixed-to-oracle regret reduction. Blended realizes 79.3%. The small mean raw gain over validation is outlier-sensitive: 3 positive,14 negative,47 tied roots; one root (sda05-dev-52) gains .378810 in raw error. Removing that root is a descriptive sensitivity diagnostic, not a new primary test: remaining mean raw gain -.004434. Frozen primary bounded gain (1/(1+MSE) averaged per root) is -.00002717, SD .02030386; blend does not improve it. Feature-only is worse than validation overall and can be useful only as a prospective cheap-screening proposal. No post hoc blend coefficient tuning.

| Held-out family | Fixed | Validation | Feature | Blend | Compact oracle | Dense |
|---|---:|---:|---:|---:|---:|---:|
| Rank3 local | .25856 | .21596 | .19898 | .19740 | .18715 | .19936 |
| Overlap rank1 | .31736 | .29479 | .34207 | .30202 | .29479 | .30885 |
| Permutation rank2 | .28532 | .24431 | .23444 | .24504 | .23017 | .26851 |
| Dense tail | .40650 | .36889 | .38657 | .37327 | .36642 | .27620 |

Learned blend selects block4 8/64, block8 3/64, block4+rank2 18/64, overlap+rank1 25/64, row4 10/64, rank4 0/64. Validation already reaches oracle mean in overlap-rank1 family. Dense tail exposes meaningful capacity deficit even in compact oracle. The dense comparison should be interpreted by family and resource budget. Raw clean error, population Frobenius risk, each candidate and all negative controls preserved.

## Packed representation and benchmark

Candidate logical cap 288 scalar/index words, 64-word selector reservation (48 Float64 learned coefficients plus 16-word allowance). All candidate selections respect cap 352 words, with max 352 confirmed from root receipts. Dense has 1024 weight words. Block order and row indices are uint16; weights and rank factors float64. Actual inference operators are packed typed arrays. The apply function uses only the relevant blocks, optional disjoint-pair cross corrections, low-rank dot/add factors or sparse rows; no dense matrix for compact apply. Dense matrices still used in calibration/fit/feature extraction; exact audit reconstructs columns using basis queries. Block4 packed-mask parity checked on all 128 roots at 1e-10 tolerance. Other arms scored via their actual packed applies, not via independently constructed compact/dense parity pairs. Object/header, scalar metadata, temporary workspace, input/output, training/validation buffers, JIT and heap overhead are excluded from byte counts. This is serialized payload size, not process RAM. Selection evaluates all six candidates; neither feature calculation nor validation has been shown to reduce total fit cost.

Representative first development root only, 2048 warm-ups/arm and 5 x 8192 hot applies to reused inputs, median wall time from coarse Date.now. Excludes fit, selection, allocations outside loop, and production-device cost. No matched native kernel or hardware claim.

| Candidate | Words | Buffer bytes | Leading MACs | Median us/apply |
|---|---:|---:|---:|---:|
| block4 | 160 | 1088 | 128 | 10.86 |
| block8 | 288 | 2112 | 256 | 20.26 |
| block4 rank2 | 288 | 2112 | 256 | 20.51 |
| overlap rank1 | 288 | 1920 | 224 | 17.58 |
| row4 | 256 | 1280 | 128 | 15.14 |
| lowrank4 | 256 | 2048 | 256 | 16.72 |
| dense | 1024 | 8192 | 1024 | 64.33 |

Blend mean candidate payload 1779 bytes and 267 logical words, plus 384 bytes of actual coefficients (48*8); conservatively adding all 64 reserved words as 512 bytes gives 2291 bytes, 3.58x smaller than dense payload. Coefficients and allowance shared across models; actual total process memory unknown. Block4+rank2 observed representative hot-apply ratio ~3.14x, overlap rank1 ~3.66x, block4 ~5.92x. Timing is V8 host-specific with one representative root; not a CPU/GPU kernel qualification. Need independent repeated benchmark on target device and a scaling sweep.

## Scientific gate

Primary bounded gain = -.0000271672, registered meaningful floor .02, hypothetical target .05, largest absolute shuffled-fit control .11932361 (rank 64 maximum, nominal 95/95 coverage 1-.95^64=.96247586 under independent identically distributed roots). Family-balanced stratified design and shared meta-fit make this only a conditional descriptive tolerance floor, not proof of valid pooled independent causal sham calibration. Negative controls share one fit each across roots; no independent selector-training replicates. The independent JS crosscheck gives REDESIGN_OR_PILOT_ONLY: unsealed heldout, hypothetical target and observed effect below floor, undefined power. No confirmation release.

## Next SDA-BPD-06: validation budget and deployment decision

Carry forward validation-only as strongest operational baseline. Prospectively freeze a new development source-family mixture with multiple independent selector training seeds. Test progressive candidate racing: build cheapest block candidate first, use feature-based shortlist of two or three, then sequentially allocate validation samples to discriminate regret. Include all six candidates for audit but meter actual construction time of the shortlisted path separately. Compare random order, fixed strongest arm, full validation, feature shortlist, confidence-bound racing, and a separate charged dense fallback. Freeze allowed validation and construction budget, effect/regret tolerance, and stopping rule before scoring. Track time-to-chosen-operator, deployed bytes, normalized regret and family-tail risk. Dense fallback must pay 1024 words and be compared on average budget and hard maximum separately. Test actual packed kernel across dimensions 32,64,128,256, use target-device profiling; no native BPD/LM adaptation until resource and regret gates are met. Consider MathCan risk certificate for validation-margin stopping and architecture-selection regret under finite-sample bounds. Keep all earlier negative findings and protected cohorts intact.
