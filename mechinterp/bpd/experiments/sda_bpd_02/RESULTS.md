# SDA-BPD-02: learned access and composed block core

**Development only.** Source and registration were committed before scoring. First attempted combined authoring script had a parse error and wrote no files; split runners were frozen separately. No native BPD or LLM causal evidence, no GPU, no release or reuse of sealed BPD cohorts. Stacked on SDA-BPD-01 draft PR #193.

## Reproduce

Node >=18, no dependencies: `node archive.mjs > archive_full.json` and `node composition.mjs > composition_full.json`. Both committed runners were fetched and executed in V8. Archive source blob 3aaeb2cd79cb1cf25c442385891c30691a223282; composition blob 91c91c32a48a7a6abc842bb3164b8d2707d1326b. ARCHIVE_RECEIPT.json holds per-root aggregate scores, observed group counts, actual hot groups for audit and all preflight input. Four ARCHIVE_PAIRED files hold all 229,376 paired success bits and retrieval IDs. COMPOSITION_RECEIPT.json holds all 86,016 composition success bits, aggregate squared errors and the tied-gradient smoke. Full per-query errors for archive are regenerated from source.

## Archive: 64 roots, 4 nested regimes, 128 writes and 64 queries/regime, 14 arms

Smoothed group counts learned from 256 past events; observable write tags balanced across 8 groups. Actual future popularity is withheld except for oracle diagnostics. The shifted regime moves all high popularity to two previously low groups. Predictor is frozen, no test-time adaptation. Binary success is squared L2 error <= .25; NMSE is mean squared L2 on unit targets. Equal-sized hybrid budgets (1007 logical words), dense 1024, archive-only 1013; no actual RAM or CPU-time matching. Four shams permute counts, preserving count histogram and capacity. No wrong accepted keys in this random-key generator; false-hit and stale-key tests remain needed. No learned neural BPD selector.

| Arm | Local stable | Local shifted | Cross stable | Cross shifted |
|---|---:|---:|---:|---:|
| Dense delta | 52.22 | 48.66 | 50.12 | 48.19 |
| Block delta | 47.53 | 47.31 | 0.95 | 0.88 |
| Uniform archive | 52.83 | 52.88 | 11.13 | 10.52 |
| Recency | 51.78 | 50.73 | 9.57 | 10.74 |
| Residual | 57.15 | 57.01 | 10.79 | 11.28 |
| Learned counts | 63.23 | 49.10 | 30.88 | 4.74 |
| Learned x residual | 68.14 | 50.00 | 30.79 | 4.37 |
| Archive-only learned | 34.69 | 3.81 | 34.47 | 4.37 |
| Archive-only uniform | 11.91 | 11.28 | 12.28 | 11.60 |
| Oracle x residual | 67.99 | 67.50 | 30.81 | 31.03 |

Success percentages; all sham and diagnostic metrics in receipts. Local stable exception success improves from 51.04% residual-only to 77.20% learned x residual; cross stable archive-only beats the hybrid on accuracy and NMSE. Historical counts nearly match oracle in stable regimes but fail under deliberately disjoint shift.

## Strict EvalMath result

Executed Python preflight.py with Git blob hash verified against upstream 0ff062f76f5534d9f18425f986ae3e750397f50c (source copied into isolated local runtime, hash-object exact match). Inputs reconstructed losslessly from archived 64 root integer counts over 256 paired observations each. Strict exit 2. Primary all-regime mean +4.2664pp, root SD 3.1950pp, 57 positive, 5 negative, 2 ties. Calibrated 95/95 upper sham quantile 12.1094pp (rank 64, coverage 96.2476%), exceeding the +8pp science floor. Nominal hypothetical target +15pp, required 10 roots by approximate power; resolution at 64 hypothetical roots 13.2283pp. Neither number authorizes confirmation: observed mean below the matched-sham floor and heldout unsealed. REDESIGN_OR_PILOT_ONLY. Calibration applies to this registered synthetic generator and count-permutation sham mechanism only. No confidence interval or hypothesis test offered for exposed architecture diagnostics.

## Composition: distinct 64 roots, three nested regimes, seven arms

Train genuine products of block linear maps from identity with SGD, 256 writes (20% independently replaced labels), 64 independent clean unseen keys, no archive. Teacher is two fixed-partition random rotation stages for local/aligned cross regimes; unstructured signed-permutation teacher is out of sparse support. Sparse models all 128 trainable weights; one-stage block4 and two-stage pair models 128 leading forward pair visits; tied two factors repeated twice uses 256. Dense 1024 weights/visits. Step .65 and global gradient clip 1, same online stream. Different actual training time and depth, no matched wall-clock result. Finite-difference derivative for shared factor at identity agreed to 1.17e-12 absolute (one entry; smoke, not complete gradient audit).

| Arm | Local success | Cross success | Unstructured success | Cross NMSE |
|---|---:|---:|---:|---:|
| Dense | 93.24 | 94.24 | 91.70 | .13148 |
| Single block4 | 100 | 0 | 0 | .66014 |
| Same pairs | 0 | 0 | 0 | .64436 |
| Local factor product | 100 | 0 | 0 | .64837 |
| Cross factor product | 0 | 99.98 | 0 | .06730 |
| Misaligned pair product | 0 | 0 | 0 | .64908 |
| Tied cross, depth4 | 0 | 81.88 | 0 | .19020 |

Teacher topology chosen deliberately to test representability. Aligned two-factor product obtains high generalization at 1/8 dense weights/leading multiplications. Unstructured failure and misaligned controls rule out universal compression claims. Increased tied depth not beneficial in this setting. Composition study is exposed exploratory structural/trainability pilot, separate from archive primary and its preflight. Distinct cohorts across studies; no claim that 128 roots constitute one common effect or that these results transfer to native looped LMs.

## SDA-BPD-03 proposal

1. Online causal history: interleave accesses and writes, never see future weights. Fit discounted counts and a drift detector from past observations. Reserve a fixed fraction of slots for policy-independent residual or uniform coverage. Compare frequency-only and residual-only; equal measured bytes including predictor state, archive IDs, stale replacement metadata and routing index. Report regret vs oracle and group-wise loss through shifts. Add near-collision keys and overwrites. Freeze shift hazard and severities before scoring.
2. Geometry: infer sparse pairing from past training examples via cross-covariance and capacity-constrained matching, freeze on unseen keys. Compare fixed, random and learned routing, include routing metadata, calibration cost, compute-matched dense and block controls. Study reachability via the product of Boolean adjacency supports: possible influence exists only along paths in ordered partitions; path existence does not guarantee arbitrary independent map parameters. Compare tied 2/4/8 passes with matched parameter and separate equal-compute budgets.
3. Joint architecture only after both modules improve on strongest controls. Fresh development roots and calibrated shams; separate confirmation registration, explicit release. Preserve all failed arms. No changes to DataGoblin pretrain.
