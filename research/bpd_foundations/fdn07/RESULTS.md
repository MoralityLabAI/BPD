# FDN-07: joint unary behavioral consistency

## Registered decision

Maximin6 improved simultaneous correctness on all six reversible continuations from **1125/1536 (73.24%)** for Mean6 to **1217/1536 (79.23%)**, a paired **+5.9896 percentage points**, below the preregistered +10 pp advancement threshold. There were 104 paired gains and 12 losses; eight of 12 model roots were positive, none negative and four tied. This positive but subthreshold development result does not justify confirmation. The registered next action is to improve the contrast or delivery before additional confirmation compute; keep the investigation unary.

All vetoes passed descriptively: Maximin6 exceeded scalar, MeanIX and each matched random sham on all-six accuracy; complete signatures improved from 1102 to 1206/1536; and reset correctness improved from clean's 21393 to 21460/21504. Maximin6 recovered 85 and corrupted 18 reset endpoints relative to clean. These observations do not calibrate the sham tail or convert the result to confirmation.

## Complete registered comparison

Twelve independently initialized model/symbol environments share one fixed two-state algebra. Each has 128 development prefixes and 20 continuations; these are repeated measures, not independent roots. Both-I/X, all-six and full-signature counts have 1536 prefixes; I/X has 3072 endpoints and reset has 21,504. Full donor is an unmatched diagnostic. Privileged6 is a recipient-specific outcome-informed optimizer run only after ordinary policies were fixed and scored; it is not a deployable policy or a certified upper bound.

| Arm | I/X /3072 | Both I/X /1536 | All six /1536 | Reset /21504 | Complete signature /1536 |
| --- | ---: | ---: | ---: | ---: | ---: |
| clean | 107 | 6 | 2 | 21393 | 2 |
| scalar | 1092 | 165 | 11 | 21291 | 11 |
| mean6 | 2675 | 1212 | 1125 | 21430 | 1102 |
| maximin6 | 2712 | 1277 | 1217 | 21460 | 1206 |
| meanIX | 2736 | 1245 | 613 | 21400 | 597 |
| shuffled6 | 783 | 177 | 141 | 21399 | 139 |
| sham0 | 371 | 19 | 3 | 21304 | 3 |
| sham1 | 386 | 14 | 2 | 21300 | 2 |
| sham2 | 354 | 12 | 2 | 21315 | 2 |
| sham3 | 372 | 10 | 1 | 21304 | 1 |
| full_donor | 2829 | 1293 | 1061 | 21381 | 1055 |
| privileged6 | 2309 | 1035 | 992 | 21457 | 967 |

The common 90-degree interventions matched per-token physical chords, averaging H 1.41998 and L 7.99999 across roots. The maximum recorded constrained head/radius/chord error was 3.34e-06, below 1e-4. The independent audit reconciled raw logits and recorded certificates; it did not independently rerun native state updates.

## Word-level and fit evidence

The following counts use 1536 prefixes per word. I = identity, X = flip, Z = reset to zero, O = reset to one; two-letter words are applied left to right.

| Word | Mean6 | Maximin6 |
| --- | ---: | ---: |
| I | 1238 | 1294 |
| X | 1437 | 1418 |
| Z | 1536 | 1536 |
| O | 1536 | 1536 |
| II | 1334 | 1360 |
| IX | 1454 | 1428 |
| IZ | 1536 | 1536 |
| IO | 1536 | 1536 |
| XI | 1357 | 1341 |
| XX | 1441 | 1421 |
| XZ | 1536 | 1533 |
| XO | 1532 | 1528 |
| ZI | 1534 | 1532 |
| ZX | 1468 | 1507 |
| ZZ | 1536 | 1536 |
| ZO | 1536 | 1536 |
| OI | 1536 | 1536 |
| OX | 1536 | 1536 |
| OZ | 1536 | 1536 |
| OO | 1536 | 1536 |

On the 42 intervention-training prefixes per root, Mean6 satisfied all six on 386/504 and Maximin6 on 420/504; on the 128 development prefixes per root they satisfied 1125/1536 and 1217/1536 respectively. Training prefixes are used in policy fitting and the two sets share the same model and algebra. Full step-by-step training losses and all arm metrics remain in the [development receipt](results/receipt.json).

Privileged6 achieved 992/1536 all-six and 967/1536 complete signatures, below the ordinary Maximin6 totals under the same 32-step per-recipient budget. This does not bound what is attainable: recipient-specific optimization, initialization, finite budget and geometry remain confounded. The result does not establish a unique failure boundary or equivalence beyond these 20 words. It does show that changing from average to a smooth worst-loss objective improved joint consistency in this small development setting without reaching the preregistered effect floor.

## Resolution and evidence

The pinned EvalMath preflight (`bc45006d675378ab963aae42dd3270939e25e150`) ran with `--report --strict`, **exit 2**, returning `PILOT_EFFECT_BELOW_FLOOR` and a blocked statistical gate. One primary comparison, +10 pp scientific minimum, 1/128 within-root resolution, and 12 independent model/environment draws were registered. The worst observed absolute sham contrast was 1.5625 pp, but a 95/95 sham tolerance bound is uncalibrated; at least 59 fresh independent sham worlds are needed for the sample-maximum rule. The estimated normal-based resolution and power in the [preflight](results/preflight-report.json) are planning estimates, not confirmation.

Source starts at full-checkout commit `26f5f54e3442e0a6c56a1814b81ca9060a5b62b4`; source/test/audit Git blobs are `874f4470c4ba9eb85b18a574d03377a9952c0de8`, `26bdab03476e25ab0857726e6dd73f3cdd561a91`, and `3ee4b4f95a755ead70198bd771cefe75664a8a53`. Windows Python 3.12.5, PyTorch 2.10.0+cpu, NumPy 2.5.5, one CPU thread; CUDA disabled for the registered run. Smoke seed 1261299 was excluded. Full-checkout unit tests passed 3/3; smoke, smoke audit, all 12 development roots, development audit, same-host replay and replay audit passed. Both runs exactly matched all root records, fitted-weight hashes and raw NPZ hashes; no cross-host identity is claimed. Each development audit reconciled 368,640 endpoints.

Raw NPZs and complete logs remain on approved local D: storage; the [SHA-256 manifest](results/raw-manifest.json) identifies the artifacts but is not a backup. [Receipt](results/receipt.json) · [Replay](results/replay-receipt.json) · [Summary](results/summary.json) · [Pilot](results/pilot.json) · [Smoke audit](results/audit-smoke.log) · [Development audit](results/audit-main.log) · [Replay audit](results/audit-replay.log).

For replay, use the commands in [README.md](README.md) from a full checkout and fresh output directories, then run the pinned preflight with `--report --strict` and preserve its exit status. Compare model/root records and raw SHA-256 hashes excluding wall time. Hosted FDN-07 execution and cross-host replication remain separate, unverified checks. No sealed cohort, pretrained download, remote model call, GPU allocation for the registered run, or merge occurred.

The user separately authorized a GPU-assisted Dory component follow-up. Its cached-feature architecture, matched random-feature control, four exploratory roots and results are reported in [Dory component](dory_component/RESULTS.md); these outcomes do not change or reselect the registered primary.
