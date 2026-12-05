# FC05 held-out rank-allocation recount

DP12 beat source-dose-matched flat rank three by **0.034416591 nats** on average across the 59 published development model roots. Its advantage fell to **0.008083953 nats** against the mean of eight source-matched, same-rank shams, below the registered **0.020** scientific mean requirement. Flat rank four achieved lower average NLL than DP12 with 16 total ranks. The registered disposition remains `FULL_TANGENT_CALIBRATION_PILOT_ONLY`. [Original protocol](../PROTOCOL.md) · [Original results](../RESULTS_20261118.md)

## All 59 roots

Each root is an independently trained four-pass DenseLooper. Each arm used the same 1,024 held-out binary cases within that root. An NLL win means lower final held-out NLL for DP12. Ties use the source receipt precision. Positive mean differences favor DP12. The last columns count strict threshold crossings in each direction. Applied to individual observations or other comparators, 0.020 is descriptive. Its registered scientific role is a cohort mean requirement for the mean-sham contrast.

| Comparator | Roots | DP12 wins / losses / ties | Comparator mean NLL | DP12 mean NLL | Paired mean advantage, nats | > +.020 | < −.020 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dose-matched flat `(3,3,3,3)` | 59 | 49 / 9 / 1 | .156038 | .121621 | +.034416591 | 26 | 0 |
| Mean of eight matched shams | 59 | 47 / 12 / 0 | .129705 | .121621 | +.008083953 | 7 | 0 |
| Lowest held-out NLL among the eight shams | 59 | 19 / 40 / 0 | .115310 | .121621 | −.006311199 | 0 | 8 |
| Flat `(4,4,4,4)` | 59 | 21 / 38 / 0 | .116836 | .121621 | −.004785589 | 1 | 5 |

The published per-root CSV supplies the registered dose-flat3, mean-sham and flat4 contrasts. Their absolute means in the table use the independent task audit. The original flat4 contrast is DP12 minus flat4 and is sign-reversed here for consistent win direction. The lowest-NLL sham is selected separately per root on that same exposed held-out NLL. It describes how often an available matched orientation could beat DP12 and is an outcome-selected comparison. [Per-root CSV](../results/FC05_PER_ROOT.csv) · [Independent task audit](../results/FC05_TASK_RECEIPT_AUDIT.json)

## Eight matched orientations

Sham index is acceptance order within a root. Each index refers to different actual directions across models. The shams retain DP12's rank tuple, use the same fixed 0.25-radian angle, and match source write RMS and first-order score moments within the registered tolerances. Pooled wins describe 472 repeated pairs nested in 59 model roots.

| Accepted sham index | Pairs | DP12 wins / losses / ties | Paired mean advantage, nats | > +.020 | < −.020 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 59 | 47 / 12 / 0 | +.007718025 | 6 | 1 |
| 1 | 59 | 41 / 18 / 0 | +.007422963 | 7 | 1 |
| 2 | 59 | 44 / 15 / 0 | +.008155045 | 11 | 1 |
| 3 | 59 | 45 / 14 / 0 | +.008681823 | 10 | 2 |
| 4 | 59 | 44 / 15 / 0 | +.009733077 | 15 | 1 |
| 5 | 59 | 46 / 13 / 0 | +.009239830 | 10 | 1 |
| 6 | 59 | 40 / 19 / 0 | +.006158503 | 8 | 2 |
| 7 | 59 | 41 / 18 / 0 | +.007562359 | 11 | 2 |
| Pooled within roots | 472 | 348 / 124 / 0 | +.008083953 | 78 | 11 |

DP12 beat at least one sham on 58/59 roots and all eight on 19/59. The direction of the mean advantage over flat3 survives against the mean matched sham, with about one quarter of the magnitude. The mean-sham advantage misses the scientific margin, and DP12 loses to an outcome-selected matched orientation on 40/59 roots. The historical strict EvalMath preflight reproduced `REDESIGN_OR_PILOT_ONLY` with exit code 2 using the original FC04 effects and independently calibrated FC05 sham floor. This recount supplies no new scientific release decision. [Original EvalMath input](../results/FC05_EVALMATH_INPUT.json) · [Original decision](../results/FC05_EVALMATH_PREFLIGHT.json)

## Originally selected rank tuples

Each cell gives mean comparator-minus-DP12 NLL, then wins/losses/ties, then the number strictly above +.020. Strata are descriptive because ranks were selected from each model's source geometry. The three singleton strata each describe one root.

| Selected tuple, visits 1–4 | Roots | Dose-matched flat3 | Mean matched sham | Lowest-NLL sham | Flat4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `(4,3,3,2)` | 22 | +.019513 · 18/4/0 · 6 | +.008923 · 18/4/0 · 2 | −.005215 · 8/14/0 · 0 | −.004427 · 7/15/0 · 0 |
| `(4,4,2,2)` | 19 | +.057188 · 17/2/0 · 12 | +.005118 · 13/6/0 · 2 | −.008390 · 5/14/0 · 0 | −.006861 · 5/14/0 · 0 |
| `(5,3,2,2)` | 15 | +.033862 · 13/2/0 · 8 | +.011854 · 14/1/0 · 3 | −.003691 · 6/9/0 · 0 | −.001439 · 8/7/0 · 1 |
| `(3,3,3,3)` | 1 | .000000 · 0/0/1 · 0 | +.008721 · 1/0/0 · 0 | −.030908 · 0/1/0 · 0 | −.032628 · 0/1/0 · 0 |
| `(3,4,3,2)` | 1 | −.000340 · 0/1/0 · 0 | +.003128 · 1/0/0 · 0 | −.001733 · 0/1/0 · 0 | −.002495 · 0/1/0 · 0 |
| `(6,2,2,2)` | 1 | +.007122 · 1/0/0 · 0 | −.006272 · 0/1/0 · 0 | −.010220 · 0/1/0 · 0 | +.002116 · 1/0/0 · 0 |

The selector spent more rank on visits 1–2 than on visits 3–4 in 58/59 models. Mean ranks were `(4.254, 3.322, 2.407, 2.017)`. This supports testing extra early-visit capacity under a fixed budget. It leaves the separate contribution of each visit unidentified because DP12 changes per-visit ranks and projector directions jointly. The `(4,4,2,2)` stratum has the largest flat3 advantage but the smallest matched-sham advantage among the three common tuples. That is a concrete reason to test equal-rank, dose-matched orientations before crediting an allocation rule.

For Inky Mini, the transferable hypothesis is that capacity might matter more at some cross-loop read edges than others. A native test can compare each edge and both edges jointly while matching physical intervention dose and using orientation controls. FC05's four visits, low-dimensional synthetic task, and selected rank tuples provide no measured Inky Mini allocation or accuracy effect. [Inkling read-edge protocol at its original source commit](https://github.com/MoralityLabAI/BPD/blob/e7fca939f7aa98c86b962a142eec3e5aaa758179/mechinterp/bpd/experiments/inkling_routing/INK_ATLAS01.md)

## Accuracy and evidence access

**Accuracy gain is unresolved.** The committed task audit contains 826 per-arm/root final NLL values, provenance for the original task files, and a check that recomputed correct counts and aggregate accuracies matched the original audit exactly. It omits the armwise counts, predictions, logits and labels. `FC05_PER_ROOT.csv` records paired NLL effects and admission details. Those values cannot recover exact binary accuracy, case-level flips, or solves. The original archive is documented to contain 59 task NPZ files with 1,024 labels per root and logits for the clean arm, five fixed arms, and eight matched shams. GitHub confirmed the archive is unexpired. The Cloud proxy denied its download on redirect to blob storage, and the connector's returned file URL was also inaccessible from the executor. The local accuracy result therefore remains null. [Published evidence manifest](../results/PUBLISHED_EVIDENCE.json) · [Original archive](https://github.com/MoralityLabAI/BPD/actions/runs/44319021117/artifacts/14434720197)

## Reproduce

From the repository root, use Python 3.11 or later. The published-input recount uses only the standard library and verifies SHA-256 before reading the 59 rows.

```sh
script=mechinterp/bpd/experiments/nc09_fixed12/full_tangent_calibration_fc05/postrun/recount_rank_allocation.py
python "$script" > /tmp/fc05-rank-recount.json
```

With the original ZIP already available locally and NumPy installed, the same command can also recount binary final accuracy and paired wins/losses from the archived logits and labels. It verifies the ZIP and each task member and checks recomputed NLL against the published audit. The binary prediction uses `z >= 0`.

```sh
python "$script" --archive /absolute/path/to/bpd-nc09-fc05-original-59-root-44319021117.zip \
  > /tmp/fc05-rank-recount-with-accuracy.json
```

The published-input recount reproduced byte for byte. Checks reconciled all tuple and sham-index counts with the overall totals and reproduced both reference means. A constructed archive test exercised correctness at zero, paired counts, the FC05 half-log-odds convention, and rejection of an incorrect ZIP digest.

The analysis used the published calibration evidence at `f5e846895b355a1bf78b5613e7442d36f03eb92c`. It performed zero training, inference calls or native rollouts. The 96-world native pilot and all scientific confirmation cohorts stayed sealed. [Machine-readable recount](FC05_RANK_ALLOCATION_RECOUNT.json)
