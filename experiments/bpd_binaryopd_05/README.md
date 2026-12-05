# BPD-BinaryOPD-05: competence-frontier density tournament

Follow-up to [Stage 04](../bpd_binaryopd_04_postcomposition/README.md). Same three 5,696-parameter composed tied-attention transformers. Local protocol/source hashes recorded before sweep (not externally timestamped). 640 fresh worlds: train 256, dev 128, confirm 256. All 2,304 worlds including earlier splits disjoint by (task, raw table); prior hashes verified. Each evaluation enumerates eight starts. No sealed sets or native pretrained LLM.

## Design

63 fits plus three frozen evaluations. 400 iterations, batch 48, two student-sampled decisions, depths 2/4/8, AdamW .0003, zero weight decay, loss normalized by 96 scored positions. Exact active budgets 192/384/768/1920/3840/38400 labels per fit via cumulative integer floors; no-active steps skip optimizer. All selectors access exact gold labels: uniform CE, lowest-gold-probability CE (surprise), maximum -p log p CE (frontier), hard positive CE on correct samples selected in descending surprise. Hard positive fills every mask. Same initial weights and RNG seeds, diverging on-policy trajectories. Frozen and dense CE controls. The .5% and 1% arms have 192 and 384 optimizer updates rather than 400; density confounds number of updates.

## Mean depth-16 endpoint accuracy (%)

Frozen 72.23; dense CE 78.91.

| Density | Uniform | Surprise | Frontier | Hard positive |
|---:|---:|---:|---:|---:|
| 0.5% |76.43|69.03|78.87|72.48|
| 1% |74.80|59.68|78.52|71.84|
| 2% |74.45|66.24|79.51|73.36|
| 5% |76.90|70.93|79.77|81.69|
| 10% |74.51|67.87|79.72|81.87|

2,419,200 scored positions, 200,448 active labels (excluding audit replays). Frontier .5% comes within .04 percentage points of dense CE with 200x fewer active labels; teacher scoring and forward passes remain dense. No equivalence or statistical significance claim. 5%/10% hard positive highest observed means; selection on confirmation results is descriptive.

At 2%: frozen seed accuracies 97.66/70.75/48.29%; frontier 96.97/77.29/64.26%; uniform 97.95/71.39/54.00%; surprise 99.37/60.64/38.72%; hard positive 99.71/70.80/49.56%; dense 98.63/78.27/59.81%. Frontier improves 226 seed-world pairs, worsens 79, ties 463 vs frozen, among 768 pairs. Worlds shared across seeds. Mean selected p at 2%: uniform .825, surprise .282, frontier .536, hard positive .514. Frontier selects 976/2304 labels in p=.3-.5. The objective -p log p is a heuristic, not a proven learning-utility measure.

## Mechanistic probes

Preselected 2% uniform/frontier/hard-positive and dense final weights (12 checkpoints). Mean depth-16 accuracy drop after reverting parameter-group updates to composed checkpoint (pp; positive means reversion hurts):

| Group | Uniform | Frontier | Hard positive | Dense |
|---|---:|---:|---:|---:|
| Attention | .75 | 1.60 | .21 | .81 |
| MLP | 1.32 | .68 | -.08 | 1.68 |
| Attention + MLP | 1.33 | 4.93 | 1.46 | 4.52 |
| Memory | .23 | .28 | .08 | .54 |
| Normalization | .90 | -.23 | -.08 | .21 |
| Start | .08 | -.05 | -.08 | -.10 |
| Readout | .76 | -.21 | -.16 | .07 |

Frontier joint attention+MLP drops by seed -1.37/5.96/10.21 pp. Larger joint mean effect than sum of individual effects suggests interaction in this intervention. Whole-group reversions have no norm-matched shams and do not identify a BPD basis.

Single-loop down-projection test: remove top rank-one component of output-row-centered update at loops 1/4/8. Three random rank-one shams per loop/model scaled to match endpoint probability RMS on independent dev. 94/108 shams meet 20% relative-mismatch threshold. Accepted case-sham pairs mean d16 drops (component/sham): loop 1 .003/.022 pp, loop 4 .038/.074 pp, loop 8 .021/.034 pp. No strong rank-one localization signal; effect matching imperfect, pairs share component cases.

## Reproduction custody

Full executed source, protocol, initial/final weights, raw per-seed and intervention receipts, aggregate receipt and manifest packaged separately in BPD-BinaryOPD-05-reproduction.zip. Replay from extracted directory with NumPy and PyTorch 2.10.0+cpu:

```sh
sha256sum -c SHA256SUMS
for s in 0 1 2; do
  python tournament.py --seed "$s" --out "seed$s.json"
  python interventions.py --seed "$s" --out "interventions$s.json"
done
python audit05.py
```

Use a copy to preserve receipt hashes; timing fields vary. Seven internal checks and ten independent audit checks passed: prereg hashes, original checkpoint and split hashes, disjoint worlds, complete 63 fits, exact mask budgets, hard-positive correctness, per-world metric reconstruction, 12 checkpoint replays, three full-fit .5% frontier replays. Replay max metric discrepancy zero. CPU only. CI not verified.

SHA-256:
- PROTOCOL.md 02f139d170aba59a3fa4851cf308f07a6d8251994a49cb1c6938cb2a5e6fbec6
- tournament.py 5aeae2bd3727e3df920d10d5f0086615008e6ec98346add32dbda071ae366a42
- interventions.py b2204aaf695819f4c5f7ed28d5c694f1b2cb7b923365e3e97f2dca0f2647853d
- audit05.py 390cea919064b8dc825daf110598954c488e8d882992d6775118b00ca5fb40ce
- receipt.json 5a5f77cfe93f65f0fe27fbbdaae28fc9f1819da22ae5fb574e6c955af12a7435
- zip e7047f664cd6a9dcc80b829e0ab320b4e5f8c08f32c28d2c76a89d30aab8c081

Evidence boundary: three shared-world seeds, synthetic same-family held-out tables, endpoint rather than path exactness, no independent family generalization. Full BPD component fitting and LoopScope reader/writer attribution remain pending.

Next: compare frontier -p log p with expected sampled logit-gradient magnitude p(1-p), projected gradient novelty and BPD-directed utility, matching optimizer-step and scoring budgets. Extend to independent Boolean repair/nullspace families. Test joint component interventions with effect-matched controls.