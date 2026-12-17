# BPD-BinaryOPD-02: recurrent neural operator and optimizer controls

Stage 1 CPU proxy for [BinaryOPD](https://arxiv.org/abs/2609.33791), following BPD-BinaryOPD-01 in this PR.

## Reproduce

Requires NumPy and PyTorch 2.10.0+cpu (follow-up uses the private PyTorch Muon helper functions). From the repo root:

```sh
python experiments/bpd_binaryopd_02/gym.py --steps 2000 --seeds 3 --batch 48 --out receipt.json
for seed in 0 1 2; do
  python experiments/bpd_binaryopd_02/optimizer_control.py --seed "$seed" --steps 2000 --out "optimizer_${seed}.json"
done
```

Verified Git blobs: gym.py 6b8c27fb8061d1bb327c33046fe0c10301af5190; optimizer_control.py 701ab324a1b6d2c070203e149afee056fec0ef77. Source blobs match local executed bytes. Five internal checks passed (disjoint generated tables, exact deterministic transition unroll, positive mask, ternary mask, parameter count). No sealed BPD sets were used.

## Design

1,441-parameter MLP scores candidate edges using source/destination bits, the supplied local table value and a task bit. Row-softmax gives a learned stochastic transition matrix P, applied recurrently to a one-hot starting state. The same P is used at every loop; this is a strongly structured recurrent policy, not a transformer. Two synthetic task families: permutation pointer chase and per-state XOR-mask transition. Both have exact deterministic teachers, softened to probability .9 on the correct endpoint and .1/7 elsewhere at each depth. Three student-sampled decisions per rollout, batch 48; depths 1, 2, 4 during training. Evaluation enumerates all 8 starting nodes of each fresh world at depths 1, 2, 4, 8, 16. Endpoint accuracy, not full path exactness.

The initial pilot inspected a 256-world split; it was reclassified as exploratory before drawing a new disjoint confirmation split. Main split sizes train/dev/pilot/confirm: 256/128/256/256. Follow-up adds 256 new control worlds. Disjointness is by (task, table), not an unseen primitive or held-out task family. All seeds share the same world splits; starts within worlds are dependent. Fixed generator, no training on confirmation or control worlds. Three seeds are exploratory, no formal inference.

Main confirmation SHA-256: 7bd93701d48a35eb7afbcb2f53eff0016f48b073b84d46e2bc9f4c63cfb953aa.
Fresh control SHA-256: b5759b013ef9bf6becace9c9bd62a585c49003976480f38614c8141ffb68b7cb.

## Main sweep

57 fits, 114,000 training-loop iterations including frozen controls, 16,416,000 trajectory positions, 17,565,696 scored positions, 4,648,249 active rewards. Mean accuracy (%) across three seeds:

| Reward | Optimizer | Pointer d4 | XOR d4 | Pointer d16 | XOR d16 |
|---|---|---:|---:|---:|---:|
| KL | AdamW | 100 | 100 | 100 | 99.87 |
| Binary | AdamW | 100 | 100 | 100 | 99.06 |
| Positive 2% | AdamW | 12.47 | 15.10 | 12.57 | 14.58 |
| Ternary 2% | AdamW | 12.47 | 11.69 | 12.63 | 11.65 |
| Random 2% | AdamW | 12.50 | 13.54 | 12.50 | 13.12 |
| Loop positive 2% | AdamW | 41.67 | 42.90 | 14.52 | 28.06 |
| KL | SGD | 70.83 | 69.47 | 70.83 | 68.23 |
| Binary | SGD | 100 | 20.77 | 98.86 | 19.69 |
| Positive 2% | SGD | 12.50 | 13.31 | 12.50 | 13.41 |
| Positive 2%, active norm | SGD | 12.47 | 13.57 | 12.47 | 13.90 |
| Random 2%, active norm | SGD | 12.57 | 12.17 | 12.50 | 11.82 |
| Positive 5% | AdamW | 100 | 100 | 97.30 | 87.63 |
| Positive 10% | AdamW | 100 | 100 | 99.80 | 96.58 |
| Positive 2%, active norm | AdamW | 12.50 | 15.04 | 12.50 | 15.14 |
| Positive 2%, KL grad norm | SGD | 12.50 | 13.87 | 12.50 | 14.16 |
| Random 2%, KL grad norm | SGD | 12.50 | 13.18 | 12.50 | 13.31 |
| Binary | Muon + AdamW biases | 100 | 100 | 100 | 99.67 |
| Positive 2% | Muon + AdamW biases | 100 | 100 | 96.58 | 86.62 |
| Frozen | AdamW | 12.50 | 14.49 | 12.50 | 15.10 |

Positive 2% rounds to 3/144 final positions, 6,000 active rewards / 288,000 scored actions in each successful sparse Muon fit. All three seeds reached 100% across 2,048 fresh starting states at d4. Loop-positive selects the same maximum number of rewards over additional intermediate draws (0.894% of all scored positions), so teacher scoring budget and denominator differ. Positive 5% and 10% realized density 5.541% and 9.534%, respectively. Sparse teacher scoring is still dense.

AdamW (zero weight decay) LR .008, SGD LR .3, Muon matrix LR .01 with match_rms_adamw and AdamW biases LR .008. KL-gradient matching scales the sparse update to the norm of the same batch's KL gradient. These settings are not a comprehensive optimizer tuning comparison.

## Focused optimizer control

18 fits, 5,184,000 scored actions, 108,000 active rewards. Separate fresh control worlds. All use positive 2% only.

| Update | Pointer d4 | XOR d4 | Pointer d16 | XOR d16 |
|---|---:|---:|---:|---:|
| Muon direction, LR .01 | 100 | 100 | 95.83 | 81.97 |
| Nesterov momentum, local Muon norm | 12.50 | 13.09 | 12.50 | 13.67 |
| AdamW .004 | 12.50 | 19.73 | 12.50 | 20.41 |
| AdamW .008 | 12.50 | 14.62 | 12.47 | 15.01 |
| AdamW .016 | 12.43 | 14.00 | 12.50 | 14.03 |
| AdamW .032 | 12.76 | 16.76 | 12.43 | 16.80 |

Muon and momentum-only control use the same Nesterov expression and bias optimizer, and the latter scales its own momentum direction to the Frobenius norm of the orthogonalized update computed on its own current gradient. This is local norm matching; realized mean matrix update norm is about .0295 vs .0137, since optimizer trajectories differ. The follow-up manually implements the PyTorch update with helper functions; exact numerical parity with torch.optim.Muon was not tested. The result supports a direction/preconditioning effect in this proxy; a paired replay of the realized Muon norm schedule and broader tuning would strengthen it.

## Loop-boundary probe

Removed top rank-1 SVD component of learned transition-logit change at one pass and compared seven cyclic column-permutation shams of the same Frobenius norm. For sparse Muon, baseline d4 accuracy 100%; ablation vs sham at loops 1, 2, 4: 99.10 vs 99.72, 99.38 vs 99.75, 98.47 vs 99.73. No strong localization claim: softmax row-constant gauge was not removed before SVD, shams are not matched by induced probability change, and independent-seed sample size is small. Native BPD component intervention and a gauge-centered, probability-effect-matched control are needed.

At d4, mean TV to the softened teacher for sparse Muon is .280 pointer / .233 XOR; full binary Muon .041 / .057. The teacher is softened independently at each depth, while the recurrent student composes a stochastic transition, so probability mass diffuses with depth. Accurate argmax endpoints do not guarantee calibration or long-horizon exactness.

## Receipt custody

Local combined raw receipt SHA-256 d458c0421082648d0bebc977d16689af8738d661245a8ce8c600296239e51685 (57 rows). Optimizer control raw receipt SHA-256 3532f2b15f76c2c174ffc7edc965f7c9b9223621a93a9001224063ac2d85e475 (18 rows). JSON includes per-fit metrics and split hashes; commands above regenerate metrics, but elapsed-time fields vary. CPU only, no API or GPU. Source and aggregate results committed; raw JSON supplied separately. Repository CI not claimed. Native transformer, nullspace and richer Boolean repair tasks remain pending.

## Next stage

Use a native weight-tied transformer (small CPU trainable checkpoint initially), exact pointer/Boolean repair/nullspace teachers, independent structure-family splits and prospective power analysis. Compare full KL, binary, 2/5/10% positive, matched random masks, loop-local sparse feedback under equal teacher scoring, AdamW, Muon and realized-norm replay. Track per-matrix singular spectra and gradient/update alignment, then map rescued directions into BPD component writes and LoopScope reads; use gauge-centered and effect-matched shams. Run held-out evaluation only after choosing the protocol. Hosted Inkling-2-Mini requires verified arbitrary-continuation probability scoring and a compatible tokenizer for genuine BinaryOPD; use the exact teacher until this is available.
