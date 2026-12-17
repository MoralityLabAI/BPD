# Voltron-inspired BPD-PTO and Engram research, 2026-12-07

Development only. PTO-inspired supervised frozen-feature proxies, not a reproduction of Thermo-RL. Original paper was unavailable during the first CPU pilot. No EvalMath sealed confirmation, real model training, or hosted CI claim.

## Exact prior and current receipts

The GitHub connector transfers UTF-8 text, so the binary archives are split into lossless base64 text segments. All seven committed blobs were fetched back and matched local Git blob SHA-1 values.

From this directory on Linux/WSL:
```sh
cat archive/part-*.b64 | base64 -d > original.tar.xz
echo 'e758fa070e4eb82944b077ed4b454c1cd8ee435fe3324c16d2705780e8ab8612  original.tar.xz' | sha256sum -c -
tar -xJf original.tar.xz
cat receipts/part-*.b64 | base64 -d > extensions-receipts.tar.xz
echo '0948838e9f3b2b60a972f6235f4db397a5476ce5ff0c6eb4cfb98c59ef9ff5ab  extensions-receipts.tar.xz' | sha256sum -c -
mkdir -p extension_receipts
tar -xJf extensions-receipts.tar.xz -C extension_receipts
(cd voltron_cpu_pilots && python audit.py)
python pto02.py --out pto02-replay.json
```

The first archive contains the complete original implementation, protocols, 54 training-arm receipts, and audit. The second contains the complete later raw receipts, including 30 PTO02 arms, 18 ENGRAM02 arms, 18 ENGRAM03 arms, and 96 simulated ensemble roots. Timing receipts are hardware dependent. Do not replace archived results with replay output.

## PTO02

Frozen-feature synthetic study, five fresh seeds, 80 AdamW steps. Uses SVD basis calibration separated from protection evaluation, controls for random and shuffled basis, and projection of actual optimizer displacement. The calibration budget is a soft target; when infeasible, the method applies full projection and records a miss. It is not a trust-region guarantee.

Mean target gain / held-out protected KL:
- AdamW: 1.273757 / 1.410286
- Hard: 0.577150 / 0.001562
- Soft: 0.955032 / 0.200185
- Adaptive: 0.738506 / 0.048169
- Random adaptive: 0.742917 / 0.655934
- Shuffled adaptive: 0.709373 / 0.634990

Adaptive retains only 58% of baseline learning, below the earlier 80% gate, and misses its calibration budget on 28 of 80 steps on average. Verdict: REDESIGN_OR_PILOT_ONLY. Future optimizer-state-aware trust-region rejection and target/protected gradient-overlap calibration require fresh roots.

`--trace` accepts an explicitly supplied trusted torch tensor dictionary containing w0, x, y, vx, vy, basis_x, cal, test, batches with the shapes in fixture(). Supply independent calibration/validation/test roots; y and vy are normalized soft target probabilities. This entry point is a frozen-head experiment, not a full-model optimizer integration. Native BPD causal repair and Goblin-PTO-01 remain untested.

Related branches:
- https://github.com/MoralityLabAI/LoopedTransformers/tree/research/voltron-engram-20261207/experiments/voltron_engram
- https://github.com/MoralityLabAI/DataGoblin/tree/research/voltron-ensemble-20261207/research/voltron_ensemble
