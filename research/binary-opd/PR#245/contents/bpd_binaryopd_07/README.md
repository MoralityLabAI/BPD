# BPD-BinaryOPD-07: adaptive gym allocation

Stage 06 verified archive; original three composed 5,696-parameter tied-attention checkpoints. Six strata: pointer/XOR transitions x depths 2/4/8. 896 fresh worlds (256 train, 128 monitor, 128 dev, 256 confirm, 64 Boolean repair, 64 nullspace-directed tables), plus 256 diagnostic worlds. 4,288 disjoint (task, raw table) entries including earlier stages; prior split hashes verified. Structured sets supply precomputed transition masks, not raw constraints. No sealed data, GPU, API, or native pretrained LM.

## Main experiment

Seven policies x three seeds, 240 updates, 96 candidate positions and two active exact labels per update, AdamW .0003 with zero weight decay. Monitor 48 sampled states per stratum every 20 updates (3,456 additional labels per fit, 16,128 forward loop positions). All policies probe equally; static uses only first probe. Adaptive distribution is 20% uniform + 80% softmax(beta=12 times utility). Difficulty utility 1-mean p; frontier mean -p log p; cost frontier divides frontier by d/2; expected-gradient mean p(1-p). Within-gym selection top -p log p except uniform-random control. Candidate trajectories include two student-sampled decisions. Local protocol/source hashes recorded before sweep; not externally timestamped.

Mean fresh-confirmation depth-16 endpoint accuracy, forward training loop positions per fit excluding monitoring, and structured d16:

| Allocator / selector | d16 | Train loops | Boolean | Nullspace |
|---|---:|---:|---:|---:|
| Frozen |71.32%|0|78.32%|82.75%|
| Uniform / uniform |74.50%|106304|79.88%|83.72%|
| Uniform / frontier |80.49%|106304|84.77%|88.35%|
| Static frontier / frontier |78.74%|118272|84.51%|87.04%|
| Difficulty / frontier |79.28%|138880|81.77%|88.15%|
| Adaptive frontier / frontier |80.31%|115776|84.05%|86.72%|
| Cost frontier / frontier |79.09%|101824|80.21%|84.96%|
| Expected gradient / frontier |79.83%|111040|85.61%|85.48%|

Per-seed d16 (frozen 96.63/71.00/46.34): uniform random 96.53/75.20/51.76; uniform frontier 97.46/80.08/63.92; dynamic frontier 96.39/79.49/65.04; cost frontier 95.31/76.66/65.28. Uniform frontier highest observed mean; adaptive and cost frontier modestly improve weakest checkpoint relative to uniform frontier. Cost frontier saves 12.05% training recurrence positions relative to adaptive frontier (10.58% including common monitoring), 4.21% vs uniform frontier (3.66% including monitoring). Cost proxy omits backward, encoding, verification, launch overhead; no measured FLOP or wall-time savings claim.

## Post-hoc mixed-batch diagnostic

Six additional fits with all six strata equally represented per update (8 trajectories x 2 decisions x 6 strata, 96 candidates, 2 selected labels), random vs global frontier selection; 107,520 training loop positions per fit, equal monitor budget. Protocol locally hashed after main results and before diagnostic. Evaluate 21 existing main weights and 6 new weights on disjoint 256-world diagnostic. Mean d16: frozen 72.90%; uniform random main 75.86%; uniform frontier main 81.71%; static frontier 79.62%; difficulty 80.62%; adaptive frontier 81.22%; cost frontier 80.96%; expected gradient 80.62%; mixed random 75.33%; mixed frontier 80.66%. Mixed frontier allocates 1,131/1,440 active labels to XOR (78.54%); mixed random 712/1,440 (49.44%). Global selection improves on mixed random but no additional mean gain relative to uniform allocation/local frontier.

## Audit and reproduction custody

27 training fits excluding replay; 6,480 updates, 622,080 scored training candidates, 12,960 active labels, 93,312 additional monitoring positions. 10 audit checks passed: protocol hashes, prior archive hashes, all split disjointness, checkpoint hashes, complete arm grid, training/probe budgets, allocation/recurrence accounting, per-world reconstruction, full-fit and weight replay, all final checkpoint diagnostic replays. 1,020 reconstructed per-world metrics, 27 final-weight replays and one full seed-2 uniform-frontier replay; zero discrepancies including all weight tensors in full replay. PyTorch 2.10.0+cpu.

Reproduction archive contains source, protocols, receipt, prior verified archive contents, final weights and SHA256SUMS. Extract and replay in a copy:
```sh
sha256sum -c SHA256SUMS
for s in 0 1 2; do python run07.py --seed "$s" --out "results/seed$s.json"; done
for s in 0 1 2; do python mixed07.py --seed "$s"; done
python run07.py --seed 2 --arms uniform:frontier --out replay/seed2.json
python audit07.py
```

SHA256:
- run07.py 14a72b347e4670516111819633f1a0ab18dc9fbe5480da23ad26cc17e67a6340
- mixed07.py 051163ef630b90e718557c139ad6f780cf21be36d752a2aa5e49e3a14392a691
- audit07.py 5fc42ba5fb7ba96784dfd82049c4f94b14a55557fe7ad7d9099f637d00fdc8bc
- receipt.json 896f3b1a9104d593c7515a6686a164cee64324034a6fc68592e0e66258501630
- BPD-BinaryOPD-07-reproduction.zip c7dd5c8ee7c3e6d5b43928c69a355196eeee582e3e0f9d1d89b12be4ed9468e5

Evidence boundary: shared world splits, three checkpoints from same architecture, same task encodings, fixed beta/exploration/cost proxy and limited depth/LR. Descriptive comparison, no superiority/equivalence claim. Uniform allocation need not monitor in deployment; monitoring deliberately matched here. CI unverified; source and weights provided in archive. Next: prospective gradient-alignment or short-horizon learning-progress allocator, independent initial checkpoints/task families, task-balanced floor, charge actual generation/monitoring/compute costs, raw-constraint input tasks. Do not tune on confirmation.
