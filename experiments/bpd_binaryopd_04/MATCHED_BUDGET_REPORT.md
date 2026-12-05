# BPD-BinaryOPD-04: matched-budget distillation after recurrent composition

## Design and provenance

Reconstructed all three Stage 03 composed 5,696-parameter tied cross-attention transformers from archived one-step weights and 3,000 intermediate CE updates each. All archived dev metrics reproduced exactly (maximum absolute error zero); 1,010,064 intermediate labels used in reconstruction, separate from OPD. Same training and development worlds; two new disjoint 256-world evaluation splits, eight starts/world. All raw tables disjoint by (task, table) across Stage 03 and 04 (1,280 total). No sealed BPD splits touched.

Main: 12 arms x 3 seeds, 600 updates, batch 48, two student-sampled decisions per update, depth 1/2/4. Endpoint and loop-local arms score exactly 96 sampled positions/update; loop-local scores one uniform loop per sample, final action advances rollout. Sparse cap 2/96 (2.0833%), realized density varies. Teacher q(correct)=.9, q(wrong)=.1/7. Positive selects top positive detached log-ratios. Gold-filtered selects only correct sampled actions with positive log-ratio. Ternary selects top absolute ratios. Random selects signed ratios at up to the number of eligible positives on its own batch. AdamW LR .0003, zero decay; Muon on six shared attention/MLP matrices LR .0003 or .001, match_rms_adamw; other parameters AdamW .0003.

## Main confirmation

Mean endpoint and full intermediate-readout path exactness (%), three seeds, two task families.

| Arm | d1 | d4 | d16 | path16 | TV16 | Active |
|---|---:|---:|---:|---:|---:|---:|
| Frozen |99.63|85.32|71.58|65.48|.33134|0|
| KL endpoint AdamW |99.95|87.43|75.70|69.81|.29170|172800|
| Binary endpoint AdamW |100|86.93|77.12|71.48|.27558|172800|
| Binary local AdamW |100|86.67|74.77|68.75|.29703|172800|
| Positive endpoint AdamW |99.72|78.43|56.41|47.51|.47360|2499|
| Positive local AdamW |99.98|82.63|56.67|48.24|.46658|2512|
| Positive endpoint Muon .0003 |99.80|84.49|61.12|54.10|.42643|2308|
| Positive local Muon .0003 |100|84.41|59.98|52.05|.43517|2193|
| Positive endpoint Muon .001 |100|78.71|59.10|51.61|.46632|2727|
| Positive local Muon .001 |100|79.80|61.33|52.88|.45450|2777|
| Random signed local Muon .0003 |99.76|84.49|68.77|61.57|.34941|2496|
| Gold-filtered positive local Muon .0003 |100|87.74|79.05|73.54|.26883|1533|
| Ternary local Muon .0003 |100|84.08|64.96|57.98|.39084|3600|

36 fitted arms, 2,073,600 scored positions, 541,045 active rewards, 3 frozen evals. Gold-filtered 1533/172800 = 0.8872% nonzero rewards, 112.72x fewer than full BinaryOPD. Gold seed 0 received no eligible rewards and stayed unchanged. Seeds 1/2 received 935/598 active rewards. Gold d16 by seed: 96.78%,83.74%,56.64% vs frozen 96.78%,70.95%,47.02%. Raw local positive Muon .0003 gave 660/2193 positive rewards to wrong actions (30.10%). Full binary endpoint 1086/10089 (10.76%); gold 0/1533. Softened teacher gives wrong actions nonzero probability, so q>p can hold for an incorrect sampled action. That can be valid distribution matching but undermine exact computation.

## Count replay control

Follow-up fixed after main results. Second fresh 256-world split. Repeat gold training and log each update's active reward count, then apply raw positive selection at that count on its own trajectory. Shortfalls when insufficient positive candidates. Repeated gold-local and binary-end train trajectories reproduced main dev metrics exactly, so second split is fresh worlds but not independent retraining evidence for those arms.

| Arm | d4 | d16 | path16 | Active | Wrong positive |
|---|---:|---:|---:|---:|---:|
| Frozen |84.91|71.68|65.06|0|0|
| Gold local |87.27|79.93|73.34|1533|0|
| Raw local count replay |85.77|68.10|61.00|1516|386|
| Gold endpoint |86.54|76.87|71.70|1660|0|
| Full binary endpoint AdamW |87.13|78.08|71.50|172800|1086|

Gold local +11.83pp d16, +12.34pp path16 over raw replay. 1516/1533 (98.89%) active slots matched, shortfalls by seed 0/5/12. Same requested count schedule, differing sampled trajectories. Follow-up 12 fits, 691,200 scored positions, 177,509 active rewards, 3 frozen evals. Main plus follow-up: 48 fits, 2,764,800 scored positions, 718,554 active rewards. CPU only. Seven preflight checks per main seed; hashes, counts and repeated dev trajectories verified.

## Evidence boundary and next stage

Exploratory three-seed synthetic same-family table holdout with exact oracle and artificial softened teacher. Gold gating is a verifier-guided variant, not standard BinaryOPD. Count replay is nearly but not exactly matched. Gold endpoint/local actual active counts differ. No gold-AdamW arm, so the result cannot establish a Muon-specific effect. No mechanistic localization or native pretrained LLM claim. No independent task-family split or statistical superiority established. All positions scored before selection, so no demonstrated reduction in teacher-query cost. Strongest checkpoint received no eligible gold updates. Stage 05: gold AdamW/Muon, exact deterministic vs softened teacher, direct verifier CE and matched update budgets, then BPD/LoopScope interventions on competent models.

## Reproduction custody

Executed source and raw per-world receipts packaged in separately supplied reproduction bundle; repository report only. Bundle includes Stage 03 warm weights/CE receipts, composed weights, selected trained checkpoints, exact scripts and per-step reward count replay schedules. PyTorch 2.10.0+cpu. From bundle's bpd_binaryopd_04 directory:
```sh
for s in 0 1 2; do
  python gym04.py --seed "$s" --prior ../bpd_binaryopd_03 --out . --steps 600
  python control04.py --seed "$s" --out control
done
```

SHA-256:
- gym04.py: 29089a0e7d972c42c505b6e908eb1357de9ee90bf931ef048e3740252a1aa8b5
- control04.py: f7e03736bc75995050837d84cabd95c1672c1568f7870cdb3d6f6dc78237abc5
- stage03_gym.py: ca6bfed17c611b8e39e8dc345eb990332cac261afec3b4f4b9495dcf6e66f9c7
- receipt04.json: 6f802dab04a83699b800c46029bd530d234a5ba248e4df79daa5e0ff508cebea
- reproduction zip: 3efc9f5ee39889db96e16af82f325a3d5edd6b03de081fbf7e394cc4286e7b0e
- confirm04: d9308cfe38e02ee71421b2bf938176aad6dcfb6261bf439c76d87bd758166b4f
- confirm04b: 46b500388843719ef4f1a193a6f2b79a6f3077d8bd0903f1ca4597dbc017ce23

Repository CI not verified. Raw receipt includes elapsed time, so serialization hashes may vary in reruns.
