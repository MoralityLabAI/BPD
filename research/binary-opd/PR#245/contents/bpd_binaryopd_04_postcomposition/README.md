# BPD-BinaryOPD-04: post-composition refinement and teacher hardness

Follow-up to Stage 03 and arXiv:2609.33791. Three 5,696-parameter tied-attention transformers reconstructed from the original warm checkpoints and 3,000-update intermediate CE procedure; Stage 03 confirmation metrics reproduce exactly. New disjoint raw tables by (task, table): 256 posttrain, 128 postdev, 256 postconfirm, 256 softness diagnostic. Total including previous splits: 1,664 worlds. Each evaluation enumerates eight starts per world. Seeds share worlds. No native LLM, API, GPU or sealed BPD sets.

## Main sweep

36 trained fits and 3 frozen evaluations. 600 updates, batch 48, two student-sampled decisions per trajectory, training depths 2/4/8. One scored action per decision, endpoint or uniformly selected loop (including endpoint); final sample advances trajectory in both. 57,600 scored positions per fit. Loop-local extra intermediate samples and supervised-depth distributions differ, so scoring-count matching is not compute matching. Soft teacher mass .9 on gold and .1/7 elsewhere. Sparse masks cap at 2/96; actual counts depend on eligible actions. Random mask matches the number of eligible positive slots in its own batch, not the realized count on a different policy. All-position gradient denominator, zero weight decay. Muon on attention/MLP matrices with match_rms_adamw, other parameters AdamW .0003.

Mean confirmation accuracy (%), both task families and all three seeds:

| Reward | Site | Optimizer LR | d1 | d2 | d4 | d8 | d16 |
|---|---|---|---:|---:|---:|---:|---:|
| Frozen | endpoint | none |99.71|94.86|86.07|75.83|73.10|
| KL | endpoint | AdamW .0003 |99.66|94.22|85.87|79.41|77.21|
| Binary | endpoint | AdamW .0003 |99.69|94.35|85.09|78.60|76.79|
| Positive | endpoint | AdamW .0003 |99.58|94.38|86.31|76.61|72.84|
| Positive | loop-local | AdamW .0003 |99.92|93.59|84.24|75.93|73.19|
| Ternary | endpoint | AdamW .0003 |99.92|93.33|75.67|64.50|61.30|
| Random binary | endpoint | AdamW .0003 |99.87|93.59|83.63|75.46|73.83|
| Positive | endpoint | Muon .0003 |99.35|93.96|85.48|74.40|69.73|
| Positive | endpoint | Muon .001 |99.50|94.16|75.99|67.22|65.61|
| Positive | loop-local | Muon .001 |100.00|94.58|85.81|75.62|71.35|
| Ternary | endpoint | Muon .001 |99.59|91.23|67.94|56.84|55.57|
| Sparse verifier | endpoint | AdamW .0003 |99.98|94.91|85.34|76.48|72.67|
| Sparse top-surprise CE | endpoint | AdamW .0003 |99.95|93.83|78.69|65.95|62.76|

Main confirmation hash: 60cac7fc003a6be7685015ccf48e5269316d88e6fb9e5fedbfb47a0ab517eb24. Depth 16 individual seed scores: frozen 98.00/73.78/47.51; KL 97.90/77.29/56.45; full binary 98.05/64.99/67.33. Mean TV at depth 16: frozen .3210, KL .2818, binary .2850. No statistical equivalence claim.

Wrong sampled actions as share of positive rewards: full binary 6.6%, sparse endpoint positive 15.6%, sparse loop positive 21.3%, ternary AdamW 37.5%, ternary Muon 47.2%. Soft teacher probability matching can upweight an incorrect action whose student probability is below .1/7. Sparse positive AdamW has 2,837 active positions out of 172,800 scored.

## Post-hoc diagnostic: hardness and sample selection

18 additional fits, same seeds, posttrain distribution, update count, AdamW .0003, and scoring budget. Fresh 256-world diagnostic split SHA256 240d71eb6bb16c045594aec274fbe999bfc6a12018430f44d1180ea747fcf4ed. Teacher mass on gold alpha, remaining mass uniform. At alpha=1 incorrect log ratios are negative infinity, used only for mask selection; finite sampled log probabilities enter the loss. CE variants require exact target labels, an information advantage over sampled-action teacher scoring.

| Method | d4 | d8 | d16 | Active / 172800 scored | Positive wrong |
|---|---:|---:|---:|---:|---:|
| Frozen |83.92|73.08|69.24|0| n/a |
| Positive alpha .9 |84.20|74.85|71.57|2837|15.6%|
| Positive alpha .99 |82.58|74.90|71.53|3341|2.0%|
| Positive alpha 1 |84.98|78.71|75.93|3600|0%|
| Top-surprise CE |78.09|62.73|59.88|3600|n/a|
| Uniform random CE |83.66|77.41|75.10|3600|n/a|
| Dense CE |85.01|78.63|76.04|172800|n/a|

Diagnostic individual depth-16 seed accuracy: frozen 96.00/66.26/45.46, hard positive 97.85/72.36/57.57, full CE 95.85/71.44/60.84. Hard positive approaches dense CE mean with 48-fold fewer active positions. Teacher scoring remains dense. Hardness changes both correctness/sign alignment and eligible positive counts; these effects are confounded. Top-surprise exact-label selection underperformed uniform random exact labels. Hard positive conditions on correct sampled action and prioritizes its surprise, equivalent to selected CE on those sampled correct actions. Hypothesis: sampling weights steer learning toward the competence frontier.

## Reproduction custody

54 trained fits, 3,110,400 scored positions, 1,010,064 exact labels in the checkpoint reconstruction (excluded from post-training counts). Seven audit checks passed: complete fits, exact prior composition metrics, split hashes, score and mask accounting, zero wrong hard-positive rewards, per-world accuracy reconstruction, six overlapping checkpoint replays with zero metric discrepancy. Original working directory receipt collision was resolved by replaying the main sweep in a separate directory. Raw receipts, source, composed checkpoints and all 18 diagnostic final weights packaged separately. PyTorch 2.10.0+cpu.

SHA256:
- stage4.py 7542e8f37720dc1ee34050fe5e80fd5ab70286f9a70ba013d804c2eedb9f4193
- softness.py b435e365c04d14dd12e7f75e73f34d3713a82422f208db8743d1081d37b38729
- gym.py ca6bfed17c611b8e39e8dc345eb990332cac261afec3b4f4b9495dcf6e66f9c7
- audit.py 1a18b8c608c53b74b375f66fe383aa7ffb34be7c354852b07390a06da3a3e74b
- combined receipt d44a72f954a67321ac17aba9a69bfcc880ee221078b28afaa255e5686a4e3b9f

Evidence boundary: three-seed exploratory same-family endpoint accuracy; no independent family generalization, statistical equivalence, causal component localization, or repository CI claim. Diagnostic selected after main results. Source/weights/receipts in separate reproduction archive. Next: preregister hard-positive vs uniform CE density tournament, match active counts and teacher information, stratify by pre-update success, test additional Boolean repair/nullspace task families and independently calibrated BPD/LoopScope component interventions on capable models.
