# BPD-BinaryOPD-03: tied-attention transformer / negative transfer result

## Results

Stage 02's sparse-Muon result did not transfer to a 5,696-parameter shared cross-attention decoder. The decoder has one dynamic state token, eight static world tokens, 24 residual dimensions, two heads and a shared 48-wide GELU MLP. Exact teacher probabilities are 0.9 for the correct endpoint and 0.1/7 elsewhere. Tasks: permutation pointer chase and per-state XOR-mask transitions. Disjoint raw tables by (task, table): train 256, dev 128, pilot 128, confirm 256. Every starting state enumerated. No existing LLM checkpoint, no API, no GPU, no sealed BPD data.

Six completed exploratory pilot fits (one seed): KL AdamW, binary AdamW and sparse Muon at 800 updates; KL AdamW, binary AdamW and 5% positive AdamW at 6000 updates. All near chance. The longer Muon pilots timed out. Three same-seed one-step warm checkpoints (3000 supervised updates, batch 48; 432000 labels total) reached 100% dev accuracy at depth one. The main endpoint OPD comparison starts from these shared checkpoints. 1500 updates, batch 48, two sampled decisions, depths drawn from 1/2/4. AdamW .003, Muon .01 with match_rms_adamw on six attention/MLP matrices; other parameters AdamW .003; zero weight decay. Positive mask at most 2/96 per update (2.0833%). Every action scored.

| Method | d1 | d2 | d4 | d8 | d16 |
|---|---:|---:|---:|---:|---:|
| Warm frozen |100.00|16.92|17.92|14.55|16.28|
| KL AdamW |97.64|31.38|18.44|17.77|17.20|
| Binary AdamW |37.28|17.22|18.07|17.29|17.45|
| Positive AdamW |77.41|14.54|12.34|12.42|12.40|
| Positive Muon |42.48|13.10|12.67|12.67|12.71|
| Norm replay |13.22|13.04|12.73|12.58|12.65|
| Dense CE intermediate |99.61|94.37|85.37|76.08|72.08|

Accuracy (%) averaged across both families and 3 seeds. Dense CE is a capacity control, 3000 updates per seed and 1010064 exact intermediate labels total; budget and objective differ. Main: 15 OPD fits, 3 CE fits, 3 frozen evaluations; 2160000 main scored positions, 890950 active rewards, plus 1958400 pilot scored positions. Five checks passed, including exact three-step Muon formula parity on a representative matrix.

## Spectral and causal controls

Muon stable rank increases from 1.29 to 8.12 in the sparse arm; mean direction cosine 0.419. Replay uses each same-seed Muon trajectory's realized absolute update norms per step and matrix, with unorthogonalized Nesterov direction. Maximum absolute discrepancy 1.863e-8. Non-matrix updates follow each arm's own AdamW trajectory. Neither arm acquires composition. Gauge-centered learned down-projection rank-one component removal at loops 1/2/4 with probability-effect-calibrated rank-one shams yields weak and inconsistent effects on dev. The baselines are near chance and calibration mismatch can exceed 50%; no causal localization claim. These results are exploratory, with three seeds sharing confirmation worlds; same-family table holdout, endpoint rather than path exactness, no independent-structure-family inference.

## Reproduction custody

Executed source SHA256:
- gym.py ca6bfed17c611b8e39e8dc345eb990332cac261afec3b4f4b9495dcf6e66f9c7
- warm.py 4947e530303f7ed38f9f4cf4062de94921c16f68565eccf16af2487249cd2b22
- finish.py a79e297a9c401c634659693a37ada5a08e9262b6b680e5c83caca9fa2ea28c68

Raw combined receipt SHA256 59f326cd437ae64fd91cd9d32d12c7834ddb67fb4841de86c501c5683256ee70. Confirmation split SHA256 1f64c3f107b882e535379bf1096c4f9dea42c7fd33640207f24d59729899e341. Receipt, checkpoints and source packaged in separate reproduction bundle. Repository CI not verified.

## Next

Use composed CE checkpoints before OPD (the present warm checkpoints only have single-step capability). Compare endpoint vs loop-local sparse feedback at equal scored-position and active reward budgets, exact target CE against sampled feedback, then test LR and mask schedules. Extend to Boolean repair and nullspace with independent held-out structure families. Only attempt BPD component intervention after a model reliably solves the task, with independently calibrated effect-matched shams. Existing Inkling-2-Mini/native LLM checkpoints remain pending.
