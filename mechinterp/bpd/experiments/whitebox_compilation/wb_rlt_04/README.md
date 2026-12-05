# WB-RLT-04 / 04B: query-efficient symbolic compilation

Development-only continuation of WB-RLT-03. Inspired by WhiteBox, using the same engineered Sudoku candidate-mask MLP teachers. No native transformer or Inkling activations, latent causal intervention, newly trained teachers, or confirmation release. All earlier sealed BPD cohorts remain untouched. Four independently trained checkpoints are reused, so the model-generalization unit count is four, not the number of boards or cell-level observations.

## Reproduce

Python 3.11+, NumPy 2.3.5, PyTorch 2.10.0 CPU. Run in this directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python wb04.py
python audit04.py
python -m unittest -v test_wb04
python teaching_set.py
```

`base.py`, `experiment.py`, `regime.py`, `preflight.py` are unchanged from WB-RLT-03; prior training metadata and checkpoint weights included. EvalMath preflight is a local transcription from prior work, upstream pin unverified. All acquisition inputs, teacher outputs, selected hypothesis IDs, scores and source hash are archived. The post-selection diagnostic labels are additional queries, never supplied to the acquisition policy. Replays were same host, not cross-host training replication.

## 04 prospective source-frozen development pilot

64 fresh extraction/evaluation puzzle pairs, 16 independent unlabeled calibration boards, 4 saved teachers. Each arm gets one shared base query and seven subsequent state queries, scoring at total budgets 2, 4, 8. Mixed-pool arms share 24 natural reference-trajectory states and 24 geometry-generated synthetic states. The synthetic states have a compatible Latin-pattern Sudoku completion constructed separately from the target puzzles. They can be off natural trajectories. Natural/witness-only controls get 24 candidates; mixed-pool controls get 48. Variable dose and no physically dose-matched controls: acquisition study only. Grammar and candidate features are privileged. For e=0 or h=0 the scheduling flag is redundant; remove ten duplicate configurations. All 38 remaining functions are separated by the later 04B witness pair.

On 16 separate calibration boards, define C(i,j) as the fraction of different predicted singleton digits (zero for unresolved), at depths 8 and 16. With H the minimum-loss posterior and uniform rule weights, maximize sum_{i,j in H} C(i,j) 1[pred_i(a)!=pred_j(a)]/|H|^2. Exact mask-signature entropy, bitwise variance, two random arms and natural-only/witness-only entropy controls. All arms choose posterior medoid using C, with lexicographic decision also reported. Primary contrast weighted vs exact entropy at two queries; four/eight secondary. Primary score is average correct-cell fraction across depths 8 and 16. Actual three formal primary-family comparisons plus descriptive acquisition arms and budgets; no significance claim. Separate eval boards never used in selection.

| Method | Exact rule at 2/4/8 | Solved at depth 16 at 2/4/8 |
|---|---|---|
| Weighted | 61/64/64 | 50/50/50 |
| Exact entropy | 61/64/64 | 50/50/50 |
| Bit variance | 41/64/64 | 51/50/50 |
| Random 1 | 4/19/32 | 46/46/45 |
| Random 2 | 10/18/35 | 46/44/48 |
| Natural entropy | 8/13/13 | 45/45/45 |
| Witness entropy | 61/64/64 | 50/50/50 |

Teacher/reference solved 50/64; exact agreement with reference on all 1536 natural and 1536 synthetic diagnostic states. Weighted minus entropy primary gain zero at each budget. Both recover the reference rule as the unique minimum-loss hypothesis in all episodes at four queries. All candidate masks retained the true digit at the recorded deployment depths. Bitwise variance at two queries happens to score slightly higher than the teacher on task accuracy; this is not fidelity superiority.

All three EvalMath outputs REDESIGN_OR_PILOT_ONLY: four reused teacher roots, unsealed development, 8pp scientific minimum, 95/95 sham floor uncalibrated. Observed worst random-arm difference per teacher is 2.122/2.083/1.273 pp at 2/4/8 queries; these are not calibrated bounds. No power extrapolation from zero-variance zero effect. Audit: 3072 pool states, 3136 arm-specific acquisition labels, 14080 arm-depth outputs, 3072 post-selection diagnostic labels; 784 distinct puzzle hashes including 640 earlier.

## 04B post-pilot finite teaching set

Fresh synthetic bank of 24 states generated from grammar only, no teacher outputs or evaluation puzzles used to select a pair. Exhaustively check all 276 state pairs and all 703 unordered rule pairs. One state distinguishes at most 647 pairs in this bank; 21 two-state sets separate all 38 functions. Select first pair (indices 4,5). Query each checkpoint twice, zero mask errors and exact reference uniquely recovered on all 4. 64 additional unique development puzzles, teacher and compiled solved 42/64, all 320 recorded state masks equal. Byte-identical teaching_set.json on same-host rerun; no teacher retraining. All 848 puzzle hashes distinct, including earlier cohorts and calibration. Synthetic witness states themselves need not be unique-solution puzzles.

Universal one-query lower bound for the reference rule within this grammar: if full-peer elimination is active, sequential full-peer rule (1,0,0) agrees with (1,7,0); if inactive, hidden-only (0,7,0) agrees. Thus every single admissible state leaves an alternative. The two fixed probes distinguish every candidate, so worst-case identification query count is exactly two in this noiseless full-deletion-mask interface. This is a finite grammar result, not a general transformer identification theorem. No statistical confirmation claimed.

## Next

Transfer the teaching-set design to the native pretrained TRM adapter with a source-safe activation interface. Before native extraction, establish a rule grammar without gold reference trajectories, test candidate-map calibration and reachable-state probes, and compare output-only teaching-set acquisition against weight-derived feature discovery under matched information and compute budgets. Prior results do not show a mechanistic-access dividend.
