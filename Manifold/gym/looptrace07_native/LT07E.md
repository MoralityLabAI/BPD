# LT-07E: small native fitting and matched-control pilot

This is an exposed-data engineering experiment, not a benchmark or confirmation. It uses the same SHA-locked 7M checkpoint and the same two public `shots` roots as `fit_sudoku.py`: one training root and one development root, one final-visit pulse at `layers.0.o_proj`, FP32, ten Adam steps, 0.002 learning rate, a 1% weight-norm cap, and no independent checkpoint replication. The roots are not held-out confirmation data. The new parameterized script admits the requested coordinate and rank values, but only the four combinations below have been tested here.

| Coordinates | SVD rank | Actual relative weight norm | Fit loss, first to last pre-update | Development NLL gain vs clean | Mean matched-control NLL gain vs clean |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0.009265 | 2.151365 to 2.150553 | +0.020869 | -0.000326 |
| 4 | 1 | 0.010000 | 2.151365 to 2.150401 | +0.022518 | -0.000354 |
| 1 | 2 | 0.010000 | 2.151365 to 2.147413 | -0.002566 | -0.002905 |
| 4 | 2 | 0.010000 | 2.151365 to 2.144475 | -0.022819 | -0.001744 |

The last row is the original fitted adapter; its original receipt was not changed. All runs maintained 48/55 training and 34/55 development correct blanks and did not solve either board. NLL values and all four individual control outcomes are in each `*_control/receipt.json`; no aggregate across roots or generalization claim is justified. The first and second rows' four trainable coordinates collapse into one effective scalar core at rank one; coordinate count is not matrix rank or effective update dimension. The first row is below the cap, so cross-row doses are not exactly equal. A clipped optimizer and shared input orientation also limit comparisons.

Each edit passed actual FP32 delivery on both roots. A post-fit loss directional derivative on the training root passed the same predeclared 1e-4 resolution and centered finite-difference agreement checks at three radii; these checks do not certify gradients at all coordinates. Four seeded right-Gram controls per edit preserve singular spectrum and the per-token local write norm on the common input, but share the edit's input-side orientation. On the development root all 20 fit/control arms passed the 1% delivery and 2e-6 local-dose checks; maximum observed per-token relative dose error was below 7e-8. The original rank-two/four-coordinate adapter was additionally checked against the same controls on the training root. These are matched local interventions, not evidence that geometry predicts behavioral safety or repair.

The corresponding `sweep_*` and `lt07c_*` directories retain trained matrices, coordinates, frozen factors, all control deltas, digit logits, state displacements, hashes, admission failures if any, and resource receipts. Each process was run under the 25-second and 6-GiB sampled process-tree watchdog. Sampling may miss transient peaks. The `loss_derivative.py` check uses the post-fit delta direction and no additional training.

This pilot does not run the requested distributed support, MLP, persistent application, all coordinate/rank settings, LoRA baselines, new task families, BPD repair, inverse localization, or monitoring. BF16 and GG-BPD-08B remain unresolved. Broader behavioral evaluation requires independent development units and a matched-sham distribution for the repository-mandated EvalMath preflight; no values were fabricated. Do not select a winner from these exposed, adaptively inspected rows or open sealed confirmation roots.
