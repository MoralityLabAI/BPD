# TRMP-GYM-02 exploratory nonlinear campaign (2026-12-01)

## Provenance and implementation
Independent scalar nonlinear recurrent message-passing fixture, no copied upstream code. Upstream TRMP main resolved to 287244a220f9fdf998a05eaf476b2c6b32f93ae9 (https://github.com/rel-int/TRMP/commit/287244a220f9fdf998a05eaf476b2c6b32f93ae9). Root LICENSE lookup returned 404; rights remain unresolved. DisCoPy dependency e84d797612000c59518f2c9f8a8bd6432d23dd39 has BSD-3-Clause LICENSE (https://github.com/rel-int/discopy-next/blob/e84d797612000c59518f2c9f8a8bd6432d23dd39/LICENSE). No imports or redistribution. Native reproduction pending.

Model: 8 learned source coefficients; 2 shared nonlinear state update coefficients; 2 answer-state recurrence coefficients; 2 readout coefficients (14 trainable scalar weights). Fixed signed graph edges; trainable shared nonlinear operator. Clamp source tanh(w*x), per-node tanh(a*h+b*incoming), answer tanh(c*answer+d*terminal). Manual exact reverse recurrence, explicit stop-gradient at the selected boundary, logistic loss, clipped SGD. No PyTorch, native TRMP, BPD decomposition, ACT, or native Sudoku reproduction. Original fixture sizes 30 nodes/32 edge entries, 10 rounds; training path depths 2–6, OOD 7–10. Graph generator uses cancel/reverse/reinforce mixture and independent teacher sign labels. Labels verify the constructed signed-path target, not learned solver correctness beyond this task. Source feature dist is the generator-known shortest-path length, not computed by a deployable graph algorithm here. Padding contributes no terminal signal.

Each script reruns the same 756 finite difference comparisons and 54 forward-parity checks: max absolute error 3.60e-10. These repeated checks are one fixture suite, not 3 independent verification sets. Each script was executed in a JS isolate, including the exact function body in its committed file. Node runtime replay and independent autograd parity remain open.

Run:
```sh
node nonlinear_pilot.js > rerun_nonlinear.json
node swap_pilot.js > rerun_swap.json
node scale_pilot.js > rerun_scale.json
```

## 02A learned alignment
8 development teacher roots (310000..310007), 1024 full-gradient observations, 4096 partial probes, 5120 ridge rows. Frozen 14-feature ridge predictor of clipped core-gradient alignment less norm penalty. No full gradients enter the allocator on the subsequent 8 roots (410000..410007); full-gradient audit is computed after allocation and excluded from the update except in the full arm. DP maximizes predicted utility under a four-round mean cap. Common forward horizon, shared training examples/initialization within root; 18*16 training examples, 256 IID and 256 OOD examples per root. 7 arms; all recorded.

| Arm | OOD accuracy | Nonzero-core gradient cosine |
|---|---:|---:|
| Fixed | 89.75% | .751 |
| Random | 84.33% | .706 |
| Topology | 69.63% | .254 |
| Trace | 85.55% | .951 |
| Shuffled | 85.25% | .778 |
| Learned | 85.64% | .870 |
| Full | 84.38% | 1 |

Learned vs fixed -4.10 pp (2/8 wins), vs shuffled +0.39 pp (4/8 wins). The shuffled arm uses the same learned selection procedure on its own evolving model state, so it is an allocation-permutation control, not exact same horizon histograms across different training trajectories. 02B fixes exchange dose exactly. Mean per-root anti-aligned examples: learned 6.625, fixed 19.5, trace 1. Learned/trace reduce opposition without improving task accuracy. Learned uses 20,160 controller MACs and 41,634 DP transitions per root, beyond 36,864 backward and 92,160 forward edge scans. Features, node updates, optimizer, dev calibration and actual audit calls add cost. This is a common backward-round cap, not equal end-to-end resources. No measured wall clock or RSS. A zero-horizon backward still computes readout gradients. No deployment advantage established.

## 02B fixed-window exchange
Fresh exploratory seeds 720000..720007; audit batch RNG 820000..820007; independent audit examples within each root. Start each batch at 4 rounds per example. Transfer 2 rounds from an example with early aligned trace to one with sign reversal and repaired trace at 6 rounds. Max exchanges 1/2/4; broad variant admits weak early magnitude. Each random control copies its corresponding trace arm's actual per-batch exchange counts before randomizing recipients and donors on a separate training trajectory. Budget exactly 1152 backward rounds per non-full arm/root. At same model state and training batch, compute an alternate fixed update and independent audit batch loss; audit neither chooses nor modifies the update.

| Arm | OOD | Matched sham OOD |
|---|---:|---:|
| Fixed | 89.16% | n/a |
| Cap 1 | 89.50% | 88.62% |
| Cap 2 (primary) | 88.28% | 89.06% |
| Cap 4 | 90.23% | 90.33% |
| Broad 2 | 86.67% | 85.84% |
| Full | 85.79% | n/a |

Primary cap2 vs fixed -0.88 pp (3/8 wins), vs matched sham -0.78 pp (3/8 wins). Cap4 advantage over fixed +1.07 pp is within sham variation; no post-selection promotion. Same-state mean audit loss improvement (fixed minus intervention) for cap1 +0.000785, cap2 +0.001273, cap4 +0.001347; matched shams negative. Broad -0.000650. This is exploratory, root-clustered and diagnostic; final held-out task advantage absent. Trace reads, comparison counts, fixed and full audit calls and extra forward calls retained. Audit calculations add substantial actual expense.

## 02C optimization confound
Separate tuning seeds 950000..950007; 5 learning rates per family (.055/.11/.22/.44/.88), 3 families = 15 configs, select by mean IID loss only. OOD tuning metrics logged, excluded from choice by implementation. Fresh roots 960000..960007, all selected families evaluated. Equal update counts, not compute. Full norm-matched arm computes both gradients at same state, scales the aggregate full recurrent/source block to fixed-block norm, keeps common readout gradients, and checks norm parity before clipping.

| Family | LR | Fresh OOD acc | Fresh OOD loss | Mean grad norm | Backward edge scans |
|---|---:|---:|---:|---:|---:|
| Fixed | .22 | 87.01% | .41216 | .48776 | 36864 |
| Full | .11 | 88.82% | .42258 | .93379 | 92160 |
| Full norm-matched | .44 | 89.06% | .36712 | .40052 | 129024 |

Full vs fixed +1.81 pp (6/8), norm-matched vs fixed +2.05 pp (4/8, 1 tie). The earlier apparent fixed superiority is not robust to LR adjustment. Norm-matching intervention changes update magnitude and consumes extra backward passes; no equal-compute claim. Need separately tune truncation, normalized update and component-based steering controls before causal attribution.

## EvalMath mechanistic-power handoff
Source: https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power . Unit = independent teacher/training-data root, n=8 per evaluated arm and scenario. Cases = 256 OOD observations per root (2048 total per arm), clustered, not independent evidence of mechanism. Primary 02A learned vs fixed and shuffled; 02B cap2 vs fixed and exact dose-matched random cap2; 02C scale/LR diagnostic, not causal confirmation. Physical dose = 4 backward rounds mean per training example (A cap, B exact), shared 10-round forward. C changes optimization under unequal compute. Suggested future meaningful floor +2 pp OOD accuracy under matched end-to-end resources; choice made after exploratory data, not a preregistered threshold for these results. Sham floor unresolved (8 independent roots insufficient for a high-confidence 95th-percentile bound). 02A screened 7 arms (6 learned contrasts); 02B 10 arms incl full, 4 trace variants x 2 contrasts; 02C 15 configurations, 2 fresh comparisons vs fixed. No significance claims, no confirmatory power calculation executed. Even unanimous 8-root results cannot repair post-selection or lack of credible sham calibration. Prior results and OOD dev metrics are exposed to experimenter; controller/optimizer selection uses only the documented dev rules. Fresh roots are exploratory due to staged design. Seeds 610000..610063 untouched by these scripts; public reservation is not a cryptographic seal. ARG-03-N sealed data untouched.

Verdict: REDESIGN_OR_PILOT_ONLY. 02A/B primary controllers failed. 02C shows optimizer sensitivity; causation and end-to-end speed unestablished. Retain all raw root receipts and negative results. Next experiment: optimize fixed baseline jointly for LR, width, horizon and CPU time; train deployable controller on counterfactual verified repair/validation loss and its uncertainty, rather than gradient cosine alone. Use low-overhead learned policy and calibrated abstention; matched random direction, gradient norm and optimizer controls. Freeze before fresh confirmation with prospectively calculated root count and sham floor. Native BPD decomposition and native TRMP need separate validated adapters, license checks and actual CPU profiling. No corpus promotion yet.
