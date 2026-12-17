# BPD-RLG-03: learned computational quotient and finite-state projection

2026-12-11. Parent RLG02 commit ed2d5110c0416cc904d974e3a9445917a86d4589. Dedicated branch research/bpd-rlg03-20261211. CPU-only development pilot. Motivated by arXiv:2611.35584; this is neither a faithful replication nor native BPD. Read root AGENTS.md and EvalMath skill. No protected cohorts, checkpoints, API or GPU consumption.

## Primary protocol

Fresh 12 rotation roots (26121300..26121311) and 12 cyclic pointer roots (26121400..26121411); distinct teacher, initialization and nuisance-data seed per root. Rotation teacher uses radius-dependent angle a+c(r^2-.6), continuous radius/phase and 10D recurrent state. Pointer teacher is a random directed 11-cycle, 26D recurrent state, training all 11 node identities twice with independent Gaussian hidden nuisance. Rotation train/eval sizes 32/128; pointer 22/132. Held-out evaluation nuisance and continuous rotation inputs from distinct RNG draws, depths 8..128 extrapolate beyond the six-step supervision. Every pointer node is observed during training, so this is horizon/nuisance generalization within a learned cycle, not unseen graph transfer.

Tied nonlinear core h'=A h+0.4 tanh(W h+b), fixed main head first k coordinates (2/11), learned linear chart Q. Same parameter shapes and paired initialization across all six arms; 500 full-batch AdamW updates at .008, weight decay .001; all arms supervise visible state MSE at depths 1..6. All receive .5 times chart MSE over depths 0..6; baseline detaches the core from chart gradients (probe only). Transition arm adds .5 MSE between Q h[t+1] and F(Q h[t]); direct adds .5 extra chart MSE at depths 1..6, energy adds .5 squared deviation in chart energy, reverse uses F inverse. F is fitted exactly from first-step train data given known rotation/permutation class. Additional teacher structure privileged in transition and reverse. No FLOP or final-loss matching; conditional first-crossing sensitivity from registration was not implemented. Independent unit is root, repeated input/loop/arm outcomes do not increase n. All data development exposed, no sealed confirmation. 144/144 fits completed, 24 fresh roots; 144 more fits replayed for audit. Fixed source protocol written locally before first execution (not remotely time-stamped). First failed streaming invocation did not create or run the pilot; synchronous rerun succeeded.

## Accuracy: percent at depths 6/8/16/32/64/128

| Rotation | 6 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| base |87.70|85.35|64.26|24.87|32.10|27.54|
| chart |87.17|86.00|69.08|27.54|27.41|26.37|
| transition |88.09|85.81|70.64|36.13|22.01|26.50|
| direct |86.98|85.35|68.16|34.77|24.02|25.52|
| energy |86.91|84.77|67.84|36.46|25.26|24.28|
| reverse |88.22|80.34|40.49|25.52|23.44|25.13|
| structural F |100|100|100|100|100|100|

| Pointer | 6 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|
| base |100|100|99.56|88.89|77.40|67.05|
| chart |100|100|99.24|92.23|79.48|66.04|
| transition |100|100|97.35|92.17|72.41|40.66|
| direct |100|100|99.37|92.30|84.28|64.58|
| energy |100|98.11|97.47|87.88|55.30|22.79|
| reverse |100|100|98.23|89.71|47.66|20.33|
| structural F |100|100|100|100|100|100|

Primary training contrast transition minus direct at 64: rotation -2.018 pp (descriptive root bootstrap 95% [-7.617,+3.973], 3/8/1 W/L/T); pointer -11.869 pp ([-27.653,+0.821], 2/6/4 W/L/T). Negative directional means, no prospective familywise inference. At 128 pointer transition loses 23.926 pp to direct. Terminal visible train MSE base/chart/transition/direct/energy/reverse rotation .002832/.003094/.003202/.003465/.004457/.003254; pointer .000104/.000148/.000285/.000213/.018226/.000357. Thus supervision and fit quality confound mechanistic attribution. Both fitted structural solvers correct at every measured depth (1536/1536 and 1584/1584). Teacher class is privileged structural ceiling.

## Equal-dose causal intervention and delivery

Transition arm at loop six: project teacher-minus-chart residual into hidden coordinates via pseudoinverse Q[:,k:], then scale direction to 5% of full state norm per case. Teacher state at loop six is oracle information, not runtime-available. Matched random directions are independent, average +/- signs; opposite and chart-null controls included. Actual displacement error <=1.05e-7, immediate full fixed visible head exactly unchanged. Correct recovery and corruption separately counted at depths 8/16/32/64/128. Delivery audit repeated fits: immediate chart residual norm fell for 1527/1536 rotation and 1584/1584 pointer inputs, median root MSE ratios .86850 and .97919. Opposite improves 0; chart-null median ratio 1.0, with FP32 noise. This is a weak correction dose for pointer (roughly 2% median MSE reduction), not proof that accurate quotient repair is impossible.

At depth 64, target net recovery vs mean signed random: rotation +0.1302 pp (descriptive root bootstrap [-1.221,+1.335], 5/6/1 W/L/T), pointer +0.3157 pp ([0,+0.679], 6/2/4). Target net recovery alone +0.5208 and +0.3157 pp; opposite +0.1953 and -0.1263 pp; null +0.4557 and +0.1263 pp. Worst observed absolute random1-random2 root sham 2.34375 and 1.89394 pp. Scientific floor 8 pp, target 20 pp, alpha .05, 24-comparison planning family, 64 hypothetical confirmation roots. 12 independent roots/task, no 95/95 calibrated sham tolerance (59 minimum), no sealed split. Both strict preflight exit 2, PILOT_EFFECT_BELOW_FLOOR, statistical_gate BLOCKED, confirmation_authorized false. Conditional normal planning minimum 9 roots is not a scientific readiness claim; uncalibrated floor and low observed effect bind. Training contrast descriptive only; no causal sham calibration for training. No GPU or confirmation.

## Selection-exposed projection follow-up

After viewing primary results, replay all 24 roots and 144 fits; assert all original per-root metric and edit records equal exactly. For base, transition and direct models, compare free recurrence, visible-only projection, hidden-zero reset, both, and chart projection plus reset. Pointer projection is argmax to one-hot, rotation projection normalizes to the input radius (available from input). Chart projection uses Q h. No teacher map or label used in these projected neural rollouts; codebook and radius are supplied structural knowledge. No retraining. Same 24 exposed roots, no independent confirmation.

| Pointer arm | Free at 128 | Visible-only | Hidden-zero only | Visible+zero | Chart+zero |
|---|---:|---:|---:|---:|---:|
| base |67.05|100|5.30|100|100|
| transition |40.66|100|8.78|99.87|100|
| direct |64.58|100|3.98|99.87|100|

All visible-only pointer projections solve 1584/1584 at all six measured depths. Hidden-zero alone harms long rollout. Chart+zero maps every canonical 11-state input to the correct next canonical state, for all 36 root/model pairs; verifies 396/396 finite transitions and 4752/4752 first-step evaluation inputs. Visible+zero certifies 34/36 root/model pairs (12/11/11); remaining two miss initial cases. By induction, chart+zero produces correct arbitrary-depth rollouts on these fixed finite machines from the checked evaluation inputs, assuming the same deterministic floating-point execution and fixed weights. This is a finite enumeration certificate for the induced categorical map, not exact-real arithmetic, arbitrary nuisance, new graph, or general LLM proof. Visible-only has no such certificate because hidden state persists. 128-loop rotation visible-only accuracy base/transition/direct 26.69/33.92/30.14 vs free 27.54/26.50/25.52; at 32 loops visible-only 56.64/64.52/63.41 vs free 24.87/36.13/34.77. Radius preservation helps medium horizons but leaves phase drift. Hidden-zero and chart+zero generally damage rotation performance.

## Reproduction and provenance

Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5, CPU single-thread; deterministic algorithms enabled. From this directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python pilot.py rotation > rotation.json
python pilot.py pointer > pointer.json
python audit.py rotation > audit_rotation.json
python audit.py pointer > audit_pointer.json
python analyze.py
python -m py_compile pilot.py audit.py analyze.py preflight.py
sha256sum -c SHA256SUMS
```

Self-tests for F fit, forward/reverse, finite output, categorical parity passed on both runs. Full original root records exactly equal on same-host refit; no byte-identical cross-host claim. Dose/head parity checks pass. Audit includes categorical-state closure and one-step enumeration. 696 compact per-root count rows (all primary fit, structural ceiling, recovery/corruption edits, projection arms), regenerated by analyze.py. All full raw JSON, preflight inputs/outputs, logs, registration and source in full-receipts archive. Source-identical EvalMath preflight Git blob bc45006d675378ab963aae42dd3270939e25e150 (from RLG02). Hosted repository-wide suite separate; not run locally. No native model training. 

## Next

RLG04: fresh development graphs and learn a quantizer/codebook from training-only hidden states without privileged one-hot access. Compare continuous rollout, nearest learned prototype, soft projection, random codebook, hidden-only correction, fixed visible projection ceiling. Use multi-state tasks with branching, longer independent sequences, distractor/partial observation and novel graphs; hold out graph roots rather than merely initial nuisance. Test whether preserving computational state through projection permits longer depth with unchanged parameters, and quantify projection cost and errors. Require matched physical intervention and fresh sham calibration before any mechanistic confirmation. Keep all legacy seals intact.
