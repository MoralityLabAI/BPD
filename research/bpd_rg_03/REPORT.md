# BPD-RG-03: fresh-root phase and spectral controls

Development only. Registration committed before execution at
9b937ef3b1fd576c0d132aaac6e395a8f0a5f967. Parent BPD-RG-02:
fb124907e039768965a3887e58440532c6c5e575. No protected cohorts or native
checkpoints accessed. No GPU, pretrained weight downloads or confirmation
authorized. Prior RG-02 fits reconstructed deterministically and frozen.
AGENTS.md and EvalMath mechanistic-resolution skill read in previous stage.

## Protocol and results

64 new calibration nuisance roots (seed 2612110301), 128 disjoint fresh
development nuisance roots (seed 2612110302), four sign pairs per root.
Fit 701 primary; 702/703 sensitivity, shared roots and not independent
additional observations. Fixed rank four and loop boundaries 0/1. Primary
bounded effect = ((low_1-high_1)-(low_0-high_0))/2; each term is exact
counterfactual recovery, baseline ineligible or failed delivery counts zero.
One primary comparison; scientific floor .08; target .25; resolution .125
(conservative per-root granularity). Two random-v-random interaction shams.
Rank-matched bases fixed within each population; inference conditional on
fit and bases. Select dose on calibration fit 701 only: .25 -> .033203125,
.50 -> .759765625, .75 -> .92578125; chose .75 before dev generation.
The 75%-state-norm dose is large/off-manifold, not a naturalistic intervention.

| Seed | Mode | Clean/512 | Full donor/512 | Interaction | Max sham |
|---|---|---:|---:|---:|---:|
|701|ordered|512|512|.9345703125|.375|
|701|joint|512|512|.48828125|.5|
|701|phase_only|277|277|.158203125|.25|
|702|ordered|512|512|.986328125|.25|
|702|joint|512|512|.50390625|.5|
|702|phase_only|274|274|.2158203125|.625|
|703|ordered|512|512|.7607421875|.375|
|703|joint|512|512|.4716796875|.5|
|703|phase_only|272|272|.1494140625|.375|

Joint permutation shuffles both signal and phase together; clean and full
donor logits match ordered within atol/rtol 1e-5. The architecture is
permutation equivariant before its mean head. Token order changes the
DCT basis relative to the signal even when computation stays identical.
Primary recovery moves from high 508/512 vs low 39/512 at loop 0
to high 24/512 vs low 512/512 at loop 1. Under joint permutation the
initial high advantage disappears (150 vs 160/512) while final low stays
512/512. This is a strong example of dependence on token-axis ordering,
not evidence for a universal DCT band. Phase-only breaks the task encoding
and changes eligibility (277/274/272), so treat as OOD descriptive control,
not as matched-accuracy causal comparison. Recovery here is intentional
counterfactual switching and can corrupt the original correct answer.
No claim of repairing naturally incorrect reasoning. All nine panels
had zero delivery failures, with same-dose checks and zero-dose/full-head
resume parity passed. The full donor replacement on this proxy reproduces
its counterfactual head.

## All development arm counts

Arm order 0:high,0:low,0:r0,0:r1,0:r2,1:high,1:low,1:r0,1:r1,1:r2.
Each count is out of 512. Recovery / original-clean corruption arrays:

```
701 ordered 508,39,183,232,165,24,512,97,152,162 / 508,39,183,232,165,24,512,97,152,162
701 joint 150,160,174,155,155,2,512,158,163,172 / 150,160,174,156,156,2,512,158,163,172
701 phase_only 145,110,105,119,128,76,203,100,108,100 / 145,110,105,119,129,76,203,100,108,100
702 ordered 512,14,160,159,127,0,512,18,34,91 / 512,14,160,159,130,0,512,18,34,91
702 joint 154,150,131,110,108,0,512,33,45,32 / 154,150,132,113,111,0,512,33,45,32
702 phase_only 162,113,109,110,120,49,221,96,129,96 / 162,113,109,110,121,49,221,96,129,96
703 ordered 512,149,196,235,162,96,512,156,146,160 / 512,149,196,235,163,96,512,156,146,160
703 joint 219,230,198,189,192,18,512,157,163,179 / 219,230,199,193,195,18,512,157,163,179
703 phase_only 143,91,92,114,116,83,184,83,100,92 / 143,91,92,114,117,83,184,83,100,92
```

## EvalMath

Official preflight.py blob bc45006d675378ab963aae42dd3270939e25e150
verified with git hash-object. Strict exit 2: TARGET_BELOW_EFFECT_FLOOR.
Statistical gate BLOCKED. Pilot signal above floor, .9345703125, root SD
.08145581707486978; 72 roots effect 1, 45 effect .875, 11 effect .75.
95/95 sham floor .375 (order statistic 126/128). Mechanistic floor .375
exceeds registered target .25; approximate resolvable effect .39517069938356175
for proposed 128 confirmation units; no 80% power root estimate because
target below floor. Reasons heldout_unsealed, target_below_mechanistic_variation_floor,
confirmation_underpowered. No confirmed claim, no rewriting original
target after seeing results. Improve matched sham instrument and freeze
a new prospectively justified target. This remains a synthetic result.

Exact primary recovery bits below: one hex digit per root, most-significant
bit first for signs (--,-+,+-,++). Corruption equals recovery for all ten
arms in this ordered primary panel, clean/eligible/delivery bits all one.
All other raw cases retained in deterministic generated results.json.

```
0:high fff7fffffffff7ffffffffffffffffffffffffffffff7ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7ffffffffffffffffff
0:low 80220800020002000002200220000000002000022000220000800020202022002020002000000002002020200020200008000000000002000022800022802000
0:r0 8ca4888cc48c8c88c8cc48c8e88c88ecc88a888c88884c8cc8888a88c888cc8c44ccc8cc88888eecc8a88ce88c884ee88888848a888c8c888cac888cc8888888
0:r1 33333333333233333333323233332223333333232333333333323233333333333333333333333223232333233333322323333233333232333323333323332333
0:r2 8c8c888c8c8c8c88c8cc8c88c88c888888c8888c8888c888c8888888c88888888ccc88c88c8888c8c8c88c8888888c8888c8cc888888ccc888c888c888888cc8
1:high 00202000000000000000220020002020000020202000000200000200000000000000000000000020002000200000022020200002020000002000000002000200
1:low ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff
1:r0 8080888880808088888a0088aa808880888808802888008888888a0808880000000008008888aa2808a8808088000a88a888008888808000880088080a888a88
1:r1 a2a223a222222222222222222222a2222a2a22222222622222322a23222a222222222222322322232222a22222222aa22a2a222a222222222222b32222222222
1:r2 88a4888e8c8e8c8888ccaa88a8888880888888a8a888c88888888a88ea88888888c88888888888a888a888a8888888a8a888aea88a888c88a8a888888a888a88
```

## Replay

Python 3.13.5, PyTorch 2.10.0+cpu, NumPy 2.3.5. Single CPU thread,
deterministic algorithms. Run from repository root:

```sh
OMP_NUM_THREADS=1 python research/bpd_rg_03/experiment.py
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot research/bpd_rg_03/power_input.json --strict --report --out research/bpd_rg_03/preflight_result.json
python research/bpd_rg_03/native_chase.py --smoke
```

Both complete main/preflight executions matched all five JSON byte hashes.
Expected preflight exit 2. Generated raw data contain all development and
calibration per-case recovery, corruption and delivery bits. Native smoke
16 untrained fixture rows, 2 loop boundaries, 5 arms, parity and dose
assertions passed. Hosted CI not run; real native inference never run.

SHA-256:
- protocol.json f542e16b9b6dae31958bd6bcec55e2115f49a7778ab91c31e7d1216bb61d6f06
- experiment.py 88a467bac66d49d1480f82389ba5ffa9cf33d55ade59acdb62446ab57c5efc7c
- native_chase.py aacc9275e083a70d14a45a411effb079ebba5e4b194e360043af1e0d64ce6ca9
- parent pilot.py 8a354956a98b9fd1d3ae525eab3b5cffc49e93a139afa6dd5e1235edbbc8f7a7
- selection.json 9884f35b6c0b53b6e2ca7ca694eb23e8ebb3a03fa397ce2c197e16955c26535d
- results.json 7ed03a3657205a0364ff7f624d3f3af6a06cd50f4f39d205e5c5e0ef39dab559
- power_input.json 2722695984ebca07db48de5aca64cc5d3ce6e918fa1074f8a7a0cad401ce0662
- preflight_result.json 21a5fdb63dde30ca346568838f8d3efe9b00fcf859743a0d7079032a949566f0

## Native next action

Existing BPD LoopedChase adapter at main snapshot 85010e6fa516d3313508ce380a2ffe994c8a75f2:
mechinterp/bpd/adapters/looped_chase.py and mechinterp/loopscope01/scripts/loopscope_toy.py.
New native_chase.py has checksum-gated local checkpoint loading, graph
edge-swap counterfactuals and two edge-order variants per root, trace parity,
full donor replacement and fixed rank/dose controls. Fixture smoke only.
Requires native development registration before use: trusted local checkpoint
and explicit seed, depth/horizon compatible with checkpoint training,
fresh roots disjoint from training/sealed data; check fidelity and full
donor intervention headroom before interpreting band effects. Recipient
input is reinjected each loop; full donor replacement can be overwritten.
Current native runner always uses a depth token, so fixed-depth checkpoints
trained without that token require adaptation; do not silently mix them.
The script emits raw native rows, not a registered native preflight.
Use independent calibration then freeze one band/loop contrast and run
official preflight on native root effects. Do not equate switching a
counterfactual answer with improving original task accuracy.

Dory hook inspected at
mechinterp/dark_fiber_gyms/dory_story_sae/instrument/dory_story_sae_native.cpp
at same snapshot. It currently samples only eight prompt positions and
permits write only at length 1. A full-prefix spectral patch cannot be
implemented by this existing interface as-is. Extend callback to capture
and write contiguous [T,d] FP32 tensors on a single full-prefix prefill
microbatch; verify strides, exact token ID alignment and write coverage,
full-head same-value parity, actual post-write chord/radius, no stale KV
reuse or future-token leakage. Compare edge-order and paraphrase variants
with root grouping and same rank/dose nulls. Basil/Dory adapters and
checkpoints unavailable in runtime. No native model claim.
