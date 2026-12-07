# CIM-05: constrained routing and calibration guard

Date 2026-12-07. Prior: [CIM-04](https://github.com/MoralityLabAI/BPD/tree/e453493665bda76204d5cd092e86182b07f5c102/research/workstreams/fusion-and-runtime/cim_04_capacity). [CIM-02 native trace bridge](https://github.com/MoralityLabAI/LoopedTransformers/tree/b02076e0f33f7923443d8d538d9084df7e59f579/research_gym/cim_02_trace_bridge). Registration committed before execution at b33fd2f7e04bf4976c2760bc2a819b0c1c07f91d. All roots are fresh but exposed synthetic development. No native model, GPU, physical power or protected data.

## Decision

Primary cap4/local: calibrated inference-only 0.670410 MiB/request; adaptive guard 0.662638 (1.1593% relative saving; 0.2590603 pp normalized by 3 MiB). Accuracy 89.1276% -> 89.2293%; all-correct episodes 26.6602% -> 26.9043%. Both mean quality gates passed. 9/50/5 cost wins/ties/losses; zero roots failed the 1 pp accuracy gate, 3 failed the 2 pp episode gate. Adaptive fallback in 50/64 roots. Wrong-address guarded control 0.663656 MiB/request, close to adaptive; 59/64 fallback. Fixed-grid guard 0.639160 (4.6613% relative saving), 89.2293% accuracy, 27.0996% perfect, fallback 40/64; it uses six separately fitted continuations, a larger fitting budget than the adaptive trajectory. Adaptive claim fails the registered 5 pp normalized cost floor. No mechanism confirmation.

Raw fixed lambda .75 achieved 0.611369 MiB/request, 8.8068% relative saving with mean accuracy 88.7044% and perfect 25.8789%. This is a post-readout exploratory candidate; no promotion. Lambda 1.5 cuts traffic further but fails quality. All arms and both regimes are kept. Exact oracle sees true future skills and requires perfect correctness under LRU; errorful routes are not constrained by that optimum.

## Method

The adaptive surrogate is mean expected normalized byte cost + mu*mean(1-p_valid) + nu*(1-product(p_valid)) along a sampled, stop-gradient cache trajectory. Six blocks; control feedback uses greedy baseline targets on a separate controller set, with per-capacity projected multipliers. Shared task-only 96-episode warmup is computed once and reused by candidates; independently initialized replicate has its own warmup. Fixed arms use online SGD with LR .12; adaptive accumulates whole-episode gradients with LR*T relative to the normalized mean surrogate, so update granularity differs. This implementation choice is disclosed; controller is a biased feedback heuristic, not a proof of constraint satisfaction. The wrong-address cost gradient is norm-matched at each sham state before the common objective normalization; it does not match trajectories or realized total gradient dose. 110,592 checks passed, max absolute norm error 1.1102230246251565e-16. Independent task-only replicate supplies repeatability, not a causal sham. Calibration on 48 disjoint local episodes selects policies relative to the inference-only quality budget; development has 32 fresh episodes per regime. Raw fixed penalties and all controller checkpoints retained. Unequal expert sizes mean arithmetic is unmatched. No physical speed or energy claim.

## Complete grid

64 synthetic worlds, 25 arms per capacity/regime cell. MiB/request includes cold cache misses. Accuracy and perfect episode percentages. 24 contrasts vs inference-only per primary cell; remaining cells descriptive. No p-values or independent token claims.

| Regime | Cache MiB | Arm | MiB/request | Accuracy % | Perfect % |
|---|---:|---|---:|---:|---:|
| local | 4 | inference | 0.670410 | 89.1276 | 26.6602 |
| local | 4 | replicate | 0.679891 | 89.2049 | 26.6113 |
| local | 4 | fixed_0 | 0.720581 | 89.1927 | 26.4160 |
| local | 4 | fixed_0.1 | 0.685628 | 89.2415 | 26.3672 |
| local | 4 | fixed_0.25 | 0.656779 | 89.1439 | 26.2207 |
| local | 4 | fixed_0.5 | 0.631429 | 88.9811 | 26.2695 |
| local | 4 | fixed_0.75 | 0.611369 | 88.7044 | 25.8789 |
| local | 4 | fixed_1.5 | 0.489624 | 84.8674 | 21.9238 |
| local | 4 | adaptive_1 | 0.711141 | 89.5142 | 26.8066 |
| local | 4 | adaptive_2 | 0.694295 | 89.3514 | 26.3672 |
| local | 4 | adaptive_3 | 0.684855 | 89.3311 | 26.3672 |
| local | 4 | adaptive_4 | 0.686646 | 89.4287 | 26.4160 |
| local | 4 | adaptive_5 | 0.678752 | 89.3270 | 26.2695 |
| local | 4 | adaptive_6 | 0.674235 | 89.3433 | 26.4648 |
| local | 4 | wrong_1 | 0.751302 | 89.5020 | 26.7578 |
| local | 4 | wrong_2 | 0.759806 | 89.4816 | 26.6602 |
| local | 4 | wrong_3 | 0.769816 | 89.1968 | 26.0254 |
| local | 4 | wrong_4 | 0.783407 | 89.1357 | 25.9277 |
| local | 4 | wrong_5 | 0.779297 | 89.0299 | 25.7324 |
| local | 4 | wrong_6 | 0.780558 | 88.7329 | 25.2441 |
| local | 4 | adaptive_guard | 0.662638 | 89.2293 | 26.9043 |
| local | 4 | wrong_guard | 0.663656 | 89.1073 | 26.7090 |
| local | 4 | fixed_guard | 0.639160 | 89.2293 | 27.0996 |
| local | 4 | greedy_oracle | 0.492757 | 100.0000 | 100.0000 |
| local | 4 | exact_oracle | 0.453817 | 100.0000 | 100.0000 |
| local | 6 | inference | 0.512939 | 89.1479 | 26.1719 |
| local | 6 | replicate | 0.511393 | 89.1195 | 26.1230 |
| local | 6 | fixed_0 | 0.537191 | 89.3433 | 26.2207 |
| local | 6 | fixed_0.1 | 0.508870 | 89.2497 | 26.2695 |
| local | 6 | fixed_0.25 | 0.489746 | 88.7533 | 26.0254 |
| local | 6 | fixed_0.5 | 0.469686 | 88.5091 | 25.1465 |
| local | 6 | fixed_0.75 | 0.459106 | 88.1226 | 25.0000 |
| local | 6 | fixed_1.5 | 0.409058 | 85.1440 | 21.2891 |
| local | 6 | adaptive_1 | 0.508911 | 89.4287 | 26.6113 |
| local | 6 | adaptive_2 | 0.506592 | 89.4124 | 26.4160 |
| local | 6 | adaptive_3 | 0.498372 | 89.3880 | 26.3672 |
| local | 6 | adaptive_4 | 0.498372 | 89.3921 | 26.4648 |
| local | 6 | adaptive_5 | 0.496663 | 89.2985 | 26.1230 |
| local | 6 | adaptive_6 | 0.494263 | 89.4002 | 26.4160 |
| local | 6 | wrong_1 | 0.534505 | 89.4816 | 26.9043 |
| local | 6 | wrong_2 | 0.537150 | 89.4938 | 26.7090 |
| local | 6 | wrong_3 | 0.544149 | 89.4613 | 26.5625 |
| local | 6 | wrong_4 | 0.548910 | 89.4043 | 26.1719 |
| local | 6 | wrong_5 | 0.550903 | 89.3433 | 26.0742 |
| local | 6 | wrong_6 | 0.553833 | 89.3880 | 26.0742 |
| local | 6 | adaptive_guard | 0.505778 | 89.1154 | 26.0254 |
| local | 6 | wrong_guard | 0.507161 | 89.1398 | 26.1230 |
| local | 6 | fixed_guard | 0.494995 | 89.1073 | 26.2207 |
| local | 6 | greedy_oracle | 0.430542 | 100.0000 | 100.0000 |
| local | 6 | exact_oracle | 0.391968 | 100.0000 | 100.0000 |
| iid | 4 | inference | 0.895142 | 89.0015 | 26.1719 |
| iid | 4 | replicate | 0.902262 | 89.0544 | 26.2695 |
| iid | 4 | fixed_0 | 0.970174 | 89.3351 | 27.2461 |
| iid | 4 | fixed_0.1 | 0.916626 | 89.4002 | 27.0508 |
| iid | 4 | fixed_0.25 | 0.885335 | 89.3717 | 26.9043 |
| iid | 4 | fixed_0.5 | 0.838216 | 89.1602 | 26.4160 |
| iid | 4 | fixed_0.75 | 0.800578 | 88.3870 | 24.6094 |
| iid | 4 | fixed_1.5 | 0.604655 | 83.2031 | 15.9180 |
| iid | 4 | adaptive_1 | 0.966187 | 89.8112 | 27.8320 |
| iid | 4 | adaptive_2 | 0.941691 | 89.6403 | 27.4902 |
| iid | 4 | adaptive_3 | 0.928670 | 89.6159 | 27.5391 |
| iid | 4 | adaptive_4 | 0.934245 | 89.7542 | 27.8809 |
| iid | 4 | adaptive_5 | 0.919596 | 89.6200 | 27.8320 |
| iid | 4 | adaptive_6 | 0.911011 | 89.6118 | 27.6367 |
| iid | 4 | wrong_1 | 1.026571 | 89.7868 | 27.9297 |
| iid | 4 | wrong_2 | 1.029622 | 89.7705 | 27.7832 |
| iid | 4 | wrong_3 | 1.031413 | 89.4124 | 27.1484 |
| iid | 4 | wrong_4 | 1.050415 | 89.3962 | 27.1484 |
| iid | 4 | wrong_5 | 1.037964 | 89.0869 | 26.6602 |
| iid | 4 | wrong_6 | 1.037150 | 88.8957 | 26.6602 |
| iid | 4 | adaptive_guard | 0.882243 | 89.1235 | 26.1719 |
| iid | 4 | wrong_guard | 0.885132 | 89.0177 | 26.2207 |
| iid | 4 | fixed_guard | 0.844564 | 89.1276 | 26.0254 |
| iid | 4 | greedy_oracle | 0.743286 | 100.0000 | 100.0000 |
| iid | 4 | exact_oracle | 0.678345 | 100.0000 | 100.0000 |
| iid | 6 | inference | 0.613200 | 89.3595 | 27.2949 |
| iid | 6 | replicate | 0.607137 | 89.2415 | 27.0020 |
| iid | 6 | fixed_0 | 0.642537 | 89.5630 | 27.9785 |
| iid | 6 | fixed_0.1 | 0.606852 | 89.5060 | 27.7344 |
| iid | 6 | fixed_0.25 | 0.576742 | 88.8794 | 26.6602 |
| iid | 6 | fixed_0.5 | 0.548869 | 88.7004 | 25.2441 |
| iid | 6 | fixed_0.75 | 0.531616 | 87.9761 | 24.2188 |
| iid | 6 | fixed_1.5 | 0.460815 | 83.7850 | 17.9199 |
| iid | 6 | adaptive_1 | 0.599202 | 89.7339 | 27.8809 |
| iid | 6 | adaptive_2 | 0.601156 | 89.8397 | 28.2227 |
| iid | 6 | adaptive_3 | 0.590861 | 89.7990 | 27.8809 |
| iid | 6 | adaptive_4 | 0.591838 | 89.7990 | 27.8809 |
| iid | 6 | adaptive_5 | 0.586711 | 89.6688 | 27.8320 |
| iid | 6 | adaptive_6 | 0.585775 | 89.8112 | 28.0273 |
| iid | 6 | wrong_1 | 0.635946 | 89.8071 | 27.9785 |
| iid | 6 | wrong_2 | 0.635986 | 89.7868 | 27.6855 |
| iid | 6 | wrong_3 | 0.647013 | 89.7461 | 27.3926 |
| iid | 6 | wrong_4 | 0.653605 | 89.7624 | 27.5879 |
| iid | 6 | wrong_5 | 0.654704 | 89.6851 | 27.2461 |
| iid | 6 | wrong_6 | 0.654663 | 89.7542 | 27.6367 |
| iid | 6 | adaptive_guard | 0.602702 | 89.3433 | 27.2461 |
| iid | 6 | wrong_guard | 0.603963 | 89.3433 | 27.0508 |
| iid | 6 | fixed_guard | 0.586792 | 89.3188 | 26.9043 |
| iid | 6 | greedy_oracle | 0.556396 | 100.0000 | 100.0000 |
| iid | 6 | exact_oracle | 0.496297 | 100.0000 | 100.0000 |

## Verification and scientific gate

V8 tool isolate executed 1,142,784 training requests, 2,359,296 non-offline-oracle routed decisions (including privileged greedy oracle), 8,192 offline DP episodes, 12/12 finite-difference surrogate gradient checks and 432/432 DP vs brute-force checks. All per-episode cost/correctness outcomes, calibration grids, selections, root summaries and controller histories archived. No standalone Node replay or repository-wide/hosted CI executed here. Node floating-point last-bit portability remains untested.

Python 3.13.5 executed exact upstream EvalMath preflight.py locally. Planner Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494. Reconstructed input from archived pairs, verified Git blob 4f0b3eede4f17f409253517702e18453d95f883e and SHA-256 fe09c5f9a8f2adba42689c4776d533743e70b9fadbbb9a59c388246686cb4159. Strict exit 2; output SHA-256 dfac408863f0c8e9c486de7bbd786e774c398bbe8e3f819fb17ad93add011df5.

REDESIGN_OR_PILOT_ONLY: mean 0.0025906 below 0.05 meaningful threshold and 0.0972222 repeatability floor (95/95 sample maximum conditional on independent roots, rank 64). Independence unaudited and heldout unsealed. Hypothetical target .12 and normal-based planning returns 9 roots (minimum exact sign root count), approximate resolvable effect .104418 at 64 roots; this cannot establish observed mechanism or justify confirmation. No release.

## Replay

```sh
sha256sum -c SHA256SUMS
node router.mjs replay
for f in receipt.json calibration.json preflight_input.json episodes_local4.json episodes_local6.json episodes_iid4.json episodes_iid6.json; do cmp "$f" "replay/$f"; done
python preflight.py --pilot preflight_input.json --out replay/preflight_result.json --strict
# expected exit 2
cmp preflight_result.json replay/preflight_result.json
```

If floating-point summaries differ, inspect discrete outcomes separately and preserve original receipts.

## Next decision

Stop expanding the current adaptive controller. The fixed lambda .75 result merits a separately registered fresh development comparison against inference-only and equal-compute fixed training with both quality gates. An inference-only confidence-aware eviction/admission policy should be a strong baseline; the exact LRU oracle does not bound alternative replacement policies. Better statistical resolution requires an independent repeatability calibration and native task units. Prioritize the CIM-02 native trace producer on a local SHA-locked authorized DataGoblin/looped checkpoint before more synthetic controller optimization: output parity, true expert identity and quantized bytes, KV/activation traffic, accepted tokens, warm/cold regimes, and hardware counters where available. Native task quality and power must be measured separately. No paid compute or protected data authorized. No native checkpoint available or inspected in this run.
