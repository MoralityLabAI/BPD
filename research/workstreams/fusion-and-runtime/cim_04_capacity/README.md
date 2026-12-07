# CIM-04: capacity-conditioned routing, exact byte-cost oracle

Date 2026-12-07. [CIM-03](https://github.com/MoralityLabAI/BPD/tree/5a64b4d3d7b7c7bd8af928f43b47718a5bf094d8/research/workstreams/fusion-and-runtime/cim_03_routing). [CIM-02 trace bridge](https://github.com/MoralityLabAI/LoopedTransformers/tree/b02076e0f33f7923443d8d538d9084df7e59f579/research_gym/cim_02_trace_bridge). Registration committed before execution at 7039ab36f3ed9250677a62070eb1515d1753f093. All 64 roots are exposed synthetic development. No model checkpoint, native inference, GPU, protected data, paid compute, or power measurement.

## Verdict

Primary cap4 local: 0.585992 vs 0.716417 MiB/request, 18.20% relative saving; 4.3475 pp of fixed maximum byte traffic, below the registered 5 pp floor. Accuracy 87.7550% vs 89.2144%, loss 1.4594 pp, fails the 1 pp quality gate. Whole-episode success 25.1302% vs 27.0182%. Root cost wins/ties/losses 41/12/11, 23/64 roots exceed the 1 pp accuracy loss. Do not promote training or change the primary gate.

The 6 MiB secondary conditions meet the descriptive mean accuracy budget and yield savings; these are exposed and cannot become a new primary without fresh development. Wrong-address penalty raises traffic. Exact offline optimum constrains every request to a valid expert and knows future hidden skills; it provides a conditional reference, not an achievable online lower bound for policies permitted to make errors. An invalid route may use fewer bytes. Unequal expert sizes also mean compute and physical intervention dose are not matched. Report only synthetic memory traffic, not speed, energy, task equivalence, or causal mechanisms.

## All scored cells

MiB/request is cold-start weighted expert loads, equal root macro averaging. Each cell 64 worlds x 24 episodes x 12 requests. Accuracy and whole-episode success in percent.

| Regime | Budget MiB | Arm | MiB/request | Accuracy % | Episode success % |
|---|---:|---|---:|---:|---:|
| local | 4 | base | 0.771973 | 89.4260 | 27.2135 |
| local | 4 | heuristic | 0.716417 | 89.2144 | 27.0182 |
| local | 4 | resident | 0.585992 | 87.7550 | 25.1302 |
| local | 4 | wrong | 0.982910 | 88.7912 | 25.5208 |
| local | 4 | replicate | 0.706760 | 89.2524 | 26.9531 |
| local | 4 | greedy_oracle | 0.499512 | 100.0000 | 100.0000 |
| local | 4 | exact_oracle | 0.458984 | 100.0000 | 100.0000 |
| local | 6 | base | 0.548720 | 89.3663 | 27.3438 |
| local | 6 | heuristic | 0.515679 | 89.1005 | 26.7578 |
| local | 6 | resident | 0.450575 | 88.3626 | 25.8464 |
| local | 6 | wrong | 0.679959 | 88.4983 | 25.0651 |
| local | 6 | replicate | 0.509223 | 89.1005 | 27.0833 |
| local | 6 | greedy_oracle | 0.428385 | 100.0000 | 100.0000 |
| local | 6 | exact_oracle | 0.388401 | 100.0000 | 100.0000 |
| iid | 4 | base | 1.040744 | 89.7081 | 26.7578 |
| iid | 4 | heuristic | 0.961914 | 89.2036 | 25.4557 |
| iid | 4 | resident | 0.764486 | 87.7496 | 23.2422 |
| iid | 4 | wrong | 1.278320 | 88.9486 | 24.9349 |
| iid | 4 | replicate | 0.949219 | 89.1276 | 25.3255 |
| iid | 4 | greedy_oracle | 0.731011 | 100.0000 | 100.0000 |
| iid | 4 | exact_oracle | 0.673123 | 100.0000 | 100.0000 |
| iid | 6 | base | 0.671332 | 89.5399 | 26.4974 |
| iid | 6 | heuristic | 0.621148 | 89.2741 | 26.1068 |
| iid | 6 | resident | 0.508464 | 88.3247 | 24.1536 |
| iid | 6 | wrong | 0.860406 | 88.6556 | 24.2839 |
| iid | 6 | replicate | 0.615451 | 89.1602 | 25.9115 |
| iid | 6 | greedy_oracle | 0.539931 | 100.0000 | 100.0000 |
| iid | 6 | exact_oracle | 0.475749 | 100.0000 | 100.0000 |

## Method and verification

The loss is -log mass on valid experts plus 0.75 times the probability-weighted miss cost divided by 3 MiB. Cache state is stop-gradient. Observed skills corrupted with probability .15. The calibrated frozen-router heuristic chooses the cheapest expert within a logit margin; grid selection uses separate calibration only. A second task-only fit with independent initialization and its own heuristic calibration supplies repeatability variation, not a physically matched causal sham. Wrong-address arm permutes the cost vector; gradient norms are recorded, but not matched. PRNG is domain-separated deterministic xorshift with FNV-derived seeds; independence remains unverified. Exact dynamic programming searches all correct routes under the fixed LRU state transition, not optimal arbitrary replacement. All DP calls use true hidden skills and include cold start.

The CPU JavaScript execution completed 294,912 updates, 442,368 routed decisions (including the greedy privileged oracle), 6,144 exact offline episodes, 12 finite-difference gradient checks and 432 exact DP vs independent brute-force checks. All per-episode cost/correctness results, root summaries, geometry, calibration grids and mean penalty gradient norms are archived. All branches of the prescribed grid ran; no discarded roots. Code executed in the V8 tool isolate; standalone Node replay and hosted CI were not executed in this step. Local Python 3.13.5 executed the unmodified EvalMath preflight on reconstructed byte-identical input (Git blob 4c4bea0b792d0eb72ff1dc901e835113098f9172). Upstream planner Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494.

`REDESIGN_OR_PILOT_ONLY`: mean fixed-denominator effect 0.0434751, 95/95 repeatability magnitude statistic 0.1226852 (max, rank 64; coverage conditional on independence), target 0.12 below floor. Approximate resolvable effect 0.1461965 with 64 hypothetical future units; no finite planned sample size from this target. Heldout unsealed and independence unverified. Repeatability sham is not a matched intervention. Preflight exit 2 as expected, quality gate failed independently. No confirmation authorized.

## Replay

Node >=18, Python 3 standard library. From this directory:
```sh
sha256sum -c SHA256SUMS
node router.mjs replay
for f in receipt.json episodes_local.json episodes_iid.json preflight_input.json; do cmp "$f" "replay/$f"; done
python preflight.py --pilot preflight_input.json --out replay/preflight_result.json --strict
# Expected exit 2 (pilot only).
cmp preflight_result.json replay/preflight_result.json
```
JavaScript math may have platform-dependent last-bit differences in floating-point summaries. Compare discrete episodes first and account for differences rather than changing archived receipts.

## Next development proposal (CIM-05, unrun)

Use a constrained policy objective with separate train and calibration data: minimize expected byte cost subject to a prespecified task-accuracy and all-correct episode budget. Compare an adaptive dual variable with a fixed lambda grid and a frozen heuristic with a confidence/risk threshold at matched byte budgets. Include task-only learned and inference-only controls, wrong-address adversarial control, independent replicate variation and a separately specified matched gradient-dose sham. Report full cost-quality Pareto curves rather than choosing a winner using development outcomes. Preregister a new root roster, a meaningful byte-normalized improvement and root-level accuracy and episode gates; run strict EvalMath. The 6 MiB finding is exploratory. A native run needs local SHA-locked DataGoblin or looped MoE checkpoint and trace producer for the CIM-02 adapter, including KV, activations, quantization metadata and output parity. Preserve protected evaluation data. No paid compute authorized.
