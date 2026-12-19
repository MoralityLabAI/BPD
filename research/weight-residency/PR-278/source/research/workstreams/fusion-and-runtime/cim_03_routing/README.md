# CIM-03: residency-aware router training

Development pilot, 2026-12-07. [CIM-01 source and traffic accounting](https://github.com/MoralityLabAI/BPD/tree/ce263dcfe9dc42dae77f9490ed01d8b6c9fb2f2a/research/workstreams/fusion-and-runtime/cim_01_residency); [CIM-02 native trace bridge](https://github.com/MoralityLabAI/LoopedTransformers/tree/b02076e0f33f7923443d8d538d9084df7e59f579/research_gym/cim_02_trace_bridge). Registration was committed before execution at 92745f482c903aeabc7c1631bc4ef68c5a64ddac. All results remain selection-exposed synthetic development.

## Objective and mechanism

For current skill s, previous chosen expert j, valid expert set V(s), and softmax p, train the tabular additive router with loss -log(sum(p[e] for e in V(s))) + lambda*(1-p[j]). For the first request omit the locality term. The added gradient is lambda*p[k]*(p[j]-I(k=j)); the full analytic gradient passed 32 central finite-difference checks to 1e-8. Same per-root initial logits, skill sequences, training iterations, and sampling uniforms for task-only (lambda 0), real residency penalty (0.5), and deranged-target penalty (0.5). The hard sampled previous action is stop-gradient; trajectories differ. Equal coefficient is not equal realized gradient norm. The simple inference heuristic uses the task-only fitted logits, choosing the previous expert if within 0.5 of the maximal logit. The privileged greedy valid-set oracle keeps the previous expert if valid, else chooses highest-logit valid expert; it is not a globally optimal cache oracle.

Each root has a permuted eight-expert cycle with two eligible experts per skill, so local skill transitions have deliberately constructed overlap. 64 seeded worlds, three fitted arms per world, 128 training episodes x 16 requests per fit, 393,216 total SGD updates. Each of two dev regimes has 32 episodes x 16 requests per world and arm, 32,768 decisions per arm/regime. Five scored arms across two regimes: 640 root/arm/regime rows, 327,680 scored decisions. These are repeated observations on 64 generated worlds, not 327,680 independent units. Consecutive LCG seeds and shared generator support make statistical independence unverified. No confirmation set is registered or opened.

## All mean results

Values are percentages; cache costs include one cold start per episode. Accuracy and whole-episode success were 100% in every arm and regime on this explicit-validity ceiling task.

| Regime | Arm | 1-block miss | 2-block miss | Mean per-root max expert share |
|---|---|---:|---:|---:|
| local | baseline | 49.5148 | 35.4431 | 25.3906 |
| local | residency | 39.6240 | 27.5055 | 26.0986 |
| local | shuffled | 52.6672 | 36.4502 | 26.3550 |
| local | heuristic | 44.0399 | 32.9651 | 23.6603 |
| local | oracle | 39.3311 | 32.0129 | 22.0520 |
| iid | baseline | 81.4117 | 66.5100 | 25.0397 |
| iid | residency | 77.3773 | 60.5530 | 25.5402 |
| iid | shuffled | 83.0627 | 68.3167 | 24.5392 |
| iid | heuristic | 79.0436 | 64.6393 | 24.2462 |
| iid | oracle | 77.0782 | 63.3362 | 23.5870 |

Primary one-block local comparison: 9.890747 percentage points fewer misses (19.98% relative reduction), 64 wins/0 ties/0 losses; all 64 roots meet the <=1pp correctness-loss gate. Two-block local reduction 7.93762 pp. Iid one-block reduction 4.03442 pp. Local residency is 0.29297 pp behind privileged greedy reuse at cap1; it beats that heuristic at cap2, which is not surprising because the latter only optimizes immediate reuse, not two-block residence. The local residency model increases the mean maximum expert share by 0.7080 pp versus task-only. A real MoE has load balance, differing expert sizes, compute/communication bottlenecks and task tradeoffs absent here.

## Evidence gate: REDESIGN_OR_PILOT_ONLY

Actual upstream EvalMath preflight.py (Git blob 0ff062f76f5534d9f18425f986ae3e750397f50c, SHA-256 c2621a7900930f81ed53799ce439ee1c8f2d7006918a04ef57b5381630d15494) executed on the exact archived input. Strict exit 2 is the expected blocked verdict. The mean effect 0.09890747 is below the 95/95 sham magnitude tolerance statistic 0.298828125 (rank 64 of 64, conditional on independence), as is the prospective target 0.15. The planner returns no 80% power estimate; approximate resolvable effect at 64 planned units is 0.316579. Independence unverified and no sealed readout. The deranged target actively encourages a wrong address, so its worst absolute perturbation is a stringent and potentially unsuitable repeatability proxy; this registration cannot be relaxed after observing outcomes. No mechanistic confirmation, equivalence, native task-quality preservation or physical energy claim. No GPU or paid compute used, no protected data accessed.

## Replay

Node v22.16.0 standalone CPU replay: 1.03 s elapsed, peak RSS 72,264 KiB; exact 90,360-byte archived receipt reproduced, remote Git blob e9b54ae94dbba7da861714bc88d139f84788ef7e. Python 3.13.5 strict preflight on exact archived input (Git blob c5bdcfccb9bca1baa545172dcad17a0098cea0c2). The planner source was fetched from EvalMath and copied byte-for-byte, verified by Git blob. The source, raw receipt, registration, preflight input/output and planner are included. Repository-wide and hosted CI not run by this pilot.

```sh
sha256sum -c SHA256SUMS
node router.mjs > replay.json
cmp receipt.json replay.json
python preflight.py --pilot preflight_input.json --out replay_preflight.json --strict
# Expected exit 2; compare the output even though the evidence gate failed.
cmp preflight_result.json replay_preflight.json
```

## CIM-04 development proposal (unrun)

Use a stronger inference-only baseline: predict eligible experts from frozen baseline logits, then choose a member of the actual resident set under a prospectively calibrated task-confidence threshold. Include finite oracle optimum by dynamic programming for small fixed episodes and multiple cache capacities, to expose headroom rather than treating greedy reuse as optimal. Use independent root generation with domain-separated random streams and held-out root families, and variable overlapping eligibility, rare compulsory expert switches, noisy skill observations and multi-step task credit. Separate wrong-address penalty as an adversarial control from a matched sham (e.g., independent within-root seed replicate or frequency-matched random resident set, with observed gradient-norm matching and all sham arms preserved). Preregister the physical byte cost, task-success loss gate, proper sham floor and comparison family; rerun strict EvalMath before any confirmation. The prior 64 roots are exposed and cannot serve as new confirmation. Once a local model checkpoint is available, integrate the differentiable cost with real top-k routing probabilities and use CIM-02 to score native weight traffic with exact output/task metrics. No native weights are present in this pilot.
