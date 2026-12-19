# CIM-01: weight residency and recurrent depth

Date: 2026-12-07. Evidence tier: exact deterministic accounting over declared synthetic traces, engineering pilot only. No native model weights, sealed data, GPU, hardware timing, accuracy, or silicon power measurements. BPD and LoopedTransformers AGENTS.md plus EvalMath mechanistic-resolution skill/FSI-01 were reviewed. Strict statistical preflight is inapplicable to this finite trace accounting: there are zero independent model roots and no measured causal task endpoint. Native experiment is blocked pending a development trace and matched sham calibration.

## Design

Two hypothetical INT4 models: mini450 = 65 MB dense + 16 x 10 MB experts (225 MB total, 85 MB/loop active); moe500 = 2,500 MB dense + 50 x 4,950 MB experts (250 GB total, 12.4 GB/loop active, 24.8B active parameters). MB is decimal; quantization scales, activation and KV capacity, bandwidth contention and packet overhead excluded. These are illustrative sizes, not DataGoblin or a shipping chip configuration.

The paired intervention is physical weight identity: tied blocks reuse one address across loops; untied blocks get a distinct address per loop. Both have identical bytes requested and arithmetic, but untied unique parameters scale with depth. Routing is identical within a pair. Sticky repeats two experts within each token, uniform samples pairs each loop, phase uses a four-expert pool for eight consecutive tokens. Each trace contains 32 tokens. Four loop depths per profile; three deterministic evaluation seeds; three route families; seven cache capacities; LRU and frequency-pinned static cache (two separate calibration seeds). Static is filled on first demand; all cold misses charged. Capacity zero is exact streaming; sufficiently large LRU is compulsory-miss lower bound. Whole-block cache; oversized blocks bypass; no prefetch. Calibration seeds are separate but this is a selected synthetic roster, not a held-out native readout.

Primary endpoint: external weight MB per output token; primary contrast tied versus untied LRU at matched logical demand. Physical dose: same schedule, expert IDs, precision, and request sizes. Secondary contrasts: static versus LRU, capacity sensitivity, routing regimes and streaming. 72 constructed paired traces, 1,008 paired policy/capacity arms, 2,016 total arms. Number of independent model roots: 0. No significance, population extrapolation, sham floor, mechanistic minimum or power claimed. All comparisons and individual outcomes archived; selection-exposed development only. Verdict: SYNTHETIC_ENGINEERING_PILOT_ONLY.

## Results

Mean MB per token across the three deterministic evaluation seeds; all misses from cold start included. Tied reduction is relative to pure streaming.

| Profile | Loops | Capacity MB | Routing | Stream | Tied LRU | Untied LRU | Tied static | Tied reduction |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| mini450 | 32 | 85 | sticky | 2720.00 | 20.68 | 2720.00 | 552.66 | 99.24% |
| mini450 | 32 | 85 | uniform | 2720.00 | 581.20 | 2720.00 | 563.80 | 78.63% |
| mini450 | 32 | 85 | phase | 2720.00 | 372.34 | 2720.00 | 564.01 | 86.31% |
| mini450 | 32 | 225 | sticky | 2720.00 | 6.82 | 2720.00 | 6.82 | 99.75% |
| mini450 | 32 | 225 | uniform | 2720.00 | 7.03 | 2720.00 | 7.03 | 99.74% |
| mini450 | 32 | 225 | phase | 2720.00 | 7.03 | 2720.00 | 7.03 | 99.74% |
| mini450 | 32 | 2048 | sticky | 2720.00 | 6.82 | 2720.00 | 6.82 | 99.75% |
| mini450 | 32 | 2048 | uniform | 2720.00 | 7.03 | 2720.00 | 7.03 | 99.74% |
| mini450 | 32 | 2048 | phase | 2720.00 | 7.03 | 2720.00 | 7.03 | 99.74% |
| moe500 | 1 | 32000 | sticky | 12400.00 | 9256.25 | 9256.25 | 9462.50 | 25.35% |
| moe500 | 1 | 32000 | uniform | 12400.00 | 9256.25 | 9256.25 | 9462.50 | 25.35% |
| moe500 | 1 | 32000 | phase | 12400.00 | 2553.13 | 2553.13 | 9978.13 | 79.41% |
| moe500 | 8 | 32000 | sticky | 99200.00 | 9256.25 | 99200.00 | 71904.69 | 90.67% |
| moe500 | 8 | 32000 | uniform | 99200.00 | 72265.63 | 99200.00 | 72626.56 | 27.15% |
| moe500 | 8 | 32000 | phase | 99200.00 | 2553.13 | 99200.00 | 79278.13 | 97.43% |
| moe500 | 8 | 250000 | sticky | 99200.00 | 5904.69 | 74462.50 | 11628.13 | 94.05% |
| moe500 | 8 | 250000 | uniform | 99200.00 | 7812.50 | 71935.94 | 7812.50 | 92.12% |
| moe500 | 8 | 250000 | phase | 99200.00 | 2553.13 | 20373.44 | 45659.38 | 97.43% |

The model tests the opportunity for residency, not its realization in hardware. It credits no speedup for weight sharing unless the simulated cache actually avoids external reads. A small capacity or unfavorable routing can destroy reuse; a static pinning plan can lose to online LRU under shifted experts. A full-capacity tied cache still pays every compulsory load. Untied is an equal-work control, not an equal-parameter or equal-quality model.

For target throughput T output tokens/s, external bandwidth = external MB/token * T / 1000 GB/s. For e_ext and e_local in pJ/bit and e_op in pJ/op, an illustrative accounted energy per token is (8 * external_bytes * e_ext + 8 * logical_weight_bytes * e_local + 4 * logical_weight_bytes * e_op) * 1e-12 J, assuming INT4, one MAC per active weight, two operations/MAC. Local use is charged on every request even when external reads are eliminated. An actual CiM array can use a different physical energy model; these coefficients must be measured or bounded per implementation. Attention, routing, activations, interconnect, leakage, cooling, conversion, peripheral and host power remain outside the equation. This is neither a latency prediction nor evidence for a 250 W 500B appliance.

## Replay and evidence

```sh
sha256sum -c SHA256SUMS
node cim.mjs > replay.json
cmp receipt.json replay.json
````

The simulator and tests ran in the ChatGPT connector's V8 JavaScript isolate; the exact tested function source was serialized into cim.mjs. Standalone Node execution and repository-wide/hosted CI were not run in this pilot. 2548 exhaustive short-trace LRU/reference cases, 7 hand checks, capacity/conservation/equal-demand/depth-one/full-cache invariants passed. The receipt includes each trace arm and the SHA-256 of cim.mjs. SHA256SUMS locks source and receipt. No packages, weights or external input files. Command above regenerates the exact compact receipt in Node 18+.

## CIM-02 native development handoff

Use a local SHA-locked DataGoblin or other permitted checkpoint. Before running native inference, register the root-level design and run EvalMath strict preflight on independent development effects and matched sham variation if making a causal behavioral claim. Do not touch sealed confirmation cohorts. Capture ordered physical weight-storage identity, bytes including quant metadata, expert IDs, loop index, token, sequence and batch, shape/dtype, activation/KV traffic, cache/prefetch and measured timestamps. An instrumented and uninstrumented deterministic decode must agree token-for-token. Measure matched memory schedules on the same exact output work, including cold loads, warm steady state, multi-stream contention, batching and native host/accelerator energy if available. Compare explicit address-sharing, untied/clone address control, shuffled routing with identical per-loop top-k counts, static pinning fit on calibration only and online LRU. Report root-level native task accuracy separately; no accuracy equivalence inferred from trace reuse. Treat LoopD draft/verify scheduling as a separate arm at matched accepted tokens; include rejected draft work and causal dependency constraints. Model immutable quantized backbone plus TinyLoRA sidecar with exact adapter reads/writes, activation traffic and merge/requantization costs. Evaluate total joules per accepted token and task-successful completion; record hardware, clocks and power sensor scope, calibration, measurement resolution, independent units, and negative outcomes. Zero GPU or paid compute authorized by this pilot. No native execution or hardware claims made here.
