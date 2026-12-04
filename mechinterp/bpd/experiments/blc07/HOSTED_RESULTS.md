# BLC-07 hosted Inkling development results

BPD source `2ba574731231666630a6053fffea644c95ccef1f` includes PR #239. The CPU reference reproduced 5,376/5,376 exact outputs and all six original tests passed. The provider smoke returned the exact free-tier model ID. All inference ran through that ID.

The main campaign completed 1,776 terminal requests across 64 development roots and 16 train roots. The extension completed 448 requests across 8 new roots. Each generator seed contributes one graph per initial depth band or one graph per extension depth. The model checkpoint is shared across roots.

At depths 5–6, bidirectional prompting scored 16/64 and explicit forward CoT scored 28/64. The paired mean reasoning-token saving was -167.5 tokens. A negative saving indicates more observed tokens for the bidirectional prompt.

The backward-derived state demonstration scored 0/64 and the prefix demonstration scored 2/64. 0 pairs were correct under both prompts. The shared cap limits conclusions about successful traces under supervision.

## Seven-arm exact accuracy

| Arm | 2–4 | 5–6 | 8 | 12 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| Forward traversal | 63/64 | 60/64 | 8/8 | 6/8 | 4/8 | 0/8 |
| Inverse traversal | 61/64 | 43/64 | 0/8 | 0/8 | 0/8 | 0/8 |
| Causal edit | 64/64 | 63/64 | 8/8 | 6/8 | 4/8 | 0/8 |
| Nuisance edit | 64/64 | 63/64 | 8/8 | 6/8 | 2/8 | 0/8 |
| Boundary substitution | 20/64 | 19/64 | 1/8 | 0/8 | 0/8 | 0/8 |
| Compatible meet | 35/64 | 18/64 | 0/8 | 1/8 | 0/8 | 0/8 |
| Incompatible meet | 31/64 | 9/64 | 0/8 | 0/8 | 0/8 | 0/8 |

Each cell scores the full JSON output. In the original traversal arms that includes the entire trace. Capped and malformed responses stay in the denominators. The conditional extension gate used forward endpoint accuracy against a 1/8 uniform-node baseline in both initial bands.

| Depth | Forward endpoint | Causal change | Nuisance unchanged | Nuisance both correct | Forward/inverse agree incorrectly | Incompatible false match |
|---|---:|---:|---:|---:|---:|---:|
| 2–4 | 63/64 | 63/64 | 63/64 | 63/64 | 1/64 | 0/64 |
| 5–6 | 60/64 | 60/64 | 59/64 | 59/64 | 1/64 | 0/64 |
| 8 | 8/8 | 8/8 | 8/8 | 8/8 | 0/8 | 0/8 |
| 12 | 6/8 | 4/8 | 5/8 | 5/8 | 0/8 | 0/8 |
| 16 | 4/8 | 2/8 | 2/8 | 2/8 | 0/8 | 0/8 |
| 32 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 | 0/8 |

Pair denominators include unavailable sides. The machine-readable reports contain recovery, corruption, jointly correct causal edits, and per-arm usage, validity and latency.

## Matched strategy prompts and in-context supervision

| Depth | Method | Exact | Capped | Mean reasoning tokens observed | Median latency (s) |
|---|---|---:|---:|---:|---:|
| 2–4 | Direct answer only | 4/64 | 58 | 1005.8 | 9.6 |
| 2–4 | Direct with scratchpad cue | 36/64 | 18 | 808.3 | 7.1 |
| 2–4 | Forward CoT | 33/64 | 13 | 713.9 | 5.7 |
| 2–4 | Backward CoT | 23/64 | 40 | 922.5 | 8.9 |
| 2–4 | Bidirectional | 11/64 | 49 | 984.3 | 7.8 |
| 5–6 | Direct answer only | 4/64 | 59 | 1010.3 | 9.1 |
| 5–6 | Direct with scratchpad cue | 25/64 | 29 | 883.2 | 7.7 |
| 5–6 | Forward CoT | 28/64 | 21 | 820.9 | 6.1 |
| 5–6 | Backward CoT | 9/64 | 52 | 993.8 | 8.4 |
| 5–6 | Bidirectional | 16/64 | 44 | 988.9 | 8.3 |
| 5–6 | Prefix supervision | 2/64 | 57 | 1006.0 | 7.9 |
| 5–6 | Backward-derived intermediate state | 0/64 | 61 | 1012.4 | 8.5 |
| 8 | Direct answer only | 0/8 | 8 | 1022.0 | 7.0 |
| 8 | Direct with scratchpad cue | 1/8 | 7 | 1016.6 | 12.7 |
| 8 | Forward CoT | 0/8 | 5 | 969.4 | 9.1 |
| 8 | Backward CoT | 0/8 | 8 | 1022.0 | 8.3 |
| 8 | Bidirectional | 0/8 | 8 | 1022.0 | 9.5 |
| 8 | Prefix supervision | 0/8 | 8 | 1022.0 | 10.8 |
| 8 | Backward-derived intermediate state | 0/8 | 8 | 1022.0 | 11.2 |
| 12 | Direct answer only | 0/8 | 8 | 1022.0 | 7.4 |
| 12 | Direct with scratchpad cue | 1/8 | 7 | 1013.2 | 11.0 |
| 12 | Forward CoT | 0/8 | 7 | 1009.2 | 11.0 |
| 12 | Backward CoT | 0/8 | 8 | 1022.0 | 12.1 |
| 12 | Bidirectional | 0/8 | 8 | 1022.0 | 9.7 |
| 12 | Prefix supervision | 0/8 | 8 | 1022.0 | 11.5 |
| 12 | Backward-derived intermediate state | 0/8 | 8 | 1022.0 | 7.5 |
| 16 | Direct answer only | 0/8 | 8 | 1022.0 | 6.0 |
| 16 | Direct with scratchpad cue | 1/8 | 7 | 1001.4 | 8.6 |
| 16 | Forward CoT | 1/8 | 5 | 919.8 | 7.8 |
| 16 | Backward CoT | 0/8 | 8 | 1022.0 | 9.2 |
| 16 | Bidirectional | 0/8 | 8 | 1022.0 | 8.4 |
| 16 | Prefix supervision | 0/8 | 8 | 1022.0 | 8.1 |
| 16 | Backward-derived intermediate state | 0/8 | 8 | 1022.0 | 11.1 |
| 32 | Direct answer only | 0/8 | 8 | 1022.0 | 6.2 |
| 32 | Direct with scratchpad cue | 0/8 | 8 | 1022.0 | 8.8 |
| 32 | Forward CoT | 0/8 | 8 | 1022.0 | 6.7 |
| 32 | Backward CoT | 0/8 | 8 | 1022.0 | 7.1 |
| 32 | Bidirectional | 0/8 | 8 | 1022.0 | 5.1 |
| 32 | Prefix supervision | 0/8 | 8 | 1022.0 | 9.8 |
| 32 | Backward-derived intermediate state | 0/8 | 8 | 1022.0 | 9.0 |

| Depth | Paired contrast | Accuracy change (pp), 95% interval | Reasoning tokens saved, 95% interval | Jointly exact pairs |
|---|---|---:|---:|---:|
| 2–4 | Bidirectional over forward CoT | -34.4 [-50.0, -17.2] | -265.3 [-326.7, -201.6] | 4 |
| 5–6 | Bidirectional over forward CoT | -18.8 [-34.4, -3.1] | -167.5 [-222.5, -114.3] | 8 |
| 5–6 | Intermediate state over prefix | -3.1 [-7.8, 0.0] | -6.5 [-22.3, 11.5] | 0 |
| 8 | Bidirectional over forward CoT | 0.0 [0.0, 0.0] | -52.6 [-117.4, -7.0] | 0 |
| 8 | Intermediate state over prefix | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |
| 12 | Bidirectional over forward CoT | 0.0 [0.0, 0.0] | -12.8 [-38.2, 0.0] | 0 |
| 12 | Intermediate state over prefix | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |
| 16 | Bidirectional over forward CoT | -12.5 [-37.5, 0.0] | -102.2 [-200.4, -26.6] | 0 |
| 16 | Intermediate state over prefix | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |
| 32 | Bidirectional over forward CoT | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |
| 32 | Intermediate state over prefix | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 0 |

Seed-cluster bootstrap intervals are descriptive. Token counts measure the text returned in the provider's reasoning channel, retokenized with the Inkling-2 H200k tokenizer when the API omits a count. A shorter capped trace can coincide with failure. Latency measures terminal request time. Strategy prompts share their task information and output schema. The answer-only addendum ran after the original matched requests. Supervision shares the same verified example graph, midpoint and final label. That comparison varies the direction used to explain the example midpoint and measures in-context behavior without updating model weights.

## Training handoff and preflight

DataGoblin independently replayed 3,584 train-only chat targets across 16 train roots and 1,536 graph hashes. 77 targets use exactly verified Inkling structured outputs. The remaining targets are solver-derived. The handoff contains 5 well-formed incorrect Inkling outputs paired with their verified solver corrections. Train and development graph hashes were disjoint. Natural-language deliberation remains in the raw receipts and is outside the verified supervision labels.

Pinned EvalMath returned `REDESIGN_OR_PILOT_ONLY` in the behavioral sensitivity run. The nuisance input edit is a behavioral surrogate. The native strict invocation exited 1 because hosted inference supplied no physically dose-matched interventions or sham worlds. The study measures observable behavior and token use. Latent compaction remains unmeasured. Historical sealed cohorts were untouched.

Raw request and response bodies, failed attempts, cap probes, source hashes and replay instructions are indexed in [the evidence directory](hosted_results/README.md).
