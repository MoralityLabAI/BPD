# BLC-08 hosted follow-up design

The original eight-root grid keeps its registered prompts, four arms, equal
planned completion ceilings and early-rejection rules. The scheduler runs
all depth-16, 2048-token comparisons first. The authenticated smoke uses
nine scored attempts and two transport-only probes after an inverse check
truncated and stopped its cell. Probe calls never enter outcome scores.

The follow-ups are exploratory. These choices were frozen after seeing the
primary panel and before requesting follow-up model outputs.

## Allocation on fresh development roots

At depth 16, use roots 202612051808 through 202612051815 and a 2048-token
completion ceiling for every solution. Run all six arms on each root,
with a seeded within-root arm order. Retain the full-chain baseline and
the original fixed four-row condition, plus fixed two- and eight-row
blocks. A fixed-block reallocation control spends actual usage and allows
unused completion tokens to fund later blocks.

Both variable-cap arms reserve budget in proportion to the rows left.
A block of size \(s\) out of \(r\) remaining rows receives
\(\lfloor sB/r\rfloor\) completion tokens from the remaining balance \(B\).
The adaptive arm starts at four rows. Its next block uses eight rows
after spending at most 70% of its last cap, two rows after spending at
least 90%, and four rows otherwise, clipped to the graph end. It uses
reported completion tokens as its only allocation signal. A stop, invalid
answer or truncation ends the solution. There is no retry or exact repair.
Accumulated cap *assignments* can exceed 2048 under reuse, while the sum
of actual completions cannot. Prompt tokens and failed calls still enter
cost per exact solution.

## Checker discrimination

In the first block on each of those eight fresh roots, present checks for
the exact candidate and one seeded, uniformly chosen wrong node. The
checker gets the same four rows and either the input node (forward
repetition) or the candidate (inverse). The candidate enters the forward
decision only through offline comparison. Match per-request caps of 256
and 512 between directions for each candidate. Score a usable mismatch
separately from an unavailable checker. Report sensitivity on supplied
errors, retention of exact proposals, check tokens and latency. These
are intentionally supplied candidates. Their balanced error frequency
does not estimate the model's natural proposal error rate.

Replicate the original repeated-forward solution at depth 16 and total
cap 2048 on each of the original eight roots. The within-arm repeat
difference supplies a behavioral repeatability surrogate for a strict
EvalMath sensitivity run. A native preflight requires physically
dose-matched activation shams, which the API cannot supply.

## Training handoff

Use a distinct generator namespace on roots 202612052800 through
202612052807, with depths 8 and 16 and graph hash buckets 0 through 7.
Run four-row forward trajectories at budget 2048, plus single inverse
prompts at the same ceiling to sample genuine errors. The inverse task's
starting node is the registry node interpreted as a terminal value. The
symbolic solver is used only after inference for exact scoring and
repair labels. Export fully verified forward trajectories and strict,
well-formed incorrect outputs paired with exact local corrections.
Malformed and truncated outputs stay in the raw experiment receipts.
The data admission verifier independently replays every exported
transition and checks its originating task, split, cap, and label
provenance. The train-only archive includes the development graph hash
registry for an overlap check and excludes development samples.

### Controlled training-state repairs

The first train-only panel yielded no incorrect structured responses.
For each train graph, take the independently verified input to its last
four rows and substitute a different node using a deterministic root rule.
Run Inkling on those same four rows with the corrupted node and the original
last-block cap. Admit a pair only when Inkling exactly propagates the corrupt
state to a wrong global endpoint and the original exact run independently
supplies a verified correct-state comparator. The chosen label comes from
the exact solver.

These are state interventions on the training split. The repaired and
corrupted prompts differ in the boundary node. The two-prompt state-repair
schema preserves both contexts so downstream consumers can distinguish
these pairs from same-prompt natural-error preferences.
