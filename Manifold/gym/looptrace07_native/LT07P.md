# LT-07P: response prediction from known benign edits

LT-07O measures projection energy after observing a target response. Here
we forecast the entire held-out vector without projecting it or fitting
its magnitude. This is an offline retrospective engineering analysis,
not independent validation or a causal behavioral experiment.

## Cycle forecast

Use admitted LT-07N arrays and fixed physical coordinates. Hold out a
whole H-cycle. The predictor sees the other two cycles' local writes
and terminal tangents. On the test cycle it may see the clean local
write matrix (no edited response), the known physical coordinate and
the visit phase. Fixed comparators: zero, pooled and same-phase
coordinate means, phase-offset mean, symmetric local-metric transport
with same-phase and offset controls, and local-write ridge on pooled or
same-phase training rows. Ridge is fixed at 0.01 times mean training
kernel diagonal. There is no optimization over test outcomes.

The symmetric Gram roots use the common physical weight frame:
train response is premultiplied by the inverse root of its local Gram,
then the average is transported by the test local Gram root. This
differs from independently rotating arbitrary whitened coordinates.
Rank cutoffs and unresolved local dimensions are recorded.

## Native forecast

Reuse all 16 committed LT-07J/K roots and five already executed benign
weight edits. Check archive, registration, checkpoint, adapter, root,
delta identity and recorded dose/delivery gates; ensure every named
arm uses identical stored weights across roots. Train templates on
J and forecast K, then reverse. Targets are complete terminal H
displacement and centered digit-logit change, with no target-dependent
normalization. Compare pooled arm, same arm, other arm, same arm
position-averaged by prefix/board role and zero. Keep all roots and
arms, including ceiling cases. Known arm identity is allowed, while
held-out edited activations, logits and task outcomes are used only
after predictions. No model execution or checkpoint downloads.

Report energy-weighted skill = 1 - squared error / target energy,
mean per-case skill, cosine on nonzero pairs, and zero-target behavior.
Negative skill means predicting zero would have lower squared error.
All methods and fold results are retained. No new independent roots;
the native rosters share a checkpoint and adapter and were exposed.
Existing LT-07J/K REDESIGN_OR_PILOT_ONLY verdicts remain unchanged.
No safety detector, learned BPD factor correspondence or repair result.

    python -m Manifold.gym.looptrace07_native.response_forecast --atlas OUT --summary OUT/summary.json --out OUT/forecast.json

CI uses the random-weight fixture and committed native response
archives only. Native visit-atlas execution remains local and separate.
