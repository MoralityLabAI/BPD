# LT-07O: cross-cycle response compression (offline engineering)

LT-07N records a full physical coordinate basis at all 21 visits. Each
visit has a local-write matrix L and terminal response matrix T with
coordinate directions as rows. Whiten the retained row metric of L and
apply the same map to T. This describes the terminal response per unit
local-write norm and is invariant to orthogonal changes of the resulting
local frame. Directions unresolved in the local metric are excluded as
in LT-07N. The local singular cutoff is relative 1e-6 in singular values,
and the separate downstream frame uses the same relative cutoff.

Partition the visits into three H-cycles, each with six L and one H
update. Fit a shared response span from two cycles, weighting each
nonzero whitened visit block to unit Frobenius norm. For the third cycle,
score fraction of squared response energy in the training-only frame.
Preserve zero/unresolved downstream blocks as null observations rather
than perfect reconstructions. Fixed ranks 1, 2, 4, 8; primary engineering
diagnostic rank-4 pooled mean heldout-visit energy in the coupled state.
Compare same-phase frames (two training visits), phase-offset frames
(next phase modulo 7, two training visits), and a descriptive oracle
fitted on the heldout cycle itself. Actual basis rank is reported if
smaller than the requested rank. Report equal-visit and energy-weighted
averages, minimum visit, cycle breakdown and cross-cycle principal-angle
overlaps. Do not select ranks or discard unfavorable cycles.

Projection on a heldout vector assumes that vector is observed; it
tests compression rather than predicting its coordinates. Repeated
visits of one board are not independent samples; no causal, safety,
behavioral or cross-checkpoint claim. The oracle is not a transfer
score. The random-weight fixture is an instrument check only. Native
analysis uses the same locally generated, complete and admitted LT-07N
atlas; no new model calls, no new roots. Recheck source identity,
physical frame and every pulse response hash and admission against
the LT-07N summary before processing.

    python -m Manifold.gym.looptrace07_native.coordinate_replay --atlas OUT --require-complete --out OUT/summary.json
    python -m Manifold.gym.looptrace07_native.cycle_frames --atlas OUT --summary OUT/summary.json --out OUT/cycle-frames.json

CI reruns the random-weight LT-07N fixture then executes this offline
reducer. The existing native EvalMath verdicts remain
REDESIGN_OR_PILOT_ONLY. No automatic checkpoint download or confirmation.
