# LENS-CAT-02/03: qualified lens training, null incremental retraining

[64-update gym](https://github.com/MoralityLabAI/BPD/actions/runs/47614797882)
and [short-budget curves](https://github.com/MoralityLabAI/BPD/actions/runs/47615081550)
completed successfully. The first run has 24 adapter fits, 1536 updates,
36864 replay transition calls, three independently trained small teachers
and six frozen lenses. All three teacher/lens qualification gates passed.
All eight arms reached 100% terminal accuracy on all four populations.
Base depth16 94.6181%; base depth24 88.0208%. Max first-step full-tape
gradient discrepancy 3.26e-9; edge replay error zero.

The extension reuses those exact teachers and lenses, 16 fresh depth8
training words, new evaluation words, 24 adapter fits and 384 updates.
Checkpoint steps 0,1,2,4,8,16 were frozen before evaluation. Max first-step
gradient discrepancy 7.451e-9. At depth32, every same-batch arm has identical
aggregate accuracy at each checkpoint: 76.0417%, 76.5625%, 76.5625%,
77.6042%, 79.8611%, 85.0694%. Mean over the five nonzero update counts
is 79.13194%. The alternate batch task-only run has 80.10417% early
accuracy and 86.97917% at step16. Primary reverse-edge minus task-only
contrast is 0 on every one of 24 clustered roots. Depth64 at step16:
task-only 57.2917%, reverse-edge 57.1181%. NLL differences among same-batch
arms are small. Both runs retain REDESIGN_OR_PILOT_ONLY. No equivalence
claim. One grammar and instruction library, no untouched confirmation
population, model seeds nested over repeated word roots.

## Calibration gradient magnitude

From the archived 36 seed-word calibration pairs, the mean ratio of
unweighted reversible lens gradient norm to task gradient norm grows
from .00347 at visit1 to .20346 at visit7. With the actual alpha=.25
and uniform visit weights, the triangle-inequality upper bound on the
combined auxiliary norm relative to task norm averages .016595.
With the aligned visit weights it averages .027724. The exact parallel
projection of the weighted summed auxiliary gradient onto the task
gradient, expressed relative to task gradient norm, averages .009982
and .018391 respectively. This follows from linearity of dot products;
the norm bound is not an observed combined norm. These are initial
calibration measurements, not throughout-training or Adam update ratios.
The highly accurate lens supplies weak additional credit in this fixture.

## Independent archive audit

The two original Actions archives (IDs 15972389572 and 15972574435)
have verified SHA256 digests and 870 referenced member digests. An
independent NumPy audit reconstructed all saved exact forward/inverse
semantic traces and recomputed terminal accuracy, root scores, NLL,
and the two primary comparisons. It also recomputed the 02 lens-state
accuracy from saved logits. 43,439 checks, zero mismatches; 684 prediction
arrays, 131,328 terminal predictions, 580,608 intermediate/endpoint
lens-state predictions. No new neural execution or optimization replay.
The full audit receipt is LENS_CAT_AUDIT.json. The per-run receipts are
LENS_RETRAIN_RESULTS.json and LENS_RETRAIN_CURVE_RESULTS.json.

## Decision

Stop the structured permutation sweeps. Exact adjoint engineering is
qualified in CI. Incremental task benefit is unresolved, including at
early updates. Prioritize a native gradient-utility and semantic lens
qualification experiment with actual parameter-space gradient scaling
and a rollback-controlled finite update test. See LENS_NATIVE_GYM.md.
