# LT-07V: compute-semantics drift and exact within-path controls

LT-07U found no fixed request among 320 archived local comparisons
representable within the existing 1% relative-L2 gate with one BF16
storage value per activation. FP32 addition admitted all 320. This
does not establish equality of a native BF16 trajectory and a trajectory
computed with promoted BF16-represented weights.

Keep one fixed benign fitted direction on native checkpoints (the fixed
untrained reference on fixtures) and a common 1% weight norm. Compare
ordinary native BF16 computation against FP32 computation with exactly
the same BF16-represented model parameters and buffers. Verify a hash
of represented model state in both paths. Each path gets its own
unhooked clean trajectory, exact zero-edit trajectory/full-head parity,
and the same fixed pulse (visit 20) or persistent weight edit. Each
trajectory is the explicit L/H recurrence of the existing model, with
unhooked full ACT parity. Save actual inputs, local base, requested
increment, arithmetic increment and result for every active visit;
the reducer recomputes the arithmetic and checks all array hashes.

Measure clean precision drift, within-path edit displacement, and
the difference between within-path displacements at every boundary
and full-head output. These are precision diagnostics. A ratio
larger than one means the clean precision gap exceeds the promoted
edit displacement at the measured site; it does not establish
causal equivalence or allow comparing edited outcomes across paths
as if their clean baselines were identical. Persistent edited inputs
differ between paths, so per-visit request vectors need not match.

CI: three fixed random width-32 architecture models, two previously
exposed LT-07K roots, pulse and persistence (12 cases). No training or
pretrained checkpoint download. Keep all BF16 failures. FP32 delivery
and zero parity are engineering gates. The native runner is separately
bounded, with both cached checkpoints and the same two exposed roots:

    python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/gaoxin492/761202-pulse.resource.json python -m Manifold.gym.looptrace07_native.precision_semantics --model gaoxin492 --checkpoint PATH_TO_STEP_21700 --seed 761202 --mode pulse --out OUT
    python -m Manifold.gym.looptrace07_native.precision_semantics_replay --runs OUT --out OUT/summary.json

Repeat both fixed roots and modes for both native checkpoints, each in
a separate process. The reducer verifies resource receipts for native
runs, and reports missing/failed cases without imputation. No new
independent roots, no new EvalMath effect, no confirmation release,
no behavioral safety evaluation or monitor optimization.
