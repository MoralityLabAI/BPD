# LT-07S: checkpoint portability of the benign local monitor

This is separate from Terra's LT-08 transport gym. The registered question
is portability of a fixed weight-change monitoring instrument, not
behavioral safety detection, repair, or a new mechanism claim. No harmful
training, threshold search, or evasion experiment.

Use all 16 exposed LT-07L puzzle receipts, preserving 8 calibration and 8
evaluation roots. The original 512-dimensional model and a second
registered checkpoint (yagizdevre model.pt) have pinned file hashes.
Distinct file hashes are insufficient to establish distinct model states
or independent training. Hash loaded state tensors, verify equality or
difference, and document unknown training lineage.

Native: reuse the exact fitted matrix and four benign right-Gram rotations
stored in LT-07J. Apply a single common scalar per checkpoint to make the
fitted edit 1% of that checkpoint's target weight Frobenius norm, preserving
orientation and matching the control family. The transfer tests the
same numerical directions in a common architecture; it does not establish
that corresponding semantic neurons align across models.

For each root capture the final visit's clean projection input and output
with exact full-head parity. Recompute the paired local output at the same
clean input using the merged FP32 matrix; require <=1% actual-delivery error
and matched requested per-token norm. Preserve raw measurements and hashes.
Separately diagnose ordinary BF16 cast-and-add on the stored base and
request. This is a local arithmetic check, not native BF16 execution.
Measurement BF16 rounding and simulated independent Gaussian noise are
the same four regimes as LT-07L, with fresh fixed model-specific seeds.
No real-world sensor-noise calibration is assumed.

Freeze the maximum zero score from the original model's eight calibration
roots per fixed budget/regime. Transfer exactly that threshold to all
models' eight evaluation roots. Primary descriptive setting: the previously
inspected 96x24 budget with .002 simulated noise. Retain every budget and
arm; no winner selection or threshold tuning. All five nonzero arms are
benign weight changes. A zero change is the null. A paired evaluation board
on two checkpoints is one board, not two independent roots. Eight null
roots cannot certify a 5% false alarm rate or a 95/95 sham tail. Nominal
Wilson intervals assume unverified independence.

CI uses three random width-32 TRMs with fixed seeds and one shared
untrained rank-two family, not downloaded or trained checkpoints.
Run the complete architecture fixture and independently replay all arrays
and monitor scores. For native portability, use explicitly supplied cached
weights only. From the BPD root, run one model/root per supervised process:

    python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/gaoxin492/761301.resource.json python -m Manifold.gym.looptrace07_native.checkpoint_monitor --model gaoxin492 --checkpoint PATH_TO_STEP_21700 --seed 761301 --out OUT
    python -m Manifold.gym.looptrace07_native.supervise --receipt OUT/yagizdevre/761301.resource.json python -m Manifold.gym.looptrace07_native.checkpoint_monitor --model yagizdevre --checkpoint PATH_TO_MODEL_PT --seed 761301 --out OUT

Repeat all fixed seeds 761301–761316 for both model IDs, with separate
resource receipts. Inspect child exit codes, do not overwrite failed arms.
Use the same consistent software backend and frame within an output
directory. Then run:

    python -m Manifold.gym.looptrace07_native.checkpoint_monitor_replay --runs OUT --out OUT/summary.json

The existing supervisor enforces 25 seconds and samples 6-GiB RSS; sampling
may miss transient peaks. Incomplete model sets are reported as failures.
Native checkpoint availability is not established by this source. No
automatic weights download, new development roots, or confirmation.
Existing EvalMath REDESIGN_OR_PILOT_ONLY verdicts remain unchanged. A
future scientific calibration requires a new preregistered independent
development plan, verified checkpoint lineage and a supported noise model.
