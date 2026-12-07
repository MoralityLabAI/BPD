# LT-07T: simulated-noise null calibration audit

LT-07S's fixed 96x24 source threshold gave zero-edit alarms 1/8, 8/8,
7/8 on three random-weight TRMs, despite all 120 evaluation benign
weight-change cases being detected. All 240 merged FP32 delivery arms
passed, and ordinary local BF16 addition failed the 1% error gate in all
240. Retain these results. Native portability remains unexecuted.

This is a retrospective engineering diagnosis of threshold drift using
the exact known simulated-noise model. Under a zero edit, identical
rounded outputs receive independent Gaussian perturbations on both
sides. After the fixed orthonormal sketch, the mean squared difference
divided by twice the known per-coordinate noise variance has expected
value one. Its ideal Gaussian null times the number of recorded scalars
has a chi-square distribution. The original ratio also divides by
projected clean RMS, which can differ between models. Report the ratio
of projected clean RMS to full clean RMS and the null energy statistic.

Use the same archived data, registered budgets and noise streams from
LT-07S; compare the source-model maximum ratio threshold, per-model
maximum ratio threshold using its own eight calibration roots, source
maximum noise-normalized energy, and the fixed theoretical pointwise
5% Gaussian threshold. The per-model calibration consumes target-model
calibration data and is not zero-shot transfer. The known-noise
reference assumes the simulated noise RMS is supplied, not estimated
from an operational system. Evaluate all fixed settings; no threshold
tuning, selection, or operational false-alarm guarantee. Only the two
nonzero-noise regimes have a defined Gaussian variance denominator.
Keep all five benign edits as weight-change positives.

Also rerun the original native LT-07L archived measurements through the
same analysis. They provide pretrained-model local-output measurements,
not new checkpoint calls. For each evaluation root, run 64 independently
seeded zero-change noise realizations at the fixed 96x24 budget under
each of the two specified regimes. These are conditional simulations
on already exposed outputs, not independent roots, and verify only
the assumed null. The analytic threshold is pointwise, not a
simultaneous guarantee across budgets, regimes or repeated looks.

Preserve archive and source hashes. Run existing LT-07S and LT-07L
replay gates. No model training, checkpoint download, new roots,
harmful intervention, monitor-evasion experiment, or confirmation.
The previous EvalMath verdicts stay unchanged.

CI: reproduce the S fixture then run:

    python -m Manifold.gym.looptrace07_native.noise_null_audit --runs lt07s-fixture --fixture --archived-l --out lt07t-null-audit.json

Native S archives may later be supplied without --fixture; the replay
requires complete admitted resource-supervised receipts.
