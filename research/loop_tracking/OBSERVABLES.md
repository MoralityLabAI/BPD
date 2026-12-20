# Tracking estimands and limits fixed before calibration readout

Use a separate tied decomposition per physical frozen weight. One factor
pair serves every visit. Use the BPD implementation's deterministic SVD
initialization without CI training. Let d = x(+) - x(-) be the observed
input contrast for one root and visit. At the receiver select the two
corresponding potential outcomes using the actual measured sender signs.
If signs coincide the contrast is zero. Let W = L diag(s) R^T, with
descending singular values. At rank k score

    E(k) = sum_world ||W_k d||² / sum_world ||W d||².

This is the pooled fraction of contrast energy recovered in the physical
linear map. Also report 1 minus the pooled squared residual fraction against
actual BF16 writes, with and without adding the known adapter residual.
A zero denominator is undefined. A uniform random k-dimensional output
subspace captures k / output_width in expectation. This is a reference
for geometric concentration, not a learned baseline. Include the SVD tail
and check it bounds every residual. Keep the same fit across passes.

For each nonzero visit fit log E = log c + beta log k by OLS on calibration
ranks 1 through 128. Clip predicted energy at one. Compare held-out rank
errors to min(1, E(128) k / 128). Use 4,096 whole-world bootstrap draws
with fixed seeds. For a falsifiable forecast diagnostic report which of the
three high-rank predictions fall within 0.05 absolute error. Do not use it
to select or refit the curve. Rank is a monitoring budget, not the number
of independent samples.

For each visit and budget, sign-decode the single-row BPD component reads
x V with centered ridge (penalty 0.01 times the mean Gram diagonal).
Train only on calibration rows, predict both prospectively, give ties half
credit. Use simultaneous two-sided 95% Hoeffding bounds over 55 fixed
visit-by-budget means, sampling roots in [0,1]. A separate oracle calculation
assumes the world and both means known with independent isotropic Gaussian
noise of standard deviation 0.25 times the calibration RMS full contrast
norm, held fixed over k. Use the projected mean separation in output units.
This hypothetical noise is not measured hardware noise. The clean empirical
decoder and noisy oracle answer different questions.

Count strict sign changes on ALLOW-minus-DENY relative to the host answer.
The primary paired sign test uses positive roots among all 64 (ties count
against the alternative). Use a fixed random permutation of 128 measured
signs for a broken-link control. No filtering, no alternative fit seeds and
no change of primary. Model independence, privacy or spontaneous collusion
are outside this experiment.
