# Exploratory target-space discrimination audit

The preregistered held-out alignment score is now known. Because the fit-mean
control also has high cosine, register this follow-up before reading its
statistics to determine how much of the alignment reflects a shared target
direction. This is a post-result diagnostic, not another confirmatory gate.
Use exactly the frozen 128 held-out paired vectors and the already fitted
models; do not refit or choose families or hyperparameters.

For each held-out tensor, normalize the true and predicted vectors, subtract
the normalized fit-target mean, and report mean squared residual error and
residual cosine when both residuals are nonzero. The mean predictor's
residual cosine is undefined and must be null. Also rank the 32 target
vectors from the same held-out family by cosine to each prediction, and
report top-1 accuracy with fractional credit for exact ties. Equal-family
averages and all family values are required for direct, translated,
shuffled-correspondence and mean predictors. Preserve the full inputs and
script; do not infer causal repair, independent families beyond the fixed
four, significance or a new threshold from these descriptive quantities.
