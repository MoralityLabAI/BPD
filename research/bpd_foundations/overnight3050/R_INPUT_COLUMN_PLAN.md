# Exploratory R input-column coordinate baselines

Register this after observing the rank-4 R-only spectrum and before reading
any R-column values. The lens's `R.weight` is a 4-by-5 matrix whose first
four input columns receive latent `z` and whose final column receives the
supplied target-bit feature. For each of the five input columns, construct
the exact rank-4 coordinate basis selecting that column across its four
output rows. This uses no fitted parameters and keeps every column.

On the same original and fresh one-block development roots, report each
column's share of R-block and total gradient energy, per root and averaged
equally across roots. Compare the five coordinate bases with the already
fixed R-only fit-PCA rank-4 basis and its four rank-4 random controls. Also
report the aggregate of the first four latent-input columns and verify that
all five column shares sum to the R-block gradient energy. Independently
replay every coordinate and root value. Do not score the failed two-block
gradients, fit to development data, select a winning column for advancement,
or treat the 16 chunks within a root as independent units.

This is a post-result mechanistic description of one fixed lens and unary
algebra. The target feature is supplied in all inherited experimental arms;
the coordinate basis is not a native Theta tangent or an intervention.
No behavioral, statistical-significance, confirmation or gate claim follows.
