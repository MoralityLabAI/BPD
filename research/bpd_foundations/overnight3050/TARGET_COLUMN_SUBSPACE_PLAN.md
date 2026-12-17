# Exploratory target-column subspace overlap

Register this after seeing the target-column and rank-4 capture results but
before examining subspace overlaps. Construct the fixed four-coordinate
target-bit-column basis in the 532-parameter lens. Compare it with the
already defined fit-only R-block PCA rank-4 basis, the four fixed R-only
random rank-4 bases, original whole-lens PCA rank-16 basis, four fixed
whole-lens random rank-16 bases, and all four saved Theta rank-16 bases.

For each comparator, report all four principal cosines and the fraction
`||Q_target.T @ Q_comparator||_F^2 / 4` of target-column subspace captured.
For a random rank-4 basis in the 20-coordinate R block, the isotropic
reference is 4/20; for a random rank-16 basis in the full 532 coordinates,
it is 16/532. Fit PCA only on the original equal-weighted fit roots, use
the existing random seeds and exact frozen Theta witnesses, retain every
comparator and verify all input hashes. Audit the principal cosines and
overlaps with an independent eigendecomposition.

This is an exploratory comparison at one fixed lens base after observing
the coordinate results. It does not prove that PCA learned a behavior,
establish a cause of Theta's low capture, resolve incomplete per-arm CUDA
parity, authorize a causal pilot or form a statistical gate. No new
models, gradient roots, training or protected data are needed.
