# Lens-parameter block allocation

The translated Theta rank-16 basis placed 65.96% of its orthonormal energy
in `D.weight`, 29.66% in `E.weight` and 4.38% in `R.weight`. The fit-only
PCA basis placed 78.83%, 4.40% and 16.77% respectively. The isotropic
dimension references are 48.12%, 48.12% and 3.76%.

The original development gradients placed equal-root mean squared-norm
fractions of 56.30%, 4.14% and 39.56% in D/E/R; the fresh one-block roots
gave 69.61%, 4.24% and 26.15%. These values suggest a block-allocation
mismatch, particularly underrepresentation of the R block in sampled Theta
directions. A block fraction alone does not determine subspace overlap or
prove a mechanism. The data share one lens base and unary algebra, and the
existing mixed-device Theta-control limitation remains.

All four Theta conditionings, PCA and four random bases, all 24 per-root
gradient values and exact input hashes are in
`receipts/lens_block_allocation/`. Independent PyTorch Gram-eigenspace and
per-root replay matched block fractions within 1.0e-15. No two-block
development gradient was scored.
