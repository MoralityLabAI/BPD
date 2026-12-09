# Exploratory block-restricted rank-16 baselines

Register this after seeing block allocations and the fit-only scaling
results, before reading block-restricted capture. Fix the same D/E/R lens
blocks and the original 12 fit roots, original 12 development roots and 12
fresh one-block development roots. For each block separately, fit rank-16
uncentered unit-gradient PCA using only the original fit roots and embed its
directions into the full 532-dimensional lens with zeros in the other two
blocks. Also generate four random rank-16 bases restricted to that block,
using seeds 801–804 and standard normal matrices of the block's own size.
All three blocks have at least 16 coordinates. Keep every block and random
control; do not tune dimensions, select roots, or use development gradients
to fit these bases.

Report per-root and equal-root global gradient-energy capture for each
restricted PCA and random basis, alongside the fixed whole-lens PCA and
whole-lens random references. Also report the corresponding within-block
energy fraction and the isotropic rank/block-dimension reference. The
R-only basis is 16-dimensional in a 20-coordinate block, so even random
directions are expected to cover a large part of that block; no baseline is
evidence of behavior or a native Theta tangent. Audit all calculations with
an independent eigendecomposition and QR/SVD replay.

This is a post-result exploratory geometry diagnostic on one lens and one
unary algebra. Do not score the failed two-block gradients, infer causal
intervention performance, treat chunks as independent roots, make a
significance claim or reopen the Theta gate. No model training, new roots,
protected data or parameter sweep is authorized by this analysis.
