# Exploratory lens-parameter block allocation

Register this after the subspace-overlap result and before examining block
allocations. Use the original frozen 532-parameter lens layout in sorted
key order: `D.weight` 256 coordinates, `E.weight` 256 and `R.weight` 20.
Verify those keys, shapes and exact base hash. For each of the four saved
rank-16 Theta bases, original fit-only PCA and the four fixed random bases,
report the fraction of orthonormal basis energy in each parameter block.
The isotropic random reference is block dimension divided by 532.

For the original 12 one-block development roots and the 12 separately
audited fresh one-block development roots, report per-root and equal-root
average fractions of gradient squared norm in each block. Use the same
16 chunks per root and keep both cohorts separate. Do not use the unscored
two-block gradients, refit any basis, select a rank, drop roots or combine
chunks into independent units. Audit the block totals and per-root values
using an independent implementation; preserve all input hashes.

This is an exploratory description on an already exposed lens and one unary
algebra. Block allocation can suggest a mismatch but does not prove the
cause of Theta's poor gradient capture, demonstrate behavioral repair,
validate cross-device parity, authorize a causal pilot or form a new gate.
