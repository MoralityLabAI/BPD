# Exploratory fit-only block-scaled subspaces

The block-allocation mismatch is now known. Before reading any new capture
values, register one deterministic diagnostic motivated by that exposed
result. Compute the equal-fit-root mean squared-norm fraction `p_fit` in
each D/E/R block from the original 12 fit-root unit gradients only. Compute
the translated-Theta rank-16 basis block fractions `p_theta` from its frozen
sampled Jacobian only. Define a fixed diagonal parameter-space map whose
constant for each block is `sqrt(p_fit / p_theta)`. Reject zero or nonfinite
fractions; do not tune, clip or choose a scale from development results.

Apply this **same** map to each frozen Theta basis, the original fit-only
PCA basis and all four fixed random bases, then re-orthonormalize each to
rank 16. Report scaled and unscaled equal-root gradient capture and all root
values on the original and the fresh one-block development cohorts, with
their separate random controls. Compute the scalings from fit data only and
retain all components and input hashes. Independently replay the fixed map,
orthonormal spans and root-level captures.

The scaled directions are an engineered parameter-space counterfactual,
**not** the native Theta Jacobian or necessarily realizable by frozen Theta.
This post-result, fit-derived diagnostic uses previously exposed development
data, one fixed lens and one unary algebra; no result can pass the original
Theta gate, demonstrate matched-dose behavioral repair, authorize a causal
pilot, or establish statistical significance. Do not use the failed
two-block gradients, train any model, sweep scales or access new roots.
