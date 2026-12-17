# Exploratory R upstream-gradient audit

Register this after the frozen-upstream reference result and before reading
new upstream-gradient values. Reconstruct only the same two fresh smoke
teachers and 12 audited fresh one-block development teachers, verifying
their existing digests. For each of their 16 chunks and fixed multipliers
1 and 8, reproduce the existing lens loss while retaining the per-example
gradient with respect to the R linear preactivation and the R input vector.
No lens weights are optimized. Teacher reconstruction repeats the already
registered teacher training.

For every chunk, independently reconstruct the 4-by-5 R weight gradient as
the matrix product `preactivation_gradient.T @ R_input` and compare it with
the saved z-scale R gradient, requiring maximum absolute error at most
1e-5. First run and verify the two smoke roots. Then retain all 12 fresh
development roots without substitution, and report per-root/equal-root
cosine, actual-to-baseline norm ratio and relative L2 difference between
the multiplier-8 and multiplier-1 per-example upstream-gradient arrays.
Report all chunks and verify the saved R input values and gradient products
independently. If any required product check fails, preserve the failure and
do not score this diagnostic. Do not score the failed original cohort.

This post-result chain-rule audit can describe how upstream derivatives
changed; it cannot establish a behavioral repair mechanism or statistical
significance. It uses one exposed unary-algebra cohort and does not reopen
the Theta gate or authorize new causal work. Use CPU only, the same thermal,
memory and output limits, and stop before the original final audit hour.
