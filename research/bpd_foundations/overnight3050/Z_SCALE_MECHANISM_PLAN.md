# Exploratory z-scale local mechanism description

Register this after the fixed z-scale gradient result and before reading
new decomposition values. Use only the 12 fresh one-block roots whose
multiplier-8 derivative audit passed, and their saved pre-intervention L,
z and target-bit values. Do not score the failed original-cohort
counterfactual gradients. Load the same fixed lens weights, and compute the
R preactivation and `1 - tanh(preactivation)^2` for z multipliers 1 and 8.
Report per-root and equal-root mean absolute preactivation, mean derivative,
and the fraction of entries with absolute preactivation greater than 2.

From the same audited fresh-cohort gradient chunks, report per-root and
equal-root mean absolute Euclidean norms of the four target-column and 16
latent-column R-gradient coordinates, plus their per-chunk ratio. Report
both fixed multipliers and retain all 16 chunks per root. Independently
replay all coordinate sums, saved z values, preactivations and summaries.
The preactivation check is a local numerical observation: z scaling changes
the forward and backward computations together, so these summaries cannot
alone separate input scale, tanh response and gradient cancellation.

This is a post-result diagnostic on an exposed one-algebra development
cohort, not a behavior test, significance claim, native Theta result or new
gate. Do not train a lens, choose a multiplier or threshold from results,
access new roots or protected data, or use the failed original-cohort
counterfactual gradients. Use the same CPU and thermal limits.
