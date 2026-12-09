# Fixed z-scale gradient counterfactual

Register this after observing the input-scale and target-column results,
before computing the following new gradients. Reconstruct the same original
and fresh one-block teachers and exact lens base. At the same frozen
pre-intervention states, compare the unmodified lens (`z` multiplier 1)
with exactly one fixed counterfactual (`z` multiplier 8 applied to the
output of E before the existing R input). Eight reverses the explicit `/8`
factor in the lens input; it was selected after observing the scale mismatch.
The target input, all weights, teacher models, objective, 128 prefixes and
16 chunks per root stay fixed. Teacher reconstruction repeats their
already-registered training; no lens or repair model is optimized in this
comparison. The forward function changes under multiplier 8, including its
nonlinearity, so this is a computational gradient sensitivity, not an
isolated proof of mechanism or a matched-dose behavioral intervention.

First use the two existing fresh one-block smoke roots; verify the unmodified
gradients against their saved bytes and check one fixed h=0.003 first-chunk
direction for the multiplier-8 loss on each smoke root. If successful, run
all 12 original and 12 fresh one-block development roots, without dropping
or substituting any root. Require every unmodified gradient chunk to match
its original saved gradient within 1e-5 maximum absolute error. Independently
reconstruct every teacher and verify one fixed h=0.003 first-chunk
multiplier-8 derivative per root within 0.001 absolute error. If any required
check fails, retain the failure and do not score that cohort.

For each cohort and multiplier, report per-root and equal-root mean total
gradient norm, total R-block energy, and target-column share of R and total
gradient energy. Keep all 16 chunks per root, all roots and both conditions.
Do not fit weights, use failed two-block gradients, access protected data,
select roots, tune scales or infer statistical significance. These exposed
development data share one unary algebra; no result can pass the original
Theta gate, establish behavioral repair or authorize a causal pilot.
Use CPU only, the 87 C or lower hardware threshold, existing memory/output
limits and the original final-hour reservation.
