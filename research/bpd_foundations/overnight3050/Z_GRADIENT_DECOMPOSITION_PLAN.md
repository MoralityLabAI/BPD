# Frozen-upstream gradient decomposition

Register this after seeing the z-scale and local-norm results and before
reading any directional-comparison values. For each of the 16 audited
gradient chunks in each of the 12 fresh one-block roots, construct a fixed
algebraic reference from the multiplier-1 R gradient: multiply its first
four input columns by 8 and leave the target-bit column unchanged. This is
the R-gradient transformation that would occur if the upstream R
preactivation derivative were held fixed while the latent inputs were
multiplied by 8. It is a diagnostic reference, not a new model or actual
gradient computation.

Compare that reference with the already saved actual multiplier-8 R
gradient using per-chunk cosine, actual-to-reference norm ratio and
relative L2 error normalized by the actual gradient norm. Also compare
the target-column vectors across multipliers and the actual latent-column
vector with the eightfold baseline latent-column vector. Average chunks
within roots and then roots equally; report every root and all three
comparisons. Require nonzero finite vectors and independently replay the
coordinate mapping and metrics. Keep the original failed cohort unscored.

This is a post-result algebraic diagnostic on one exposed unary-algebra
cohort. Agreement is consistent with, but cannot prove, an unchanged
upstream derivative; disagreement does not identify its cause. It is not a
causal behavioral intervention, statistical test, native Theta result or
advancement gate. Do not fit a model, choose a scale, access new roots or
protected data, or alter the fixed resource limits.
