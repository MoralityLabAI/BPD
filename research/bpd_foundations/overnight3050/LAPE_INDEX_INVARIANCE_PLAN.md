# Exploratory metadata-index invariance diagnostic

Register this post-result analysis before inspecting its new metrics. Use
only the already collected six development architecture classes: the four
original held-out classes and the two additional classes. The upstream
instruction says numeric indices are unimportant, so determine whether the
existing small-Qwen, 8B-store, translated and shuffled-correspondence
representations behave consistently with that instruction.

Within each family, normalize a tensor key by replacing any dot-delimited
all-numeric component with `#`, keeping the exact tensor shape. Define a
same-role pair as two distinct rows with that same normalized key and shape;
define a different-role matched pair as two rows of identical shape whose
normalized keys differ. Report all pair counts and the mean within-space
cosine for each family and each representation. For each existing predictor,
also calculate within-family top-1 target retrieval, granting fractional
credit for ties, once using exact row identity and once accepting any target
with the same normalized key and shape. Keep all families even when a
same-role pair is unavailable, reporting null instead of inventing pairs.

Equal-family means are descriptive, not tests: layer pairs and tensors share
architectures, models and repeated metadata. This reuses development data
whose earlier scores are already known, and cannot establish behavioral
repair, hidden pretraining separation, a significance level, or a new gate.
No Qwen or Theta model is loaded and no new data, roots, fit, threshold or
hyperparameter is selected. Retain all per-family values and verify the
arithmetic independently under the same resource watchdog.
