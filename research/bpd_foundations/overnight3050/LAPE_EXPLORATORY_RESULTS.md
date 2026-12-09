# Exploratory LAPE discrimination

The post-result diagnostic fixed in `LAPE_EXPLORATORY_PLAN.md` asks whether
translation distinguishes tensors beyond a shared target-space direction.
On the same four held-out families, mean centered-residual cosine was
0.595 for ridge translation, 0.060 for the shuffled-correspondence control,
and 0.206 for direct small-Qwen. The mean control has an identically zero
predicted residual, so its residual cosine is undefined.

Within each family, ranking its 32 genuine stored target vectors by cosine
gave 44/128 fractional-credit top-1 matches for ridge (34.375%), 6/128 for
shuffled correspondence (4.6875%), 4/128 for the fit mean (3.125%), and
1/128 for direct vectors (0.78125%). Ridge family counts were 16, 4, 11 and
13 of 32 respectively. This is an in-sample ranking among the already
registered held-out metadata strings, not retrieval over arbitrary models.
Exact or near-duplicate tensor descriptions can make this task easier; the
result is not a behavioral outcome, a significance test, or a new gate.

An independent PyTorch FP64 implementation reproduced all family-level
descriptive metrics to 1.3e-16. Per-tensor and family values, source-bound
inputs, and supervision receipts are retained in
`receipts/lape_exploratory/`.
