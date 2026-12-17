# Descriptive audit of stopped Dory capture

Register this inspection before reading the saved feature values. Use only the
13 completed true/wrong pairs from fit root 1261901 in the retained stopped
pilot. Verify the SHA-256 values against `receipts/LOCAL_RAW_MANIFEST.json`,
the recorded partial-capture audit, the completion count and finite 32-vector
shapes. Do not use the additional unpaired true response, fit a model, score
behavior, rerun Dory, or access development or confirmation data.

For each completed pair compute the Euclidean distance between projected
features, each feature's distance from the common projected baseline, and the
cosine between the two baseline-centered responses when both are nonzero.
Report all per-pair values, medians and ranges, plus the mean and total energy
of the paired differences and the RMS centered response magnitude. The ratio
of paired-difference RMS to pooled baseline-centered RMS is a scale diagnostic,
not a calibrated signal-to-noise ratio. Record zero norms as null cosines.

Retain exact input hashes, code hash, floating-point precision and pair count.
Replay the calculations independently from the stored raw Dory responses and
fixed output projection, without using the saved feature arrays as the audit's
numerical input. Compare each recovered feature and every pairwise metric.
These 13 pairs share one native model/symbol root and an incomplete fit
roster; they are repeated observations. This post-stop exploratory check
cannot support a component gate, causal interpretation, generalization
claim, calibrated hypothesis test, or estimate of behavioral improvement.
