# Descriptive geometry of the stopped Dory capture

The pre-registered [inspection plan](DORY_PARTIAL_GEOMETRY_PLAN.md) was
committed as `efe930d` before feature values were read for this analysis.
It uses 13 completed true/wrong pairs from a single incomplete fit root,
1261901. The additional unpaired true response was excluded. The original
thermal stop, no-restart instruction, missing Qwen comparator and unrun
behavioral evaluation remain unchanged.

In the fixed 32-dimensional Dory output projection, the median paired
true/wrong Euclidean distance was **0.001370**, with range 0.000823 to
0.001504. Median baseline-centered true/wrong cosine was 0.408, with range
-0.069 to 0.691. The RMS pair distance was 0.001267 and pooled RMS distance
from the common baseline was 0.001134; their ratio was 1.118. This ratio is
a scale comparison, not a calibrated signal-to-noise measurement. The mean
paired-difference vector had norm 0.000172. All individual observations,
additional descriptive statistics and exact input hashes are in
`receipts/dory_partial_geometry/report.json`.

An independent implementation projected the 26 retained raw Dory response
states and recomputed the metrics using PyTorch FP64 arithmetic. All 26
reconstructed FP32 features matched the saved vectors exactly; all 69 scalar
metric checks matched exactly in this environment. The raw response archive
remains on the authorized local host and is SHA-locked in the report and
`receipts/LOCAL_RAW_MANIFEST.json`. Both CPU-supervised processes exited 0;
maximum sampled temperatures were 69 C and 71 C, respectively.

The result establishes that these saved projected responses were not identical
under the registered paired state writes. The observations share one model,
one symbol environment and a partially observed fit roster. They do not show
that Dory identifies the intended state, that its representation generalizes,
or that conditioning improves repair. No new independent root, fitted lens,
development outcome, statistical gate or causal conclusion was produced.

The atlas includes separate source-locked rows for the thermal stop and this
descriptive inspection. An initial atlas validation rejected a mistyped Git
blob ID; after correction all three source-link and retrieval-logic tests
passed. Both test runs are retained in `receipts/atlas_dory_update/`.
