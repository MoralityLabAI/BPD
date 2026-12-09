# Fit-only block-scaled counterfactual

One fixed diagonal map was computed from the original fit roots and the
translated Theta basis after the block mismatch was observed. Its D/E/R
scales were 0.969514, 0.364163 and 2.787706. No development data determined
the scales. The map was applied to every fixed basis, followed by rank-16
re-orthonormalization.

| Basis and cohort | Unscaled capture | Block-scaled capture |
| --- | ---: | ---: |
| Translated Theta, original development | 0.022041 | 0.055584 |
| Mean random basis, original development | 0.027271 | 0.106610 |
| Fit-only PCA, original development | 0.510853 | 0.525474 |
| Translated Theta, fresh one-block development | 0.022469 | 0.046863 |
| Mean random basis, fresh one-block development | 0.029041 | 0.086629 |
| Fit-only PCA, fresh one-block development | 0.457274 | 0.455997 |

The fixed map increased translated-Theta capture but increased the matched
random controls more. This is a post-result diagnostic, not a native Theta
Jacobian: the scaled directions may not be realizable by frozen Theta and
cannot pass the original gate or establish a behavioral result. It uses one
lens and unary algebra and does not establish a causal explanation. Every
root, fixed control, scale and hash is retained in
`receipts/fit_block_scaling/`. An independent PyTorch FP64 eigenspace and
scaled-SVD replay matched the fixed map and root captures within 1.23e-15.
