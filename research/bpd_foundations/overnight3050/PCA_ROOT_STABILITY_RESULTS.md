# Exploratory PCA fit-root sensitivity

In the fixed post-result leave-one-fit-root-out analysis, rank-16 PCA's
mean development gradient capture ranged from 0.499731 to 0.513136 across
the 12 omitted-fit-root folds; the average fold score was 0.507355. The
full-fit value was 0.510853 and the mean of four fixed random bases was
0.027271. All fold-by-development-root values are retained in
`receipts/pca_root_stability/`.

A separate PyTorch Gram-eigendecomposition replay reproduced root-level
capture to 3.0e-15. This sensitivity analysis reuses the same 12 development
roots and unary algebra; it is not independent replication, a confidence
interval or evidence that PCA directions improve behavior. The Theta
numerical advancement criteria remain unmet.
