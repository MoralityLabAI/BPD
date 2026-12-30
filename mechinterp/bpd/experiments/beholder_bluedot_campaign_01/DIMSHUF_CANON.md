# Corrected dimension-shuffle canonicalization gate (Nanbeige, GPU)

Coordinate relabeling = permute the 32 latent code dimensions consistently. SSE retrained under dim-shuffle: acc 0.5882 vs orig 0.6471, AUROC 0.7347 vs 0.6739, prediction agreement 0.7647 -> gate FALSE. Learned SSE is dimension-order dependent (non-canonical), matching strandB3; cheap spectral stats remain canonicalization-true arm.
