# Block-restricted rank-16 baselines

On the original development roots, fit-only directions confined to the
20-coordinate R block captured 0.395613 of total gradient energy; the
mean of four R-only random rank-16 bases captured 0.327345. On the fresh
one-block roots, the corresponding values were 0.261423 and 0.215274.
R-only PCA captured 0.999925 and 0.999858 of the R-block gradient energy;
the four random bases captured 0.826863 and 0.822339. The uniform isotropic
within-R reference is 16/20 = 0.8.

For comparison, whole-lens rank-16 PCA captured 0.510853 and 0.457274 on
the two root sets. D-only PCA captured 0.161985 and 0.245690; E-only PCA
captured 0.006726 and 0.007261. All D/E/R random controls and per-root
values are retained in `receipts/lens_block_only_baselines/`.

These are block-restricted geometric controls, not native Theta directions,
matched-dose interventions or behavioral outcomes. A rank-16 random basis
occupies most of a 20-dimensional block, so its strong R-only capture is an
important baseline rather than evidence of learned repair. This is an
exposed-data observation on one unary algebra. Independent PyTorch
Gram-eigenspace and random-SVD replay matched every root capture to 2.67e-15.
