# Exploratory fixed-rank R-block spectrum

Register this after the observed rank-16 R-only result and before reading
any other R-only ranks. Use the same original fit roots and the same two
one-block development cohorts. Fit one R-only uncentered unit-gradient PCA
basis from the 20-coordinate R block of the original fit roots, with equal
root weighting. Fix nested ranks 1, 2, 4, 8 and 16 before scoring. Generate
four fixed 20-by-16 normal matrices with seeds 801–804; their nested QR
columns provide matched R-only random bases at each rank.

At every registered rank, report fit singular values and per-root/equal-root
global gradient-energy capture and within-R energy capture for PCA and all
four random controls, separately for the two development cohorts. Retain
all ranks, roots and controls; do not choose a rank for advancement, change
the fitting data, or score the failed two-block gradients. Independently
replay the basis spans and all root metrics.

This post-result spectrum is an exploratory description of a small
20-parameter block, not a causal intervention, matched-dose behavioral
effect, statistical significance test, native Theta result or new gate.
The nested ranks and seeds are correlated measurements, and all roots share
the same unary algebra.
