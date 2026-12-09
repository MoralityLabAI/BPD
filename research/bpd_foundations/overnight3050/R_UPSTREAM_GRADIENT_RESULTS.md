# R preactivation upstream gradients

On the 12 audited fresh one-block roots, the per-example R-preactivation
gradient under multiplier 8 had mean cosine 0.558661 with the multiplier-1
gradient, mean multiplier-8/baseline norm ratio 1.197947, and mean relative
L2 change 1.154753 normalized by the multiplier-8 norm. These are averages
over 16 chunks within each root and then equally over roots; they are not
ratios computed from cohort-mean norms.

For all 192 chunks and both settings, the saved preactivation gradient and
R input reconstructed the previously recorded 4-by-5 R-weight gradient.
The independent FP64 product replay's maximum absolute error was 1.16e-7;
the fixed eightfold input relation matched exactly. A separate PyTorch FP64
replay matched all root comparison metrics within 4.45e-16. Records are
in `receipts/r_upstream_dev/` and `receipts/r_upstream_smoke/`.

The upstream derivatives changed substantially in this fixed computational
counterfactual. This does not identify whether the cause is tanh response,
downstream trajectories, loss-branch switching or their interaction, and it
does not establish behavioral improvement. The failed original cohort
remains unscored; all fresh roots share one unary algebra.
