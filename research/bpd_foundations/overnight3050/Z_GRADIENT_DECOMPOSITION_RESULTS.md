# Frozen-upstream R-gradient reference

For each audited fresh-cohort gradient chunk, the baseline R gradient was
transformed by multiplying its four latent-input columns by eight while
leaving its target-bit column unchanged. Compared with the actual
multiplier-8 R gradient, that fixed reference had equal-root mean cosine
0.613807, actual/reference norm ratio 1.225791 and relative L2 error
1.099147, with the error normalized by the actual gradient norm.

The corresponding target-column cosine was 0.637499 and the latent-column
cosine was 0.538718. These are means of per-chunk ratios or cosines; they
are not ratios of the separately reported mean norms. The reference does
not closely reproduce the actual gradients on average, so simply scaling
the old R-gradient columns is not a complete account of the counterfactual.
It does not by itself identify whether tanh response, downstream state
changes or cancellation caused the difference.

All 12 roots and 16 repeated chunks per root are retained in
`receipts/z_gradient_decomposition/`; the failed original cohort was not
scored. Independent explicit-coordinate FP64 replay matched root metrics
within 1.78e-15. This is a post-result algebraic diagnostic on one unary
algebra, not behavioral evidence, a statistical test or an advancement gate.
