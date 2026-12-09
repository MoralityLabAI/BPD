# Fixed z-scale gradient counterfactual

On the 12 audited fresh one-block roots, multiplying the latent z input by
eight reduced the equal-root mean target-column share of R-gradient energy
from 0.968754 to 0.456116. The R block's share of total gradient energy
changed from 0.261452 to 0.154146, the target column's share of total energy
from 0.255396 to 0.068864, and mean full-gradient norm from 0.259111 to
0.501610. These are paired computations at the same saved teacher states,
with fixed lens weights; the multiplier changes the forward function and
its nonlinear derivative. It does not establish a behavioral improvement or
isolate input scale as the only mechanism.

The two-root smoke passed. Across all 24 development roots, every
unmodified gradient chunk replayed exactly. The multiplier-8 first-chunk
directional audit passed for all 12 fresh roots (maximum h=0.003 absolute
error 0.000128), but failed for original root 1261813 (0.001509 versus the
fixed 0.001 limit). As preregistered, the original cohort was retained but
not scored; only the independently passing fresh cohort is summarized.
The separate FP64 score replay and all baseline chunks agreed within
2.23e-16 and exactly, respectively. Full records and telemetry are in
`receipts/z_scale_dev/` and `receipts/z_scale_smoke/`.

The export receipt's shorthand “no training” refers to no new lens or
repair fitting: deterministic teacher reconstruction repeated the
previously registered 128 teacher updates. This is a post-result numerical
counterfactual on one unary algebra, not a Theta tangent, behavioral
intervention, confirmation, significance test or advancement gate.
