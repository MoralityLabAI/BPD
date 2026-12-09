# Lens-input scale diagnostic

After exact teacher reconstruction, the mean per-root RMS of the four
pre-intervention `z = E(flatten(L)/8)` inputs was 0.070470 on the original
12 development roots and 0.069279 on the 12 fresh one-block roots. The
supplied target-bit input had magnitude exactly 1 throughout. Maximum
absolute z values were 0.240946 and 0.254951, respectively. Per-coordinate,
per-root and per-prefix values are retained in
`receipts/lens_input_scale/`.

The scale difference is consistent with the observed concentration of R
gradient energy in the target column, but input scale alone does not prove
the cause: the upstream derivative and cancellation across examples also
matter. All 24 teacher digests matched the prior receipts. A separate
direct FP32 linear replay from the saved L states reproduced z and the
reported summaries exactly. This is an exposed-data observation on one
unary algebra, not behavioral repair or a gate.
