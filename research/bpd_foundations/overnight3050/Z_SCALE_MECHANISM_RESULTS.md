# Local z-scale decomposition

On the 12 fresh one-block roots that passed the multiplier-8 derivative
audit, mean target-column R-gradient norm was 0.134446 at multiplier 1 and
0.132740 at multiplier 8. Mean latent-column R-gradient norm rose from
0.018336 to 0.149370; the mean per-chunk target-to-latent norm ratio fell
from 7.899 to 1.011. All summaries average roots equally after averaging
their 16 correlated chunks.

Using the saved pre-intervention z and target-bit inputs with fixed R
weights, mean absolute R preactivation changed from 0.270574 to 0.334208
and mean `1 - tanh(preactivation)^2` from 0.910281 to 0.863780. No saved
preactivation exceeded absolute value 2 in either condition. These values
are computed in FP64 from saved FP32 inputs and weights. They show that the
nonlinearity changed alongside input scale; they do not by themselves
isolate the upstream-gradient or cancellation mechanisms.

Only the audited fresh cohort was analyzed; the original cohort's failed
counterfactual derivative audit remains retained and unscored. Independent
saved-L, explicit-coordinate and FP64 replay agreed within 1.78e-15.
Per-root values and telemetry are in `receipts/z_scale_mechanism/`. This is
not a behavior test, native Theta result, significance claim or new gate.
