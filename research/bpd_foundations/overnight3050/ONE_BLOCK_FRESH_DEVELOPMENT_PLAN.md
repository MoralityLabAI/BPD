# Fresh one-block development roots after the depth-audit failure

The two-block audit and its post-failure supplemental diagnostic both
failed; the two-block development gradients must not be scored. The
already registered same-seed one-block controls are an independent
development lane using the fixed 12 model/symbol seeds and two smoke seeds
from `TRM_DEPTH_PAIRED_PLAN.md`. They are new one-block teachers but share
symbols and initial shared weights with the unscored two-block models. Do
not treat the two arms as independent roots or compute a depth contrast.

Before inspecting any one-block outputs, retain the original 128 teacher
updates, shared initial parameters, optimizer, 16 gradient chunks and
unary algebra. Reconstruct every teacher and audit the same fixed first-chunk
direction using central differences at h=0.03, 0.01 and 0.003. For this
new prospective one-block lane, the prespecified h=0.003 absolute error
must be at most 0.001 for every root; also report the original h=0.01
errors without selection. This choice follows the observed two-block
failure and is not an independent preregistration of that failed audit.
Two smoke roots and their checks must pass before the 12 development roots.

Only if the one-block audit passes, evaluate the previously frozen 12-root
PCA basis, translated/direct/shuffled Theta Jacobians and four random bases
on the 12 fresh one-block roots, using the same equal-root rank-16 metric.
No new fitting, tuning, root substitution, intervention, sealed cohort or
statistical gate is authorized. The existing CPU-control CUDA-parity
limitations and common unary algebra remain; report the outcome as an
exploratory fresh-root observation, not behavioral repair or confirmation.
Retain all failures and stop before the original final audit hour.
