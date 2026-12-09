# Two-block development audit failure

The first independent audit regenerated all 12 fixed teachers and reached
its aggregate numerical check, but exited 1 because a registered condition
failed. Its supervisor and traceback are preserved. The original audit code
raised before writing the individual witnesses, so this failure alone does
not identify which condition or root failed.

The audit was amended only to write its complete per-root witness and pass
status before raising on the same 0.001 absolute-error and exact-fidelity
checks. Its thresholds and root roster were not changed. A separate rerun
records the failed or passing details; the original failure remains evidence
and no downstream geometry is authorized if the registered audit fails.

The retained rerun identified root 2273002: its h=0.01 error was
0.001315, above 0.001. The supplemental local-derivative check in
`TRM_DEPTH_FD_AMENDMENT.md` also failed its fixed criteria, although FP32
and surrounding FP64 autograd projections agreed closely. Source inspection
showed that the native TRM's `rms_norm` explicitly casts intermediate values
to FP32, so the supplemental run was mixed precision even after converting
the surrounding model and loss to FP64. The large-step active maximum also
changed for root 2273002. These observations do not prove every discrepancy
has the same cause. The two-block development gradients remain unscored.
