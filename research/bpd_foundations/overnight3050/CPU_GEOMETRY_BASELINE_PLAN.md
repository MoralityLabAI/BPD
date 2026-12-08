# CPU-only gradient baselines and synthetic Theta smoke

This continuation uses only the already exported native gradients and the
pinned Theta source. No pretrained Theta or Qwen checkpoint is loaded and no
GPU or confirmation cohort is used. The 82 C Dory stop remains binding; this
work does not resume that pilot.

For a descriptive baseline, freeze rank 16, the maximum number of sampled
Theta directions in the protocol, before inspecting these results. Apply the
same uncentered, unit-gradient, equal-root-weighted PCA as `theta01/geometry.py`
to the 12 fit roots. Compare its squared capture of the 12 development roots'
gradient directions to four 16-dimensional random bases using seeds
801--804, and report all root-level values. Report the complete fit singular
spectrum and the participation ratio and entropy effective rank of the
root-weighted normalized fit-gradient matrix, with the definitions explicit.
Run and record all calculations in FP64 and retain the original FP32 input.
The fixed 16-dimensional PCA is a provisional baseline; the actual Theta
tangent rank is unknown, so this is not a rank-matched Theta comparison and
cannot pass or fail the Theta gate. The dev gradients were generated in the
preceding run and were already available to the researcher; no sealed
readout, causal effect or population claim is implied.

Separately construct a tiny randomly initialized, frozen model from the
actual upstream Theta architecture at commit
`4c77ccff3332889664bd60f9fd81ff9ac7562998`. Use synthetic LAPE inputs and
only the four excluded engineering-smoke gradient roots. Exercise the amended
probe's CPU decode, exact residual initialization, h=.03/.015 finite
differences and reverse-mode VJP. A small in-memory adapter replaces
`from_pretrained` solely to expose this random model to the same probe; a
dummy SHA-locked metadata file is not a checkpoint. Retain both pass and
failure, including errors and raw numerical witnesses. This test does not
evaluate Theta-200M, pretrained weights, CUDA parity, conditioning quality,
gradient capture or behavior. Resource supervision uses the existing CPU
watchdog (20 minutes, 4 GiB process-tree RSS, >=2 GiB host free, <=2 GiB
staged output and an 82 C sensor stop). `strict_cpu_supervisor.py` applies
these limits and records the absolute deadline and sampled telemetry.
