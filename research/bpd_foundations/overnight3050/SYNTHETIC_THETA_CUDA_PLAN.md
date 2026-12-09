# Synthetic Theta CUDA engineering smoke

After the separate Dory pilot stopped at 82 C and released its lease, this
independent smoke may run only if the GPU sensor has cooled below 82 C and
VRAMorama admits a fresh 3,072 MiB lease without taking over another job.
It does not resume Dory. Use the same tiny random, frozen upstream Theta
architecture, synthetic LAPE and excluded engineering roots as the CPU
smoke. No pretrained checkpoint or scientific development readout is used.

The amended probe must compare CPU and CUDA FP32 latent and both fixed
decoder outputs at atol=rtol=2e-4, then check exact residual initialization,
16 fixed directions, h=.03/.015 central differences and reverse-mode VJP.
Its PyTorch allocator is capped at 2 GiB. The external supervisor must
verify the inherited live lease, stop at 82 C, preserve >=2 GiB free host
RAM, cap the child process tree at 4 GiB RSS and staged output at 2 GiB,
and stop by a five-minute deadline. Record all numerical witnesses, parity
failures, telemetry, actual runtime and lease release. Pass or failure is
engineering evidence for the random small model only: it cannot establish
Theta-200M parity, pretrained weight geometry, conditioning quality, or
the causal gate.
