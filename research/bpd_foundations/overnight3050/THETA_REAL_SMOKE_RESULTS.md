# Pretrained Theta-200M numerical smoke

The publisher-verified Theta-200M checkpoint (216,198,784 parameters) was
loaded with the verified direct small-Qwen lens vectors and the four excluded
engineering-smoke roots. The first loader attempt failed before weights
loaded; its configuration compatibility fix and failure receipt are recorded
in `THETA_CONFIG_COMPAT_AMENDMENT.md`.

With that fix, the real checkpoint passed CPU/CUDA FP32 parity (maximum
absolute difference **1.5795e-5**, atol=rtol=2e-4), exact residual
initialization, half-step finite differences (**0.0036322** relative error)
and reverse-mode VJP (**0.0056593** relative error), both below 0.05. An
independent CPU audit recomputed the saved numerical witnesses, including
direction orthogonality, without rerunning the model.

The actual 3,072 MiB VRAMorama lease was released after the process exited 0.
The supervisor observed at most 1,003 MiB GPU use and 83 C; PyTorch peak
allocated memory was 942,123,520 bytes. The probe took 3.188 seconds inside
the process and 18.437 seconds including supervised startup and input
verification. Raw numerical witnesses, checkpoint/conditioning hashes,
failures and telemetry are in `receipts/theta_real_smoke/`.

This is a real pretrained Theta engineering check, not a behavioral result
or scientific geometry gate. The direct small-Qwen conditioning is diagnostic
until the separately registered architecture-heldout LAPE alignment gate is
audited and passed. No causal or joint pilot is authorized by this smoke.
