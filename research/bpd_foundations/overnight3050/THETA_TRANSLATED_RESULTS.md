# Pretrained Theta with translated and control conditioning

Using the fixed 12 fit and 12 development native model/symbol roots, the
publisher-verified 216,198,784-parameter Theta checkpoint and the frozen
small-Qwen-derived caches, the sampled rank-16 results were:

| Conditioning | Theta capture | Fit-only PCA | Mean of four random bases |
| --- | ---: | ---: | ---: |
| Ridge translated | 0.022041 | 0.510853 | 0.027271 |
| Direct small-Qwen | 0.032962 | 0.510853 | 0.027271 |
| Shuffled training correspondence | 0.023780 | 0.510853 | 0.027271 |
| Shuffled native tensor keys | 0.022856 | 0.510853 | 0.027271 |

Capture is the equal-root mean fraction of development gradient energy
projected onto the 16 sampled Theta directions. Ridge-translated capture
was 0.005230 below random and 0.488812 below PCA. It therefore misses both
registered numerical advancement criteria, including +0.10 over random.
No causal Theta or joint Dory-Theta pilot is authorized by this result.
These observations use one unary algebra and do not establish a general
negative theorem about Theta or other parameterizations.

Translated conditioning completed on CUDA under a genuine 3 GiB lease.
Exact residual initialization, finite differences (half-step relative error
0.003834), VJP (0.004604) and CPU/CUDA FP32 parity (maximum absolute error
3.12e-5) passed and were independently replayed from saved witnesses.
The direct CUDA control was stopped at 87 C and VRAMorama also reported a
GPU reset event in its job window; the cause was not established. Its saved
partial parity arrays were finite and within tolerance (max 3.61e-5), but
the probe was incomplete. The three fixed controls were then run on CPU:
their residual, half-step and VJP checks passed and their saved CPU witnesses
were independently rechecked. Those runs have no complete per-arm CUDA
parity receipts. The comparison therefore mixes devices and is diagnostic;
the original full cross-device comparison and component gate are incomplete.

An independent Gram-eigendecomposition and QR audit reproduced all four
arms' root-level geometry within 7.78e-16. Entropy effective ranks of the
16 sampled singular directions were 14.260, 10.608, 13.614 and 13.918 in
table order; these are not full-Jacobian ranks. Per-root values, four random
controls, spectra, raw numerical witnesses, failed run and telemetry are in
`receipts/theta_family_geometry/` and `receipts/theta_direct_stop_87/`.
