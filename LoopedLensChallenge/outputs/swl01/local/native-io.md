# SWL01 local capture and native I/O

The local RTX 5080 ran the pinned Inkling-2-Mini weights on all 88 public-development cases. One resident SQUID invocation captured the 64 training and calibration cases. A separate sequential invocation began after the probe and feature-selection artifacts were frozen and captured all 24 evaluation cases. The two invocation processes did not overlap. Each case used the exact archived token IDs and the final prompt position. The token lengths were 198–240 with context limit 1,024 and zero truncation.

The capture bank includes pre-layer residuals at visits 12, 17, 24, 29, 36 and 41 and the full 200,058-token final score vector. It also includes the actual layer-17 Q-projection input at visits 17, 29 and 41, as FP16 trace data. The existing trace binary captures the six recurrent sites requested here. Its trace coverage omits visits 42 and 47. The separately reconstructed dense Q reference can use the native BF16 tensor `model.llm.layers.17.attn.wq_du.weight`, with shape `[3072,2304]`. The Q data in the capture files are inputs from actual inference.

| Capture | Cases | Pre-layer shape | Q input shape | Native final score shape |
|---|---:|---|---|---|
| Train + calibration | 64 | [64,6,2304] FP32 | [64,3,2304] FP16 | [64,200058] FP32 |
| Evaluation | 24 | [24,6,2304] FP32 | [24,3,2304] FP16 | [24,200058] FP32 |

The inference path was SQUID NVFP4 with FP8 KV, host embedding, MTP off and one greedy token. Native trace parsing verified every packed prompt token and payload. Model loading took 211.60 seconds on the training run and 218.06 seconds on evaluation. The physical GPU sample during resident execution was 14,827 MiB used and 1,089 MiB free. The existing local model and executable identities were verified and linked in each manifest.

The initial packed-offload PyTorch run passed its smoke check for all eight sites. Its per-case time then climbed from roughly 10–13 seconds to 49, 71 and 80 seconds. The process was stopped after 30 train/calibration cases had run. Its incremental parity file recovered the E0 activations and final logits from the first two generator roots. The remaining completed activations were unsaved in process memory when the run ended. The WSL fallback required an approved local escalation after the default sandbox denied WSL access. [Initial preflight](preflight.json) · [Recovered PyTorch parity sample](pytorch-partial-parity-sample.npz)

- Train/calibration inputs, activations and identity. [Prompt token sequences](capture-train-calibration-tokens.txt) · [Capture arrays](capture-train-calibration.npz) · [Manifest](capture-train-calibration-manifest.json) · [SQUID log](squid-train.log)
- Fresh evaluation inputs, activations and identity. [Prompt token sequences](capture-evaluation-tokens.txt) · [Capture arrays](capture-evaluation.npz) · [Manifest](capture-evaluation-manifest.json) · [SQUID log](squid-evaluation.log) · [Launcher receipt](squid-evaluation-run.json)

The local replay uses `work/swl-local/normalize.py`, `work/swl-local/run_squid.ps1` and `work/swl-local/pack_squid.py`. The interrupted packed-offload path is in `work/swl-local/forward.py`. Both branches use the existing local checkpoint, with the shard SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`.
