# NAN-THETA-01 with WeMM LAPE

The original NAN-THETA-01 crossed Qwen control replay reproduced all 40 archived witness arrays bit for bit. Substituting ridge-aligned WeMM in Theta-200M's decoder only preserved the two sampled weight directions well. Substituting it in the encoder moved the posterior mean by 33.4% and reduced both directional cosines. The aligned wrong-key arm preserved the directions better than the aligned correct key under the same latent step, so the test gives no evidence of reliable key-specific substitution.

## Replay evidence

The replay used the original frozen Theta-200M model and CPU FP32 implementation, the same 8,192 physical weights in Nanbeige4.3 layer 0's K projection, and the same latent directions and epsilon grid. It kept the published, native Qwen, small-Qwen translator, and wrong-key controls. The first control invocation rejected the CRLF checkout copy of the parity receipt. The canonical original LF file passed the unchanged SHA-256 gate. All eight original controls and all eight new arms preserved exact FP32 and BF16 anchors and passed the original finite-difference checks. The largest projected relative error over all new steps was 1.24%, and the largest successive-step change in the finite-difference vectors was 1.96%.

The 16 ridge fit rows came from eight public archived fit families, with two canonically selected rows per family. The fit used the archive's native Qwen-derived 512-component targets. It used no exact keys from the eight Nanbeige evaluations. Mean native-Qwen cosine on those eight evaluations was −0.016 for direct truncation, 0.826 for the fit target mean, and 0.879 for ridge alignment. On the six rows with exact bundled LAPE, corresponding means were −0.017, 0.824, and 0.879.

## Crossed comparison

Each pair reports the cosine of the two sampled weight directions versus native Qwen at the middle epsilon. The registered K-projection embedding itself had cosine 0.938 to native Qwen after ridge alignment.

| Conditioning | Encoder only | Decoder only | Both stages |
| --- | ---: | ---: | ---: |
| Published Qwen LAPE | .941, .868 | 1.000, 1.000 | .941, .869 |
| Frozen translated small Qwen | .763, .737 | .978, .981 | .748, .727 |
| WeMM direct first 512 | .460, .473 | .577, .632 | .393, .343 |
| WeMM ridge, correct key | .713, .675 | .965, .978 | .675, .650 |
| Ridge fit target mean | — | — | .647, .580 |
| WeMM ridge, wrong key | — | — | .742, .723 |

The wrong-key arm uses the registered gate-projection key in the unchanged K-projection window. This comparison fixes the latent step, while the BF16 weight displacement varies across arms. The correct ridge arm moved the weights by 1.16e-4 in BF16 L2, versus 7.48e-5 for wrong-key ridge and about 1.04e-4 for native Qwen. A direction closer to Qwen here does not establish a matched-dose functional advantage. Task-logit effects, repair, and generalization require further measurements on independent behavioral roots.

The RTX 5080 encoded all 24 descriptions in 563.8 s including initialization, at 3.89 input tokens/s and 0.043 documents/s. Peak device-wide VRAM was 13,852 MiB, the peak runner working set was 8.00 GiB, and peak temperature was 50.5°C under the 83°C stop. The new CPU diagnostic took 32.0 s and peaked at 1.34 GiB sampled process RSS.

The next larger substitution test is the [NAN-THETA-02 Harrier and Qwen LAPE calibration](https://github.com/MoralityLabAI/BPD/blob/2f8ea2cc4f822cf4709b6d1a5c1efa2a2767e544/research/bpd_foundations/nan_theta02/RESULTS.md), which provides 512 calibration anchors. For a downstream initialization comparison, [NAN-THETA-03 Phase C](https://github.com/MoralityLabAI/BPD/blob/e86b2c2c8878c340cffd7dc942408a9f3cad10f8/research/bpd_foundations/nan_theta03/RESULTS.md) provides the train-only gradient-SVD and random baselines. Preserve the archived arms and use a separately frozen development readout before interpreting any new task effect.

[Protocol](NAN_THETA01_PROTOCOL.md) · [Replay](NAN_THETA01_REPLAY_WINDOWS.md) · [Metrics](nan_theta01_wemm_metrics.json)
