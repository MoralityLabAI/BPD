# Native Qwen3-Embedding-8B LAPE calibration

This continuation starts from `8bca72a5cff5985c7a2a40e11475441f2c0885fd`. That commit freezes the previous workstation manifest. The target here is a numerical calibration of Theta's native conditioning on exact Nanbeige4.3 tensor metadata. The [registration](native_lape_registration.json) fixes six published row matches, two keys with no exact published row, and one physical decoder window. The 32-root behavioral study and all sealed partitions are outside this numerical calibration.

## Inputs

- Qwen3-Embedding-8B `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`. Provision the explicit files in [qwen8b_lock.json](qwen8b_lock.json) and verify all sizes and SHA-256 hashes. The worker loads the encoder with `trust_remote_code=False` and uses BF16. [Publisher snapshot](https://huggingface.co/Qwen/Qwen3-Embedding-8B/tree/1d8ad4ca9b3dd8059ad90a75d4983776a23d44af)
- Qwen3-Embedding-0.6B `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`. The optional comparator uses CPU FP32 and the frozen PR #326 ridge coefficients, bias, and fit mean. The exact current strings are checked against the archived paired set for overlap. [Comparator lock](qwen06b_lock.json)
- Nanbeige4.3-3B `e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de`. Reuse the original checked snapshot. The GPU audit reads its safetensor headers and index to confirm the full shapes. The CPU decoder audit rehashes the one physical shard containing the selected weight. [Nanbeige lock](nanbeige43_lock.json)
- Theta-200M `0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5` and its exact `preprocessing/lape_index.json`, `preprocessing/lape.safetensors` and `preprocessing/lape_config.json`. Use upstream Theta checkout `4c77ccff3332889664bd60f9fd81ff9ac7562998` for the CPU decoder audit. The decoder verifies the published `model/config.json` and `model/model.safetensors` SHA-256 hashes before loading. [Checkpoint](https://huggingface.co/weightspacelabs/theta-200M/tree/0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5) · [Source](https://github.com/weightspacelabs/theta/tree/4c77ccff3332889664bd60f9fd81ff9ac7562998)

The runtime uses Python 3.12, Torch `2.10.0+cu128` for GPU embedding, Transformers `4.57.6`, Tokenizers `0.22.2`, Hugging Face Hub `0.36.2`, and Diffusers `0.35.2` for Theta. Add the pinned upstream Theta checkout's `src` directory to `PYTHONPATH` for the CPU step. Use task-local Hugging Face caches outside Git. The GPU supervisor retains the 83°C thermal stop and the previous host and CUDA caps. Its LAPE deadline is eight minutes, including full shard hashing and two streamed encoder forwards. The decoder runs on CPU after the GPU worker has fully exited.

## Replay

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$LapeRun = Join-Path $Runs 'native-qwen8b'
$BridgeRun = Join-Path $Runs 'translated-qwen06b'
python -m research.bpd_foundations.nan_theta01.cuda_guard --snapshot $Qwen8B --lape-nanbeige $Nanbeige --lape-theta $Theta --out-dir $LapeRun
python -m research.bpd_foundations.nan_theta01.small_lape_bridge --snapshot $Qwen06B --nanbeige $Nanbeige --lape-run $LapeRun --out-dir $BridgeRun
python -m research.bpd_foundations.nan_theta01.theta_anchor --theta $Theta --theta-source $ThetaSource --nanbeige $Nanbeige --lape-run $LapeRun --bridge-run $BridgeRun --out-dir (Join-Path $Runs 'theta-anchor')
```

The encoder uses the exact upstream prompt, left padding, an attended terminal token, last-token pooling, and FP32 L2 normalization of the first 512 features. It compares unit vectors with the published store and checks one batch-versus-solo embedding. Stop before decoding if any published cosine is below 0.995 or the batch-versus-solo cosine is below 0.999. A reference failure is a numerical finding and should retain the raw vectors.

The CPU test uses only the first 32 tokens of the first K-projection window, with the full immutable `(1024, 3072)` key and shape for LAPE. It compares native 8B, bundled, translated 0.6B and a fixed wrong-key conditioning vector. It measures the residual anchor before and after conversion, three finite-difference steps, projected reverse-mode derivatives, and realized FP32 and BF16 weight displacement. These are local decoder checks at a fixed latent dose. The larger benchmark calls for fit-only selection, matched realized dose, task loss, native recurrence intervention, repair and corruption, and independent development roots.

### Exploratory split of encoder and decoder conditioning

The initial anchor runs showed different sampled weight directions despite near-identical native and published input embeddings. A follow-up fixes either the encoding signal or the decoding signal at native 8B and substitutes bundled LAPE or translated 0.6B at the other stage. Use the same committed key, window, two directions, epsilon grid and tolerances. Compare each crossed arm's direction cosine against the native/native arm. Each arm has its own decoder residual anchor. This diagnostic was chosen after seeing the initial results and preserves the initial receipts separately.

```powershell
python -m research.bpd_foundations.nan_theta01.theta_anchor --theta $Theta --theta-source $ThetaSource --nanbeige $Nanbeige --lape-run $LapeRun --bridge-run $BridgeRun --crossed --out-dir (Join-Path $Runs 'theta-crossed')
```
