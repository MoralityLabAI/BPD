# Theta-1B and semantic bridge replay

Use the [checkpoint manifest](checkpoint_manifest.json), the previously locked [Qwen snapshot manifest](../nan_theta01/qwen8b_lock.json), and the dedicated Windows runtime from [the WeMM replay](REPLAY_WINDOWS.md). Validate the local snapshots before inference. Keep the verified Qwen snapshot separate from previous caches if any file differs. The checks cover all shards and tokenizer files. The local Theta snapshot includes its pinned model and bundled LAPE table.

The documented binary packages were installed into a fresh venv. The WeMM build uses CUDA Toolkit 12.9. The separate PyTorch wheel supplies its CUDA 12.8 runtime.

    $runtime = 'D:\models\wemm-theta01-runtime'
    python -m venv (Join-Path $runtime 'theta-env')
    $envPython = Join-Path $runtime 'theta-env\Scripts\python.exe'
    & $envPython -m pip install --no-cache-dir 'torch==2.11.0' 'torchvision==0.26.0' --index-url https://download.pytorch.org/whl/cu128
    & $envPython -m pip install --no-cache-dir 'transformers==5.24.1' 'diffusers==0.43.0' 'huggingface-hub==2.5.0' 'safetensors==0.8.0' 'psutil==7.2.2'
    $qwenOverlay = Join-Path $runtime 'qwen-tf457'
    & $envPython -m pip install --no-cache-dir --no-deps --target $qwenOverlay 'transformers==4.57.6' 'huggingface-hub==0.36.2' 'tokenizers==0.22.2'

Run the remaining commands from the BPD checkout root after staging the pinned Theta source and validated weights. Run the GPU commands sequentially. Each command below uses a fresh output directory. The temporary Python path applies only to the existing Qwen streaming code, which uses the 4.57.6 rotary embedding constructor.

    $family = 'research\bpd_foundations\wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01.run_theta_baseline'
    $fit = Join-Path $family 'bridge_smoke_fit.json'
    $prompts = Join-Path $runtime 'theta-bridge-prompts.json'
    $qwen = Join-Path $runtime 'theta-qwen-bridge'
    $wemm = Join-Path $runtime 'theta-wemm-bridge'
    $theta = Join-Path $runtime 'theta-comparison'
    & $envPython -B -m $module prompts $prompts --fit-manifest $fit
    $priorPythonPath = $env:PYTHONPATH
    $env:PYTHONPATH = $qwenOverlay
    try {
        & $envPython -B -m $module qwen (Join-Path $runtime 'qwen8-verified') $qwen --fit-manifest $fit --verify
        if ($LASTEXITCODE -ne 0) { throw 'Qwen encoding failed' }
    } finally {
        $env:PYTHONPATH = $priorPythonPath
    }
    python -B (Join-Path $family 'smoke_wemm_windows.py') (Join-Path $runtime 'build-cuda\bin\wemm-native-embed.exe') 'D:\models\WeMM-Embedding-Omni-35B-A3B-GGUF' (Join-Path $runtime 'cuda-12.9\bin') $wemm --gpu-layers 14 --working-set-gib 8 --deadline-seconds 840 --cases-json $prompts
    & $envPython -B -m $module theta 'D:\models\nan-theta02\theta-1B' (Join-Path $runtime 'theta-src') $theta --qwen-descriptions (Join-Path $qwen 'qwen_descriptions.npz') --wemm-vector (Join-Path $wemm 'matched.f32') --fit-manifest $fit --refine-steps 3
    & $envPython -B -m unittest discover -s $family -v

The 12 GiB WeMM process cap reached the host RAM stop threshold on this larger batch. The 8 GiB cap completed all 13 descriptions with identical offload settings. The separate engineering fixture uses the source classifier's logits on 64 held-out synthetic feature vectors. Results on those vectors are repeated observations from one fitted classifier, so they do not establish cross-model generalization.
