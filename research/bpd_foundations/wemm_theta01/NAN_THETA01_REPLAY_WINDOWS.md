# Replay the NAN-THETA-01 numerical calibration with WeMM

Start from the [original replay and source pins](../nan_theta01/NATIVE_LAPE_REPLAY.md), the [frozen registration](../nan_theta01/native_lape_registration.json), and the [WeMM Windows runtime](REPLAY_WINDOWS.md). Work from the BPD checkout root. Use the original Windows CPU dependency overlay with Transformers 4.57.6 and Diffusers 0.35.2 for the Theta-200M phase. The original source checkout and cached model inputs are read-only.

The translated comparator hashes the bytes of the native Qwen parity JSON. A Windows checkout can replace its LF line endings with CRLF and trigger a receipt rejection. Use the bytes from the original run, or extract the historical Git blobs without checkout conversion.

    $archiveFile = Join-Path (Get-Location) 'nan-theta-archive.tar'
    git -C '<BPD checkout>' archive e738b09ec2862f085e8b0ea93ca10c4df8860cba research/bpd_foundations/nan_theta01/receipts/native-lape -o $archiveFile
    tar -xf $archiveFile

The command above is for a fresh scratch directory. In the commands below, set the variables to the corresponding directories. The output directory for each command must be new. Keep the runtime cache and raw vectors outside Git.

    $family = 'research\bpd_foundations\wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01.run_nan_theta_wemm'
    $prior = '<original NAN-THETA-01 work directory>'
    $receipt = '<canonical archived native-lape directory>'
    $runtime = 'D:\models\wemm-theta01-runtime'
    $theta = 'D:\models\codex-nan-theta01\theta200m-0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5'
    $nan = Join-Path $prior 'nanbeige43-e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de'
    $source = Join-Path $prior 'theta-upstream'
    $prompts = Join-Path $runtime 'nan-theta01-prompts.json'
    $controls = Join-Path $runtime 'nan-theta01-controls'
    $wemm = Join-Path $runtime 'nan-theta01-wemm'
    $comparison = Join-Path $runtime 'nan-theta01-comparison'
    $env:PYTHONPATH = "$prior\qwen-runtime;$prior\nanbeige-runtime;$source\src"
    $env:HF_HUB_OFFLINE = '1'
    python -B -m research.bpd_foundations.nan_theta01.theta_anchor --theta $theta --theta-source $source --nanbeige $nan --lape-run $receipt --bridge-run $receipt --crossed --out-dir $controls
    python -B -m $module prompts $prompts
    python -B (Join-Path $family 'smoke_wemm_windows.py') (Join-Path $runtime 'build-cuda\bin\wemm-native-embed.exe') 'D:\models\WeMM-Embedding-Omni-35B-A3B-GGUF' (Join-Path $runtime 'cuda-12.9\bin') $wemm --gpu-layers 14 --working-set-gib 8 --thermal-stop-c 83 --deadline-seconds 1800 --cases-json $prompts
    python -B -m $module score $theta $source $nan $wemm $controls $comparison

Run the GPU command only after the control CPU process exits. Run the final CPU comparison only after the WeMM worker exits. The comparison verifies all original archived derivative arrays against the fresh control replay before scoring the WeMM conditions.
