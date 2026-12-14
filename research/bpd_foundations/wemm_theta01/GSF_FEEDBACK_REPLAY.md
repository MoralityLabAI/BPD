# Replay the GSF-10 state-matched feedback test

Start from the [registered protocol](GSF_FEEDBACK_PROTOCOL.md), [original native parity and checkpoint receipt](https://github.com/MoralityLabAI/LoopedTransformers/tree/7cc0c62c9db0c98f901457ce26954da00569aa8a/research_gym/lf_dflash01), and [WeMM Windows runtime](REPLAY_WINDOWS.md). Use the local GSF-10 `target.pt` and [exact target source](https://github.com/MoralityLabAI/HybridTRMLDT/blob/6a50a934857bab41257acaf5741c09b97fc5f4d2/research_gym/benchmarks/floodgates_gym/gym.py). The runner verifies both files and the loaded model state. Keep the model and raw full-head capture outside Git.

From the BPD checkout root, set `$run` to an existing new scratch directory and define `$gsfSource`, `$gsfCheckpoint`, `$thetaSource`, `$thetaCheckpoint`, and `$prior` using the verified source, model and [original NAN-THETA-01 CPU environment](NAN_THETA01_REPLAY_WINDOWS.md).

    $runtime = 'D:\models\wemm-theta01-runtime'
    $family = 'research/bpd_foundations/wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01'
    $wemm = Join-Path $run 'wemm'
    $qwen = Join-Path $run 'qwen-cpu'
    $prompts = Join-Path $run 'prompts.json'
    $out = Join-Path $run 'feedback'
    python -B -m "$module.prepare_gsf_feedback" prompts $prompts
    python -B "$family/smoke_wemm_windows.py" "$runtime/build-cuda/bin/wemm-native-embed.exe" 'D:\models\WeMM-Embedding-Omni-35B-A3B-GGUF' "$runtime/cuda-12.9/bin" $wemm --gpu-layers 14 --working-set-gib 6 --thermal-stop-c 83 --deadline-seconds 510 --cases-json $prompts

After the WeMM process exits, generate Qwen metadata vectors and run the CPU feedback and audit steps. Use the [pinned EvalMath preflight](https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py) as `$evalmath`; its SHA-256 is `9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602`. Keep the original 16-row ridge cache from [NAN-THETA-01](NAN_THETA01_REPLAY_WINDOWS.md).

    $env:HF_HUB_OFFLINE = '1'
    $env:CUDA_VISIBLE_DEVICES = ''
    $env:PYTHONPATH = "$prior/qwen-runtime;$prior/nanbeige-runtime;$thetaSource/src"
    python -B -m "$module.prepare_gsf_feedback" qwen "$runtime/qwen8-verified" $qwen
    python -B -m "$module.run_gsf_feedback" --source $gsfSource --checkpoint $gsfCheckpoint --theta-source $thetaSource --theta-checkpoint $thetaCheckpoint --wemm $wemm --wemm-fit "$runtime/nan-theta01-lape-wemm-v1" --qwen $qwen --out $out
    python -B -m "$module.audit_gsf_feedback" $out (Join-Path $run 'audit.json')
    python -B $evalmath --pilot "$out/preflight_input.json" --strict --report --out (Join-Path $run 'preflight.json')
    python -B -m unittest discover -s $family -v

The run records the complete synthetic source roster and every scored arm. The audit recomputes primary and sham effects from the original 11-token head and independently measures the delivered state chord, radius, and exact equality of unaffected logits. The strict preflight may exit 2 for the development design, which designates no sealed confirmation roster.
