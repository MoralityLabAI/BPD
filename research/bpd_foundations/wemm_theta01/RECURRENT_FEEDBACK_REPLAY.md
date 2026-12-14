# Replay the recurrent revision feedback pilot

Use a LoopedTransformers checkout containing the [four archived LRM-REV-02 model roots](https://github.com/MoralityLabAI/LoopedTransformers/tree/f932520ef9d88ef0fd5b3334e37a3fcd97bddd6e/mechinterp/revision_memory_gym). The runner reads the published summary and source by Git object, so Windows checkout line endings do not alter the provenance check. Binary archives and checkpoints must match their original SHA-256 receipts. Use fresh output paths. The source data are public synthetic engineering episodes.

Run from the BPD checkout root. Set `$run` to an existing workspace scratch directory. Use the [WeMM Windows runtime](REPLAY_WINDOWS.md), the verified [Qwen snapshot and CUDA runtime](THETA_REPLAY_WINDOWS.md) and the older CPU environment from the [NAN-THETA-01 replay](NAN_THETA01_REPLAY_WINDOWS.md).

    $runtime = 'D:\models\wemm-theta01-runtime'
    $family = 'research/bpd_foundations/wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01'
    $wemm = Join-Path $run 'wemm-6gib'
    $qwen = Join-Path $run 'qwen'
    $out = Join-Path $run 'feedback'
    $prompts = Join-Path $run 'prompts.json'
    python -B -m "$module.prepare_recurrent_feedback" prompts $prompts
    python -B "$family/smoke_wemm_windows.py" "$runtime/build-cuda/bin/wemm-native-embed.exe" 'D:\models\WeMM-Embedding-Omni-35B-A3B-GGUF' "$runtime/cuda-12.9/bin" $wemm --gpu-layers 14 --working-set-gib 6 --thermal-stop-c 83 --deadline-seconds 420 --cases-json $prompts

After the WeMM process finishes, use the original Windows CPU overlay for Qwen and Theta. The CPU Qwen worker verifies the complete BF16 checkpoint and requires a cosine of at least 0.995 against one archived native CUDA LAPE row for calibration. `$thetaCheckpoint` is the local 200M checkpoint, `$thetaSource` is its pinned upstream source checkout, `$looped` is the LoopedTransformers checkout, and `$prior` is the original NAN-THETA-01 scratch directory. `$evalmath` is the published script at [the pinned EvalMath commit](https://github.com/MoralityLabAI/EvalMath/blob/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power/scripts/preflight.py).

    $env:CUDA_VISIBLE_DEVICES = ''
    $env:HF_HUB_OFFLINE = '1'
    $env:PYTHONPATH = "$prior/qwen-runtime;$prior/nanbeige-runtime;$thetaSource/src"
    python -B -m "$module.prepare_recurrent_feedback" qwen "$runtime/qwen8-verified" $qwen --cpu
    python -B -m "$module.run_recurrent_feedback" --looped-repo $looped --theta-checkpoint $thetaCheckpoint --theta-source $thetaSource --wemm $wemm --wemm-fit "$runtime/nan-theta01-lape-wemm-v1" --qwen $qwen --out $out
    python -B -m "$module.audit_recurrent_feedback" $out (Join-Path $run 'audit.json')
    python -B $evalmath --pilot "$out/preflight_input.json" --strict --report --out (Join-Path $run 'preflight.json')
    python -B -m unittest discover -s $family -v

The fit cache comes from the prior [WeMM NAN-THETA-01 run](NAN_THETA01_REPLAY_WINDOWS.md). Reuse all 16 selected fit rows. The input hashes in the result distinguish the original cache from a numerical replay. The strict planner can exit 2 for this exposed four-root run. Preserve the returned verdict even when the recurrent engineering and raw-output audit pass.
