# Replay paired-head BPD lesion localization

Use the [registered experiment](GSF_LOCALIZATION_PROTOCOL.md), original GSF-10 source and archived checkpoint, and verified CPU Theta and metadata caches from the [matched-state replay](GSF_FEEDBACK_REPLAY.md). Set `$gsfSource`, `$gsfCheckpoint`, `$thetaSource`, `$thetaCheckpoint`, `$prior`, `$priorRun`, and `$evalmath` as in the earlier replays. The less recent metrics in this bundle supply the prefix rosters to exclude. Set both `$trained` and `$run` to fresh output directories. All new model checkpoints and program raw readout files stay outside Git.

    $runtime = 'D:\models\wemm-theta01-runtime'
    $family = 'research/bpd_foundations/wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01'
    $env:CUDA_VISIBLE_DEVICES = ''
    $env:HF_HUB_OFFLINE = '1'
    python -B -m "$module.prepare_gsf_localization" --source $gsfSource --checkpoint $gsfCheckpoint --out $trained
    $env:PYTHONPATH = "$prior/qwen-runtime;$prior/nanbeige-runtime;$thetaSource/src"
    python -B -m "$module.run_gsf_localization" --source $gsfSource --checkpoint $gsfCheckpoint --trained $trained --theta-source $thetaSource --theta-checkpoint $thetaCheckpoint --wemm "$priorRun/wemm" --wemm-fit "$runtime/nan-theta01-lape-wemm-v1" --qwen "$priorRun/qwen-cpu" --out $run
    python -B -m "$module.audit_gsf_localization" $run $trained "$run/audit.json"
    python -B $evalmath --pilot "$run/preflight_input.json" --strict --report --out "$run/strict.json"
    python -B -m unittest discover -s $family -v

The replay asserts fixed ranks, prefix disjointness, verified checkpoint SHA-256 and exact disturbance supports. The audit independently scores preflight effects from native full-head logits, checks the two physical dose contracts and BPD spans, and recomputes inverse coverage from the verified frozen weight tensors. Eight model roots support a development observation. The strict EvalMath command can exit 2 because the matched-sham bound needs more independent roots and the protocol designates no sealed confirmation readout.
