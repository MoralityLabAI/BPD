# Replay clean-head feedback on matched GSF-10 lesions

Set `$gsfSource`, `$gsfCheckpoint`, `$thetaSource`, `$thetaCheckpoint`, `$prior`, `$priorRun` and `$evalmath` from the [paired-head localization replay](GSF_LOCALIZATION_REPLAY.md). Use the source SHA-locked CPU environment and the verified Qwen and WeMM context caches. Set `$trained` and `$run` to fresh output directories. The included earlier metrics supply excluded task prefixes. Both local checkpoint pools and the per-case native logits stay outside Git.

    $runtime = 'D:\models\wemm-theta01-runtime'
    $family = 'research/bpd_foundations/wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01'
    $env:CUDA_VISIBLE_DEVICES = ''
    $env:HF_HUB_OFFLINE = '1'
    python -B -m "$module.prepare_gsf_clean_feedback" --source $gsfSource --checkpoint $gsfCheckpoint --out $trained
    $env:PYTHONPATH = "$prior/qwen-runtime;$prior/nanbeige-runtime;$thetaSource/src"
    python -B -m "$module.run_gsf_clean_feedback" --source $gsfSource --checkpoint $gsfCheckpoint --trained $trained --theta-source $thetaSource --theta-checkpoint $thetaCheckpoint --wemm "$priorRun/wemm" --wemm-fit "$runtime/nan-theta01-lape-wemm-v1" --qwen "$priorRun/qwen-cpu" --out $run
    python -B -m "$module.audit_gsf_clean_feedback" $run $trained "$run/audit.json"
    python -B -m "$module.check_gsf_clean_gradient" --source $gsfSource --checkpoint $gsfCheckpoint --trained $trained --output "$run/native-gradient-check.json"
    python -B $evalmath --pilot "$run/preflight_input.json" --strict --report --out "$run/strict.json"
    python -B -m unittest discover -s $family -v

The audit checks fixed component masks, the exact within-period teacher shuffles, development KL, root-paired behavioral effects, realized state and weight doses, and output equality at untouched sites. Retrain with the same prepare command in a new directory to check the state, file and roster hashes in the training replay. The strict result still requires a separately designated sealed confirmation cohort and a sufficiently calibrated independent sham bound.
