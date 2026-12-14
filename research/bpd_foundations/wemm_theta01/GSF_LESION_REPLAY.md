# Replay the reversible shared-component lesion

The test reuses the verified GSF-10 source, the archived trained checkpoint, frozen Theta-200M and the cached Qwen and WeMM vectors from the [matched-state pilot](GSF_FEEDBACK_REPLAY.md). Use that page to set `$gsfSource`, `$gsfCheckpoint`, `$thetaSource`, `$thetaCheckpoint`, `$prior`, `$priorRun` and `$evalmath`. Set `$trained` and `$run` to fresh output directories. The tracked GSF pilot metrics are used to exclude the earlier prefix rosters. The [component protocol](GSF_COMPONENT_REPLAY.md) gives the verified BPD source and ridge cache.

    $runtime = 'D:\models\wemm-theta01-runtime'
    $family = 'research/bpd_foundations/wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01'
    $env:CUDA_VISIBLE_DEVICES = ''
    $env:HF_HUB_OFFLINE = '1'
    python -B -m "$module.prepare_gsf_lesion" --source $gsfSource --checkpoint $gsfCheckpoint --out $trained
    $env:PYTHONPATH = "$prior/qwen-runtime;$prior/nanbeige-runtime;$thetaSource/src"
    python -B -m "$module.run_gsf_lesion" --source $gsfSource --checkpoint $gsfCheckpoint --trained $trained --theta-source $thetaSource --theta-checkpoint $thetaCheckpoint --wemm "$priorRun/wemm" --wemm-fit "$runtime/nan-theta01-lape-wemm-v1" --qwen "$priorRun/qwen-cpu" --out $run
    python -B -m "$module.audit_gsf_lesion" $run "$run/audit-with-inverse.json" --trained $trained --checkpoint $gsfCheckpoint
    python -B $evalmath --pilot "$run/preflight_input.json" --strict --report --out "$run/strict.json"
    python -B -m unittest discover -s $family -v

The audit checks all three local readout archives and recomputes the checkpoint-level paired effects and matched shams. The optional inverse geometry uses the verified clean checkpoints to calculate the true inverse weight direction after the development run. It is an explanatory diagnostic. The two new training runs can be regenerated under the same CPU runtime into a second directory and checked against the published checkpoint, tensor and roster hashes. Keep all checkpoint binaries and per-case full-head arrays outside Git. The expected EvalMath strict exit is 2. [Training replay receipt](gsf_lesion_training_replay.json)
