# Replay the GSF-10 shared-component feedback pilot

Start with the [registered component comparison](GSF_COMPONENT_PROTOCOL.md) and a successful [GSF-10 metadata replay](GSF_FEEDBACK_REPLAY.md). Use the same source, checkpoint, Qwen metadata vectors, two WeMM vectors, pinned Theta-200M and ridge fit. The BPD component runner reads the verified `config.py` and `components.py` Git blobs from BPD commit `6571a749e2b812a90d05908f33e35f8b63acbfae`; include that commit in the local checkout. The SHA-locked CPU target is the original full 11-token GSF-10 model.

From the BPD checkout root, configure the same original CPU dependency overlay and the variables in the prior replay. Here `$priorRun` contains the earlier GSF `wemm` and `qwen-cpu` folders, and `$run` is a new output directory. The previous result's committed JSON supplies the older prefixes for the independent audit. The completed raw NPZ stays outside Git.

    $runtime = 'D:\models\wemm-theta01-runtime'
    $family = 'research/bpd_foundations/wemm_theta01'
    $module = 'research.bpd_foundations.wemm_theta01'
    $env:PYTHONPATH = "$prior/qwen-runtime;$prior/nanbeige-runtime;$thetaSource/src"
    $env:CUDA_VISIBLE_DEVICES = ''
    $env:HF_HUB_OFFLINE = '1'
    python -B -m "$module.run_gsf_components" --source $gsfSource --checkpoint $gsfCheckpoint --theta-source $thetaSource --theta-checkpoint $thetaCheckpoint --wemm "$priorRun/wemm" --wemm-fit "$runtime/nan-theta01-lape-wemm-v1" --qwen "$priorRun/qwen-cpu" --out $run
    python -B -m "$module.audit_gsf_components" $run (Join-Path $run 'audit.json')
    python -B $evalmath --pilot "$run/preflight_input.json" --strict --report --out (Join-Path $run 'strict.json')
    python -B -m unittest discover -s $family -v

The independent audit uses the raw complete-head logits, physical site displacement, realized weight writes and component basis. It recomputes the prefix-level effects and shams and verifies the dense equivalent of the BPD writes against the native-path parity receipt. The strict EvalMath script is the same `814bc8f4bdac895f13c2811a204ba711503b8516` Git blob used in the previous replay.
