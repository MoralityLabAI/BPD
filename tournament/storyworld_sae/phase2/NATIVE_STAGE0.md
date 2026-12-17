# LENS-CAT native stage 0: actual packed-expert derivative gate

TRN08 loaded one frozen native checkpoint with eager packed experts read
directly from disk. The loader at LoopedTransformers 4b9c9fb2 uses decoded
constant expert matrices, F.linear, routing weights and index_add_.
Those primitives suggest a differentiable path, subject to actual model
execution. Keeping the dequantized matrices on the full autograd tape
may exceed the 16 GB GPU. The new reference scopes non-reentrant
activation checkpointing to each expert invocation. It replays the
existing eager expert forward with its actual routing inputs; no
approximate derivative or inverse. All other native activations may
remain on the tape. Do not claim full CATLOOP segment memory scaling
from expert checkpointing.

native_stage0.py binds the immutable SLT04 shared LoRA adapter and the
actual site-17 dense query projection. Verifies SHA256 of the original
shard, dense staging snapshot and tokenizer from TRN08; records all
dense metadata, Python implementation hashes and exact checkout
identity. No BPD factor bank required for this derivative-only phase.
The dense staging config is not assumed to equal the official quantized
config. The model has three shared query invocations and 24 physical
expert layers. One tiny tokenization-checked engineering prompt, no
task outcome based target selection. No model weights downloaded.

Predeclared checks: zero-adapter logit parity, actual early/middle/late
invocation cotangents and leaf gradients, full-tape versus expert replay
relative L2 <=.025 for both, full-vocab max error <=1e-4, exact leading
token, measured recomputation. Record actual CUDA allocator peaks for
both paths. Measure central finite loss secants at factor-space radii
.005/.02/.08/.32, against delivered FP32 perturbations and actual
gradient dot products. Require at least one sign-correct resolved
secant with relative error <=.35, minimum signal 1e-4. These tolerances
are initial engineering choices, not proof of global differentiability
through discrete routing or BF16 casts. Report every radius, including
unresolved or contradictory measurements. Compute unrounded effective
dense LoRA delta norm ||AB-A0B0||_F from small Gram matrices, distinct
from rounded actual query writes or factor-space norms. One successful
prompt does not establish stability across routes, longer sequences or
semantic losses.

All probes restore original adapter bytes. No optimizer. A failed
full tape (including OOM) remains a blocked reference qualification;
do not promote a replay-only run to gradient parity. The worker writes
heartbeat receipts and preserves failure information. The TRN08
supervisor is unchanged. Its progress timeout is not a total wall-time
limit. Choose a fresh output dir and use one local model process.
No API calls, training, or NDIF.

## Reproduction (actual local GPU)

From BPD/tournament/storyworld_sae, put the BPD root on PYTHONPATH.
Use an exact sibling LoopedTransformers checkout at
4b9c9fb2d794bab095363721c57690a23fab3d10. Pass actual local paths
from the successful TRN08 run. Optional --package-dir is the existing
offline pinned Transformers environment directory.

    python -m phase2.trn08_supervisor --out RUN_DIR/supervisor.jsonl \
      --heartbeat RUN_DIR/worker/heartbeat.json --timeout 1200 -- \
      python -m phase2.native_stage0 --lt LT_CHECKOUT --shard PACKED_SHARD \
        --snapshot DENSE_SNAPSHOT --tokenizer TOKENIZER_JSON --out RUN_DIR/worker

Use shell-appropriate quoting/continuations on Windows. A successful
return means stage0_prompt_qualified only. It does not unlock native
retraining automatically. The independent semantic and retention
qualification stages in LENS_NATIVE_GYM.md still apply. If stage 0
fails, preserve the exact receipt, diagnose the actual failing
primitive or resource boundary and only then register a revised probe.
Do not run more native SFT or another synthetic efficacy sweep.

CI tests exercise the actual shared dense adapter, expert replay,
local gradient parity, factor rollback, effective-weight accounting,
and failure admission on a tiny recurrent CPU module. They do not
load pretrained weights. Full native stage0 execution remains local.


### Reference tape fallback

If the original device full tape is too large, preserve that run's OOM
receipt and use a new output directory with `--reference-cpu-tape-mib
3072` (or another prospectively bounded value, maximum 4096). The
reference uses saved-tensor hooks to copy actual saved CUDA tensors
to CPU without changing values or precision. An explicit cumulative
payload cap refuses further copies; host available RAM must exceed
the cap plus 8 GiB before loading. This is still a full-tape autograd
reference, now offloaded, rather than recomputation. Record actual
host RSS, CUDA peaks, cumulative copied bytes and unpack calls; do not
compare its wall time to an on-device full tape without disclosure.
The CPU test checks exact gradient parity and cap failure cleanup.
If both references are blocked, no native qualification is claimed.

## Verified CI contract receipt

[Run 47650391354](https://github.com/MoralityLabAI/BPD/actions/runs/47650391354) passed five CPU contracts: tied replay and finite secants, capped host tape, low-rank weight accounting, wrong invocation roster rejection, and rollback on failed forward. All four implementation workflows passed at 2fa4d082. Three earlier CI attempts failed at sibling package imports; the runner now verifies the pinned sibling checkout and imports its exact files under an isolated namespace. NumPy dependency is explicit. See NATIVE_STAGE0_RESULTS.json for the receipt. The tests do not measure native Inkling gradients, GPU resource use, or training efficacy.
