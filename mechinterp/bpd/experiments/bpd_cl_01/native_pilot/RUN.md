# Native operator commands

The December 5 local pre-fit registration has SHA-256 `11e7c48595474922bd477f74dc7538c937ac073c8569691f348e1541f3457a1b`. It binds the unchanged PR reference, source hashes, assignments, actual checkpoint, snapshot, tokenizer and implementation. There are 288 distinct latent worlds. All eight target integers have single-token realizations. Four CPU contracts passed. The EvalMath input uses only an earlier 92-root integer development receipt. It classifies this comparison as pilot-only. [Registration](evidence/registration.json) · [Resolution](evidence/resolution.json)

Use the local native CUDA Python environment with PyTorch 2.11.0+cu128 and Transformers 5.24.0. The module prefix is `mechinterp.bpd.experiments.bpd_cl_01.native_pilot`. Start in the experiment workspace containing the isolated PR checkout under `outputs/BPD-CL-01`, the pinned LoopedTransformers checkout and the previously verified native text snapshot under `work/bpd-site17/snapshot`. Add the GPU dependency overlay and those two checkouts to PYTHONPATH in that order.

```powershell
$workspace = (Get-Location).Path
$env:PYTHONPATH = "$workspace\work\gpu-research-packages;$workspace\outputs\BPD-CL-01;$workspace\outputs\LoopedTransformers"
$env:PYTHONUTF8 = "1"
$env:HF_HUB_OFFLINE = "1"
$env:CUBLAS_WORKSPACE_CONFIG = ":4096:8"
$module = "mechinterp.bpd.experiments.bpd_cl_01.native_pilot"
$native = @("--workspace", ".", "--work", "work/bpd-cl01-native", "--weights", $env:INKY_SHARD, "--tokenizer", $env:INKY_TOKENIZER)
python -m "$module.test_pilot"
python -m "$module.registration" @native
python -u -m "$module.run" @native
python -m "$module.export" --work work/bpd-cl01-native --out outputs/BPD-CL-01/mechinterp/bpd/experiments/bpd_cl_01/native_pilot/evidence
```

Set `INKY_SHARD` and `INKY_TOKENIZER` to the original shard and tokenizer paths on this machine. The two SHA-256 checks must pass. Run the native comparisons in an exclusive GPU slot. Use `--part fit`, `--part train --seed 151`, `--part train --seed 163`, `--part train --seed 167`, `--part tune` and `--part pilot` for separate invocations in that order. Native optimizer state, Adam moments, adversarial momentum and RNG states are saved on each completed update. The pilot locks all three fitted choices before its first capture.
