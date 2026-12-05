# Native Stage 1 paused after one update

The operator stopped Inky Mini on December 5, 2026 at 06:41:44 Taipei for travel. The run completed its 256 fit and 128 tuning renderings, captured all six registered visits, and persisted seed 151's first native update. Seeds 163 and 167 have zero updates. The 96-world pilot has no captured states, fitted selections, pilot lock or scores. The registered gain against SVD and full affine remains unmeasured. [CPU checkpoint audit](checkpoint.json) · [Preregistered protocol](../PROTOCOL.md)

| Verified artifact in operator storage | SHA-256 |
|---|---|
| Pre-fit registration | `11e7c48595474922bd477f74dc7538c937ac073c8569691f348e1541f3457a1b` |
| Fit states, BF16 | `4f4a8dd991e8a9f165cd9d2605c91eaab3f406ba106f86a292cb182341da4edf` |
| Tuning states, BF16 | `98aff6a21e89a4c4b87f1eb5abfd4737ee633a224820a35e8779162d0afa51c8` |
| Seed 151 initial SVD, BPD and reconstruction factors | `aec1c862bf910667791bc064db103e8c56fc738df169df2d356214a7993e4d2c` |
| Seed 151 optimizer restart, 2,080,661 bytes | `526065e81a627e79c544ac82498c88b43fdc29f5063d29d400c512705489d691` |

The first closed-loop update took 115.19 seconds. Its training loss was 42.12686. At the initial checkpoint the clean final vocabulary logits exactly matched the original model. The eight-update qualification block is still open. The CPU audit verified finite states and paired moments for 12 native Adam parameters, two reconstruction Adam parameters and the persistent PGD adversary. Each optimizer was at update one. The file also contains the CI network, wrapper state, reconstruction factors, per-trainer RNG, CUDA RNG and CPU RNG. [CPU audit implementation](../analysis/audit_pause.py)

## Resume when the operator releases the GPU

Run from the original workspace that contains `work/bpd-cl01-native` and the two checkouts. The complete native runner revalidates the registered code and capture hashes, restores seed 151 from its atomic save and begins its second update. It then fits seeds 163 and 167, freezes every arm on tuning data and scores the pilot. The hashes above identify the state at the travel stop.

```powershell
$ws = (Get-Location).Path
$py = Join-Path $env:USERPROFILE '.venvs/dg-rv2-torch/Scripts/python.exe'
$shard = 'D:/models/inkling-2-mini/model-00001-of-00001.safetensors'
$tok = Join-Path $env:USERPROFILE '.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/tokenizer.json'
$env:PYTHONPATH = "$ws\work\gpu-research-packages;$ws\outputs\BPD-CL-01;$ws\outputs\LoopedTransformers"
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONUTF8 = '1'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
& $py -u -m mechinterp.bpd.experiments.bpd_cl_01.native_pilot.run --workspace . --work work/bpd-cl01-native --weights $shard --tokenizer $tok
```

The CPU audit can be replayed against the original paused state with `python outputs/BPD-CL-01/mechinterp/bpd/experiments/bpd_cl_01/native_pilot/analysis/audit_pause.py work/bpd-cl01-native work/inky-cl01-pause-recheck.json`. Its report contains metadata and numeric diagnostics. The model weights, fitted tensors and optimizer state remain in local operator storage.
