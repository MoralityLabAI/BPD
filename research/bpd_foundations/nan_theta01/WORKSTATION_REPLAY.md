# NAN-THETA-01 workstation replay

The starting BPD commit is `cd0360aeddadb0d8aa137e98c16e119943b30fb6`. Use the registration in [PROTOCOL.md](PROTOCOL.md) for all scored work. The commands below replay source and instrumentation checks with synthetic prompts and random fixture weights or the pinned Nanbeige4.3 checkpoint. No benchmark roots are inputs to these commands.

## Model and runtime

Use `nanbeige43_lock.json` to provision only the listed files from [Nanbeige4.3-3B revision e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de). Download explicitly into a local directory outside Git. The native script verifies the pinned configuration, both Python source modules, tokenizer files and both weights before loading the full checkpoint. An interrupted transfer can be resumed against the same immutable revision. Verify the final SHA-256s before treating it as complete.

Use a local Python 3.12 environment with CPU PyTorch 2.15.0, Transformers 4.51.1, Tokenizers 0.21.4, Hugging Face Hub 0.36.2, SentencePiece 0.2.0, Protobuf 5.29.3 and psutil. Keep the Hugging Face module cache outside Git. Run from the BPD root with `$Snapshot` set to the pinned local model directory and `$Runs` set to an existing directory for new outputs.

```powershell
$env:HF_HUB_OFFLINE = '1'
$env:HF_HOME = Join-Path $Runs 'hf-cache'
python -m research.bpd_foundations.nan_theta01.native_parity --snapshot $Snapshot --fixture --out (Join-Path $Runs 'native43-fixture.json')
python -m research.bpd_foundations.nan_theta01.native_parity --snapshot $Snapshot --out (Join-Path $Runs 'native43-pretrained-cpu.json')
python research/bpd_foundations/nan_theta01/fixture.py
```

For the RTX 5080 BF16 run, select PyTorch `2.10.0+cu128` with the same Transformers and tokenizer packages. The supervisor requires an idle RTX 5080 with at least 12 GiB free, samples temperature and total device memory, and stops its own process at 83°C or on contention, telemetry loss, or a resource breach. It does not restart the worker. The CUDA allocation cap is 11 GiB, the host available-memory floor is 8 GiB, and the sampled process RSS cap is 14 GiB.

```powershell
python -m research.bpd_foundations.nan_theta01.cuda_guard --snapshot $Snapshot --fixture --out-dir (Join-Path $Runs 'gpu-fixture')
python -m research.bpd_foundations.nan_theta01.cuda_guard --snapshot $Snapshot --out-dir (Join-Path $Runs 'gpu-pretrained')
```

The no-cache eager PyTorch path calls the same 22 physical decoder modules twice. It applies the same final RMSNorm at both boundaries. The port replaces only the first normalized output, verifies that pass two receives that exact tensor, and checks the realized FP32 norm of the native-dtype prefix difference. It requires bit-identical final-position state at the write boundary. The identity comparison covers every token position and vocabulary entry in the returned logits. The bounded reader uses the verified safetensor header offsets to materialize one module at a time, then restores the original parameter slots. The CPU FP32 reference casts at materialization and the BF16 run uses the checkpoint tensor dtype. Both use the original rotary, attention, residual and output-head implementations. Each parity comparison is within a precision and backend.

The reduced upstream-code fixture exercises an actual prefix write and a separate cache-enabled call. In the pinned eager path, the attention module uses a physical layer index for cache updates in both recurrence passes, while the vLLM path has distinct logical cache indices. Keep `use_cache=False` for the PyTorch instrument and record any later cache backend validation separately. Cache-enabled fixture failure is retained in the receipt.

## Public Collatz completion smoke

`receipts/collatz-trace-development.json` freezes 32 public COL-02 trace source roots with canonical manifest SHA-256 `499f7e19a87603498ac6ba48927efbb6cc9abfb104be6548de7e1ced353d36fa`. Its first, cross-basin calibration case at `d=13` is the sole completion smoke root. Run the same recipient and visible task text against both checkpoints. Each gets four greedy no-cache generation forwards per native chat mode. Only an EOS-terminated answer consisting of the exact target letter is a correct completion. Retain unfinished outputs and token IDs as censored, including thinking text that did not close within the budget. This small and intentionally capped run checks the generation instrument. It provides no estimate across the 32 roots.

```powershell
$Trace = 'research/bpd_foundations/nan_theta01/receipts/collatz-trace-development.json'
python -m research.bpd_foundations.nan_theta01.cuda_guard --snapshot $Snapshot --collatz-smoke $Trace --out-dir (Join-Path $Runs 'collatz-43')
python -m research.bpd_foundations.nan_theta01.cuda_guard --snapshot $Snapshot42 --collatz-smoke $Trace --comparator --out-dir (Join-Path $Runs 'collatz-42')
```

Provision `$Snapshot42` explicitly from [Nanbeige4.2-3B revision 451ed48c3273ecef7ea8faaa43c31ce529763bb1](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/tree/451ed48c3273ecef7ea8faaa43c31ce529763bb1) using `nanbeige42_lock.json`. The configuration's default enables caching. The matched smoke disables caching for both models and makes the same generation calls through each model's own forward.

## Metadata and LAPE

For a metadata-only replay, obtain the first 65,536 bytes of each immutable Nanbeige shard via HTTP Range, or use the two complete local shards. The audit SHA-locks the headers and verifies their exact key sets, BF16 shapes, offsets and advertised file sizes. For the optional index match, obtain `preprocessing/lape_index.json` from [Theta-200M revision 0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5](https://huggingface.co/weightspacelabs/theta-200M/tree/0c0c5ffcf657ee1239c92edbdcfc9d912e87f8b5/preprocessing).

```powershell
python -m research.bpd_foundations.nan_theta01.audit_metadata --model-index (Join-Path $Snapshot 'model.safetensors.index.json') --shard-headers $Shard1 $Shard2 --lape-index $LapeIndex
```

The LAPE audit uses the exact canonical `name: {key}, shape: {shape}` string for each two-dimensional decoder matrix. A unique row binds metadata only. Decoder loading, embedding values, anchor identity, derivative parity and comparative geometry require subsequent measurement on fit-only tensor windows.

## Remaining gates

Freeze the available matched 4.2/4.3 development population and modes before scoring. Obtain full donor headroom before fit-only triadic routing or frozen Theta scoring. The older 4.2 streaming loader expects `loop_idx` at its native layer hook. The pinned 4.3 eager path loops over the same module sequence without exposing that keyword, so this port verifies the actual layer order and the tensor that crosses each norm boundary.

The registered unit is the independent source world within a task family. Neither parity prompt represents a development root. The primary improvement floor is +10 percentage points and the clean-corruption increase cap is +2 points, with matched delivered doses and Holm across the frozen primary family. Run the [pinned EvalMath skill](https://github.com/MoralityLabAI/EvalMath/tree/814bc8f4bdac895f13c2811a204ba711503b8516/skills/evalmath-mechinterp-power) with `--pilot pilot.json --strict --report` on observed independent development effects and matched shams before scaling. The sample-maximum 95/95 sham rule requires 59 independent development worlds per claimed calibration population. Preserve all sealed cohorts.
