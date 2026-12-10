# GPU04 execution

See the [Dory RTX 5080 results](results/DORY_RTX5080_20261210/RESULTS.md), [raw archive manifest](results/DORY_RTX5080_20261210/ARCHIVE_MANIFEST.json) and [reproduction instructions](REPRODUCE_DORY.md).

Read AGENTS.md, PROTOCOL.md and the pinned EvalMath mechanistic-resolution skill. GPU03 stays separate. Run from a full BPD checkout.

```powershell
python -B -m unittest research.bpd_foundations.rlt_gpu04.test_experiment -v
python -B -m research.bpd_foundations.rlt_gpu04.gym --device cpu --smoke --out runs/gpu04-cpu-smoke
python -B -m research.bpd_foundations.rlt_gpu04.audit runs/gpu04-cpu-smoke
$deadline = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 2700
vramorama run --vram 3G --owner DORY-RLT-GPU-04 --wait 45 --enforce-vram 0 -- python -B -u -m research.bpd_foundations.rlt_gpu04.supervise runs/gpu04 --deadline-epoch $deadline
```

The inherited GPU watchdog is RTX 5080-specific. Do not change its limits to fit another machine without a separate resource contract. On interruption audit completed roots using --partial, then resume into a new output path with --resume-from runs/gpu04/development and the original deadline. Preserve earlier logs and any failures. The supervisor runs smoke, audit, development, audit and replay if measured duration fits. Compare raw hashes and non-timing metadata, then run the pinned EvalMath preflight:

```powershell
python -B /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/gpu04/development/pilot.json --report --strict --out runs/gpu04/preflight-report.json
```

No scientific run is implied by this preparation. Hosted workflow exercises source contracts, excluded CPU smoke and independent NumPy audit. Actual CUDA, local lease, and all registered development roots require owner execution.
