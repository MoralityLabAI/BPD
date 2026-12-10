# Verify the GPU-04 evidence

Use the full BPD checkout at `55dd5c24105d7bac3114025f3688521693b54efe` (or the subsequent handoff commit, which leaves all hashed execution Python files untouched so `source_sha256` remains `6e64358a0acc5d57344175646c6f7937872e332d648a9d1fdbc6fd6009968559`).

`results/DORY_RTX5080_20261210/ARCHIVE_MANIFEST.json` records the SHA-256 and byte length of `DORY-RLT-GPU-04-evidence.zip` (stored in approved local storage outside Git) and of all 116 archived entries, including raw NPZ tensors (`raw-*.npz`), original logs, receipts, telemetry, and EvalMath outputs. Verify the archive SHA-256 and per-entry hashes before using extracted raw files.

## Verification commands

Point `$evidence` to the extracted `DORY-RLT-GPU-04-evidence.zip` directory and `$evalmath` to the EvalMath checkout pinned at `814bc8f4bdac895f13c2811a204ba711503b8516`. From the root of BPD:

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONUTF8='1'

python -B -m unittest research.bpd_foundations.rlt_gpu01.test_gym research.bpd_foundations.rlt_gpu02.test_experiment research.bpd_foundations.rlt_gpu04.test_experiment -v
python -B -m research.bpd_foundations.rlt_gpu04.audit "$evidence/cpu-smoke"
python -B -m research.bpd_foundations.rlt_gpu04.replay "$evidence/cpu-smoke" "$evidence/cpu-replay"
python -B -m research.bpd_foundations.rlt_gpu04.audit "$evidence/leased-attempt2/cuda-smoke"
python -B -m research.bpd_foundations.rlt_gpu04.audit "$evidence/leased-attempt4/cuda-smoke"
python -B -m research.bpd_foundations.rlt_gpu04.replay "$evidence/leased-attempt2/cuda-smoke" "$evidence/leased-attempt4/cuda-smoke"
python -B -m research.bpd_foundations.rlt_gpu04.audit "$evidence/leased-attempt2/development" --partial
python -B "$evalmath/skills/evalmath-mechinterp-power/scripts/preflight.py" --pilot "$evidence/leased-attempt4/development/pilot.json" --report --strict
```

### Independent 12-root development audit (noting upstream `audit.py` CLI bug)

On full non-smoke runs (`not smoke and not partial`), `research/bpd_foundations/rlt_gpu04/audit.py` at `55dd5c24105d7bac3114025f3688521693b54efe` evaluates `advancement` to a `numpy.bool_` (`np.False_`), causing `json.dumps()` in `__main__` to raise `TypeError: Object of type bool is not JSON serializable` after every assertion has already passed. To invoke the exact unpatched `audit()` function on the 12-root development directory and print JSON:

```powershell
python -B -c "import json, pathlib; from research.bpd_foundations.rlt_gpu04.audit import audit; r = audit(pathlib.Path(r'$evidence/leased-attempt4/development')); r['advancement'] = bool(r['advancement']); print(json.dumps(r, indent=2))"
```

## Runtime contract for a fresh leased CUDA replay

The RTX 5080 execution used a real 3 GiB VRAMorama lease, 2 GiB PyTorch allocator fraction, 4 GiB host working-set ceiling, 2 GiB output ceiling, 71 °C root-boundary cooldown, 82 °C hard stop, FP32, math SDPA, deterministic algorithms, TF32 disabled, and 1 CPU thread (Torch `2.11.0+cu128`, CUDA `12.8`, driver `577.05`, Python `3.12.10`, NumPy `2.5.3`). Full 12-root CUDA development replay was not completed within the original 45-minute deadline (`1796862170`) due to an active unrelated WSL workload; running a fresh replay requires a separate authorized lease and deadline.
