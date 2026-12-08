# Replay and inspect the Dory receipts

Use the full BPD checkout on `research/bpd-rlt-dory-gpu01`. The original source and registration are reachable from the user-pinned commit `cfd1bfdce1e5a4e546becee4cad9db5836f29fff`. `ARCHIVE_MANIFEST.json` records the later execution commits and all raw SHA-256 values. Extract `DORY-RLT-GPU-01-evidence.zip` and verify the archive and its entries against the manifest. The repository carries the sanitized text and JSON receipts from the archive. The archive carries the original logs and each complete root NPZ, including all logits, L path states, loss traces, and restart outcomes.

The host used Windows, Python 3.12, Torch `2.11.0+cu128`, driver `577.05`, one CPU thread, FP32 with TF32 disabled, and mathematical SDPA. The host-side supervisor requires `psutil`, `nvidia-smi` and VRAMorama. The run used locally available libraries and fresh generated unary-algebra examples. No checkpoints or confirmation data were fetched. The two early source commits contain the exact original training functions, and `resume-source-comparison.log` verifies the execution amendment did not change them.

From the root of BPD, set `$evidence` to the extracted archive directory and `$evalmath` to the exact EvalMath checkout at `814bc8f4bdac895f13c2811a204ba711503b8516`.

```powershell
python -B -m unittest research.bpd_foundations.rlt_gpu01.test_gym -v
python -B -m research.bpd_foundations.rlt_gpu01.audit "$evidence/leased-primary/cuda-smoke"
python -B -m research.bpd_foundations.rlt_gpu01.audit "$evidence/leased-primary/development" --partial
python -B -m research.bpd_foundations.rlt_gpu01.summarize partial "$evidence/leased-primary/development" --out "$evidence/analysis-partial/summary-recomputed.json"
python -B "$evalmath/skills/evalmath-mechinterp-power/scripts/preflight.py" --pilot "$evidence/analysis-partial/pilot-matched.json" --report --strict
```

For a completed twelve-root run, use `audit` without `--partial`. The `summarize primary` command requires its normal `receipt.json` and `pilot.json`. If a complete replay exists, `--replay` compares exact raw SHA-256, fit and teacher hashes, and all root metadata after removing timing fields. Use `summarize prime` to independently audit optimizer-comparison receipts when present. The independent checks recompute labels, scores, and L geometry. The H and native head parity certificates come from equality checks inside the intervention runner.

```powershell
python -B -m research.bpd_foundations.rlt_gpu01.summarize primary "$evidence/leased-continuation/development" --replay "$evidence/leased-continuation/replay" --out "$evidence/analysis-final/summary-recomputed.json"
python -B "$evalmath/skills/evalmath-mechinterp-power/scripts/preflight.py" --pilot "$evidence/analysis-final/pilot-matched.json" --report --strict
```

The original unamended lease starts from commit `b55f32017ba17595322bcee99edae28b02a400ad`. The cooldown resume uses `c9859459c71bdff9fb704645ebb7e84c611310b9` or later. A new locally authorized lease would use the supervisor commands below. The original deadline is recorded in the evidence archive. Resumed runs must carry forward the validated existing prefix and use the same deadline as that original run.

```powershell
vramorama run --vram 3G --owner DORY-RLT-GPU-01 --wait $admissionWindow --enforce-vram 0 -- python -B -u -m research.bpd_foundations.rlt_gpu01.supervise $newOutput --deadline-epoch $deadline
vramorama run --vram 3G --owner DORY-RLT-GPU-01 --wait $admissionWindow --enforce-vram 0 -- python -B -u -m research.bpd_foundations.rlt_gpu01.supervise $newOutput --deadline-epoch $deadline --resume-from "$evidence/leased-primary/development"
```

The native Prime optimizer comparison has a separate preregistration. Its CPU reference parity check uses the untouched source at Prime RL v0.12.0 commit `0c846e03b025a65b3c9a62a439f547a48ecc938a`. Pass `--prime-checkout $prime` to the leased supervisor only after the primary engineering gates and within the same deadline.

```powershell
python -B -m research.bpd_foundations.rlt_gpu01.prime_comparison --mode cpu-parity --checkout $prime
python -B -m research.bpd_foundations.rlt_gpu01.summarize prime "$evidence/leased-prime/prime-development" --out "$evidence/analysis-final/prime-audit-recomputed.json"
```
