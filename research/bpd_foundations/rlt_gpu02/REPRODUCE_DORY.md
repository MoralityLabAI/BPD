# Verify the GPU-02 evidence

Use the full BPD checkout. `ARCHIVE_MANIFEST.json` in the dated results directory records the original verified commit, the execution commits and SHA-256 for each archived file. The raw archive stores the original local logs, held and fit logits, pre- and post-edit L states, loss trajectories, per-restart logits and losses, selected indices and root records. The repository contains shareable receipts and summary statistics. Verify the archive SHA and its entries before using the raw files.

The CUDA run uses an admitted 3 GiB VRAMorama lease, a 2 GiB allocator cap, FP32, mathematical SDPA, deterministic algorithms, TF32 disabled, and one CPU thread. The runtime records Torch, CUDA, NumPy, Python, GPU model and driver. The inherited watchdog keeps the 82 °C hard stop. Cooldown to 71 °C runs before each root and each privileged development solver. A root that completed before a stop can be resumed only with its exact source, environment and raw hash verified.

From the root of BPD, point `$evidence` to the extracted transfer archive and `$evalmath` to the EvalMath checkout at `814bc8f4bdac895f13c2811a204ba711503b8516`. Set `$run` to the completed leased directory shown in the manifest.

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m unittest research.bpd_foundations.rlt_gpu01.test_gym research.bpd_foundations.rlt_gpu02.test_experiment -v
python -B -m research.bpd_foundations.rlt_gpu02.audit "$evidence/cpu-smoke"
python -B -m research.bpd_foundations.rlt_gpu02.audit "$run/cuda-smoke"
python -B -m research.bpd_foundations.rlt_gpu02.summarize "$run/development" --replay "$run/replay" --out "$evidence/summary-recomputed.json"
python -B "$evalmath/skills/evalmath-mechinterp-power/scripts/preflight.py" --pilot "$run/development/pilot.json" --report --strict
```

The independent audit uses held logits and task labels to verify exact native argmax outcomes, weakest margins, all resets, per-token cumulative chord and restart selection. H and full-head equality come from the runner. The summary bootstraps independent model/symbol roots and treats observations within each root as dependent. The `--replay` comparison checks raw SHA-256, teacher and fit hashes, and non-timing root metadata.

The user authorized the duration override for this execution. The supervisor still verifies the live lease, thermals, CUDA capacity, process memory and output limits. On a new separately authorized run, use a fresh target directory and real lease. A completed prefix can be carried forward by adding `--resume-from $completedPrefix`. Inspect interrupted evidence with `audit --partial`.

```powershell
vramorama run --vram 3G --owner DORY-RLT-GPU-02 --wait 120 --enforce-vram 0 -- python -B -u -m research.bpd_foundations.rlt_gpu02.supervise $newOutput --no-deadline
```
