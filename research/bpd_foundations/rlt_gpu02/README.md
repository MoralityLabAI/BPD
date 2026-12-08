# GPU02 execution and preparation status

See the [Dory RTX 5080 results](results/DORY_RTX5080_20261208/RESULTS.md), [raw archive manifest](results/DORY_RTX5080_20261208/ARCHIVE_MANIFEST.json) and [reproduction instructions](REPRODUCE_DORY.md).

Historical preparation record. Parent GPU01 final head fe14f34d0368bf70c426988815fdc94fc714e0d7. Protocol frozen at afa66962bb92b64b39b98549d8258d85bfc66ade. Source 2ee7b79d018e1cb83fac80d61679cf14cac6eee6. This gym separates the objective from write scheduling via a 2x2 design. The primary is margin-repeat versus CE-repeat. One-shot comparisons and privileged headroom are secondary.

## Local engineering receipt
CPU Torch 2.10.0+cpu, NumPy 2.3.5, one thread. The new experiment/audit/test Git blobs were independently computed locally and match the remote. 3/3 new unit tests passed; direct CPU engineering run (excluded seed 1261899, 8 teacher steps, 2 lens updates, 1 privileged restart) and replay passed. Independent audit reconciled 35,840 held endpoints each, all four learned train scores, saved restart losses, selected logits and path geometry. Max path error 1.430511474609375e-6, max independent restart loss error 2.384185791015625e-7. Both objectives' CPU-to-CPU parity was exact; CUDA parity remains untested. Raw SHA-256 aa14c714d9e59ff888cbf6ac3ac86215b3f73181ac14494ea2dac0d73ce77cf4 identical on replay, all root metadata excluding timings identical. The smoke was invoked directly through experiment.run and audit, not through the new leased CLI. Git DNS blocked full checkout; the prior CPU source bridge was used, with the parent teacher modified to expose its history as in the final parent source. The full-checkout integration, new CLI, supervisor, CUDA, hosted checks, full development and preflight are never-run here. No inference on scientific improvement from smoke.

## Dory commands
From full checkout with local Torch CUDA, NumPy, psutil, VRAMorama, nvidia-smi. Read protocol, check GPU and other jobs, use same absolute 45-minute deadline for admission, run and replay. The supervisor inherits live ledger admission and thermal/resource checks from GPU01, and the gym checks source digest plus runtime environment on resume. Do not supply a fabricated lease ID.

```powershell
python -B -m unittest research.bpd_foundations.rlt_gpu01.test_gym research.bpd_foundations.rlt_gpu02.test_experiment -v
python -B -m research.bpd_foundations.rlt_gpu02.gym --device cpu --smoke --out runs/gpu02-cpu-smoke
python -B -m research.bpd_foundations.rlt_gpu02.audit runs/gpu02-cpu-smoke
$deadline = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 2700
vramorama run --vram 3G --owner DORY-RLT-GPU-02 --wait 45 --enforce-vram 0 -- python -B -u -m research.bpd_foundations.rlt_gpu02.supervise runs/gpu02 --deadline-epoch $deadline
```

The supervisor runs CUDA smoke, audit, development, audit, and replay if measured duration fits remaining time. On thermal stop, independently audit the completed prefix with `--partial` and resume with a fresh output directory and the original deadline, adding `--resume-from runs/gpu02/development` to the same supervisor command. Preserve earlier logs. If the source digest or environment differs, stop rather than combine different numerical recipes.

For the completed Dory run, the user authorized `--no-deadline` in place of `--deadline-epoch`. See the [thermal and duration amendment](AMENDMENT_THERMAL_BOUNDARIES.md).

```powershell
python -B /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/gpu02/development/pilot.json --report --strict --out runs/gpu02/preflight-report.json
```

Use actual completed path after resume and pinned EvalMath 814bc8f4bdac895f13c2811a204ba711503b8516. Retain exit and reasons. Compare all raw hashes and non-timing root metadata on replay. Report strict margin and exact correctness separately; for ties exact native argmax controls primary. No sealed cohorts. Archive raw NPZs and logs, verify remote commit and update draft PR.
