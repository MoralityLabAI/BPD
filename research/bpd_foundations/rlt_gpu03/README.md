# GPU03 preparation receipt and execution

Status: prepared, no scientific development readout. Parent GPU02 final head 8892ca5019d5e96f94c674d09b802d3b22380596; protocol preregistration aaf156378394b59dfb98380750200c0061adc44d; code/audit/test head 00dcb955227203a216a7e45575fee7afe3a28bc5. All twelve registered scientific roots remain untouched. See PROTOCOL.md and AGENT_GOAL.md.

## Local checks

CPU Python 3.13.5 / Torch 2.10.0+cpu / NumPy 2.3.5. The three new tested source blobs match the remote: experiment.py 0da27800451250e822844217357c3552ca78c86b, audit.py 1fed1b6472f0924f26ba7bf243000afac30dd21a, test_experiment.py 98cc3e9afb118afe4765fd13faee1614926e7246. 3/3 local unit tests passed, including a synthetic nonempty same-target derangement and two-visit alignment gradient, success-first restart selection, and zero-eligible fallback. Direct reduced CPU smoke on excluded seed 1261999 and exact replay passed 40,960 held endpoints per audit; geometry error 1.430511474609375e-6 and reconstructed restart loss error 1.1920928955078125e-7. CPU-to-CPU parity exact on CE and synthetic nonempty imitation gradients for one write. Both reduced oracle fits generated zero successful train recipients. Separate excluded-seed, train-only diagnostic (128 teacher steps, four restarts of 96 updates each, both schedules) also yielded 0/40 successes for each schedule in 12.86 seconds; no held logits scored in this diagnostic. This is an engineering observation on one excluded root, not the registered pilot. No tuning in response. Preserve zero-coverage roots, report support by root, and verify genuine supervision before interpreting the effect.

Git DNS prevented full checkout (Could not resolve host: github.com), so local execution used the previously retained CPU native-source bridge with teacher history. The new leased driver/supervisor, real CUDA parity, full-checkout integration and hosted CI have not run here. Smoke was invoked directly using experiment.run and the independent audit. No scientific development effects, so EvalMath preflight was not run. Initial test warning (tensor-to-scalar conversion) corrected by detach; nearest-neighbor distance changed to direct Euclidean difference before final smoke, which retained identical raw output. Original and final smoke/replay receipts archived. The independent audit checks train/held row IDs, selected restart loss/logits, success masks, same-target shuffle permutation, tangent directions, nearest index eligibility, fit and held scores and L geometry. H/head parity relies on runner. Held-direction alignment to an oracle cannot be measured without a forbidden held oracle; report fit imitation loss and held behavioral generalization separately. Train-only nearest-neighbor baseline uses held L and supplied target bit, never held future logits.

## Commands for Dory

Use a full BPD checkout and the existing local CUDA/VRAMorama environment. Read AGENTS.md, PROTOCOL.md and pinned EvalMath skill first. Run all nine relevant tests and CPU smoke before lease; CUDA smoke uses the inherited live-ledger supervisor. The original 45-minute cap covers admission, all attempts and replay; do not use the GPU02 no-deadline option without an explicit prospective authorization for GPU03. Do not disturb other jobs. Preserve failed starts, partial receipts, telemetry and actual exit status.

```powershell
python -B -m unittest research.bpd_foundations.rlt_gpu01.test_gym research.bpd_foundations.rlt_gpu02.test_experiment research.bpd_foundations.rlt_gpu03.test_experiment -v
python -B -m research.bpd_foundations.rlt_gpu03.gym --device cpu --smoke --out runs/gpu03-cpu-smoke
python -B -m research.bpd_foundations.rlt_gpu03.audit runs/gpu03-cpu-smoke
$deadline = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 2700
vramorama run --vram 3G --owner DORY-RLT-GPU-03 --wait 45 --enforce-vram 0 -- python -B -u -m research.bpd_foundations.rlt_gpu03.supervise runs/gpu03 --deadline-epoch $deadline
```

The supervisor runs CUDA smoke, audit, development, audit and replay if enough time remains. On a thermal interruption, audit the completed prefix via `--partial`, then resume into a fresh output directory with `--resume-from runs/gpu03/development` and the original deadline. The driver rejects different source/environment and raw-hash mismatch. Run the pinned planner on the completed development path:

```powershell
python -B /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/gpu03/development/pilot.json --report --strict --out runs/gpu03/preflight-report.json
```

Use actual pinned EvalMath checkout 814bc8f4bdac895f13c2811a204ba711503b8516 and record exit. Report all root effects, paired counts, root bootstrap, teacher and eligible coverage, matched shams, all vetoes and secondary contrasts. Compute replay comparison of raw hashes and non-timing metadata. Commit/push shareable code, sanitized receipts, manifest and report; verify remote ref, update draft PR. Archive raw data in approved local storage. No cloud, protected cohort or confirmation. If coverage is zero for any root retain it in primary ITT scoring; if all roots have zero eligible supervision, interpret the primary as a failed instrument and stop the same recipe.
