# RLT-GPU-01 preparation receipt

The Dory RTX 5080 run, independent replay, strict EvalMath preflight and native Prime Muon comparison are recorded in the [2026-12-08 results](results/DORY_RTX5080_20261208/RESULTS.md), with the [archive manifest](results/DORY_RTX5080_20261208/ARCHIVE_MANIFEST.json) and [reproduction commands](results/DORY_RTX5080_20261208/REPRODUCE.md).

Status: GPU-native gym ready for Dory's local smoke and leased development run. Protocol registered before outcomes at e1043d929a2544926cf453a981c09503fcc31585. Source commit 8d56ea415b3fe5c4852d2c58b745060e24a5742d. Parent RLT-PI-01 fef884ca22801c025e57cddc6d3a9073c9e5c958. Twelve registered development roots untouched. No scientific readout, CUDA fit, upstream Prime GPU arm, full-checkout integration, or hosted CI run here. No confirmation access. EvalMath preflight awaits independent development effects; never run a planning gate on the engineering smoke.

## Local engineering checks
CPU PyTorch 2.10.0+cpu, Python 3.13.5, NumPy 2.3.5, one thread, native source bridge from RLT-PI-01 transfer archive. Git checkout blocked by DNS (Could not resolve host: github.com); no CUDA in runtime. Local unit tests 3/3 passed (algebra, chord/gradient, vectorized order vs explicit serial native calls, including repeat). Engineering smoke seed 1261599, eight teacher and two lens/privileged steps, one diagnostic restart, all 13 arms. Audit independently reconciled 33,280 endpoints, 20-word labels, L path radius/chord, paired counts and selected restart index; maximum geometry error 1.430511474609375e-6, tolerance 1e-4. H/head parity checked by runner; audit does not independently reconstruct H. CPU-to-CPU parity logit/gradient errors zero, exact argmax; this does not test CUDA. Same-host smoke replay identical raw hashes and all root metrics/weight hashes excluding timing and timing-bearing parity receipt. Initial pre-final instrumentation smoke also passed. Negative CLI checks (CUDA without lease; CPU development) both exit 2 as expected.

Local source Git blobs: gym.py 019a65a3dfa4e8115fe460aeafc2c80111eabe87, test_gym.py 996610f5af2a09a710873f8b08fdbd1cecbd720a, audit.py 34c28aebdd554a364b2967ca9d247af823da7d7d; all verified identical to remote source commit. Transfer archive contains local bridge and raw engineering smoke, replay receipt and exact file manifest; no GPU outcomes. Source bridge is a local excerpt of native TRM and FDN03 helpers, not full-checkout verification. The RLT01 lens and audit are exact prior files. Do not deploy the bridge instead of full BPD on Dory. Use full-checkout tests, CPU/CUDA forward/backward parity, real lease, telemetry/watchdog, and fresh CUDA development receipts. Actual GPU speedup is unresolved.

## Design boundaries
The first native teacher fit stays on CPU; differentiable lens training, continuation scoring and privileged diagnostic use CUDA. All 16 length-two paths are batched. No claim that a single 532-parameter lens or tiny teacher saturates RTX 5080. Primary is joint four reversible two-step words at equal cumulative absolute chord; one-step repeat is half dose, so all-six/full20 scores descriptive. Same total path length does not imply same net displacement or gradient cost. Target bit and public operation update are oracle-supplied. Optional Prime native GPU arm needs separate frozen registration and direct upstream package parity; current mandatory mechanism study uses AdamW.

## Commands
Read PROTOCOL.md and AGENT_GOAL.md. Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch. Run via local VRAMorama admission using an actual lease, not a fabricated string. Smoke receipt is required for CUDA development, same source, GPU and Torch/CUDA versions. The CLI enforces the allocator limit and free VRAM; external supervisor must enforce lease, temperature, host RAM, elapsed time and disk limits.

```sh
python -m unittest research.bpd_foundations.rlt_gpu01.test_gym -v
python -m research.bpd_foundations.rlt_gpu01.gym --device cpu --smoke --out runs/rlt-gpu01-cpu-smoke
python -m research.bpd_foundations.rlt_gpu01.gym --device cuda --lease-id REAL_LEASE --smoke --out runs/rlt-gpu01-cuda-smoke
python -m research.bpd_foundations.rlt_gpu01.audit runs/rlt-gpu01-cuda-smoke
python -m research.bpd_foundations.rlt_gpu01.gym --device cuda --lease-id REAL_LEASE --smoke-receipt runs/rlt-gpu01-cuda-smoke/receipt.json --out runs/rlt-gpu01
python -m research.bpd_foundations.rlt_gpu01.audit runs/rlt-gpu01
python /path/to/EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot runs/rlt-gpu01/pilot.json --report --strict --out runs/rlt-gpu01/preflight-report.json
```

Replace REAL_LEASE with actual supervisor acknowledgement; no automatic GPU admission is performed by this CLI. Same command to fresh replay directory within total budget; compare raw/weight hashes, preserving numeric differences and failures. Stop if budget, lease, audit or parity fails. Pinned EvalMath 814bc8f4bdac895f13c2811a204ba711503b8516. 
