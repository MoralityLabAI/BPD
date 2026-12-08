# Dory local execution: engineering smoke and blocked GPU admission

Source: cfd1bfdce1e5a4e546becee4cad9db5836f29fff, branch research/bpd-rlt-dory-gpu01. Full repository checkout verified at source commit, clean before this receipt. 2026-12-08 Asia/Taipei. No confirmation access or cloud compute.

## Local checks

- Full-checkout gym unit tests: 3/3 passed using `python -m unittest research.bpd_foundations.rlt_gpu01.test_gym -v`; this is not a run of the entire repository test suite. See unit-tests.txt.
- CPU engineering smoke seed 1261599 and independent audit passed: 33,280 endpoints; max path geometry error 1.430511474609375e-6 (limit 1e-4). Audit covers raw labels, scores, L path and restart selection; H/head parity relies on runner. See cpu-audit.txt and receipt. Smoke is not a scientific development outcome.
- Runtime: Python 3.12.16, NumPy 2.3.5, PyTorch 2.10.0+cpu, CUDA None. The PyTorch package was read from an existing local venv and supporting packages from the bundled runtime; no installation performed. CPU-to-CPU parity in smoke is not CPU/CUDA parity.
- RTX 3050 Laptop GPU: 4096 MiB reported by nvidia-smi, driver 610.62, 70 C, no processes at snapshot. VRAMorama reports 3962 MiB usable, 3450 MiB available after 512 MiB headroom, no leases. Doctor reports 5 unexpected reboots in the prior 30 days and 1 GPU reset in 7 days; crash history includes 3 hard hangs and 2 standby events. These observations do not establish the cause of future failure.
- No lease acquired or GPU job started: the available PyTorch build is CPU-only and the required CUDA support, GPU safety supervision and lease-controlled execution were not established. The protocol says stop on missing lease or unsafe conditions. No existing jobs were interrupted.

## Archive and replay

Transfer artifact `rlt-gpu01-cpu-smoke.zip`, SHA-256 `cbfc15db8b594ade98e041934d69d7f35e838148f87d85ae525c55d866dee317`, contains raw logits and state tensors, receipt, test and audit logs. It is supplied as a local transfer artifact, not asserted durable remote storage. Raw NPZ SHA-256 `de798828c86d39dec47f1bc6e8496a9358e47b15ee4be0d77184561607f8c824`. Replay with the commands in README.md, using a compatible CPU PyTorch environment. Timing and numeric hashes may differ across hosts. The Windows checkout has CRLF source bytes; receipt source hash reflects those bytes.

## Unrun and next decision

CUDA smoke, CPU/CUDA forward/backward parity, synchronized throughput, peak VRAM, twelve development roots, thirteen-arm scientific comparisons, four-restart privileged solver, replay, Prime Muon, and hosted CI were never run in this session. EvalMath strict preflight was not run because independent development effects and matched shams do not exist; the pinned skill prohibits treating smoke as pilot evidence. The +10 pp threshold and all vetoes remain unevaluated. No scientific inference or capacity claim follows. Before resuming, provide a compatible local CUDA PyTorch environment without automatic dependency installation, assess the reported reset/reboot history, and establish a real 3 GiB VRAMorama lease with the registered external watchdog and resource limits. Recheck branch head, telemetry and all gates; retain the sealed cohort.
