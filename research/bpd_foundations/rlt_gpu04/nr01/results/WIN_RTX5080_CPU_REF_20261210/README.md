# DORY-GPU04-NR01: Hydrogen CPU Reference & Historical Evidence Verification (2026-12-10)

## Scope & Constraints
- **CPU only; zero GPU leases or jobs.**
- **Historical execution commit:** `55dd5c24105d7bac3114025f3688521693b54efe` (`source_sha256`: `6e64358a0acc5d57344175646c6f7937872e332d648a9d1fdbc6fd6009968559`).
- **Confirmation remains SEALED;** original 5080 adaptive effect (`+4.6875 pp`) and 3050 replay (`-46.09375 pp`) verdicts are preserved unchanged.
- **No raw `.npz`/`.zip` binaries committed to Git;** raw archives and checkpoints are stored in approved local transfer storage.

## Phase A: Historical 5080 Evidence Recovery
- Verified `DORY-RLT-GPU-04-evidence.zip`: `110,503,637` bytes, SHA-256 `6c22079e8562aaace5fb7a1becccb220929b61e5a03bb99ea33cce551eeae081`.
- Verified `116/116` entries against `results/DORY_RTX5080_20261210/ARCHIVE_MANIFEST.json` (`0` mismatches).
- Extracted `leased-attempt4/development/{raw-1262410.npz, root-1262410.json, receipt.json}` and copied the full archive to approved local transfer storage.

## Phase B: CPU Numerical Reference (Root `1262410`)
- **Tests:**
  - `python -m unittest -v test_diagnose`: **9/9 passed**.
  - `python -B -m unittest research.bpd_foundations.rlt_gpu01.test_gym research.bpd_foundations.rlt_gpu02.test_experiment research.bpd_foundations.rlt_gpu04.test_experiment -v` (on `55dd5c24`): **9/9 passed**.
- **Environment (`environment.json`):** Windows 11, Python `3.12.10`, NumPy `2.5.4`, PyTorch `2.15.0+cpu`, `OMP/MKL/OPENBLAS_NUM_THREADS=1`, fingerprint SHA-256 `9bc517f811670b6fa77ab3fa7fbd5d64aacf64b535ad0308dcffdc1e70967696`.
- **Two-process CPU capture (`cpu-replay.json`):** `same_host_exact=true`, `first_byte_difference=null`, `first_outside_tolerance=null`, `first_argmax_flip=null` across all `350` tensors.
- **Uninstrumented vs. captured vs. historical 5080:**
  - `teacher_sha256`: `c1b1cac3e683033c3cb94ca788454b49e23f0ee2bfccbf9f1d4f54bf5c900b3c` (**exact match**)
  - `initial_lens_sha256`: `ec528441a6bd391c2e8382f588a13cfee5eb5bce62d59abda7c0e6b18b46ff0c` (**exact match**)
  - `tokens`, `held_H`, `held_L`, `held_state`, `teacher_loss_history` (final loss `0.0028482156340032816`): **exact byte match (`max_abs=0`)**.

## Phase C: Cross-Host Handoff
- Historical 5080 artifacts and the newly reconstructed CPU reference checkpoint (`cpu-reference-1262410.npz`, `2,353,232` bytes, SHA-256 `6feecd356d899bebb69fc014030c147ffa88e4af34a2c81fb36968419c647aaf`) are staged separately in approved local transfer storage and indexed in `handoff-manifest.json`.
