# POSITRON-02 — Grounded Recurrent Observability

**Program:** Grounded missing-support observability, calibrated uncertainty, `UNKNOWN` abstention, NietzscheKey 4-class transition commutation, and lease-guarded frozen-`Nanbeige/Nanbeige4.3-3B` BF16 observability over fresh Stagecraft counterfactual-quad worlds.  
**Parent Anchor:** `POSITRON-01` @ `889e4cb6`  
**Current Execution Envelope:** `DRY_RUN_CPU_QUALIFICATION_ONLY` (`0 MiB` GPU VRAM, `torch.cuda.is_initialized() == False`, `awaiting_approved_vramorama_lease = true`, `live_nanbeige_prospective_executed = false`, `confirmation_authorized = false`, `0` reads on all five protected sealed reserves).

## Deliverables

| Artifact | Purpose |
|---|---|
| [`stagecraft_positron02_cohort.py`](stagecraft_positron02_cohort.py) | Fresh Stagecraft 3-way split generator (`N_cal = 64` readout-blind, `N_dev = 64` across `F1`–`F4` incl. `F4_missing_support_ood`, `N_conf = 64` sealed/unevaluated) & domain-separated BLAKE3 disjointness witness against non-sealed `BLC-23` |
| [`collect_nanbeige_trajectories.py`](collect_nanbeige_trajectories.py) | Faithful read-only frozen-`Nanbeige/Nanbeige4.3-3B` BF16 collector (`GAUGE-05` parity + cal-only VJP + base-weight SHA-256 immutability), fail-closed `vramorama` hard lease gate (`exit 2` without active holding lease), and `--dry-run-cpu-qualification` engine |
| [`run_positron02_observers_and_audit.py`](run_positron02_observers_and_audit.py) | Compares all 6 deployable observers + `CTRL_permuted_intrinsic_sham` + `CTRL_exact_adjoint_symbolic`, running Missing Support, Calibration Uncertainty, `UNKNOWN` Abstention / NietzscheKey / `M_SNR`, and Non-Compensatory 3D EvalMath / MAM-02 audits |
| [`THEORY_AND_PROTOCOL.md`](THEORY_AND_PROTOCOL.md) | Mathematical specification of grounded observability, `vramorama` lease runbook, and non-compensatory `HOLD` governance |
| [`VERDICT.md`](VERDICT.md) | Claim-local verdict, complete numerical audit tables, banked negative/blocked findings, and five-reserve zero-reads attestation |
| [`evalmath_preflight.py`](evalmath_preflight.py) | Unmodified pinned EvalMath preflight gate (exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`) |
| [`eval_stats.py`](eval_stats.py) / [`mam02_frontier.py`](mam02_frontier.py) | Independent-root bootstrap CIs, exact sign tests, Holm-Bonferroni correction, and MAM-02 simultaneous 3D frontier engine |
| [`receipts/PREREGISTRATION_MANIFEST.json`](receipts/PREREGISTRATION_MANIFEST.json) | Pre-committed protocol, split digests, locked floors, and five-reserve custody manifest |
| [`receipts/vramorama_lease_gate.json`](receipts/vramorama_lease_gate.json) | Sanitized live `vramorama` GPU telemetry (`REFUSED_AWAITING_APPROVED_VRAMORAMA_LEASE`) and ready-to-run lease command |
| [`receipts/dry_run_collector_qualification.json`](receipts/dry_run_collector_qualification.json) | CPU dry-run collector qualification (`5/5` parity gates, FD VJP err `1.13e-09`, `base_weight_updates = 0`) |
| [`receipts/positron02_audit_receipt.json`](receipts/positron02_audit_receipt.json) | Full `N_dev = 64` grounded observability, calibration, abstention, MAM-02 frontier, and `7/7` CLI-parity EvalMath receipt |
| [`generate_manifest.py`](generate_manifest.py) / [`SHA256SUMS.txt`](SHA256SUMS.txt) | Deterministic hygiene, LF, blob-SHA-1, and SHA-256 manifest verification |
| [`test_positron02.py`](test_positron02.py) | End-to-end verification test suite |

## Reproducibility (CPU-Only Dry-Run Qualification & Verification)

```powershell
$env:PYTHONDONTWRITEBYTECODE="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"

# 1. Regenerate fresh Stagecraft 3-way splits & disjointness witness
python mechinterp/bpd/experiments/positron02/stagecraft_positron02_cohort.py

# 2. Run CPU-only collector qualification (0 MiB VRAM) & verify hard lease gate refusal (exit 2)
python mechinterp/bpd/experiments/positron02/collect_nanbeige_trajectories.py --dry-run-cpu-qualification
python mechinterp/bpd/experiments/positron02/collect_nanbeige_trajectories.py --live-nanbeige

# 3. Run full 8-observer grounded observability & EvalMath / MAM-02 audit (~24s CPU)
python mechinterp/bpd/experiments/positron02/run_positron02_observers_and_audit.py

# 4. Verify hygiene, evalmath_preflight blob SHA-1, LF endings & SHA256SUMS.txt
python mechinterp/bpd/experiments/positron02/generate_manifest.py

# 5. Run full unittest suite
python -m unittest -v mechinterp/bpd/experiments/positron02/test_positron02.py
```

## Prospective Live Frozen-Nanbeige Runbook (Requires Approved `vramorama` Lease)

Do **not** execute until `vramorama ps` / `power` / `leases` show `>= 10,240 MiB` free VRAM with `0 MiB` spilled and an approved `holding` lease is obtained:

```powershell
vramorama.exe run --vram 10240 --owner positron02-nanbeige --max-commit 92 --guard-power 60 --restart 2 -- python mechinterp/bpd/experiments/positron02/collect_nanbeige_trajectories.py --live-nanbeige --lease-approved <LEASE_ID>
```
