# BPD-HOLONOMY-RECON-02

Independent reconstruction and frozen qualification of INT-4's quad-cycle polar holonomy experiment, reconciliation with Astra's `KDV-HOLONOMY-01` (`MoralityLabAI/RSITopology @ 61d2ba6f`, local `244fef6`) negative transformer findings, and prospective multiscale sampling evaluation.

- **Verdict**: [VERDICT.md](VERDICT.md) — **REFUTED (Well-Documented Negative)** under frozen July lineage/noise gates and the corrected four-control baseline (local overlap, actual PyTorch VJP, visit clock, reconstruction error).
- **Full Technical Report**: [REPORT.md](REPORT.md)
- **Frozen Preregistration**: [PREREGISTRATION.json](PREREGISTRATION.json)
- **Canonical Reproducible Receipt**: [receipts/reproducible_receipt.json](receipts/reproducible_receipt.json)
- **Integrity Manifest**: [SHA256SUMS.txt](SHA256SUMS.txt)

## Directory Layout

| Path | Description |
| :--- | :--- |
| `src/holonomy_core.py` | July-convention polar transport, cycle composition, reflection suppression, orientation liveness, fast exact Gram SVD frame estimation, Bartlett-Wishart matched flat noise null, and synthetic flat/curved fixtures |
| `src/quad_audit.py` | `SealedReserveFirewall` (`sealed_reads = 0`), programmatic `BAE-CORPUS-01` verifier & join audit, behavioral edge classifier, vectorized exact closed-form Ridge four-control regression, paired root bootstrap, and root-permuted feature null |
| `src/extract_cpu_banks.py` | Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) bit-exact `bs=1` extractor for `stock_qwen08b`, `30m_q1_ord`, `30m_q2_ord`, and `basil_1b` with exact PyTorch VJPs and genuine counterfactual causal tail patching |
| `src/audit_qwen_30m_basil.py` | Tasks 1–4 & 5a full four-arm audit + pre-extracted Basil-1B dual-clock audit |
| `src/audit_nanbeige_centibeige.py` | Task 5b exact Astra `0/660` replication, cohort-pooled rank-4/8 audit, and `CentiBeige` physical vs causal Vanilla-vs-EBR audit |
| `src/multiscale_prospective.py` | Task 6 planted synthetic fixed-budget multiscale test + prospective neural visit-stride and embedding-interpolation test |
| `src/build_reproducible_receipt.py` | Path scrubber, constant-target sanitizer, Astra head resolver, and `SHA256SUMS.txt` builder |
| `receipts/` | Complete machine-readable receipts (`qwen_30m_basil_audit.json`, `nanbeige_centibeige_audit.json`, `multiscale_prospective.json`, `root_predictions_qwen_30m_basil.jsonl`, `failure_cases.json`, `reproducible_receipt.json`) |
| `tests/test_holonomy_recon_02.py` | Unit tests verifying July fixture parity, orientation liveness, Bartlett-Wishart null parity, sklearn Ridge `<1e-11` parity, `SealedReserveFirewall`, and committed receipt integrity |

## Reproduction

Configure external cache paths via environment variables (`BPD_HOLONOMY_CACHE_ROOT`, `BPD_30M_Q1_DIR`, `BPD_30M_Q2_DIR`, `BPD_BASIL_1B_DIR`, `BPD_BASIL_UPSTREAM_SRC`, `BPD_BASIL_DUALCLOCK_DIR`, `BPD_CENTIPEDE_ROOT`, `BPD_CENTIBEIGE_SHARDS_DIR`, `BPD_CENTIBEIGE_CODEC_PATH`, `BPD_ASTRA_REPO_DIR`) and run strictly on CPU:

```bash
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=1
pytest -v research/bpd-holonomy-recon-02/tests/test_holonomy_recon_02.py
python -u research/bpd-holonomy-recon-02/src/audit_nanbeige_centibeige.py
python -u research/bpd-holonomy-recon-02/src/multiscale_prospective.py
python -u research/bpd-holonomy-recon-02/src/audit_qwen_30m_basil.py
python -u research/bpd-holonomy-recon-02/src/build_reproducible_receipt.py
```
