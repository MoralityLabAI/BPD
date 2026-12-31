# BAE-HARDEN-01: Paired Semantic-Binding Tournament (`stock Qwen / Q1 / Q2`)

Matched-supervision, bit-exact wire-budget (`256 B` and `512 B`) tournament comparing **SAE vs BAE vs coupled PCA/linear, 2-byte margin, margin+PCA/linear, flat MLP, visit-shuffled, and label-permuted controls** on root-disjoint 4-class Paired Semantic-Binding Operation Attribution (explicitly separating true constraint-flip attribution from matched decoy and meaning-preserving rewrite rejection).

- **Full Report & Verdict:** [REPORT.md](REPORT.md)
- **Locked Preregistration (pre-confirm SHA-256):** [PREREGISTRATION.json](PREREGISTRATION.json) · [PREREGISTRATION_SHA256.txt](PREREGISTRATION_SHA256.txt)
- **Raw Receipts:** `receipts/pilot_results.json`, `receipts/pilot_per_root_receipts.json`, `receipts/confirm_results.json`, `receipts/confirm_per_root_receipts.json`, `receipts/extraction_receipt_dev_phase.json`, `receipts/extraction_receipt_confirm_phase.json`
- **File Checksums:** [SHA256SUMS.txt](SHA256SUMS.txt)

## Offline Verification (CPU-Only, `0 MiB` GPU VRAM, `0` Sealed Reserve Reads)

```bash
PYTHONPATH=mechinterp/bpd/experiments/bae_harden_01_sb python mechinterp/bpd/experiments/bae_harden_01_sb/test_bae_harden_01_sb.py -v
python mechinterp/bpd/experiments/bae_harden_01_sb/verify_audit.py
```
