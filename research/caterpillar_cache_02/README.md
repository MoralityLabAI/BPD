# CATERPILLAR-CACHE-02

Clean-room follow-on to [PR #491 (`CATERPILLAR-CACHE-01`)](https://github.com/MoralityLabAI/BPD/pull/491) (`2bf1f2d138a9fdc25a58a81accc1a72af6f502b4`) testing four independent tracks on fresh root-disjoint cohorts:

1. **Track 1 (`phase1_qwen_cf5_fused_gate.py`)**: Zero-sync GPU-native `FusedStaticLinearGate` (`4,108` params) and `FusedStaticMLPGate` (`263,172` params) on fresh disjoint `CF5-Fresh-02` (`120` sealed roots / `240` plays, `100M_Q2_ord` & `30M_Q2_ord`) + live `torch.cuda.Event` wall-clock benchmarking (`N = 120`, `bs = 1`).
2. **Track 2 (`phase2_qwen_multitoken_decode.py`)**: Actual KV+GDN-cached multi-token greedy JSON decoding on fresh disjoint `MT-KVJSON-02` (`64` fresh sealed roots each on `100M_Q2_ord` & `30M_Q2_ord`).
3. **Track 3 (`phase3_aleph_competent_multitoken.py`)**: Competent `Aleph-A-1B` (`scale06_ordinary_5m`, 24v pure full-attention, 24-slot KV cache, all `168` LoRA pairs) on fresh domain-disjoint `DistillBench-Fresh-02 (64)` and held-out `MRMB_DEV (42)`.
4. **Track 4 (`phase4_evalmath_and_separate_audit.py`)**: Strictly isolated BPD vs. temporal BAE vs. `CTRL_SHUFFLED_BAE` vs. static linear gate scientific audit (`receipts/bpd_vs_bae_separate_audit.json`) + verbatim `evalmath_preflight.py` (`bc45006d675378ab963aae42dd3270939e25e150`) on `100` dev roots (`sealed_reads = 0`).

## Key Artifacts
- [`REPORT.md`](REPORT.md) — Complete results, CIs, Holm-Bonferroni p-values, and multi-token failure analysis.
- [`VERDICT.md`](VERDICT.md) — Concise track-by-track verdict and engineering boundaries.
- [`PREREGISTRATION.json`](PREREGISTRATION.json) — Locked preregistration and checkpoint pins.
- [`receipts/reproducible_receipt.json`](receipts/reproducible_receipt.json) — Master consolidated receipt.
- [`receipts/track1_qwen_cf5_confirm.json`](receipts/track1_qwen_cf5_confirm.json) — Track 1 sealed confirm + live CUDA timings.
- [`receipts/track2_qwen_multitoken_confirm.json`](receipts/track2_qwen_multitoken_confirm.json) — Track 2 live multi-token JSON decode (`100M` & `30M`).
- [`receipts/track3_aleph_competent_multitoken.json`](receipts/track3_aleph_competent_multitoken.json) — Track 3 Aleph competent multi-token JSON.
- [`receipts/bpd_vs_bae_separate_audit.json`](receipts/bpd_vs_bae_separate_audit.json) — Strictly separate BPD/BAE/Shuffled-BAE audit.
- [`receipts/evalmath_dev_preflight_summary.json`](receipts/evalmath_dev_preflight_summary.json) — Verbatim EvalMath dev preflight (`N = 100`, `sealed_reads = 0`).
- [`SHA256SUMS.txt`](SHA256SUMS.txt) — Integrity manifest across all code, docs, and receipts.

## Reproduction & Verification
```bash
pytest research/caterpillar_cache_02/tests/test_caterpillar_cache_02.py -v
```
