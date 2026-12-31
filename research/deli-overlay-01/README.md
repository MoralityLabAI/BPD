# DELI-OVERLAY-01 — Cross-Visit Physical-Block Overlay (`Q0` 24v vs `Q2` 44v)

Same-weights comparison of stock `Q0` (`P4 A4 B4 M4 C8`, 24 visits) and nested `Q2` (`P4 ((A4)^2 B4 M4)^2 C8`, 44 visits) on `Qwen/Qwen3.5-0.8B@2fc06364715b967f1860aea9cf38778875588b17` (BF16 SHA-256 `04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696`), across Sudoku (`sapientinc/sudoku-extreme-1k`) and Stagecraft (`BLC-21` fresh disjoint seed band `2027500001..2027500032`).

See [`REPORT.md`](REPORT.md) and [`VERDICT.md`](VERDICT.md) for the full Phase-0 qualification, identical-scale physical-block overlay, Anti-Goodhart #481 codec comparison, and live ablation validation results.

## Reproducible Commands

```bash
# 1. Run invariant unit tests (CPU, zero GPU/NPU)
CUDA_VISIBLE_DEVICES="" pytest research/deli-overlay-01/tests/test_deli_overlay_01.py -v

# 2. Run Phase 0 BF16 CPU + Q4 CPU parity & accuracy qualification (zero NPU contention)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u research/deli-overlay-01/run_phase0_qualification.py --stage cpu_both

# 3. Run full spare-NPU-yielding 64-root pipeline (yields politely to external NPU jobs & keeps >= 4 GB RAM free)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 python -u research/deli-overlay-01/run_npu_stages_when_spare.py
```

## Directory Layout

- `PREREGISTRATION.json` — Frozen pins, SHA-256 weight locks, 64-root split, and resource/Anti-Goodhart gates
- `deli_overlay/` — Resource/spare-NPU/firewall guards, 64-root cohort builder, instrumented Q0/Q2 Q4+BF16 runners, identical-scale overlay + Anti-Goodhart #481 SAE/BAE engine, pinned `evalmath_preflight.py` (`bc45006d...`)
- `receipts/` — Verified provenance, root manifest, Phase 0 parity/accuracy, Phase 2 overlays & codecs, Phase 3 live ablation + matched sham receipts, master `reproducible_receipt.json`
- `tests/test_deli_overlay_01.py` — Deterministic invariant & hygiene tests
