# DELI-OVERLAY-02

Native BF16 semantic localization pilot (`100M_Q2_ord`) and matched recurrence contrast (`30M_Q2_ord` nested vs `30M_Q1_ord` flat) on 2-hop KV attention recall (`kv_recall`) and 7-node topological DAG dependency (`logic_dependency`) with balanced answer-changing and answer-preserving counterfactuals and mandatory live sham-controlled causal validation.

## Quick Links
- Full report: [`REPORT.md`](./REPORT.md)
- Candid verdict: [`VERDICT.md`](./VERDICT.md)
- Preregistration: [`PREREGISTRATION.json`](./PREREGISTRATION.json)
- Master receipt: [`receipts/reproducible_receipt.json`](./receipts/reproducible_receipt.json)
- Hugging Face full BF16 activation banks (`190.25 MB`): [`AlephFunk/deli-overlay-02-bf16-banks`](https://huggingface.co/datasets/AlephFunk/deli-overlay-02-bf16-banks) ([manifest](./receipts/hf_activation_banks_manifest.json))

## Directory Layout

```text
research/deli-overlay-02/
├── PREREGISTRATION.json                 # Locked checkpoints, SHA-256s, cohort & causal gate
├── REPORT.md                            # Complete native BF16 empirical report
├── VERDICT.md                           # Candid pass/fail semantic localization verdict
├── SHA256SUMS.txt                       # Integrity hashes for all committed code & receipts
├── deli_overlay_02/
│   ├── cohorts.py                       # 64-root balanced CF cohort + SealedReserveFirewall
│   ├── bf16_runner.py                   # Native BF16 CUDA Q1/Q2 runner + live patch hooks
│   ├── analysis.py                      # Root-grouped CV, Anti-Goodhart #481 codecs, bootstrap/Holm
│   └── evalmath_preflight.py            # Pinned EvalMath preflight (git blob bc45006d...)
├── run_phase0_1_bf16_capture.py         # Phase 0-1 greedy decode + 44-visit BF16 capture
├── update_kv_value_capture.py           # Zero-leakage KV value first-digit readout capture
├── run_phase2_overlay_and_codecs.py     # Phase 2 shared-scale overlays, codecs, 30M Q2 vs Q1
├── run_phase3_live_causal.py            # Phase 3 held-out live BF16 ablations & donor patching
├── receipts/                            # Compact JSON receipts + EvalMath preflight reports
└── tests/test_deli_overlay_02.py        # Deterministic unit, firewall & hygiene test suite
```

## Reproduction Commands

All GPU phases were scheduled via `vramorama` (peak `2,963 MiB` VRAM, native BF16 CUDA):

```bash
# 1. Verify deterministic invariants, firewall, EvalMath pin, and zero host path leaks
pytest research/deli-overlay-02/tests/test_deli_overlay_02.py -v

# 2. Phase 0-1: Native BF16 competence & 44-visit component capture (requires verified checkpoints)
python research/deli-overlay-02/run_phase0_1_bf16_capture.py --ckpt-root <CKPT_DIR> --tok-dir <TOK_DIR> --cache-dir <CACHE_DIR>
python research/deli-overlay-02/update_kv_value_capture.py --ckpt-root <CKPT_DIR> --tok-dir <TOK_DIR> --cache-dir <CACHE_DIR>

# 3. Phase 2: Identical-scale physical overlays, Anti-Goodhart #481 codec ladder, 30M Q2 vs Q1
python research/deli-overlay-02/run_phase2_overlay_and_codecs.py --cache-dir <CACHE_DIR>

# 4. Phase 3: Held-out live BF16 CUDA interventions vs orthogonal & non-localized block shams
python research/deli-overlay-02/run_phase3_live_causal.py --ckpt-root <CKPT_DIR> --tok-dir <TOK_DIR> --cache-dir <CACHE_DIR>
```
