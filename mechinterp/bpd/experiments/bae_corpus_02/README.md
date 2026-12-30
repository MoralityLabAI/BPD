# BAE-CORPUS-02

Follow-up mechanistic ablation and cue-ablation audit stacked on [`MoralityLabAI/BPD#453`](https://github.com/MoralityLabAI/BPD/pull/453) (`research/bae-corpus-01@2fec7ecc9a2131854a8409062e15a5d9c45b1536`).

- **PR #453 and `E:\bae_corpus_01_staging\` remain untouched** (read-only inputs only).
- **Zero sealed reserves opened** (`BAE-CORPUS-01` `confirm_sealed` `[1,170,001..1,180,128]` and all 12 prior reserves untouched).
- **Headline finding:** A controlled batch-size / optimizer-step audit (`h2_batch_size_control.py`) found that PR `#453`'s headline Basil-1B `centipede_coda_ctx (W=16)` gain over `centipede_coda_last (W=1)` — and the smaller Qwen `Q1`/`Q2` `W=16` edge — were **batch-size / step-count confounds** (`bs=16` vs `32` on Basil; `bs=32` vs `64` on Qwen), not evidence of `W=16` token-window attention.
- **Cue-ablation status:** CPU surface TF-IDF, depth sweep, window-position, LOSO, rewrite-gap, and raw safetensor `embed_tokens` controls completed (`0` overlap fresh 64-root polarity-swap cohort generated at `[1,190,001..1,190,064]`). GPU 4-probe / `phys_layer 0` extraction (`h3_cue_ablated_farm_and_extract.py`) was cleanly refused by `check_lease_and_vram` (`2575 MiB > 300 MiB`) to preserve another active RTX 3050 lease (`aleph-rco-01`).

See [REPORT.md](REPORT.md) for full tables and [reproduce_audit.py](reproduce_audit.py) for offline integrity checks.

## Verification

```powershell
$env:PYTHONPATH="mechinterp/bpd/experiments/bae_corpus_02;mechinterp/bpd/experiments/bae_corpus_01;mechinterp/bpd/experiments/bae02"
python -m unittest mechinterp/bpd/experiments/bae_corpus_02/test_bae_corpus_02.py -v
python mechinterp/bpd/experiments/bae_corpus_02/reproduce_audit.py
```
