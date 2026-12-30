# BAE-CORPUS-02

Follow-up mechanistic ablation and cue-ablation audit stacked on [`MoralityLabAI/BPD#453`](https://github.com/MoralityLabAI/BPD/pull/453) (`research/bae-corpus-01@2fec7ecc9a2131854a8409062e15a5d9c45b1536`).

- **PR #453 and `E:\bae_corpus_01_staging\` remain untouched** (read-only inputs only).
- **Zero sealed reserves opened** (`BAE-CORPUS-01` `confirm_sealed` `[1,170,001..1,180,128]` and all 12 prior reserves untouched).
- **Headline finding:** A controlled batch-size / optimizer-step audit (`h2_batch_size_control.py`) found that PR `#453`'s headline Basil-1B `centipede_coda_ctx (W=16)` gain over `centipede_coda_last (W=1)` — and the smaller Qwen `Q1`/`Q2` `W=16` edge — were **batch-size / step-count confounds** (`bs=16` vs `32` on Basil; `bs=32` vs `64` on Qwen), not evidence of `W=16` token-window attention.
- **Cue-ablation status (`COMPLETE`, 3/3 arms `weights_unchanged=True`):** CPU surface TF-IDF, depth sweep, window-position, LOSO, rewrite-gap, raw safetensor `embed_tokens`, `phys_layer 0`, and full 4-probe + frozen-logit evaluations on the fresh 64-root rule-polarity-swap cohort (`[1,190,001..1,190,064]`, `bc01_prompt_overlap = 0`) are all complete. Extraction ran automatically on CPU (`0 MiB` GPU VRAM, exact right-padded causal batching, parity verified to `~1e-5`) to preserve an active host RTX 3050 lease (`aleph-rco-01`).
- **Key `H3` finding:** Mid-layer `4p` probes genuinely compute the underlying predicate (`cf_numeric_flip`: `0.9062–0.9219` acc / `0.9756–0.9912` AUROC; `+0.170..+0.179` over `phys_layer 0`, `p=0.0`), yet **collapse on `swap_rule_polarity`** (`Q1: 0.0312/0.0157`, `Stock: 0.2344/0.2275`, `Q2: 0.4375/0.2382`), and all 3 frozen models' own `ACTIVE − VOID` logits flip **`0.0%`** (`Q2 swap AUROC = 0.0000`). A data-design audit also caught `mod 4 / mod 2` subtask-polarity aliasing and proved `Q2`'s apparent `classification` flip was a uniform `+POSITIVE` shift across all 4 subtasks (`+0.181..+0.768`).

See [REPORT.md](REPORT.md) for full tables and [reproduce_audit.py](reproduce_audit.py) for offline integrity checks.

## Verification

```powershell
$env:PYTHONPATH="mechinterp/bpd/experiments/bae_corpus_02;mechinterp/bpd/experiments/bae_corpus_01;mechinterp/bpd/experiments/bae02"
python -m unittest mechinterp/bpd/experiments/bae_corpus_02/test_bae_corpus_02.py -v
python mechinterp/bpd/experiments/bae_corpus_02/reproduce_audit.py
```
