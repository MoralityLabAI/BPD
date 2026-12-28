# `NB-EBR-GRAFT-01` — Coupled Inter-Pass EBR Re-Architecture on Frozen `Nanbeige/Nanbeige4.3-3B`

Isolated local post-training & evaluation study (`\$0.00` paid cloud compute; unquantized BF16 on local RTX 5080 via `vramorama`) comparing **coupled inter-pass re-architectures** injected cleanly at the exact Loop-0 → Loop-1 boundary (`h_1 -> h_1'`) of frozen [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) (`4.17B` params, native `22 × 2 = 44` shared stack, `d = 3072`, `rope_theta = 120,000,000`, `skip_loop_final_norm = false`).

## Deliverables Index

- **Final Experimental Report & Honest Verdict:** [`REPORT.md`](REPORT.md)
- **Experimental Matrix & Upstream Pins:** [`configs/graft_matrix.json`](configs/graft_matrix.json)
- **Core Coupled Architecture, Dataset, Probe & Trainer:**
  - [`src/nanbeige43_ebr_graft.py`](src/nanbeige43_ebr_graft.py) — `CoupledNanbeige43Graft`, `InterPassEBRModule` (closed-form analytic Riemannian $\nabla_{\text{Riem}} E_\phi = d \cdot \nabla_{\text{Eucl}} E_\phi$ on unit-RMS sphere, `0.0` initial logit diff, `use_cache=True` per-loop KV parity, Loop-0 `no_grad()` + Loop-1 checkpoint), and parameter-matched `OrdinaryInterPassMLP` (`2.51M` params, `0.068%` match).
  - [`src/graft_dataset.py`](src/graft_dataset.py) — BLC-21 Stagecraft root-disjoint splits (`train=480`, `cal=96`, `dev_unseen=192`, `0` BLC-17 overlap, `nb_ebr_pt_01_sealed_confirm_64` strictly UNOPENED) + 40-item multi-token general retention canary (`RETENTION_CANARY_40`).
  - [`src/probe_5080_vram_parity.py`](src/probe_5080_vram_parity.py) — Real `Nanbeige4.3-3B` BF16 & NF4 VRAM, `delta=0` parity, and KV-cache parity probe.
  - [`src/train_eval_graft_5080.py`](src/train_eval_graft_5080.py) — Local BF16 trainer & evaluator (`all_regimes` and zero-shot cross-regime `ood_n1n3_to_n4`, Muon+AdamW + bias-corrected EMA, `cal`-only epoch selection, causal `disable_gate` & `shuffle_context` ablations, multi-token retention canary).
- **Offline CPU Unit Tests (`8/8` PASS):** [`tests/test_nanbeige43_ebr_graft.py`](tests/test_nanbeige43_ebr_graft.py)
- **Replayable Receipts & Integrity Hashes:** [`receipts/`](receipts/) · [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)

## Quick Replay

```bash
# Offline CPU parity, analytic gradient, Riemannian scale-invariance & custody tests
pytest -v research/nb_ebr_graft_01/tests/test_nanbeige43_ebr_graft.py

# Real Nanbeige 4.3-3B BF16 VRAM & parity probe (~8.66 GiB peak VRAM, $0.00)
python research/nb_ebr_graft_01/src/probe_5080_vram_parity.py --model-dir /path/to/Nanbeige4.3-3B --quant bf16 --out-json research/nb_ebr_graft_01/receipts/probe_5080_bf16.json

# Coupled inter-pass post-training & evaluation (in-distribution & zero-shot OOD prose)
python research/nb_ebr_graft_01/src/train_eval_graft_5080.py --model-dir /path/to/Nanbeige4.3-3B --quant bf16 --regime-mode all_regimes --epochs 3 --grad-accum 8 --out-dir /tmp/nb_ebr_graft_all
python research/nb_ebr_graft_01/src/train_eval_graft_5080.py --model-dir /path/to/Nanbeige4.3-3B --quant bf16 --regime-mode ood_n1n3_to_n4 --epochs 3 --grad-accum 8 --out-dir /tmp/nb_ebr_graft_ood
```
