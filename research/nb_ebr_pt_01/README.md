# `NB-EBR-PT-01` — Nanbeige Nested Meta-Coda Qualification (Narrow Decoupled Energy Observer)

Isolated pre-compute qualification package for a **narrow, independently supervised energy/meta-coda observer** over frozen [`Nanbeige/Nanbeige4.3-3B@1839e48b`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) (`22` layers × `2` native passes, frozen).

Rather than another general reasoning SFT or a premature coupled latent retrofit (cf. [`Gimme/qwen_gimme_ebr_01`](https://github.com/MoralityLabAI/DataGoblin/blob/691351b111f01bde6e7ba4cd2caa389d92d00dfc/Gimme/qwen_gimme_ebr_01/REPORT.md)), `NB-EBR-PT-01` asks whether a small decoupled observer (`~1.61M` params at `d=3072`) trained on fresh [`BLC-21`](https://github.com/MoralityLabAI/BPD/tree/805f235debc3394838014013308c94231489cecf/mechinterp/bpd/experiments/blc21) benign Stagecraft worlds with verifier-labeled intermediate transitions (`CORRECT_REVISION`, `REGRESSION`, `STABLE_VALID`, `STABLE_WRONG`) can **distinguish verified semantic progress from mere latent stationarity** on unseen worlds and meaning-preserving rewrites — beating native output confidence (`GAUGE-05`), ordinary supervised, and spherical matched controls before any coupled architecture is ever considered.

## Deliverables Index

- **Final Qualification & Stage-B Report:** [`REPORT.md`](REPORT.md)
- **Dataset Manifest & Seal Custody (`72` `BLC-17` hashes excluded):** [`DATASET_MANIFEST.md`](DATASET_MANIFEST.md) · [`configs/dataset_manifest.json`](configs/dataset_manifest.json) · [`configs/sealed_cohort_exclusions.json`](configs/sealed_cohort_exclusions.json)
- **Optimizer Audit (`EBR` App. A.2 Muon+AdamW, Bias-Corrected EMA, Closed-Form $\nabla_z E$):** [`OPTIMIZER_AUDIT.md`](OPTIMIZER_AUDIT.md) · [`receipts/optimizer_audit.json`](receipts/optimizer_audit.json)
- **VRAMorama Lease Estimate & NPU Plan (`0` GPU compute committed; Path A NPU+CPU executed at `0 MiB` GPU VRAM):** [`manifests/LEASE_AND_COMPUTE_PLAN.md`](manifests/LEASE_AND_COMPUTE_PLAN.md) · [`manifests/vramorama_lease_estimate.json`](manifests/vramorama_lease_estimate.json) · [`manifests/stage_b_feature_cache_uri.json`](manifests/stage_b_feature_cache_uri.json)
- **Pinned Sources & Matched Controls Configs:** [`configs/upstream_pins.json`](configs/upstream_pins.json) · [`configs/matched_controls_spec.json`](configs/matched_controls_spec.json)
- **CPU Reference, Stage-B NPU/CPU Source & Tests:** [`src/`](src/) · [`tests/test_nb_ebr_pt_01.py`](tests/test_nb_ebr_pt_01.py)
- **Replayable Receipts & Integrity Checksums:** [`receipts/cpu_reference_benchmark.json`](receipts/cpu_reference_benchmark.json) · [`receipts/stage_b_npu_extraction_receipt.json`](receipts/stage_b_npu_extraction_receipt.json) · [`receipts/stage_b_npu_benchmark.json`](receipts/stage_b_npu_benchmark.json) · [`receipts/SHA256SUMS.txt`](receipts/SHA256SUMS.txt)

## Quick Replay (`0 MiB` GPU VRAM, `0` Paid Compute)

```bash
# Stage A: CPU reference qualification + optimizer audit
python research/nb_ebr_pt_01/src/cpu_reference_trainer.py

# Stage B Path A: Live frozen Nanbeige 4.3-3B XDNA2 NPU extraction + d=3072 CPU observer training
python research/nb_ebr_pt_01/src/stage_b_extract_npu.py --batch-size 16
python research/nb_ebr_pt_01/src/stage_b_train_observers.py --epochs 30 --batch-size 32 --threads 4

# Verify all receipts, pins, seals, parity, and SHA-256 checksums
pytest -v research/nb_ebr_pt_01/tests/test_nb_ebr_pt_01.py
```
