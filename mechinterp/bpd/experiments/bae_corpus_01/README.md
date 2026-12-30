# BAE-CORPUS-01: Overnight Recurrent Interpretability Data Refinery

Reusable, hash-verified multi-architecture activation and verifiable-supervision corpus built on a single 4 GiB RTX 3050 (`base_weight_updates = 0`, zero paid API/GPU fallback).

- **Start here:** [REPORT.md](REPORT.md) (qualified facts, negative findings, unresolved hypotheses)
- **Data contract & provenance:** [DATASET_CARD.md](DATASET_CARD.md)
- **Astra machine-readable index:** [ASTRA_MANIFEST.json](ASTRA_MANIFEST.json)
- **Immutable shard hashes (`E:/bae_corpus_01_staging/`, `896` files, `2.17 GiB`):** [shard_manifest.json](shard_manifest.json)
- **Frozen observer checkpoints (`34` `.pt` files):** [frozen_observers_manifest.json](frozen_observers_manifest.json)
- **Scores & math corpus:** `scores/` (`observer_tournament_results.json`, `basil_observer_results.json`, `live_replay_results.json`, `subtask_accuracy.json`, `evalmath_preflight_receipts/`), `math_corpus/geometry_and_spectra.json`

## Offline Audit & Tests

```powershell
$env:PYTHONPATH='mechinterp/bpd/experiments/bae_corpus_01'
python mechinterp/bpd/experiments/bae_corpus_01/test_bae_corpus_01.py -v
python mechinterp/bpd/experiments/bae_corpus_01/reproduce_audit.py
```
