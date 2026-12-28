# LOOP-MO-BENCH-01 (BPD Topology Adapter)

Registers the four fixed BPD/native checkpoint families (`nanbeige-4.3-3b`, `basil-1b`, `qwen3.5-0.8b-q0`, `qwen3.5-0.8b-q2-ord`) as MOBench-compatible `OrganismSpec` records pinned to:

- **MOBench upstream:** [`fa41f2d4e749`](https://github.com/science-of-model-organisms/mobench/tree/fa41f2d4e749939ae92ed59095a4f724826cd78a)
- **Canonical EvalMath harness & offline/fake qualification:** `MoralityLabAI/EvalMath` `experiments/loop_mo_bench_01/` (exact commit SHA recorded in [receipts/adapter_manifest.json](receipts/adapter_manifest.json))

**Evidence tier:** `offline_fake_harness_plumbing` only. Zero weights loaded, zero training, `$0.00` paid compute, and `fresh_sealed` (64 roots, `9202001..9202064`) remains **SEALED**.

## Test

```bash
python -m pytest mechinterp/bpd/experiments/loop_mo_bench_01/test_checkpoints_adapter.py -q
```
