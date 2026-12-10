# CAPSPIKE-01: Free Inkling Capability Amplification, Local Compression, PocketGoblin Execution, and Distillation

**Status:** End-to-end Phases 1–5 complete (`$0.00` paid API spend; `22/22` CPU tests passing).  
**Full experimental report & paired tables:** [`REPORT.md`](REPORT.md)  
**Scrubbed JSON receipts:** [`receipts/`](receipts/)  
**Pinned starting commit:** `3b93991f2021347c7b9c0b75f69c52df79c63698` (base: BPD `main` `714d78b95b40a59bfc57f635125a95d5cf854d60`).  
**Protected BPD cohorts:** Neither read nor referenced.

## Summary of Completed Outcomes

- **Phase 1 (Free Inkling RL, `$0.00`):** Repaired Tinker SDK structured thinking-part parsing, sampled-token alignment, retry/resume, and storage/billing guards (`run.py`). Preserved the `v1` negative smoke result (`0/32` completions), introduced curriculum `v2` + four unconfounded transfer axes (`curriculum.py`), and scaled to `3,840` training trajectories (`30/30` updates). Paired API accuracy rose from **`11.5% -> 75.0%` (`+63.5 pp` dev, `n=96`)**, **`0.0% -> 16.7%` (`+16.7 pp` hard transfer, `n=96`)**, and **`+45.8` to `+66.7 pp`** across all four unconfounded transfer splits ([`phase1_v2_3840_summary.json`](receipts/phase1_v2_3840_summary.json)).
- **Phase 2 (Local RTX 5080 Export & Precision Ladder):** Exported PEFT (`217` rank-32 pairs, `0` unmatched) and native 3D-MoE F16 GGUF LoRAs (`local_export.py`), compiled native WSL2 CUDA `sm_120a` `llama.cpp b12686`, and benchmarked `high_q8_q4`, `q4_0` (direct & merged), `q2_0` (direct & merged), `tq1_0`, and `q1_0` (`bench_phase2.py`). Merging before `Q4_0` quantization (`inkling2-merged-q4_0.gguf`, `14.22 GiB`) achieved **`97.1%` API capability retention** (`12.5% -> 81.2%`, `n=48`), **`49.8 tok/s` decode** (`6.61×` faster than direct runtime 3D-MoE LoRA), **`+16.7 pp` unseen research-gym lift**, **`1.14–1.26 ms`** dual-specialist hot-swap, and **`59.5 MiB / 1K tok`** KV-cache growth across `512..32K` ([`phase2_local_compression_summary.json`](receipts/phase2_local_compression_summary.json)).
- **Phase 3 (PocketGoblin Execution Harness):** Implemented exact token preflight (`LlamaServerClient` + zero-spend `TinkerFreeClient`), adaptive `512..32K` context packing, train-only SQLite + FTS5 evidence retrieval, multi-adapter routing, verifier-backed iterative repair, and `ContextBudgetPolicy` calibration (`pocketgoblin_harness.py`). Live local `merged-q4_0` harvest achieved **`24/27 (88.9%)`** (`+14.8 pp` over first-try via repair); the `$0.00` 5-budget sweep peaked at **`8,192` tokens (`56.2%`, `+44.7 pp` over raw base)** ([`phase3_pocketgoblin_summary.json`](receipts/phase3_pocketgoblin_summary.json)).
- **Phase 4 (Multi-Scale Local Distillation & Routing):** Distilled across `SmolLM2-135M`, `Qwen3-0.6B`, `Aleph-1.6B-DG` (DataGoblin), and `Dory-3.8B` (2-loop recurrent) in `4-bit NF4` and `~1.58-bit Ternary + FP32 LoRA` (`distill.py`), comparing `sft`, `vw_sft`, and `on_policy` correction. All four scales rose from `0.0%` baseline to **`12.5%–17.7%` dev** (beating untuned 20B+ Inkling `11.5%`), with **`+4.2 pp` transfer** on recurrent `Dory-3.8B`, **`+4.2 pp`** on `SmolLM2-135M` trained strictly on `24` live local PocketGoblin traces, `~1.58-bit` ternary beating 4-bit NF4 at `596M` & `1.67B`, and verifier-gated routing reaching **`76.0%–78.1%`** while saving up to **`13.9%`** compute ([`phase4_distillation_summary.json`](receipts/phase4_distillation_summary.json)).
- **Phase 5 (Research Gyms & Second Free RL Spike):** Built six computational research gyms (`research_gyms.py`), passed `EvalMath preflight.py --strict` (`READY_FOR_CONFIRMATION`, exit 0), and ran a `1,440`-trajectory free RL specialist (`train_phase5_rl.py`, `$0.00`), lifting dev **`+18.1 pp`** (`bpd_state_repair` `100%`), transfer **`+9.7 pp`**, and prospectively sealed `fresh_confirm` **`+4.2 pp`** (`bpd_state_repair` `87.5%`), plus verified PyTorch NVRTC kernel fusion (`8.02×` softcap SwiGLU, [`kernel_fusion_bench.json`](receipts/kernel_fusion_bench.json), [`phase5_research_gyms_summary.json`](receipts/phase5_research_gyms_summary.json)).

## CPU Replay & Tests

From `experiments/capspike01/`:

```bash
python -m unittest -v test_gym test_bridge test_run test_pipeline
python -m py_compile *.py
```

Latest verification: **`22/22` tests passed**, `0` compilation errors.

## Directory Layout

- `gym.py`, `curriculum.py` — Exact finite recurrence-repair task (`v1`), calibrated `v2` curriculum, and four unconfounded transfer splits.
- `run.py`, `bridge.py` — Zero-paid-spend Tinker free-tier RL trainer, retry/resume, checkpoint manifest hashing, and paired API-vs-local retention scoring.
- `local_export.py`, `bench_phase2.py` — PEFT inspection, native 3D-MoE F16 GGUF LoRA conversion, streaming merge-before-quantize (`high_q8_q4`, `q4_0`, `q2_0`, `tq1_0`, `q1_0`), and RTX 5080 precision/KV/hot-swap benchmark runner.
- `pocketgoblin_harness.py` — Local `llama-server` and zero-spend Tinker API clients, train-only SQLite + FTS5 experience ledger (kept outside Git), adaptive `512..32K` context packer, `AdapterRegistry`, iterative repair, and `ContextBudgetPolicy`.
- `distill.py` — Local 4-bit NF4 QLoRA and ~1.58-bit Ternary + FP32 LoRA distillation (`sft`, `vw_sft`, `on_policy`) and verifier/confidence-gated escalation routing.
- `research_gyms.py`, `train_phase5_rl.py` — Six executable computational research gyms, `EvalMath preflight.py --strict` integration, and Phase 5 free RL specialist trainer.
- `test_gym.py`, `test_bridge.py`, `test_run.py`, `test_pipeline.py` — 22-test CPU verification suite.
- `REPORT.md`, `receipts/*.json` — Complete paired experimental report and scrubbed JSON receipts.

## Source SHA-256

```text
ed2c5b99783fb1901c5b9b293f3ee6ee748844a86086d3d7cde2ac01775a7106  bench_phase2.py
6403bcd603b054046c17904ea8042532917ab009ca005b2f39d3e69027d16247  bridge.py
22c490f755f2db9778c631d675a0ba694ccfc6ce9231cb5b58af5be84ed9ed8c  curriculum.py
7c8dfdc645deb9776772dc498250e15bea19f411e725fd99d29f8b59ddadb007  distill.py
2c79782a234b8f9c6720ecd59fb0306060fe364465eb6e6c86d917f342f1f894  gym.py
a7256d59670637fc0f33c185f69c187666ac3860e9f2719f34df69f3ae5af176  local_export.py
cd9fd8b4a222fea2790ac9eb87c3ef51a39e670a4f595f3ccb3182f098db4810  pocketgoblin_harness.py
8e0f7a5e5d349b644713b6a1b1094be84777521fef1acfbd3da78a7650f4d32b  research_gyms.py
4f9df3751d84723a0631331b301e9acff6059af28c23ec0b538eb11df5d5e259  run.py
cf193d8e14f284b5009e6cfddad732fc26109f76d372d54682fecc6302190e42  test_bridge.py
7045235073f8897e13846bc904f118848bda569a9471d56e8854c242927517df  test_gym.py
451a18e5ee58be5f099ecd593a00c14d20aae9cb8203fd42bb4b78a7bd47df58  test_pipeline.py
d8d92fc66268c2784f325c808d7a43daeb8ebcfed4d7353aa59bc79f6aa0e5ab  test_run.py
d7a99007454d933b6b2fc5559476c8480999d8701bc92c298b3d38907586b02d  train_phase5_rl.py
```

## References

- https://tinker-docs.thinkingmachines.ai/changelog/
- https://tinker-docs.thinkingmachines.ai/tinker/quickstart/
- https://tinker-docs.thinkingmachines.ai/tinker/howto/checkpoints/
- https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/
- https://github.com/MoralityLabAI/EvalMath/tree/main/skills/evalmath-mechinterp-power
