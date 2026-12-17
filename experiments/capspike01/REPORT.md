# CAPSPIKE-01 Final Report: Free Inkling Capability Amplification, Local Compression, PocketGoblin Execution, Distillation, and Research Gyms

**Date:** 2026-12-10  
**Repository:** `MoralityLabAI/BPD`  
**Branch:** `research/capspike-01-20261209`  
**Pinned Starting Commit:** `3b93991f2021347c7b9c0b75f69c52df79c63698`  
**Total Paid API Expenditure:** **`$0.00`** (`billing_delta_usd = 0.0` across all Tinker free-tier RL, evaluation, and PocketGoblin runs)  
**Local Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (`16 GB` VRAM, CUDA `12.8`, `sm_120a`), WSL2 Ubuntu 24.04 (`llama.cpp` `b12686` native CUDA build)  
**Protected BPD Cohorts:** Untouched (`NC09`, `AMM03`–`AMM11`, `ARG-03-N`, `FSI-04` were neither read nor referenced)

---

## Executive Summary

CAPSPIKE-01 completed all five phases end to end at **`$0.00` paid API spend**, demonstrating an unbroken pipeline from free verifier-backed reinforcement learning on `thinkingmachines/Inkling-2-Mini:peft:65536:free`, through verified PEFT and GGUF export/compression on a single local RTX 5080 (`16 GB` VRAM), into PocketGoblin adaptive context management and experience harvesting, local multi-scale student distillation (`135M` → `596M` → `1.67B` DataGoblin → `3.8B` recurrent), and expansion to six computational research gyms gated by `EvalMath preflight.py --strict`.

| Milestone | Target | Measured Outcome | Receipt |
| :--- | :--- | :--- | :--- |
| **Phase 1: Free Inkling RL (`v2`)** | `>= +10 pp` dev, `+` transfer, `$0.00` | **`11.5% -> 75.0%` (`+63.5 pp` dev, `n=96`)**; transfer **`+16.7 pp`** (`n=96`); unconfounded transfer **`+45.8` to `+66.7 pp`**; `3,840` rollouts, `30/30` updates, `$0.00` | [`phase1_v2_3840_summary.json`](receipts/phase1_v2_3840_summary.json) |
| **Phase 2: Local RTX 5080 Export** | `>= 80%` API retention on RTX 5080 | **`q4_0_merged`: `12.5% -> 81.2%` (`+68.8 pp`, `97.1%` API retention, `n=48`)**, `49.8 tok/s` decode (`6.61×` faster than direct 3D-MoE LoRA), `14.18 GiB` VRAM, `+16.7 pp` unseen research gym lift; **`1.14–1.26 ms`** dual-specialist hot-swap; `59.5 MiB / 1K tok` KV growth (`512..32K`) | [`phase2_local_compression_summary.json`](receipts/phase2_local_compression_summary.json) |
| **Phase 3: PocketGoblin Harness** | `512..32K` sweep, retrieval, repair, ledger | Local `merged-q4_0` harvest **`24/27 (88.9%)`** (`+14.8 pp` over first-try via verifier repair, `24` train roots in SQLite+FTS5); `$0.00` API 5-budget sweep peaks at **`8192` (`56.2%`, `+44.7 pp` over raw base)**; adaptive repair **`43.8%`** (`5` repair wins) | [`phase3_pocketgoblin_summary.json`](receipts/phase3_pocketgoblin_summary.json) |
| **Phase 4: Multi-Scale Distillation** | Measurable gain in `100M / DG / ~3B` + routing | **14 runs across `135M`, `596M`, `1.67B` DataGoblin, `3.8B` Dory** (all `0.0%` base): up to **`+17.7 pp` dev** (`SmolLM2-135M`, `Dory-3.8B`), **`+4.2 pp` transfer** (`Dory-3.8B` recurrent), **`+4.2 pp` from just `24` live local PocketGoblin traces**, `~1.58-bit` ternary beating 4-bit NF4 at `596M` & `1.67B`, verifier-gated routing **`76.0%–78.1%`** (beating `75.0%` teacher, saving up to `13.9%` compute) | [`phase4_distillation_summary.json`](receipts/phase4_distillation_summary.json) |
| **Phase 5: 6 Research Gyms + 2nd RL** | EvalMath preflight + sealed `fresh_confirm` | `EvalMath preflight.py --strict` → **`READY_FOR_CONFIRMATION` (exit 0)**; `1,440`-rollout free RL (`$0.00`): **`+18.1 pp` dev** (`bpd_state_repair` `100%`), **`+9.7 pp` transfer**, **`+4.2 pp` prospectively sealed `fresh_confirm`** (`bpd_state_repair` `87.5%`), PEFT + GGUF LoRA exported | [`phase5_research_gyms_summary.json`](receipts/phase5_research_gyms_summary.json) |

---

## Phase 1: Free Inkling-2-Mini Capability Spike (`$0.00`)

### 1.1 SDK Compatibility, Zero-Spend Guards, and Curriculum Calibration

Live preflight against Tinker SDK (`0.40.1`) / Cookbook (`0.7.1`) verified free-tier eligibility (`billing_window_cost_usd = 0.0`, `storage_rate_usd_per_gb_month = 0.0`) for `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Three runtime issues in the initial source bundle were diagnosed and repaired in [`run.py`](run.py):

1. **Structured thinking-part parsing:** `TmlV0Renderer.parse_response()` returns structured content parts (`{"type": "thinking", ...}` and `{"type": "text", ...}`); updated `parse_sequence()` to separate reasoning trace character counts from graded final assistant text.
2. **Sampled-token alignment & retry/resume:** Fixed sampled logprob/mask alignment for `importance_sampling` RL updates, added exponential-backoff retry for transient `HTTP 429`/`5xx` rate limits, and added step-atomic JSONL + optimizer-state resume.
3. **Preserved negative result (`smoke_v1_negative`):** The original `v1` curriculum (`n in {4,5}, p in {5,7}, steps=3`) produced **`0/32` completions and `0` mixed-reward groups** at `max_tokens=2048` (`mean_output_tokens = 2048.0`, [`smoke_v1_negative.json`](receipts/smoke_v1_negative.json)), yielding `0` RL updates. Diagnostic calibration probes ([`calibration_probes.json`](receipts/calibration_probes.json)) showed that `v1` still yielded only `2/32` (`6.25%`) even at `max_tokens=4096`.

To establish healthy reward diversity without changing the exact verifier or mathematical structure, we constructed curriculum `v2` ([`curriculum.py`](curriculum.py)): `n in {3,4}, p in {3,5}, steps=2` for `train`/`dev`, plus a hard confounded `transfer` (`n=5, p=7, steps=2, kv_rev`) and four **unconfounded single-axis transfer splits** (`transfer_fmt`, `transfer_mod`, `transfer_dim`, `transfer_steps`). Calibration on `v2` immediately yielded `37.5%` solve rate and `50%` mixed groups (`smoke_v2_1step`: `9/32` solved, `7/8` mixed groups, `1` clean optimizer update, [`smoke_v2_1step.json`](receipts/smoke_v2_1step.json)).

### 1.2 Full 3,840-Trajectory Free RL Run (`capspike01-v2-3840`)

Trained rank-32 LoRA (`lr = 5e-5`, `temperature = 0.7`, `effort = 0.3`, `max_tokens = 2048`, `30` rounds × `32` roots × `4` rollouts = **`3,840` training trajectories**, `30/30` optimizer updates, **`billing_delta_usd = 0.0`**).

| Split | Description | `n` | `base_api` | `tuned_api` | Gain | Mean Output Tokens (`base -> tuned`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`dev`** | Primary in-distribution (`n in {3,4}, p in {3,5}, s=2`) | 96 | 11/96 (11.5%) | **72/96 (75.0%)** | **+63.5 pp** | `2002.2 -> 1239.6` (`-38.1%`) |
| **`transfer`** | Hard confounded OOD (`n=5, p=7, s=2, kv_rev`) | 96 | 0/96 (0.0%) | **16/96 (16.7%)** | **+16.7 pp** | `2048.0 -> 1966.2` |
| **`transfer_fmt`** | Unconfounded prompt format shift (`kv_rev`) | 48 | 15/48 (31.2%) | **37/48 (77.1%)** | **+45.8 pp** | `1934.8 -> 1091.1` |
| **`transfer_mod`** | Unconfounded modulus shift (`p=7`) | 48 | 3/48 (6.2%) | **35/48 (72.9%)** | **+66.7 pp** | `2018.4 -> 1330.8` |
| **`transfer_dim`** | Unconfounded dimension shift (`n=5`) | 48 | 0/48 (0.0%) | **22/48 (45.8%)** | **+45.8 pp** | `2048.0 -> 1621.0` |
| **`transfer_steps`** | Unconfounded recurrence depth shift (`steps=3`) | 48 | 2/48 (4.2%) | **29/48 (60.4%)** | **+56.2 pp** | `2031.3 -> 1502.3` |

### 1.3 Exported Adapter Anatomy and Integrity

- **PEFT Export (`capspike01-v2-3840-final`):** `adapter_model.safetensors` (`1,484,522,693` bytes, SHA-256 `a114971c9f55cb425e0680ece2f0aa191640601b338dbdee4bd8b775a083fe35`), `adapter_config.json` (`934` bytes, SHA-256 `7c4821f8f443de1d52d092093c5bdb57bafcfe431bd83b0c28b51852283a86bd`).
- **Tensor structure:** `434` F32 tensors (`217` rank-32 pairs, `r=32, alpha=32, scaling=1.0`) covering all 24 layers' dense attention (`wq_du`, `wk_dv`, `wv_dv`, `wo_ud`, `wr_du`, `gate_attn`), `lm_head` (`output.weight`), and 3D MoE experts (`w1`, `w3`, `w2`). Exact inspection confirmed shared `w1.lora_A == w3.lora_A` (`max_abs_diff = 0.0`, shape `(1, 32, 2304)` across 128 experts), allowing lossless rank-32 fused GGUF `ffn_gate_up_exps` projection.
- **Native GGUF LoRA (`capspike01-v2-3840-lora-f16.gguf`):** `1.525 GiB`, SHA-256 `18cb5638076d3a742392a5151078bbad5ae05d909a03224b289ef329fe187d54`, `193` fused GGUF LoRA pairs, `0` unmatched keys, exported in `28.83 s` via [`local_export.py`](local_export.py).
- **Platform constraint discovered:** Tinker `external_weights` checkpoints cannot be passed to `create_sampling_client()` (`400 BadRequestError`: sampling requires `sampler_weights`), reinforcing the necessity of local GGUF delivery in Phase 2.

---

## Phase 2: Local Export, Compression, and RTX 5080 Precision Ladder

### 2.1 Local Delivery Engineering & Root-Cause Fixes

1. **Native WSL2 `sm_120a` build:** Compiled `llama.cpp` `b12686` (`CUDA 12.8`, `-march=native`) directly inside WSL2 ext4 (`llama-server` + `libggml-base.so`), reducing GGUF load latency from `4+ min` over Windows 9P to `14–29 s`.
2. **`LazyNumpyTensor` zero-read bug fix:** Under `eager=False`, `gguf-py` passed lazy wrappers for dense tensors (`token_embd`, `output`, `attn_*`); calling `np.ascontiguousarray()` before materializing produced all-zero weights (`std = 0.0`, `"GGGG..."` output). Fixed in [`local_export.py`](local_export.py) via `LazyNumpyTensor.to_eager` + `LazyTorchTensor.to_eager` (verified `max_abs_diff = 0.0` against official `conversion/inkling2.py`) plus a mandatory post-write integrity guard requiring finite `std > 1e-5` on embedding, attention, MoE, and output tensors.
3. **Chat template parity:** `chat_template.jinja` defaults to `reasoning_effort=0.9` unless `chat_template_kwargs: {"reasoning_effort": 0.3}` is passed, and `llama-server` uses `reasoning_budget_tokens`. Both were aligned with the Tinker renderer in [`pocketgoblin_harness.py`](pocketgoblin_harness.py) and [`bench_phase2.py`](bench_phase2.py).

### 2.2 Precision Ladder: Direct LoRA Attachment vs Merge-Before-Quantization

All local models were evaluated on identical paired roots (`temperature=0.7`, `reasoning_effort=0.3`, `max_tokens=2048` on coherent tiers) against their **same-precision untuned local baseline** and the **paired cloud API contrast** (`base_api -> tuned_api`) on the exact same root subset ([`phase2_local_compression_summary.json`](receipts/phase2_local_compression_summary.json)).

| Precision & Delivery Mode | GGUF Size (GiB) | CPU MoE Layers | Paired `dev` Base → Tuned | Local Gain | API Retention | `transfer` Base → Tuned | Unseen Gyms Base → Tuned | Peak VRAM (MiB) | Peak RSS (MiB) | Prefill (tok/s) | Decode (tok/s) | Switch (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`high_q8_q4` (direct LoRA)** | `16.42` + `1.53` | 8 | `1/8 (12.5%) -> 6/8 (75.0%)` | `+62.5 pp` | `71.4%` (`n=8`) | — | `4/4 (100%)` (tuned) | `14,980` | `8,007` | `72.5` (base `135.7`) | `3.48` (base `17.55`) | `1.54` |
| **`q4_0_merged` (WINNER)** | **`14.22`** | **2** | **`6/48 (12.5%) -> 39/48 (81.2%)`** | **`+68.8 pp`** | **`97.1%` (`n=48`)** | **`0/24 -> 3/24 (12.5%)`** (`75.0%` ret) | **`14/18 (77.8%) -> 17/18 (94.4%)`** (`+16.7 pp`) | **`14,180`** | **`2,237`** | **`287.9`** | **`49.83`** | `0` (merged) |
| **`q4_0_direct_lora`** | `14.22` + `1.53` | 5 | `2/12 (16.7%) -> 9/12 (75.0%)` | `+58.3 pp` | `63.6%` (`n=12`) | — | — | `13,612` | `4,233` | `136.0` | `7.54` | `1.50` |
| **`q2_0_direct_lora`** (`2.25 bpw`) | `7.82` + `1.53` | 0 | `0/16 -> 0/8 (0.0%)` | `0.0 pp` | `0.0%` | `0/4` | `0/4` | `9,828` | `2,722` | `183.7` | `8.04` | `1.32` |
| **`q2_0_merged`** (`2.25 bpw`) | `7.82` | 0 | `0/16 -> 0/8 (0.0%)` | `0.0 pp` | `0.0%` | `0/4` | `0/4` | `8,372` | `2,745` | `314.4` (`363.5` tr) | `59.51` (`77.17` tr) | `0` (merged) |
| **`tq1_0_base` / `tq1_0_merged`** (`1.69 bpw`) | `5.67` | 0 (CPU fallback) | `0/8 -> 0/8 (0.0%)` | `0.0 pp` | `0.0%` | `0/4` | `0/4` | `2,794` | `4,433` | `70.9 / 56.8` | `24.64 / 22.48` | `0` |
| **`q1_0_base`** (`1.125 bpw`) | `4.61` | 0 | `0/8 (0.0%)` | — | `0.0%` | `0/4` | `0/4` | `4,976` | `1,142` | `372.5` | `70.36` | — |
| **`q1_0_direct_lora`** (`1.125 bpw`) | `4.61` + `1.53` | 0 | `0/4 (0.0%)` | `0.0 pp` | `0.0%` | `0/2` | `0/4` | `6,540` | `1,182` | `226.2` | `8.43` | — |

**Key Phase 2 Findings:**

1. **Merge-Before-Quantization is decisive for 3D-MoE looped serving:** Merging all `217/217` LoRA pairs (`145` dense + `72` experts, `0` unmatched) prior to `Q4_0` quantization (`inkling2-merged-q4_0.gguf`, SHA-256 `3f94d96043a61d3a73ca058aba6ce69f288b15776c425b1ef6a9d20e6a19215c`) achieved **`97.1%` API capability retention** (`39/48 = 81.2%`, matching cloud `tuned_api` `39/48` exactly!), cut mean output tokens `-41.3%` (`2015.8 -> 1184.0`), and delivered **`6.61×` faster decode (`49.83` vs `7.54 tok/s`)** and `-2.0 GiB` lower RSS than direct runtime LoRA attachment. Across all bitwidths (`q4_0`, `q2_0`, `q1_0`), runtime 3D-MoE `build_lora_mm_id` across 48 looped passes imposed a **`6.6×–9.9×` decode latency penalty** and `+1.53 GiB` VRAM overhead.
2. **Positive cross-domain generalization without forgetting:** On 18 unseen research gym tasks (`loop_routing`, `molt_kv_opt`, `bpd_state_repair`), `q4_0_merged` improved over `base_q4_0` from `14/18 (77.8%)` to **`17/18 (94.4%, +16.7 pp)`**, lifting unseen `bpd_state_repair` from `2/6 (33.3%)` to `5/6 (83.3%)`.
3. **Sub-2ms multi-specialist hot-swap:** Loading **both** `capspike01-v2-3840-lora-f16.gguf` (Phase 1) and `capspike01-phase5-research-lora-f16.gguf` (Phase 5) simultaneously on `base-q4_0` (`ncm=8`, `14,160 MiB` VRAM, `15.02 s` load) switched active specialists in **`1.14 ms` (Phase 1)**, **`1.26 ms` (Phase 5)**, and **`1.11 ms` (base)** via `/lora-adapters`.
4. **Sharp 2-bit / 1-bit RTN quantization cliff:** Post-training RTN quantization without importance-matrix calibration or QAT collapses Inkling-2-Mini's 3-pass looped MoE at `<= 2.25 bpw` (`0/8` on `q2_0`, `tq1_0`, and `q1_0` for both base and merged/direct-LoRA). Additionally, `llama.cpp b12686` lacks a CUDA `MUL_MAT_ID` kernel for `TQ1_0`, silently falling back to CPU execution for MoE weights (`2,794 MiB` VRAM / `4,433 MiB` RAM, `24.6 tok/s`), whereas `Q1_0` executes 100% on CUDA (`4,976 MiB` VRAM, `70.4 tok/s`).

### 2.3 KV-Cache Scaling Across `512` to `32,768` Context (`100% GPU`, `q2_0_merged`)

| Context Size | Prompt Tokens | `vram_delta` (MiB) | Peak VRAM (MiB) | RSS (MiB) | Prefill (tok/s) | Decode (tok/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `233` | `7,926` | `8,042` | `1,315.5` | `275.2` | `50.64` |
| `2,048` | `1,361` | `8,118` | `8,346` | `1,642.9` | `603.7` | `58.92` |
| `8,192` | `5,547` | `8,482` | `8,710` | `1,653.7` | `684.3` | `54.52` |
| `16,384` | `11,113` | `8,936` | `9,164` | `1,658.6` | `627.6` | `51.06` |
| `32,768` | `22,245` | `9,844` | `10,072` | `1,674.9` | `645.0` | `40.56` |

Total KV-cache growth from `512` to `32,768` tokens (`+32,256` tokens) is only **`+1,918 MiB` (`59.5 MiB / 1K tokens`, `60.9 KiB/token`)**, sustaining `645 tok/s` prefill and `40.6 tok/s` decode even at `22,245` prompt tokens while leaving `~5.8 GiB` VRAM headroom.

---

## Phase 3: PocketGoblin Harness, Adaptive Context Packing, and Experience Harvesting

Implemented in [`pocketgoblin_harness.py`](pocketgoblin_harness.py) with exact token preflight (`/apply-template` + `/tokenize` for local `LlamaServerClient` and `TmlV0Renderer` exact token counting for zero-spend `TinkerFreeClient`), train-only SQLite + FTS5 BM25 evidence retrieval (`ExperienceLedger`, strictly persisted outside Git), multi-adapter routing (`AdapterRegistry` mapping `v1/v2/v2m` → `lora_index=0` and `bpd_state_repair/mech_intervention/triton_quant_opt` → `lora_index=1`), observable-only verifier diagnosis (`TRUNCATED`, `FORMAT_ERROR`, `LENGTH_ERROR`, `TRACE_MISMATCH`, `NON_MINIMAL_CARDINALITY` — zero oracle leakage), iterative repair, and `ContextBudgetPolicy` calibration ([`phase3_pocketgoblin_summary.json`](receipts/phase3_pocketgoblin_summary.json)).

### 3.1 Live Local `merged-q4_0` Harvest & Iterative Repair

Running `pocketgoblin_harness.py` live against our local `97.1%`-retention `inkling2-merged-q4_0.gguf` (`ctx=8192`, `start_budget=2048`, `max_repairs=1`, FTS5 retrieval active after root 6):
- **Solved:** **`24 / 27 (88.9%)`** verified train episodes (`20 / 27 = 74.1%` first-try + **`4` iterative verifier-repair wins** = **`+14.8 pp` lift** over first-try specialized Inkling).
- **Experience ledger:** `34` attempts logged; **`24` strictly train-split verified solutions** indexed in FTS5 and exported via `ledger.export_verified_train_jsonl()` for Phase 4 local-teacher distillation (zero dev/transfer contamination verified by unit tests and SQLite isolation).

### 3.2 Five-Budget Sweep (`512..32K`) and Adaptive Escalation (`$0.00` Free Tinker API)

Using the `24` FTS5-indexed train solutions harvested above plus `ContextBudgetPolicy` calibrated from train receipts (`n=3` → `2048`, `n=4` → `32768`), we swept all five required context budgets on `v2/dev` (`n=16` paired roots each) and adaptive policy + 2-step repair (`dev` `n=16`, `transfer` `n=16`) on untuned `Inkling-2-Mini` via `TinkerFreeClient` (`billing_delta_usd = 0.0`):

| Configuration | Split (`n`) | Solved | Accuracy | First-Try | Repair Wins | Mean Prompt Tok | Mean Output Tok | Mean Total Tok | Mean Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Fixed `512`** (no repair) | `dev` (16) | 0/16 | `0.0%` | 0 | 0 | `282.5` | `197.5` | `480.0` | `3.47` |
| **Fixed `2,048`** (`1` repair + FTS5) | `dev` (16) | 1/16 | `6.2%` | 1 | 0 | `868.2` | `3,033.5` | `3,901.7` | `15.39` |
| **Fixed `8,192` (SWEET SPOT)** (`1` repair + FTS5) | `dev` (16) | **9/16** | **`56.2%`** | **7** | **2** | `1,063.6` | `3,100.8` | `4,164.4` | `18.01` |
| **Fixed `16,384`** (`1` repair + FTS5) | `dev` (16) | 6/16 | `37.5%` | 3 | 3 | `1,258.8` | `3,663.3` | `4,922.1` | `17.50` |
| **Fixed `32,768`** (`1` repair + FTS5) | `dev` (16) | 6/16 | `37.5%` | 5 | 1 | `1,159.3` | `3,364.8` | `4,524.1` | `16.07` |
| **Adaptive Policy + Escalation** (`2` repairs) | `dev` (16) | **7/16** | **`43.8%`** | 2 | **5** | `1,826.6` | `5,087.8` | `6,914.4` | `32.84` |
| **Adaptive Policy + Escalation** (`2` repairs) | `transfer` (16) | 0/16 | `0.0%` | 0 | 0 | `2,046.3` | `5,771.0` | `7,817.3` | `39.21` |

**Finding:** Context scaling is **non-monotonic** for untuned Inkling-2-Mini. `512` starves reasoning (`0%`), `2048` still truncates (`6.2%`), and **`8192` hits a sharp minimum-sufficient-context optimum (`56.2%`, `+44.7 pp` over raw `base_api` `11.5%`)**, outperforming `16K` and `32K` (`37.5%`) while using fewer tokens (`4,164` vs `4,922`). Across the entire ledger (`264` total attempts, `53` solved), verifier-backed iterative repair contributed **`15` repair wins**.

---

## Phase 4: Multi-Scale Local Student Distillation & Escalation Routing

All four local student architectures started at **`0/96 (0.0%)`** on both `v2/dev` and `v2/transfer` across both 4-bit NF4 and ~1.58-bit ternary bases (`8/8` verified untuned baselines in [`phase4_distillation_summary.json`](receipts/phase4_distillation_summary.json)). Students were trained in [`distill.py`](distill.py) with FP32 trainable LoRA adapters and FP32 AdamW optimizer state on strictly train-only verifier-checked algebraic adjoint traces (`751` deduplicated verified Phase 1 Inkling RL roots, plus a `24`-root end-to-end live local PocketGoblin harvest run).

### 4.1 Complete 14-Run Distillation & Routing Matrix

| Student (Params / Arch) | Quant Mode | Objective / Corpus (`n`) | `dev` (`n=96`) | `transfer` (`n=96`) | Peak VRAM (MiB) | Verifier-Gated Routing Acc | Compute Saved | Confidence-Gated Acc (0.85) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Teacher (`tuned_api`)** | Cloud API | RL Reference | `72/96 (75.0%)` | `16/96 (16.7%)` | — | `75.0%` (baseline) | `0.0%` | — |
| **Untuned `Inkling-2-Mini`** | Cloud API | Untuned 20B+ Base | `11/96 (11.5%)` | `0/96 (0.0%)` | — | — | — | — |
| `SmolLM2-135M` (`135M`) | `nf4` | `vw_sft` / **Local PG only (`n=24`)** | **`4/96 (4.2%)`** | `0/96 (0.0%)` | `2,326` | `76.0%` | `3.4%` | `75.0%` (`-0.7%`) |
| `SmolLM2-135M` (`135M`) | `nf4` | `sft` / verified trace (`751`) | `13/96 (13.5%)` | `0/96 (0.0%)` | `5,363` | `77.1%` | `11.1%` | `75.0%` (`-0.6%`) |
| `SmolLM2-135M` (`135M`) | `nf4` | `sft` / canonical answer (`751`) | `15/96 (15.6%)` | `0/96 (0.0%)` | `3,805` | **`78.1%`** | `12.6%` | `75.0%` (`-0.1%`) |
| `SmolLM2-135M` (`135M`) | `nf4` | `vw_sft` / verified trace (`751`) | `16/96 (16.7%)` | `0/96 (0.0%)` | `5,363` | `76.0%` | `13.4%` | `75.0%` (`-0.6%`) |
| `SmolLM2-135M` (`135M`) | `nf4` | `on_policy` / verified trace (`751`) | **`17/96 (17.7%)`** | `0/96 (0.0%)` | `5,363` | `76.0%` | **`13.9%`** | `75.0%` (`-0.6%`) |
| `SmolLM2-135M` (`135M`) | **`ternary_1bit`** (`20.4 MiB`) | `vw_sft` / verified trace (`751`) | `14/96 (14.6%)` | `0/96 (0.0%)` | **`4,531`** (`-832`) | `77.1%` | `12.1%` | `75.0%` (`-0.6%`) |
| `Qwen3-0.6B` (`596M`) | `nf4` | `sft` / verified trace (`751`) | `12/96 (12.5%)` | **`1/96 (1.0%)`** | `5,644` | **`78.1%`** | `8.7%` | `75.0%` (`-0.9%`) |
| `Qwen3-0.6B` (`596M`) | `nf4` | `vw_sft` / verified trace (`751`) | `12/96 (12.5%)` | `0/96 (0.0%)` | `5,644` | — (stdout receipt) | — | — |
| `Qwen3-0.6B` (`596M`) | **`ternary_1bit`** (`83.9 MiB`) | `vw_sft` / verified trace (`751`) | **`13/96 (13.5%)`** | **`1/96 (1.0%)`** | **`5,278`** (`-366`) | `77.1%` | `9.0%` | `75.0%` (`-1.0%`) |
| `Aleph-1.6B-DG` (`1.67B` DG) | `nf4` | `sft` / verified trace (`751`) | `14/96 (14.6%)` | `0/96 (0.0%)` | `7,915` | `76.0%` | `12.8%` | `75.0%` (`-0.6%`) |
| `Aleph-1.6B-DG` (`1.67B` DG) | `nf4` | `vw_sft` / verified trace (`751`) | `14/96 (14.6%)` | `0/96 (0.0%)` | `7,915` | `76.0%` | `12.4%` | `75.0%` (`-0.6%`) |
| `Aleph-1.6B-DG` (`1.67B` DG) | `nf4` | `on_policy` (`s1=12/96 -> 14/96`) | `14/96 (14.6%)` | `0/96 (0.0%)` | `7,915` | `77.1%` | `11.9%` | `75.0%` (`-0.6%`) |
| `Aleph-1.6B-DG` (`1.67B` DG) | **`ternary_1bit`** (`298 MiB`) | `vw_sft` / verified trace (`751`) | **`15/96 (15.6%)`** | `0/96 (0.0%)` | `9,376` | `76.0%` | `12.8%` | `75.0%` (`-0.6%`) |
| **`Dory-3.8B` (`3.98B` 2-loop)** | **`nf4`** | **`vw_sft` / verified trace (`751`)** | **`17/96 (17.7%)`** | **`4/96 (4.2%)`** | **`6,670`** | **`76.0%`** | **`12.9%`** | `75.0%` (`-0.6%`) |

### 4.2 Key Phase 4 Scientific Findings

1. **Sub-1B & 135M distilled students beat untuned 20B+ Inkling-2-Mini:** Every student family beat untuned 20B+ `Inkling-2-Mini` (`11.5%`), peaking at **`17.7%` (`+6.2 pp` above untuned 20B+ base)** for both `SmolLM2-135M` (`0.6%` of teacher parameters!) and `Dory-3.8B`.
2. **End-to-end local closed loop verified:** Training `SmolLM2-135M` exclusively on the **`24` live local `merged-q4_0` PocketGoblin SQLite traces** lifted accuracy from `0/96` to **`4/96 (4.2%, +4.2 pp)`** in `96.9 s` (`2,326 MiB` VRAM), confirming data-scaling continuity (`0%` → `4.2%` at `n=24` → `17.7%` at `n=751`).
3. **~1.58-bit ternary base + FP32 LoRA matches or beats 4-bit NF4:** With frozen per-channel absmean `{-1, 0, +1}` base weights paired with FP32 trainable LoRA and FP32 AdamW, **`ternary_1bit` beat 4-bit NF4 by `+1.0 pp` on both `Qwen3-0.6B` (`13.5%` vs `12.5%`, `-366 MiB` VRAM) and `Aleph-1.6B-DG` DataGoblin (`15.6%` vs `14.6%`)**, and saved `-832 MiB` VRAM on `SmolLM2-135M` (`14.6%`). On `Dory-3.8B`, `ternary_1bit` converged cleanly over Epochs 1–2 (`loss 1.9815 -> 0.4773`, `6,186 MiB` VRAM = `-484 MiB` vs NF4) before a transient WSL2 WDDM TDR `cudaErrorUnknown` interrupted Epoch 3 (preserved as a diagnostic receipt).
4. **Recurrent student architecture unlocks 4× stronger OOD transfer:** `Dory-3.8B` (`n_recurrent_loops=2`) achieved **`4/96 (4.2%)`** on unseen `n=5, p=7, kv_rev` transfer — **4× higher** than any non-recurrent student (`0/96` on `SmolLM2-135M` and `Aleph-1.6B-DG`, `1/96` on `Qwen3-0.6B`) — and lowest training loss (`0.2875` in 3 epochs).
5. **Closed-loop on-policy correction lift:** On `SmolLM2-135M`, `on_policy` beat `vw_sft` and `sft` (`17.7% > 16.7% > 13.5%`). On `Aleph-1.6B-DG`, explicit Stage 1 → Stage 2 instrumentation directly measured **`12/96 -> 14/96 (+2.1 pp)`** post-escalation self-improvement from harvesting and re-fitting student failures.
6. **Verifier-gated escalation beats the teacher alone while cutting compute:** Across all runs, verifier-gated student → specialized-Inkling routing reached **`76.0%–78.1%` accuracy** (exceeding teacher-only `75.0%` by **`+1.0` to `+3.1 pp`** via complementary error profiles!) while saving **`8.7%–13.9%`** total inference compute. By contrast, uncalibrated confidence gating (`threshold = 0.85`) escalated `100%` of roots (`-0.6%` compute), demonstrating the necessity of executable verifiers for small-student routing.
7. **Tokenizer/EOS diagnostic preserved:** Initial `Qwen3-0.6B` training (without explicit `\n` + `[eos_token_id]`) yielded `0/96` strict (`7/96` exact mask prefix) because the frozen `lm_head` glued post-answer tokens onto `Answer: <mask>` instead of emitting chat token `<|im_end|>`. Fixing target termination in [`distill.py`](distill.py) immediately restored strict accuracy to `12/96–13/96` (`+12.5–13.5 pp`).

---

## Phase 5: Research Gym Expansion, EvalMath Preflight, and Second Free RL Specialist

Built six executable research gyms with exact finite oracles and distinct `train`/`dev`/`transfer`/`fresh_confirm` splits in [`research_gyms.py`](research_gyms.py) and trained a second specialist adapter via [`train_phase5_rl.py`](train_phase5_rl.py) (`$0.00`, `billing_delta_usd = 0.0`, [`phase5_research_gyms_summary.json`](receipts/phase5_research_gyms_summary.json)).

### 5.1 Six-Gym Untuned Baseline & EvalMath Preflight

- **Saturated at baseline (kept for regression monitoring):** `loop_routing` (`100% dev / 100% transfer`), `exp_design_alloc` (`100% / 100%`), `molt_kv_opt` (`100% / 87.5%`).
- **Non-saturated RL targets:** `bpd_state_repair` (`62.5% / 62.5%`), `mech_intervention` (`62.5% / 31.2%`), `triton_quant_opt` (`25.0% / 18.8%`).
- **EvalMath Mechanistic Preflight (`preflight.py --strict`):** Executed on `64` independent `mech_intervention` train worlds **before** evaluating prospectively sealed `fresh_confirm`: `mean_pilot_effect = 0.2419`, `pilot_world_sigma = 0.0617`, `observed_worst_sham = 0.12`, `approx_resolvable_effect = 0.1438`, `approx_worlds_for_80pct_power = 6`, exit code **`0`**, decision **`READY_FOR_CONFIRMATION`**.

### 5.2 Second Free RL Specialist (`capspike01-phase5-research`, `1,440` trajectories, `$0.00`)

| Gym Family | `dev` (`n=24/fam`) Base → Tuned | `transfer` (`n=24/fam`) Base → Tuned | Prospectively Sealed `fresh_confirm` (`n=24/fam`) Base → Tuned |
| :--- | :---: | :---: | :---: |
| **`bpd_state_repair`** | `16/24 (66.7%) -> 24/24 (100.0%)` (**+33.3 pp**) | `17/24 (70.8%) -> 22/24 (91.7%)` (**+20.8 pp**) | `18/24 (75.0%) -> 21/24 (87.5%)` (**+12.5 pp**) |
| **`mech_intervention`** | `15/24 (62.5%) -> 15/24 (62.5%)` (`avg_out 475 -> 433`) | `6/24 (25.0%) -> 6/24 (25.0%)` | `5/24 (20.8%) -> 5/24 (20.8%)` |
| **`triton_quant_opt`** | `4/24 (16.7%) -> 9/24 (37.5%)` (**+20.8 pp**) | `0/24 (0.0%) -> 2/24 (8.3%)` (**+8.3 pp**) | `0/24 (0.0%) -> 0/24 (0.0%)` (100% truncated at 1536 tok) |
| **Overall (`n=72/split`)** | **`35/72 (48.6%) -> 48/72 (66.7%)` (+18.1 pp)** | **`23/72 (31.9%) -> 30/72 (41.7%)` (+9.7 pp)** | **`23/72 (31.9%) -> 26/72 (36.1%)` (+4.2 pp)** |

- **Exported Phase 5 Specialist:** `adapter_model.safetensors` SHA-256 `dc2b3c996a5bb2440f6537cf0f39a24ad864c27be8d5bc5715a2965189e596e6`; native GGUF LoRA `capspike01-phase5-research-lora-f16.gguf` (`1.525 GiB`, SHA-256 `40f10e60dc635dd7e1b7c7ff563868efa7f37c920df7846a9d09ea8f94926cfc`, `193` pairs, `0` unmatched), verified live in the `1.14–1.26 ms` dual-specialist hot-swap test.
- **RTX 5080 Kernel Fusion Verification ([`kernel_fusion_bench.json`](receipts/kernel_fusion_bench.json)):** `triton 3.7.1` `cuda_utils.load_binary` raised `SIGILL/SIGSEGV` on WSL2 Blackwell `sm_120` (preserved as an environment limitation); verified PyTorch NVRTC fusion achieved **`8.02×` speedup** on `softcap_swiglu` (`0.240 ms -> 0.0299 ms`, `max_abs_err = 0.0`) and **`1.31×` speedup** on `ternary_158bit_gemv` (`0.1247 ms -> 0.0952 ms`).

---

## Negative Results, Bottlenecks, and Unresolved Limitations

1. **Sub-3-bit RTN quantization cliff (`Q2_0`, `TQ1_0`, `Q1_0`):** Post-training round-to-nearest quantization at `<= 2.25 bpw` collapses Inkling-2-Mini's 3-pass looped MoE (`0/8` accuracy) even when dense attention/embedding/output weights stay at `Q4_0`/`Q8_0`/`F32`. Solving sub-2-bit local Inkling requires importance-matrix (`imatrix`) quantization or quantization-aware post-training.
2. **Runtime 3D-MoE LoRA throughput bottleneck (`6.6×–9.9×`):** Applying unfused F16 GGUF LoRA dynamically across 48 looped MoE passes drops RTX 5080 decode from `49.8–77.2 tok/s` to `6.9–8.4 tok/s`. Merge-before-quantization resolves throughput (`49.8 tok/s`, `97.1%` retention) at the cost of per-specialist GGUF storage, while dynamic LoRA remains useful for `~1.2 ms` multi-specialist hot-swapping when latency allows.
3. **`TQ1_0` CUDA MoE fallback & Triton `sm_120` WSL2 SIGILL:** `llama.cpp b12686` lacks a CUDA `MUL_MAT_ID` kernel for `TQ1_0` (CPU fallback `24.6 tok/s`), and `triton 3.7.1` fails `load_binary` under WSL2 Blackwell `sm_120`.
4. **Student-to-teacher capability gap (`17.7%` vs `75.0%`) & `triton_quant_opt` truncation:** Distilled local students (`135M–3.8B`) achieved `+13.5` to `+17.7 pp` over `0%` base and surpassed untuned 20B+ Inkling (`11.5%`), yet remain below the RL-specialized 20B+ teacher (`75.0%`) on 4-variable modular elimination due to `751`-example corpus size and single-pass greedy decoding; scaling PocketGoblin verified harvest to `5K–10K` trajectories plus verifier-guided multi-step student search is the clearest next lever. Similarly, `triton_quant_opt` `fresh_confirm` hit `0/24` due to `100%` truncation at the `1536`-token cap.
5. **Host Windows/WSL2 operational constraints encountered & resolved:** Windows idle GPU `P8` power-state throttling (`180 MHz / 20 W`) increased unattended wall times; `D:` host drive exhaustion (`0.02 GB` free during `high_q8_q4` build) caused a temporary ext4 read-only remount (recovered cleanly via `wsl --shutdown` with zero data loss and all remaining outputs routed off-VHDX); `Dory-3.8B ternary_1bit` hit a transient WSL2 WDDM TDR `cudaErrorUnknown` during Epoch 3 after converging through Epoch 2 (`loss 0.4773`, `-484 MiB` VRAM vs NF4).
6. **Student checkpoints used vs prompt targets:** No standalone `450M` DataGoblin safetensors checkpoint was present on local disk (local HF cache held evaluation JSONs only for `aleph-direct-a-400m-gold-v1` and incomplete shards for `Qwen3-4B`); we therefore evaluated both **`Qwen3-0.6B` (`596M`)** and **`Aleph-1.6B-DG` (`1.67B` DataGoblin)** alongside **`SmolLM2-135M` (`135M`)** and **`Dory-3.8B` (`3.98B` recurrent)**.

---

## Verification, Test Status, and Reproducibility

### Unit & Compilation Verification
- **Command:** `python -m unittest -v test_gym test_bridge test_run test_pipeline && python -m py_compile *.py`
- **Result:** **`22/22` tests passed**, `0` syntax errors, `0` skipped. Covers exact finite oracles across `1,152` `v1` roots (`31,744` candidate masks), all `v2` + unconfounded transfer splits, free-only/storage guards, retry/backoff, structured thinking-part parsing, PocketGoblin adaptive escalation/repair + train-only SQLite/FTS5 isolation + `AdapterRegistry` Phase 1/5 routing, distillation corpus/trace exactness, escalation routing accounting, and all six Phase 5 research gyms (`train`/`dev`/`transfer`/`fresh_confirm`).
- **Privacy & scrub audit:** All tracked code, documentation, and `receipts/*.json` files were audited and verified free of local user paths, API keys, private Tinker checkpoint URIs, model weights, and sealed BPD cohort references.

### Source & Receipt Inventory (SHA-256)

| File | SHA-256 | Role |
| :--- | :--- | :--- |
| [`gym.py`](gym.py) | `2c79782a234b8f9c6720ecd59fb0306060fe364465eb6e6c86d917f342f1f894` | `v1` finite recurrence-repair task, exact oracle, free-model guard |
| [`curriculum.py`](curriculum.py) | `22c490f755f2db9778c631d675a0ba694ccfc6ce9231cb5b58af5be84ed9ed8c` | `v2` curriculum + 4 unconfounded transfer splits |
| [`run.py`](run.py) | `4f9df3751d84723a0631331b301e9acff6059af28c23ec0b538eb11df5d5e259` | Free-only Tinker RL trainer, retry/resume, billing & storage guards |
| [`bridge.py`](bridge.py) | `6403bcd603b054046c17904ea8042532917ab009ca005b2f39d3e69027d16247` | Paired API-vs-local retention scoring & train-only harvest |
| [`local_export.py`](local_export.py) | `a7256d59670637fc0f33c185f69c187666ac3860e9f2719f34df69f3ae5af176` | PEFT inspection, native 3D-MoE GGUF LoRA export, streaming merge+quantize |
| [`bench_phase2.py`](bench_phase2.py) | `ed2c5b99783fb1901c5b9b293f3ee6ee748844a86086d3d7cde2ac01775a7106` | Resumable Phase 2 RTX 5080 precision, hot-swap, and KV-cache harness |
| [`pocketgoblin_harness.py`](pocketgoblin_harness.py) | `cd9fd8b4a222fea2790ac9eb87c3ef51a39e670a4f595f3ccb3182f098db4810` | PocketGoblin local & free-API client, FTS5 ledger, packing, policy, repair |
| [`distill.py`](distill.py) | `7c8dfdc645deb9776772dc498250e15bea19f411e725fd99d29f8b59ddadb007` | 4-bit NF4 & ~1.58-bit Ternary student trainer (`sft`/`vw_sft`/`on_policy`) & routing |
| [`research_gyms.py`](research_gyms.py) | `8e0f7a5e5d349b644713b6a1b1094be84777521fef1acfbd3da78a7650f4d32b` | 6 executable computational research gyms + EvalMath preflight runner |
| [`train_phase5_rl.py`](train_phase5_rl.py) | `d7a99007454d933b6b2fc5559476c8480999d8701bc92c298b3d38907586b02d` | Free Tinker RL trainer for Phase 5 research gyms with EvalMath gate |
| [`test_gym.py`](test_gym.py), [`test_bridge.py`](test_bridge.py), [`test_run.py`](test_run.py), [`test_pipeline.py`](test_pipeline.py) | `70452350…`, `cf193d8e…`, `d8d92fc6…`, `451a18e5…` | 22-test CPU verification suite |

### Minimal Replay Commands

```bash
# 1. CPU unit verification (22/22 tests)
python -m unittest -v test_gym test_bridge test_run test_pipeline

# 2. Phase 1: Free-only Inkling-2-Mini RL (set TINKER_API_KEY privately; $0.00 guard enforced)
python run.py train --curriculum v2 --steps 30 --batch 32 --samples 4 \
  --eval-roots 96 --extra-eval-splits transfer_fmt,transfer_mod,transfer_dim,transfer_steps \
  --out /private/capspike01-v2-3840 --execute-free --free-storage-checked

# 3. Phase 2: Export native GGUF LoRA and merge-before-quantize Q4_0 (97.1% retention)
python local_export.py export-lora --adapter-dir /private/adapter --outfile /private/lora-f16.gguf --llama-cpp-dir /path/to/llama.cpp
python local_export.py quantize --hf-base /path/to/inkling-2-mini --adapter-dir /private/adapter \
  --profile q4_0 --outfile /private/inkling2-merged-q4_0.gguf --llama-cpp-dir /path/to/llama.cpp

# 4. Phase 3: PocketGoblin adaptive harness (local llama-server or TinkerFreeClient)
python pocketgoblin_harness.py --base-url http://127.0.0.1:18097 --curriculum v2 \
  --split dev --count 16 --budgets 512 2048 8192 16384 32768 --max-repairs 1 \
  --ledger-dir /private/experience --out /private/phase3_summary.json

# 5. Phase 4: Local quantized-base student distillation (nf4 or ternary_1bit; sft/vw_sft/on_policy)
python distill.py --student-name Dory-3.8B --model-dir /path/to/student \
  --teacher-train-jsonl /private/verified_train.jsonl --teacher-dev-jsonl /private/teacher_dev.jsonl \
  --quant-mode nf4 --objective vw_sft --rank 16 --epochs 3 --grad-checkpoint --out /private/distill_out

# 6. Phase 5: EvalMath-gated free RL across research gyms
python train_phase5_rl.py --rounds 15 --batch 24 --samples 4 --eval-per-family 24 \
  --evalmath-preflight-script /path/to/EvalMath/preflight.py \
  --out /private/phase5-rl --execute-free --free-storage-checked
```
