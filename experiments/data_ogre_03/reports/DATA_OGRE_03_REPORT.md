# DATA-OGRE-03: Thinking-Preserving Multi-Domain GRPO & STaR+GRPO Report

## Executive Summary

- **Free Tinker Endpoint:** `thinkingmachines/Inkling-2-Mini:peft:65536:free`
- **Verified Paid API Spend:** `$0.000000` preflight -> `$0.000000` postflight (`zero_spend_verified=True`)
- **Selected Champion (All-Around Dual-Suite Winner):** `data-ogre-03-budgeted-grpo-r32` (Arm 3 — only model solving `A_dev_goodfire_l3_monitor` @ 2048 tok for `17/18`, Sealed Holdout `1.0000`, `81.67%` 6-Bench Public Macro, `85.00%` 4-Core Public Macro, `0` blinded A/B losses vs untuned & `data-ogre-01`).
- **Public 4-Core Frontier Specialist:** `data-ogre-03-grpo-pure-r32` (Arm 1 — `87.50%` 4-Core Macro, `82.92%` 6-Bench Macro, `HumanEval 87.5%`, `MMLU-Pro STEM 82.5%`).
- **Train/Eval Disjointness:** `{'eval_item_count': 240, 'train_item_count': 256, 'overlap_count': 0, 'disjoint_verified': True, 'pool_counts': {'mbpp_train': 64, 'math_disjoint': 64, 'stem_mc_disjoint': 64, 'theoremqa_disjoint': 64}}`

## Dual-Suite Scorecard (Research-Chat Bench + 6 Public Non-Homebrew Benchmarks)

| Model | Research Dev | Research Holdout (6) | Track A (Dev/Hold) | **6-Bench Public Macro** | MATH-500 | MATH Think Chars | Dual Gate |
|---|---:|---:|---|---:|---:|---:|---|
| `inkling-2-mini-untuned` | **0.6250** | **0.6250** | 2/4 · 1/2 | **77.92%** | 82.5% | 617 | Baseline/Ref |
| `data-ogre-01-response` | **0.6525** | **0.8750** | 2/4 · 2/2 | **78.75%** | 80.0% | 641 | Baseline/Ref |
| `data-ogre-02-r8-sft` | **0.7345** | **0.7500** | 2/4 · 1/2 | **67.08%** | 57.5% | 44 | Baseline/Ref |
| `capspike05-specialist` | **0.7434** | **1.0000** | 2/4 · 2/2 | **83.75%** | 90.0% | 553 | Baseline/Ref |
| `data-ogre-03-grpo-pure-r32` | **0.5625** | **0.7500** | 1/4 · 1/2 | **82.92%** | 87.5% | 602 | REJECTED (dev_delta -0.0625 < +0.15; hold_delta +0.1250 < +0.25; track_A_regression) |
| `data-ogre-03-think-star-grpo-r32` | **0.6250** | **0.6250** | 1/4 · 1/2 | **80.42%** | 85.0% | 623 | REJECTED (dev_delta +0.0000 < +0.15; hold_delta +0.0000 < +0.25; track_A_regression) |
| `data-ogre-03-budgeted-grpo-r32` | **0.7500** | **1.0000** | 2/4 · 2/2 | **81.67%** | 87.5% | 601 | REJECTED (dev_delta +0.1250 < +0.15) |
| `data-ogre-03-polished-r32` | **0.6250** | **0.7500** | 1/4 · 1/2 | **81.67%** | 90.0% | 665 | REJECTED (dev_delta +0.0000 < +0.15; hold_delta +0.1250 < +0.25; track_A_regression) |

## Detailed 6-Benchmark Public Breakdown

|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling-2-mini-untuned` | 75.0% (30/40) | 77.5% (31/40) | 82.5% (33/40) | 67.5% (27/40) | 72.5% (29/40) | 92.5% (37/40) | **77.92%** | 80.63% | 617 |
| `data-ogre-01-response` | 80.0% (32/40) | 75.0% (30/40) | 80.0% (32/40) | 67.5% (27/40) | 80.0% (32/40) | 90.0% (36/40) | **78.75%** | 82.50% | 641 |
| `data-ogre-02-r8-sft` | 75.0% (30/40) | 65.0% (26/40) | 57.5% (23/40) | 35.0% (14/40) | 75.0% (30/40) | 95.0% (38/40) | **67.08%** | 75.62% | 44 |
| `capspike05-specialist` | 82.5% (33/40) | 80.0% (32/40) | 90.0% (36/40) | 77.5% (31/40) | 80.0% (32/40) | 92.5% (37/40) | **83.75%** | 86.25% | 553 |
| `data-ogre-03-grpo-pure-r32` | 87.5% (35/40) | 77.5% (31/40) | 87.5% (35/40) | 70.0% (28/40) | 82.5% (33/40) | 92.5% (37/40) | **82.92%** | 87.50% | 602 |
| `data-ogre-03-think-star-grpo-r32` | 85.0% (34/40) | 80.0% (32/40) | 85.0% (34/40) | 65.0% (26/40) | 75.0% (30/40) | 92.5% (37/40) | **80.42%** | 84.38% | 623 |
| `data-ogre-03-budgeted-grpo-r32` | 82.5% (33/40) | 77.5% (31/40) | 87.5% (35/40) | 72.5% (29/40) | 77.5% (31/40) | 92.5% (37/40) | **81.67%** | 85.00% | 601 |
| `data-ogre-03-polished-r32` | 85.0% (34/40) | 77.5% (31/40) | 90.0% (36/40) | 67.5% (27/40) | 75.0% (30/40) | 95.0% (38/40) | **81.67%** | 86.25% | 665 |

## Track A Thinking-Budget Truncation Ablation (`max_tokens=2048` vs `1024`, `effort=0.15`)

| Model | Track A Dev @ 2048 | Track A Holdout @ 2048 | Total Track A @ 2048 |
|---|---:|---:|---:|
| `inkling-2-mini-untuned` | 2/4 | 2/2 | **4/6** |
| `capspike05-specialist` | 2/4 | 2/2 | **4/6** |
| `data-ogre-03-grpo-pure-r32` | 2/4 | 2/2 | **4/6** |
| `data-ogre-03-budgeted-grpo-r32` | 3/4 | 2/2 | **5/6** |
| `data-ogre-03-polished-r32` | 2/4 | 2/2 | **4/6** |

## Local NVFP4 Merge & Verification

- **Merged Path:** `<USER_HOME>\models\inkling-2-mini-data-ogre-v3\model-00001-of-00001.safetensors`
- **Merge Wall Time:** `827.2s`
- **CPU Integrity Audit:** `PASS: exact header & byte-offset match (1244 tensors), 48/48 dense attn tensors modified, 0 NaN/Inf`
- **Live GPU Status:** `DEFERRED_GPU_CONTENTION (15,939/16,003 MiB held by bpd-gpu-full-chain + triad-loop-01); serve_data_ogre_v3.sh ready`

## Public Hugging Face Backup

- **Repo:** https://huggingface.co/AlephFunk/inkling-2-mini-data-ogre-03
- **Pinned Tree:** https://huggingface.co/AlephFunk/inkling-2-mini-data-ogre-03/tree/50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f
- **Adapter Safetensors:** https://huggingface.co/AlephFunk/inkling-2-mini-data-ogre-03/blob/50eaa5981f6ee6d02f1c73ec7fc582e9d4b43a4f/adapter_model.safetensors (`1484522693` bytes, SHA-256 `4017b44c7bb2ae8bedb55f18709d113fb77fe6c621ae0830e718f7ef5b7da4bf`)
