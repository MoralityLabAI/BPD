# DATA-OGRE-02: Research-Chat Replay Benchmark & Free Tinker Hill-Climb Report

## Executive Summary

- **Free Tinker Endpoint:** `thinkingmachines/Inkling-2-Mini:peft:65536:free`
- **Verified Paid API Spend:** `$0.000000` preflight -> `$0.000000` postflight (`zero_spend_verified=True`)
- **Harvested Failure Segments (4 Dev Sessions):** `{'raw_findstr_dump': 175, 'raw_pdf_shell_thrash': 4, 'redundant_cd_prefix': 2322, 'temp_spill_reread_loop': 208, 'noop_probe_loop': 142}`
- **Training Corpus:** `71` paired preferences, `92` repaired SFT rows (`holdout_isolation=True`)

## Paired Scorecard (`data-ogre-bench-v1`: 12 Dev + 6 Sealed Holdout)

Composite = `0.50 * Track A (Executable) + 0.25 * Track B (Critique/Synthesis) + 0.25 * Track C (Anti-Thrash Tool Discipline)`.

| Model | Dev A | Dev B | Dev C | **Dev Comp** | Hold A | Hold B | Hold C | **Hold Comp** | Local tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling-2-mini-untuned (Tinker)` | 0.500 (2/4) | 0.750 | 0.750 | **0.6250** | 0.500 (1/2) | 0.500 | 1.000 | **0.6250** | — |
| `data-ogre-02-r8-sft (Tinker)` | 0.750 (3/4) | 0.938 | 1.000 | **0.8594** | 1.000 (2/2) | 1.000 | 1.000 | **1.0000** | — |
| `data-ogre-02-r32-sft-grpo (Tinker)` | 0.750 (3/4) | 1.000 | 1.000 | **0.8750** | 1.000 (2/2) | 1.000 | 1.000 | **1.0000** | — |

## Phase 4 Local NVFP4 Merge & Verification Status

- **NVFP4 Merge:** **COMPLETE** (`144` dense BF16 attention + `48` 3D MoE expert NVFP4/MXFP8 tensors merged in `1535.4s`).
- **CPU Safetensors Integrity Check:** **PASS** (`1,244` tensors exact header & byte-offset match with base `inkling-2-mini`, `48/48` sampled dense attention tensors modified, `0` NaN/Inf).
- **Live `squid5080` NVFP4 Head-to-Head (`data-ogre-01` vs `data-ogre-02`):** **DEFERRED (GPU contention)** — concurrent `vramorama` leases (`shz-whir-prod-bench`, `bpd-bench-c2a`) held the RTX 5080 throughout the 90-minute wait window. Run `python experiments/data_ogre_02/run_phase4_head_to_head.py` once the GPU is idle to populate `receipts/phase4_head_to_head_nvfp4.json`.
- **Launch Script Ready:** `serve_data_ogre_v2.sh` (`vramorama`-scheduled).

## Hill-Climb Ledger (All Candidates, Including Rejected)

- **`data-ogre-02-r8-sft`** (rank=8, `balanced_sft_2ep`): Dev=`0.8594` (+0.2344), Holdout=`1.0000` (+0.3750), Blinded A/B=`0.583`, Gate=`PROMOTED` (PASSED_ALL_GATES)
- **`data-ogre-02-r32-sft-grpo`** (rank=32, `balanced_sft_2ep_plus_dev_grpo_2rd`): Dev=`0.8750` (+0.2500), Holdout=`1.0000` (+0.3750), Blinded A/B=`0.583`, Gate=`PROMOTED` (PASSED_ALL_GATES)

## Public Hugging Face Backup

- **Repo:** https://huggingface.co/AlephFunk/inkling-2-mini-data-ogre-02
- **Pinned Tree:** https://huggingface.co/AlephFunk/inkling-2-mini-data-ogre-02/tree/b12a5a0eba7215dbab1169f3700d7b28ed749ca6
- **Adapter Safetensors:** https://huggingface.co/AlephFunk/inkling-2-mini-data-ogre-02/blob/b12a5a0eba7215dbab1169f3700d7b28ed749ca6/adapter_model.safetensors (`1484522693` bytes, SHA-256 `da40864e5fc54244d40e23722dc1c5a40b8ddd19d1a5eba444ebcd253599d666`)
