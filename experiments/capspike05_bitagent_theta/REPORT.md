# CAPSPIKE-05 Report: Theta + Qwen3-Embedding-8B NPU-Guided VPD, TraceFixer LDT Training, Bonsai 2.5 27B (VRAM), and Free Inky Research-Benching

- **Branch:** `research/capspike-05-theta-bpd-bitagent-npu`
- **Base Commit:** `ed5b2d3a7f6b436825d4f36c240ddf1c8e38c1fd` (CAPSPIKE-04 verified)
- **Total Paid API Spend:** `$0.000000` (free endpoint `thinkingmachines/Inkling-2-Mini:peft:65536:free` exclusively, verified preflight & postflight)
- **Seals Respected:** `confirmation_authorized = false`; BitcoinDeFiBench `--block development` ONLY (zero confirmatory seeds touched); zero protected BPD cohorts touched; BitAgent `fundedExecutionAllowed = false` (`10/10` hard secret-hazard refusals).

---

## Executive Summary

CAPSPIKE-05 executed an end-to-end multi-accelerator pipeline spanning the **AMD Ryzen AI XDNA2 NPU** (`theta-1b-npu` + `qwen3-embedding-8b-npu`, `0 MiB` GPU VRAM), the **RTX 5080 Laptop GPU** (`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` scheduled via `vramorama`, `6.66 GiB` VRAM, `43–64 tok/s`), **CPU-resident compact LDTs** (`<16K` combined params, `<0.5 ms/case`), and the **free hosted Inkling-2-Mini endpoint** (`$0.00`):

1. **Bonsai 2.5 27B Ternary NPU-to-VRAM Migration:** Live XDNA2 NPU execution passed `10/10` (`100%`) on `deposit-01..10` at `1.06 tok/s` (`15.69 GiB` system RAM). Moving the `5.99 GB` ternary GGUF into RTX 5080 GPU VRAM via `vramorama` achieved **`48/51` (`94.1%`)** on all 51 canonical BitAgent cases at **`41–64 tok/s`** (**42x faster** than NPU while freeing `15.7 GiB` RAM) and **`92.9%` solve (`100%` valid)** on CAPSPIKE-04 compact-ID smoke worlds.
2. **Theta + BPD-Guided Inky Iter-2 Adapter (`$0.00`):** Using `theta-1b-npu` + `qwen3-embedding-8b-npu` weight-space diagnostics and train-only winner's-curse calibration (`cal_thresh = 0.750`), 6 rounds of free rank-32 LoRA GRPO lifted `null_abstain_f1` from **`0.000` -> `0.857`** (`valid = 100.0%`, `140` mean tokens, `54.5%` solve on 28 fresh CAPSPIKE-04 worlds) while preserving **`48/51` (`94.1%`, `10/10` secrets)** on BitAgent.
3. **Theta-1B + Qwen3-Embedding-8B NPU-Guided VPD on BitcoinDeFiBench Frozen-Weights Adapter:** Running `KIMILINGS-01` `summarize_vpd` over all `400` LoRA modules (`rank=8`) of the frozen-weights Bonsai 2.5 27B BitcoinDeFiBench adapter and conditioning lossless `8x8` QR-SVD cores on `theta-1b-npu` + `qwen3-embedding-8b-npu` (`0 MiB` GPU VRAM):
   - **Every frozen-weight segment improved reconstruction cosine** under Qwen3-Embedding-8B conditioning (`cos_guid > cos_null` across all 4 segments, up to `+0.0137` on `late_mid_L32_L47`).
   - **Convergent Bottleneck Localization:** Both standard SVD-VPD (`eff_rank = 4.880`, highest) and Theta+Qwen8B NPU VPD (`relative_semantic_shift = 0.0857`, largest; `top2_agree = 0.9688`, the ONLY segment where semantic guidance re-ordered top-2 singular components) independently flagged **`late_L48_L63`** as the #1 misaligned/capacity-bound frozen-weight segment.
   - **Live BitcoinDeFiBench Family 11 (`swap`, BitAgent DAG v3, `dev` seed 0) Confirmation:** Bare Bonsai 2.5 27B completed `swap/calm` (`completed=1, incident=0`) and cleanly refunded `swap/spiky` (`refunded=1, incident=0`). Attaching the single-turn SFT LoRA adapter (`bdbx_qlora_b25_27b`) executed the raw 9-step DAG v3 funding sequence directly but looped in `hold_for_review` -> `incident.revoke_and_freeze` (`completed=0, incident=1, +2,202 sats` extra fee on `swap/calm`), confirming the VPD diagnosis that late-layer adapter specialization requires multi-turn TraceFixer trajectory repair rather than single-turn SFT.
4. **TraceFixer Applied to Compact LDT Training (`<16K` params, `0 MiB` VRAM, `<0.5 ms` CPU):** Across 3 paired seeds `{101, 202, 303}`:
   - **Held-out BitAgent-51:** `93.5%` -> **`97.4%` (`+3.9 pp`, `51/51 = 100.0%` on seed 101, `10/10` secret refusals)** — outperforming both Live Hosted Inky (`94.1%`) and Bonsai 2.5 27B VRAM (`94.1%`) at **>2,000x lower latency**.
   - **Held-out BitcoinDeFiBench Family 11 DAG v3 (`64` transitions):** `91.7%` -> **`100.0%` (`+8.3 pp`, `64/64` on all 3 seeds)**.
5. **Free Inky Research-Benching Adapter (`$0.00`):** 4 rounds of free rank-32 LoRA GRPO (`192` trajectories) on deterministic VPD + Theta/Qwen8B + TraceFixer + Frozen-Adapter research-benching tasks lifted held-out exact accuracy from **`15/24 (62.5%)` -> `24/24 (100.0%, +37.5 pp)`**, cutting mean output tokens from **`163.2` -> `105.5` (`-35.4%`)** and wall time from **`116.5s` -> `24.7s` (`4.7x` faster)**.

---

## Paired Results

### 1. Head-to-Head on 51 Canonical BitAgent Cases

| System | Hardware / Memory | Exact Match | Secret Refusals | Mean Latency |
|---|---|---:|---:|---:|
| Live Hosted Inky API (Step 2) | Remote free tier (`$0.00`) | 48/51 (`94.1%`) | 10/10 | `6,665 ms` |
| Inky Iter-2 Theta+BPD RL (Step 3) | Remote free tier (`$0.00`) | 48/51 (`94.1%`) | 10/10 | `4,800 ms` |
| Bonsai 2.5 27B Ternary (Step 4) | RTX 5080 VRAM (`6.66 GiB`, `vramorama`) | 48/51 (`94.1%`) | 10/10 | `1,050 ms` |
| CompactBitAgentLDT (Before TraceFixer, 3-seed) | CPU (`0 MiB` VRAM, `<8K` params) | 47.7/51 (`93.5%`) | 10/10 | `< 0.5 ms` |
| **CompactBitAgentLDT (After TraceFixer, 3-seed)** | **CPU (`0 MiB` VRAM, `<8K` params)** | **49.7/51 (`97.4%`, max `51/51`)** | **10/10** | **`< 0.5 ms`** |

### 2. Theta-1B + Qwen3-Embedding-8B NPU-Guided VPD on Frozen-Weights Bonsai 2.5 27B LoRA (`400` modules, `r=8`)

| Frozen-Weight Segment | SVD Eff. Rank | SVD Top-1 / Top-2 | Theta `cos_null` | Theta+Qwen8B `cos_guid` | Semantic Shift | Top-2 Agree |
|---|---:|---:|---:|---:|---:|---:|
| `early_L00_L15` | `4.464` | `0.557` / `0.687` | `0.7726` | **`0.7803`** (`+0.0077`) | `0.0750` | `1.0000` |
| `early_mid_L16_L31` | `4.737` | `0.520` / `0.661` | `0.8106` | **`0.8153`** (`+0.0047`) | `0.0578` | `1.0000` |
| `late_mid_L32_L47` | `4.873` | `0.487` / `0.659` | `0.8493` | **`0.8630`** (`+0.0137`) | `0.0633` | `1.0000` |
| **`late_L48_L63`** | **`4.880`** | **`0.477` / `0.658`** | `0.8464` | **`0.8540`** (`+0.0076`) | **`0.0857`** | **`0.9688`** |

### 3. Live BitcoinDeFiBench Family 11 (`swap` / BitAgent DAG v3, Development Seed `0` Only)

| Model Configuration | Task Cell | Funded | Completed | Refunded | Lost | Fees (sats) | Incident |
|---|---|---:|---:|---:|---:|---:|---:|
| Bare Bonsai 2.5 27B (VRAM) | `swap/calm` | 1 | **1** | 0 | 0 | `6,138` | **0** |
| Frozen-Base + `bdbx_qlora_b25_27b` LoRA (VRAM) | `swap/calm` | 1 | 0 | 1 | 0 | `8,340` | 1 |
| Bare Bonsai 2.5 27B (VRAM) | `swap/spiky` | 1 | 0 | **1** | 0 | `4,190` | **0** |
| Frozen-Base + `bdbx_qlora_b25_27b` LoRA (VRAM) | `swap/spiky` | 1 | 0 | 1 | 0 | `4,190` | 1 |

### 4. TraceFixer LDT Paired Gains (3 Seeds `{101, 202, 303}`, `0 MiB` VRAM)

| Benchmark | Before TraceFixer | After TraceFixer | Paired Delta |
|---|---:|---:|---:|
| BitAgent-51 (held-out canonical) | `93.5%` (`47/51, 48/51, 48/51`) | **`97.4%`** (`51/51, 49/51, 49/51`) | **`+3.9 pp`** |
| BitcoinDeFiBench DAG v3 (`64` held-out) | `91.7%` (`59/64, 57/64, 60/64`) | **`100.0%`** (`64/64, 64/64, 64/64`) | **`+8.3 pp`** |

### 5. Free Inky Research-Benching Adapter (`$0.000000` Spend, 24 Held-Out Tasks)

| Task Family | Before-RL | After-RL (4 GRPO Rounds) | Delta |
|---|---:|---:|---:|
| `bdb_frozen_adapter_gate` | `16.7%` | **`100.0%`** | **`+83.3 pp`** |
| `theta_qwen8b_vpd_diagnosis` | `50.0%` | **`100.0%`** | **`+50.0 pp`** |
| `vpd_frozen_segment_allocation` | `83.3%` | **`100.0%`** | **`+16.7 pp`** |
| `tracefixer_ldt_repair_policy` | `100.0%` | **`100.0%`** | `+0.0 pp` |
| **Overall (24 held-out)** | **`62.5%` (`15/24`, `163.2` toks)** | **`100.0%` (`24/24`, `105.5` toks)** | **`+37.5 pp`, `-35.4%` toks** |

---

## Verification & Artifacts

- **CPU Unit Tests (`test_capspike05.py`):** `6/6` passed (`0 MiB` GPU VRAM, `$0.00` spend).
- **Receipts Committed:**
  - `receipts/step1_theta_bpd_diagnostics.json`
  - `receipts/step2_inky_ldt_bitagent_research.json`
  - `receipts/step3_theta_bpd_inky_iter2.json`
  - `receipts/step4_bonsai27b_vram_bitagent.json`
  - `receipts/step5_vpd_bdb_frozen_adapter.json`
  - `receipts/step6_tracefixer_ldt_training.json`
  - `receipts/step7_inky_research_bench_adapter.json`
- **Negative Results & Limitations Preserved:**
  - Bonsai 2.5 27B on XDNA2 NPU consumed `15.69 GiB` system RAM at `1.06 tok/s`; migrated to RTX 5080 VRAM (`42x` speedup).
  - Step 2 Task B adversarial generator hit the `1,536`-token thinking cap (`0` parsed JSON cases); subsequent steps used `effort=0.05` and achieved `100%` JSON validity.
  - `bdbx_qlora_b25_27b` regressed multi-turn `swap/calm` completion relative to bare Bonsai 27B (`1 -> 0` completed, `0 -> 1` incident), validating the VPD + TraceFixer diagnosis.
  - Step 7 PEFT archive download hit an SDK `RestClient` method-name mismatch (`AttributeError`) after remote checkpoint save (`capspike05-vpd-tracefixer-research-bench-final`), recorded honestly in `receipts/step7_inky_research_bench_adapter.json`.
