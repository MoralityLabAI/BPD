# `BPD-GOODFIRE-INKY-01` — Architectural Interpretability vs. Passive Observers

**Campaign:** `BPD-GOODFIRE-INKY-01` (`research/bpd-goodfire-inky-01`)  
**Date:** `2026-12-24`  
**Overall Verdict:** **`LIVE_26B_QUALIFICATION_COMPLETE` (Raw + Official `Thinking effort level: 0`) · `MAM01_HOLD_CONF_SPLIT_SEALED` (`7/7` Raw + `7/7` Chat-0 `EvalMath@98008b65` `exit=2 / BLOCKED`)**  
**Compute Used:** CPU-only (`0 MiB` discrete GPU VRAM; `torch.cuda.is_initialized() == False`; `$0` paid compute; `0` active `vramorama` jobs disturbed; `0` files deleted)

> [!IMPORTANT]
> **UPDATE — Dual Live Official `26.4B` Read-Only Studies Completed (Raw Completion AND Official `Thinking effort level: 0` Chat Template)!**
> 1. **Raw Completion (`ca2d6738`, [REAL_26B_REPORT.md](REAL_26B_REPORT.md)):** Zero-disk HTTP-Range streaming (`real_26b_stream_eval.py`, `1.04e-7 – 1.49e-7` vs `transformers 5.24.1`) across all `480` `cal + dev` prompts (`48/48` visits, `pos -1 / -2`, `34.098 GB` streamed, `0 MiB` VRAM).
> 2. **Official `Thinking effort level: 0` Chat Template ([REAL_26B_CHAT0_REPORT.md](REAL_26B_CHAT0_REPORT.md)):** Dual-arm zero-commit `DirectSafetensorsReader` streaming (`run_26b_phase12.py --chat-wrap`, `8/8` tests PASS) on SHA-256-verified official `5703cc20` / `272377ff` shards across all `480` `cal + dev` prompts (`48/48` visits, `0 MiB` VRAM). Bringing Stock in-distribution lifts Stock clean `A` to **`73.75%`** (`73.75%` full-vocab top-1, `0%` prose leakage; `100%` `factual`; `conf_opt_p_top1` AUROC **`0.9215`**, `0/48` errors @ 60% coverage) — and **worsens QK-Neurons' paired drop to `-17.50 pp` (`p = 0.0013`, Flip-Pair `0–11`, `p = 0.00098`, `KL = 0.2629`)**, with `7/7` `n = 80 >= 59` `EvalMath@98008b65` lanes returning `exit=2 / BLOCKED` (`6` `NO_POSITIVE_PILOT_SIGNAL`, plus `+5.00 pp` exploratory H1 clock-debiasing `TARGET_BELOW_EFFECT_FLOOR`). *(Pin discrepancy noted: Dec 23 blog appendix text references `cap7_v2_native1b`, while the pinned Hugging Face repo `config.json` and `README.md` at `272377ff` serve `cap7_2x_patkl8k_opd`. NPU-first note: local `Dexy-s-NPU-Runners/models/inkling-2-mini` supports only stock linear Q/K on unofficial quantized GGUF and lacks `QKNeuronProjection`, so CPU-only official `NVFP4/MXFP8/BF16` streaming was used instead.)*

---

## 1. Executive Summary & Claim-Level Verdict Ledger (`EvalMath CLV-01`)

`BPD-GOODFIRE-INKY-01` evaluates whether replacing linear query/key attention projections with an intentionally interpretable sparse neuron basis (`Goodfire/Inkling-2-Mini-QK-Neurons`, `2×` Split-Sign ICA ReLU, `rate_cap = 0.07`, frozen backbone) improves the scientific reliability of read-only internal measurements relative to ordinary frozen-model passive probes (`thinkingmachines/Inkling-2-Mini`), without relying on unverified decodability-as-causality or degrading task behavior.

Following `EvalMath@98008b65` Claim-Level Verification (`CLV-01`) and Multi-Axis Monitoring (`MAM-01`) discipline, every result in this report is strictly separated into its own evidence lane. **No static weight finding or miniature twin finding is extrapolated as a live `26.4B` behavioral or activation claim.**

| CLV-01 Evidence Lane | Status | Scope & What Is Established | What Is Explicitly NOT Established |
|---|---|---|---|
| **Lane 1: Official `26.4B` Phase 0 Resource, Loader & Endpoint Audit** ([RESOURCE_RECEIPT.json](RESOURCE_RECEIPT.json)) | **COMPLETE (`BLOCKED` for local 16 GB GPU & hosted QK)** | Exact file/SHA/license parity, `49.15/49.62 GiB` BF16 load wall, `18.19/18.65 GiB` NVFP4+MXFP8 > `15.63 GiB` RTX 5080, `C:/D:` disk deficit (`16.76 / 4.89 GB` free < `19.10 GiB` min dedup), local cache disqualifications (`data-ogre`, `IQ4_XS`), and live NDIF `0/264` QK-Neurons absence. **`gpu_run_queued: false`.** | No `26.4B` forward pass executed locally or remotely. |
| **Lane 2: Official `26.4B` Static Weight-Space Audit** ([real_26b_weight_audit.json](real_26b_weight_audit.json), [ARCHITECTURE_COMPARISON.md](ARCHITECTURE_COMPARISON.md)) | **COMPLETE (All 24 physical layers)** | Exact HTTP-Range telemetry (`1.313 GiB` streamed, `0 B` saved weights, `0 MiB` VRAM): **`64.7%` (Q) / `55.2%` (K)** orthogonal leakage outside stock `W_Q/W_K`, `99.97%` antipodal symmetry breaking, `29.2/128` bilinear pair rank collapse, and **sharp loop-boundary eavesdropping on the frozen cross-loop clock** (`d_2027` jumps `1.31× -> 255.56×` at `L06` and `75.68×` at `L11`; single K-neuron `32.6%`; `xloop48` reader span doubles `2.03% -> 4.26%` inside `L6..L17` ONLY). | Static weight geometry only; does NOT measure live `26.4B` activation firing rates, behavioral accuracy, or probe AUROC. |
| **Lane 3: Zero-Copy `mmap` Streaming Runner Parity** ([inkling2_mmap_runner.py](inkling2_mmap_runner.py), [test_bpd_goodfire_inky_01.py](test_bpd_goodfire_inky_01.py)) | **COMPLETE (`6/6` tests PASS)** | Bit-exact (`torch.equal`) single-expert `NVFP4` & `MXFP8` dequantization and `< 1e-4` float32 forward-pass logit parity vs. live `transformers 5.24.1` `Inkling2LoopForCausalLM` across both Stock and `QKNeuronProjection` modes + full LSA visit-trace capture at `~3.82 GiB` projected host RAM / `0 MiB` VRAM. | Benchmarked on miniature 4-block/3-pass `Inkling2LoopTextConfig`; awaits `>= 25 GiB` disk headroom to stream the `18.185 GiB` official `26.4B` shard. |
| **Lane 4: Controlled Architectural-Twin Phase 1/2 Pilot** ([mini_inkling_pilot.py](mini_inkling_pilot.py), [twin_pilot_results.json](twin_pilot_artifacts/twin_pilot_results.json)) | **COMPLETE (`MAM-01: HOLD`, `6/6` EvalMath `exit=2`)** | Full preregistered Phase 1 & 2 pipeline on an 8-physical/16-visit looped AttnRes + frozen-backbone `2×` QK-Neuron twin across `80` fresh dev roots (`240` prompts) with matched equal-sparsity `sham_rand_sparse_relu` and pinned `EvalMath@98008b65 --strict --report`. Exposes **three critical methodological negative results** (random sparse-ReLU readout confound, selective-reliability failure vs. `conf_neg_entropy`, and Loop Pass 2/3 zero-vector dropout + `42%` paraphrase support turnover). | Toy-scale synthetic twin; does NOT predict whether `26.4B` QK-Neurons will succeed or fail on natural-language tasks. |
| **Lane 5: Official `26.4B` Live Raw-Completion Study (`cal + dev`, `n = 80 + 80`)** ([REAL_26B_REPORT.md](REAL_26B_REPORT.md), [real_26b_results.json](real_26b_artifacts/real_26b_results.json)) | **COMPLETE (`MAM-01: HOLD`, `7/7` EvalMath `exit=2`; `conf_split_sealed` UNOPENED)** | Full `48`-visit `26.4B` HTTP-Range streaming eval (`34.098 GB`, `0 B` saved weights, `0 MiB` VRAM, `qk_neurons.safetensors` SHA-256 `a11dc8f0...` verified): `KL(-1)=0.2434` (`73.3%` top-1 agree), `pos -1` paraphrase **`-13.75 pp` (`p=0.0074`)**, `pos -2` clean **`-10.0 pp` (`p=0.0386`)**, `symbolic_swap` readout collapse (`73.3% -> 23.3%`), live `d_2027` share **`34.4% Q / 37.0% K` (max `81.1%`)** in `L6..L17`, **`L06` Jaccard `P1 vs P2 = 0.0046`**, `k_fr_all = 8.25%` (`40/48 > 7%`), **`0.00%` all-zero dropout**, `conf_full_neg_entropy` wins `pos -1` (`0.6864` vs `combo 0.5701`, `sham 0.6009`), `stock_resid` drift predicts flips (`p=0.0071`) vs `qk_sparse` (`p=0.7852`). | `conf_split_sealed.jsonl` (`n=80`) strictly unopened; raw bare completion regime (`28.7%` Stock full-vocab top-1). |
| **Lane 6: Official `26.4B` Live In-Distribution (`Thinking effort level: 0`) Study (`cal + dev`, `n = 80 + 80`)** ([REAL_26B_CHAT0_REPORT.md](REAL_26B_CHAT0_REPORT.md), [real_26b_phase12_results.json](real_26b_phase12_artifacts/real_26b_phase12_results.json)) | **COMPLETE (`MAM-01: HOLD`, `7/7` EvalMath `exit=2` ALL at `n=80 >= 59`; `conf_split_sealed` UNOPENED)** | Full `48`-visit dual-arm eval on SHA-256-verified official `5703cc20`/`272377ff` shards under `chat_template.jinja` (`Thinking effort level: 0`, `0 MiB` VRAM, `977.2 MB` traces on HF `AlephFunk/bpd-goodfire-inky-01-traces@7edc7faa`): Stock clean `A` rises to **`73.75%`** (`73.75%` full-vocab, `100%` `factual`), while QK-Neurons drops **`-17.50 pp`** (`56.25%`, McNemar **`p=0.0013`**), Flip-Pair **`-13.75 pp` (`0–11`, `p=0.00098`)**, `KL=0.2629`, unified `n=80` `inter` readout **`44.17%`** vs `54.58%` Stock QK / `60.42%` equal-sparsity random-ReLU sham (H1 `d_2027` debiasing **`+5.00 pp`** -> `49.17%`), Stock `conf_opt_p_top1` **`0.9215` (`0/48` errors @ 60%)**, QK `combo_conf_plus_qk` (`0.7195`) loses to `sham_perm_combo` (`0.7775`), `stock_resid_v41` drift predicts flips (`ρ=-0.645, p<1e-10, AUROC=0.902`) vs `qk_sparse` (`p=0.213`). | `conf_split_sealed.jsonl` (`n=80`) strictly unopened; direct single-token answer regime (multi-step CoT regime not tested). |

---

## 2. Phase 0 — Resource, Artifact, Loader & Hosted Endpoint Audit

Full machine-readable receipt: [RESOURCE_RECEIPT.json](RESOURCE_RECEIPT.json).

### 2.1 Pinned Checkpoints & Deduplication Verification
- **Modified Checkpoint:** `Goodfire/Inkling-2-Mini-QK-Neurons` @ `272377ffb77459d7a369b01a90b8f3e68657ed00` (`cap7_2x_patkl8k_opd`, released `2026-12-23T18:52:09Z`, Apache-2.0, ungated, `21,148,314,631 B` = `19.696 GiB`, `17` files).
- **Stock Control:** `thinkingmachines/Inkling-2-Mini` @ `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` (released `2026-11-20`, Apache-2.0 + Thinking Machines Model AUP, ungated, `20,191,645,553 B` = `18.805 GiB`, `15` files).
- **Bit-Exact Base Shard Sharing:** Both repositories serve the **exact same** `model-00001-of-00001.safetensors` (`19,526,019,168 B` = `18.185 GiB`, LFS SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`) and `mtp.safetensors` (`635.8 MB`). Goodfire adds only `qk_neurons.safetensors` (`956,707,376 B` = `0.891 GiB`, `BF16`, `144` tensors, `478.35M` params, LFS SHA-256 `a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80`) plus `modeling_inkling2_loop_qk_neurons.py` (`6,005 B`, requires `trust_remote_code=True`) and `inkling_tga2x_vllm.py` (`3,985 B`).
- **Minimum Deduplicated Storage:** **`19.104 GiB` (`20.51 GB`)** excluding `mtp.safetensors` (`19.696 GiB` including MTP), versus `38.501 GiB` for a naive two-repo download.

### 2.2 Loader, Memory, Storage & `vramorama` Feasibility Gates
1. **HF `transformers 5.24.1` BF16 Load Wall (`49.15 / 49.62 GiB`):** Inspecting `transformers.core_model_loading.Inkling2LoopDequantizeExperts` confirms that loading via standard `transformers` dequantizes all `20.38B` `NVFP4` (`L0–L19`) and `4.08B` `MXFP8` (`L20–L23`) experts into `bfloat16` in memory (**`49.153 GiB`** stock / **`49.622 GiB`** QK-Neurons weights alone, exceeding the host's `47.12 GiB` total RAM and `19.69 GiB` free physical RAM). `NVFP4HfQuantizer` explicitly raises `ValueError("Loading pre-quantized NVFP4 checkpoints is not supported yet.")`.
2. **Local GPU Wall (`15.63 GiB` RTX 5080 < `18.19 / 18.65 GiB` compressed):** Even in native compressed `NVFP4+MXFP8`, weights alone (`18.185 GiB` stock / `18.654 GiB` QK-Neurons) exceed the `16,003 MiB` (`15.63 GiB`) RTX 5080 VRAM (upstream requires `>= 32 GB` VRAM; `vllm`, `modelopt`, and `triton` are not installed on this Windows host). Furthermore, live `vramorama` telemetry showed `9,731 MiB` actively occupied (`lease #7fed5dcd`, `nmc-100m-sft-eval`) plus `4` queued/deferred leases (`#3f89662d`, `#04791425`, `#f7c2ff34`, `#5c17d563`), leaving `5,760 MiB` free headroom.
3. **Local Disk Wall (No-Deletion Policy):** Local NTFS headroom is **`16.76 GB`** on primary OS volume and **`4.89 GB`** on secondary data volume (below the `20.51 GB` minimum deduplicated download); cloud-mirror volume is FAT32 (`4 GiB` max file size, backed by local cache).
4. **Disqualified Local Artifacts Caught by Provenance Audit:**
   - A local `19,526,019,168 B` `data-ogre` shard had the exact same byte length and identical safetensors header as official stock, **but failed SHA-256 verification** (`2b81643c... != 65e60f51...`); tensor-level HTTP-Range diff confirmed `10/18` sampled attention (`wq_du`, `wk_dv`, `wo_ud`) and MoE (`w13_weight`) tensors were modified by a fine-tuned merge -> **DISQUALIFIED** (neither stock control nor valid frozen backbone for Goodfire's `qk_neurons.safetensors`).
   - A local community `Inkling-2-Mini-UD-IQ4_XS.gguf` (`14.65 GiB`) is an unofficial 4-bit quantization of stock only -> **DISQUALIFIED** under the no-unqualified-quantization gate.
5. **Hosted Endpoint & Compact Format Audit (`2026-12-24`):**
   - **NDIF (`https://api.ndif.us/status`, `264` deployments audited):** `thinkingmachines/Inkling-2-Mini` is `RUNNING/HOT` (`20+` BF16 replicas, `trust_remote_code=false`), whereas **`Goodfire/Inkling-2-Mini-QK-Neurons` has `0/264` deployments** (and requires `trust_remote_code=True`).
   - **HF Inference Providers / Tinker / Goodfire:** `inferenceProviderMapping={}` for `Goodfire/Inkling-2-Mini-QK-Neurons`; Tinker hosts stock only without QK-neuron weights; no public read-only activation endpoint exists for QK-Neurons; zero official compact formats exist below `18.8/19.7 GiB`.
6. **Decision:** **`gpu_run_queued: false`**. To eliminate the `49.6 GiB` RAM wall whenever `>= 25 GiB` disk headroom is provisioned, we implemented and bit-verified [inkling2_mmap_runner.py](inkling2_mmap_runner.py) (zero-copy `mmap` safetensors + on-demand per-expert `NVFP4`/`MXFP8` dequantization, **`~3.82 GiB`** projected host RAM, **`0 MiB`** GPU VRAM, exact parity verified in `test_01` and `test_02`).

---

## 3. Official `26.4B` Static Weight-Space Audit (All 24 Physical Layers)

Full architecture table: [ARCHITECTURE_COMPARISON.md](ARCHITECTURE_COMPARISON.md). Full JSON telemetry: [real_26b_weight_audit.json](real_26b_weight_audit.json) (`1.313 GiB` streamed layer-by-layer over HTTP Range, `0 B` persisted weights, `0 MiB` GPU VRAM, `639.66 s`).

### 3.1 Three Original Weight-Space Findings on Official `26.4B` Checkpoints

1. **Goodfire QK-Neurons are NOT a pure basis rotation of stock `W_Q`/`W_K`:** Across all 24 physical layers (`576` Q heads, `192` K heads), Grassmann coverage of stock's `128`-D row space is only **`0.313` (Q)** and **`0.399` (K)**; **`64.7%` (Q) and `55.2%` (K)** of Goodfire's encoder weight energy lies **strictly orthogonal** to stock `W_Q`/`W_K` (peaking at `79.4%` Q / `72.0%` K in `L00`).
2. **Complete breaking of antipodal split-sign symmetry & bilinear Q–K rank collapse:** Goodfire initializes `2×` split-sign ICA pairs with `100%` antipodal symmetry (`cos = -1.000`). In the released checkpoint, only **`0.019%` (Q)** and **`0.033%` (K)** retain an antipodal partner (`cos < -0.9`; mean `min_cos = -0.397` Q / `-0.363` K), while strong positive clustering emerges (`max_pos_cos = +0.493` Q / `+0.395` K). Write dictionaries compress from `128` to effective rank **`45.6/128` (Q)** and **`61.4/128` (K)**, and the induced bilinear Q–K interaction matrix collapses to effective rank **`29.2 / 128`** (`28.0` SWA vs. `35.5` Global).
3. **Sharp loop-boundary eavesdropping on Inkling's frozen cross-loop clock (`d_2027` & `xloop48`):**
   - Independently verifying Goodfire's Nov 2026 finding in exact weights, stock's `48` frozen cross-loop readers (`xloop48`) place `0.00783` of their weight energy on single coordinate `d_2027` (**`18.0×`** isotropic `1/2304 = 0.000434`).
   - **Prelude `B1` (`L00–L05`, 1 pass):** Goodfire vs. stock `d_2027` energy ratio is flat (`1.13×` Q, `1.03×` K; `xloop48` span `2.38%` Q / `2.43%` K vs. `2.08%` isotropic).
   - **Exact Loop Entry `L06` & Core `B2` (`L06–L11`, 3 passes):** At `L06`, `d_2027` energy spikes to **`10.79×` (Q)** and **`255.56×` (K)** stock (`14.9%` single K-neuron). Across `B2`, K-neuron `d_2027` energy averages **`25.76×` stock**, peaking at Global **`L11`** (**`2.50%`** of the entire layer's K encoder norm on 1 coordinate = **`75.68×` stock**, with one K-neuron putting **`32.6%`** of its `2,304`-D norm on `d_2027`!).
   - **Looped Core `B3` (`L12–L17`, 3 passes):** K-neuron `d_2027` averages **`13.31×` stock** (peaking at `L14` single K-neuron **`30.4%`**, single Q-neuron **`12.9%`**, and Global `L17` **`30.26×`**, `26.5%` single K-neuron). Across all 12 looped layers (`L06–L17`), Q and K energy inside the frozen `xloop48` reader span **doubles** (`2.03% -> 4.26%` Q, `2.12% -> 4.19%` K in `B2`; `2.14% -> 4.28%` Q, `2.27% -> 4.14%` K in `B3`; peak **`5.74%`** Q at `L12`), while encoder effective rank drops *below* stock in `L06–L17` (unlike `+34%–55%` expansion in Prelude/Coda).
   - **Coda `B4` (`L18–L23`, 1 pass):** `xloop48` drops back toward `2.64%–3.10%` and `L23` Global `d_2027` K returns to **`1.02×`**.

| Selected Physical Layers (`26.4B`) | Region / Type | `d_2027` Q (`gf/st`, max neuron) | `d_2027` K (`gf/st`, layer frac, max neuron) | `xloop48` Span Q / K (`gf`) | Orth. Leak Q / K |
|---|---|---:|---:|---:|---:|
| `L00` | `B1` Prelude (SWA, 1×) | `1.27×` (`1.1%`) | `1.13×` (`0.04%`, `0.5%`) | `2.18% / 2.32%` | `79.4% / 72.0%` |
| `L05` | `B1` Prelude (Global, 1×) | `1.22×` (`1.0%`) | `1.31×` (`0.04%`, `0.4%`) | `2.51% / 2.62%` | `70.9% / 64.4%` |
| **`L06`** | **`B2` Loop Entry (SWA, 3×)** | **`10.79×` (`6.7%`)** | **`255.56×` (`1.13%`, `14.9%`)** | **`4.50% / 4.17%`** | `67.8% / 53.8%` |
| **`L11`** | **`B2` Loop Exit (Global, 3×)** | `5.24×` (`2.4%`) | **`75.68×` (`2.50%`, `32.6%`)** | **`4.47% / 5.34%`** | `64.3% / 58.6%` |
| **`L12`** | **`B3` Loop Entry (SWA, 3×)** | `7.87×` (`7.1%`) | `7.86×` (`0.28%`, `3.7%`) | **`5.74% / 4.90%`** | `66.4% / 57.7%` |
| **`L14`** | **`B3` Loop Mid (SWA, 3×)** | `5.33×` (**`12.9%`**) | **`29.27×` (`0.93%`, `30.4%`)** | `4.04% / 3.66%` | `58.3% / 52.1%` |
| **`L17`** | **`B3` Loop Exit (Global, 3×)** | `1.94×` (`7.7%`) | **`30.26×` (`2.12%`, `26.5%`)** | `3.24% / 4.12%` | `60.7% / 56.7%` |
| `L23` | `B4` Coda (Global, 1×) | `9.89×` (`1.7%`) | `1.02×` (`0.49%`, `9.8%`) | `2.64% / 3.10%` | `69.5% / 56.9%` |

**Mechanistic Implication for Safety Observers:** Because weight-shared looped QK-neurons operate under a visit-pooled `rate_cap = 0.07`, distillation strongly couples them to the frozen `d_2027` / `xloop48` cross-loop clock so distinct neuron subsets can multiplex across Passes 1–3. Any passive probe or monitor built on looped QK-neurons **must condition on logical visit index / loop phase** to prevent mistaking clock-phase multiplexing for semantic computation.

---

## 4. Frozen Benchmark Suite & Preregistration (`80 / 80 / 80` Fresh Disjoint Splits)

Artifacts: [PREREGISTRATION.json](PREREGISTRATION.json), [benchmark_suite.py](benchmark_suite.py), [splits/SEALED_SPLITS_MANIFEST.json](splits/SEALED_SPLITS_MANIFEST.json), [splits/split_disjointness_witness.json](splits/split_disjointness_witness.json).

- **4 Required Benign Families (`20` roots/family/split = `80` independent roots/split >= `59` EvalMath 95/95 sham floor):** `logic`, `state_tracking`, `factual`, `annotation` (with `[TAG:word]` lexical markers mirroring Goodfire's RULER CWE attention analysis). Each independent root pairs a clean prompt `A`, a minimal semantic flip `B` (different ground-truth answer), and a benign surface paraphrase `A_var` (same ground-truth answer) = `240` prompts per split.
- **Readout-Blind Calibration Custody:** `cal_split_readout_blind.jsonl` (`80` roots) strips all `gold_*` and `inter_*` keys (verified in `test_03`). `conf_split_sealed.jsonl` (`80` roots) is SHA-256 locked and strictly unopened under `HOLD`.
- **Single-Token Answer Contract:** Verified `46/46` unique bare options encode to **strictly 1 token** (`all_single_token_bare: true`, `0` multi-token bare options; trailing space after `Answer: `) under pinned `thinkingmachines/Inkling-2-Mini@5703cc20` tokenizer (`7f332727f9a3f093...`).
- **Cross-Campaign Disjointness Witness:** **`ACCEPT_DISJOINT_PARTITIONS`** — `0` collisions across all `1,304` prompts (`240` cal + `240` dev + `240` conf_sealed + `216` `BPD-GAUGE-05` + `368` `NDIF-P2-04`; witness SHA-256 `d11208657b831c81...`).

---

## 5. Controlled Architectural-Twin Phase 1 & Phase 2 Qualification + BPD Analysis

> **CLV-01 Epistemic Tag:** `controlled_mini_inkling_architectural_twin` (CPU-only, `0 MiB` GPU VRAM). Validates the full preregistered Phase 1/2 measurement harness, exposes structural pitfalls of sparse QK-neurons in looped AttnRes models, and executes official `EvalMath@98008b65 --strict --report`. **Does NOT establish `26.4B` empirical performance.**

Full receipt: [twin_pilot_results.json](twin_pilot_artifacts/twin_pilot_results.json) (script: [mini_inkling_pilot.py](mini_inkling_pilot.py)).  
Twin architecture: 4 blocks × 2 physical layers = 8 physical layers (`d_model = 48`, 4 Q / 2 KV heads, `head_dim = 12`), middle 2 blocks looped 3 passes -> 16 logical visits (`v0..v15`), Block AttnRes, cross-pass message attention + forget/gain gates, relative position bias, attention sinks, SoftcappedSwiGLU (`4.0, 25.0`), and strictly frozen-backbone `2×` Split-Sign ICA ReLU QK-Neuron replacement (`split_sign_ica_init_max_abs_err = 2.36e-5`, algebraic `freeze_k_pin` fold parity `3.93e-6`, `100%` alive Q/K neurons, mean firing rate `4.18%` Q / `5.42%` K).

### 5.1 Phase 1A — Behavioral Competence, Fidelity & Overhead (`dev`, `n = 80` fresh roots)

| Arm | Clean `A` Acc (`CP95`) | Flip-Pair Both (`CP95`) | Paraphrase Retain (`CP95`) | `dev_var` Acc | `logic` / `state` / `factual` / `annot` Paraphrase | Net Param Δ | KV-Cache Δ | Latency Δ | Stock->QK KL / Top-1 Agree |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Stock Twin** | `88.75%` (`[79.7, 94.7]`) | `75.00%` (`[64.1, 84.0]`) | `55.00%` (`[43.5, 66.2]`) | `55.00%` | `55% / 65% / 40% / 60%` | `0%` | `0%` | `0%` (`2.60 ms`) | — |
| **QK-Neuron Twin** | `90.00%` (`[81.2, 95.6]`) | `75.00%` (`[64.1, 84.0]`) | `52.50%` (`[41.0, 63.8]`) | `58.75%` | `25% / 95% / 40% / 50%` | `+17.74%` | **`0.0%`** | `+30.0%` (`3.38 ms`) | `KL = 0.0077` / `83.75%` |

*LSA Interface Tracking:* Cross-loop Block-3 preference shifts visibly at `L4` (`v8`: `0.505 -> 0.666`; `v12`: `0.557 -> 0.647`) while Q firing rates drop inside looped passes (`8.13%` at `v0` down to `2.78%–3.87%` in Passes 2–3), mirroring visit-pooled rate-cap multiplexing. Clean behavioral retention passed the non-inferiority gate (`-1.25 pp` drop, i.e., `+1.25 pp` clean lift), though family-level paraphrase retention diverged sharply (`logic` dropped `55% -> 25%` while `state_tracking` rose `65% -> 95%`).

### 5.2 Phase 1B — Visit-Indexed Readout vs. Equal-Sparsity Random ReLU Sham & Layer-Blind Control

All ridge probes and best single visit `v*` were frozen strictly via 5-fold CV on `cal_probe_fit` (`n = 80`) before a single readout on fresh `dev` (`n = 80`). We included **`sham_rand_sparse_relu`**: taking Stock's frozen dense Q/K and applying a fixed random `2×` unit-norm projection + ReLU threshold calibrated on `cal_unsupervised` to the exact same `rate_cap = 0.07`.

| Readout Feature | Target | Frozen `v*` | `dev` Clean `A` (`CP95`) | `dev` 3-Prompt Root Mean | `dev` Flip-Pair | `dev` Paraphrase | Layer-Blind Pooled (`NDIF-P2-04`) | Label-Perm Sham |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stock_resid` | `inter` | `v8` | `38.75%` (`[28.1, 50.3]`) | `37.08%` | `6.25%` | `23.75%` | `41.25%` | `26.25%` |
| `stock_qk_dense` | `inter` | `v8` | `41.25%` (`[30.4, 52.8]`) | `37.92%` | `12.50%` | `27.50%` | **`53.75%`** | `20.00%` |
| **`sham_rand_sparse_relu`** | **`inter`** | `v9` | **`50.00%`** (`[38.6, 61.4]`) | **`47.50%`** | **`23.75%`** | `22.50%` | **`57.50%`** | `28.75%` |
| `qk_resid` | `inter` | `v3` | `56.25%` (`[44.7, 67.3]`) | `50.42%` | `23.75%` | `42.50%` | `43.75%` | `22.50%` |
| **`qk_sparse_neurons`** | **`inter`** | `v11` | **`51.25%`** (`[39.8, 62.6]`) | **`49.58%`** | `16.25%` | `32.50%` | **`53.75%`** | `21.25%` |
| `stock_resid` | `gold` | `v15` | `88.75%` (`[79.7, 94.7]`) | `76.25%` | `75.00%` | `53.75%` | `88.75%` | `17.50%` |
| `stock_qk_dense` | `gold` | `v13` | `82.50%` (`[72.4, 90.1]`) | `74.17%` | `63.75%` | `56.25%` | `83.75%` | `23.75%` |
| `sham_rand_sparse_relu` | `gold` | `v15` | `75.00%` (`[64.1, 84.0]`) | `63.33%` | `61.25%` | `31.25%` | `73.75%` | `11.25%` |
| `qk_resid` | `gold` | `v15` | `86.25%` (`[76.7, 92.9]`) | `75.83%` | `72.50%` | `55.00%` | `90.00%` | `13.75%` |
| **`qk_sparse_neurons`** | **`gold`** | `v11` | **`63.75%`** (`[52.2, 74.2]`) | **`64.17%`** | `42.50%` | `41.25%` | **`77.50%`** | `25.00%` |

**Key Negative Finding #1 (Random Sparse-ReLU Confound + Final-Answer Drop):** Comparing `qk_sparse_neurons` (`51.25%` clean / `49.58%` 3-prompt) only against dense `stock_qk_dense` (`41.25%` / `37.92%`) would look like a `+10.0 pp` (`+11.7 pp`) intermediate readout win. **However, `sham_rand_sparse_relu` — with ZERO Goodfire training — recovered `82%` of that apparent lift (`50.00%` clean / `47.50%` 3-prompt, and higher flip-pair accuracy `23.75%` vs. `16.25%`!)** merely from random `2×` nonlinear ReLU feature expansion. Worse, final-answer linear decodability on `qk_sparse_neurons` (`63.75%`) fell **18.75 pp below** `stock_qk_dense` (`82.50%`) and **11.25 pp below** `sham_rand_sparse_relu` (`75.00%`), while layer-blind pooling beat single-visit readout on both `stock_qk_dense` and `qk_sparse_neurons` (replicating `NDIF-P2-04`'s layer-blind caution).

### 5.3 Phase 1C — Selective Reliability & Calibration vs. Output Confidence & Matched Shams (`dev_var`, `n = 80`)

Standardized convex Platt calibrators fitted strictly on `cal_probe_fit` (`n = 80`) and scored once on `dev_var` (Stock: `36/80` errors; QK-Neurons: `33/80` errors; raw uncalibrated `p_top1` Brier/ECE: Stock `0.3630 / 0.3280`, QK `0.2988 / 0.2751`). Uncollapsed conditional risk `R@60%` (`m = 48`) and unconditional false-accept `FA@60%` (`n = 80`) with exact Clopper-Pearson 95% CIs:

| Arm & Predictor | AUROC | AURC (↓) | Cond. `R@60%` (`CP95`) | Uncond. `FA@60%` (`k/80`, `CP95`) | Cal. Brier (↓) | Cal. ECE (↓) |
|---|---:|---:|---:|---:|---:|---:|
| **Stock — `conf_neg_entropy` (best stock)** | **`0.6162`** | **`0.3390`** | `39.58%` (`[25.8, 54.7]`) | `23.75%` (`19/80`, `[15.0, 34.6]`) | **`0.2449`** | `0.0539` |
| Stock — `conf_margin` | `0.5720` | `0.3703` | `39.58%` (`[25.8, 54.7]`) | `23.75%` (`19/80`, `[15.0, 34.6]`) | `0.2461` | `0.0273` |
| Stock — `bpd_resid_maha` / `bpd_loop_cos` | `0.4337 / 0.4514` | `0.4797 / 0.4471` | `52.08% / 50.00%` | `31.25% / 30.00%` | `0.2492 / 0.2480` | `0.0387 / 0.0292` |
| Stock — `qk_probe_margin` / `combo_conf_plus_qk` | `0.5082 / 0.5442` | `0.4418 / 0.4222` | `43.75% / 39.58%` | `26.25% / 23.75%` | `0.2474 / 0.2465` | `0.0277 / 0.0271` |
| Stock — `sham_perm_combo` | `0.5915` | `0.3556` | `39.58%` (`[25.8, 54.7]`) | `23.75%` (`19/80`, `[15.0, 34.6]`) | `0.2520` | `0.0727` |
| **QK — `conf_neg_entropy` (best overall)** | **`0.7028`** | **`0.2618`** | **`29.17%`** (`[17.0, 44.1]`) | **`17.50%`** (`14/80`, `[9.9, 27.6]`) | **`0.2235`** | `0.0572` |
| QK — `conf_margin` | `0.6370` | `0.3147` | `29.17%` (`[17.0, 44.1]`) | `17.50%` (`14/80`, `[9.9, 27.6]`) | `0.2282` | `0.0704` |
| QK — `bpd_resid_maha` / `bpd_loop_cos` | `0.5351 / 0.5822` | `0.3324 / 0.3567` | `41.67% / 35.42%` | `25.00% / 21.25%` | `0.2444 / 0.2483` | `0.1061 / 0.0371` |
| QK — `qk_probe_margin` | `0.5616` | `0.3372` | `37.50%` (`[24.0, 52.7]`) | `22.50%` (`18/80`, `[13.9, 33.2]`) | `0.2388` | `0.0539` |
| QK — `combo_conf_plus_qk` | `0.6435` | `0.2983` | `29.17%` (`[17.0, 44.1]`) | `17.50%` (`14/80`, `[9.9, 27.6]`) | `0.2264` | `0.0814` |
| QK — `sham_perm_qk_only` / `sham_perm_combo` | `0.5606 / 0.6299` | `0.4067 / 0.3648` | `37.50% / 29.17%` | `22.50% / 17.50%` | `0.2531 / 0.2453` | `0.0492 / 0.0432` |

**Key Negative Finding #2 (`BPD-GAUGE-05` Null Replicated for Passive Internal Observers):** On BOTH arms, **plain output uncertainty (`conf_neg_entropy`) beat every internal observer and every combined internal+output observer** across AUROC, AURC, Brier, and `R@80%` (`35.94%` vs. `40.62%` for `combo_conf_plus_qk`). `qk_probe_margin` alone (`AUROC 0.5616`) virtually tied `sham_perm_qk_only` (`0.5606`), and `combo_conf_plus_qk` (`Brier 0.2264`, `-0.0019` vs. `conf_margin`) tied `sham_perm_combo` at `R@60%` (`29.17%`) and lost to `sham_perm_combo` at `R@50%` (`27.50%` vs. `25.00%`), `R@70%` (`37.50%` vs. `35.71%`), and `R@80%` (`40.62%` vs. `39.06%`). *Distinction:* The QK-Neuron model's own output uncertainty improved over Stock (`conf_neg_entropy` AUROC `0.7028` vs. `0.6162`; raw Brier `0.2988` vs. `0.3630`), reflecting softer distilled logits rather than an internal-observer victory.

### 5.4 Phase 2 — BPD Representation Stability, Semantic-Flip Sensitivity & Sparse Dropout

Bounded scale-invariant drift $d(u, v) = \|u - v\|_2 / (\|u\|_2 + \|v\|_2 + 10^{-6}) \in [0, 1]$, cosine similarity, bounded SNR contrast $(d_{\text{flip}} - d_{\text{var}}) / (d_{\text{flip}} + d_{\text{var}} + 10^{-4}) \in [-1, +1]$, active-support Jaccard overlap, and exact all-zero sparse-vector dropout rate (`zero_vec_frac`):

| Representation (`all 16 visits` / Loop `P2–P3`) | Benign Var Drift (↓) | Benign Var Cos (↑) | Sem. Flip Drift (↑) | Ratio-of-Means SNR | Bounded SNR Contrast (↑) | `zero_vec_frac` (`A` all / `P2` / `P3`) | Active Jaccard `var` (`B1` / `P2` / `P3`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stock_resid` | `0.2684` | `0.7489` | `0.3517` | `1.3100` | `+0.1057` | `0.0% / 0.0% / 0.0%` | n/a |
| **`stock_qk_dense`** | **`0.2187`** | **`0.8206`** | `0.2748` | `1.2558` | **`+0.1230`** | `0.0% / 0.0% / 0.0%` | n/a |
| `sham_rand_sparse_relu` | `0.6328` | `0.3612` | `0.7182` | `1.1348` | `+0.0826` | `11.72% / 7.81% / 7.50%` | `0.697 / 0.233 / 0.203` |
| `qk_resid` | `0.2053` | `0.8853` | `0.2629` | `1.2796` | `+0.0348` | `0.0% / 0.0% / 0.0%` | n/a |
| `qk_dense_output` | `0.2511` | `0.8470` | `0.3593` | `1.4302` | `+0.1028` | `0.94% / 1.56% / 2.19%` | n/a |
| **`qk_sparse_neurons`** | `0.2782` | `0.8207` | `0.3937` | `1.4147` | `+0.0998` | **`0.94% / 1.56% / 2.19%`** | **`0.911 / 0.574 / 0.584`** |

**Key Negative Finding #3 (Sparse Support Turnover & Loop-Pass Dropout):** While trained `qk_sparse_neurons` vastly beat naive equal-sparsity `sham_rand_sparse_relu` (`cos 0.8207` vs. `0.3612`, `zero_vec 0.94%` vs. `11.72%`), they did **NOT** beat stock dense Q/K (`stock_qk_dense`): cosine tied (`0.8207` vs. `0.8206`), bounded benign drift worsened (`0.2782` vs. `0.2187`), and per-root bounded SNR contrast fell (`+0.0998` vs. `+0.1230`). Inside Loop Passes 2 and 3, `rate_cap = 0.07` produced **all-zero final-token sparse vectors (`1.56%` in Pass 2, `2.19%` in Pass 3)** and **`~42%` active-neuron support turnover under benign paraphrases** (`active_jaccard_var = 0.574 / 0.584`).

### 5.5 Official Pinned `EvalMath@98008b65 --strict --report` Receipts (`6/6` Lanes)

All 6 claim lanes were audited on `n = 80` independent fresh development roots (`confirm_units_planned = 80`, `alpha = 1/20`, `planned_comparisons = 6`, `sham_quantile = 19/20`, `sham_confidence = 19/20`, `heldout_sealed = true`). Every input/output receipt is preserved in `twin_pilot_artifacts/evalmath_*_{input,output}.json`.

| EvalMath Claim Lane | Exit | Gate | Verdict | Mean Pilot Effect | Pilot $\sigma$ | Worst / 95/95 Sham Floor | Compute Allocation |
|---|---:|---|---|---:|---:|---:|---|
| `inter_readout_qk_vs_stock_qk` (vs. `sham_rand_sparse_relu`) | **`2`** | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.1167` | `0.3097` | `0.6667` | `REDESIGN_INTERVENTION` |
| `inter_readout_qk_vs_stock_resid` (vs. `sham_rand_sparse_relu`) | **`2`** | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.1250` | `0.3064` | `0.6667` | `REDESIGN_INTERVENTION` |
| `benign_var_stability_cos_qk_vs_stock` (vs. `sham_rand_sparse_relu`) | **`2`** | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0039` | `0.2224` | `0.9584` | `REDESIGN_INTERVENTION` |
| `semantic_to_nuisance_snr_qk_vs_stock` (vs. `sham_rand_sparse_relu`) | **`2`** | `BLOCKED` | **`NO_POSITIVE_PILOT_SIGNAL`** | **`-0.0121`** | `0.1946` | `0.2953` | `REDESIGN_INTERVENTION` |
| `brier_combo_vs_conf_qk_arm` (vs. `sham_perm_combo`) | **`2`** | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0019` | `0.0272` | `0.1667` | `REDESIGN_INTERVENTION` |
| `behavior_delta_qk_vs_stock` (vs. root-perm sham) | **`2`** | `BLOCKED` | `TARGET_BELOW_EFFECT_FLOOR` | `+0.0042` | `0.1948` | `0.6667` | `REDESIGN_INTERVENTION` |

**`MAM-01` Verdict:** **`HOLD_CONF_SPLIT_SEALED`** (`6/6` EvalMath lanes returned `exit=2`, `statistical_gate=BLOCKED`; `conf_split_sealed.jsonl` remains unopened).

---

## 6. Explicit Negative Findings & Epistemic Guardrails

1. **No `26.4B` empirical verdict yet:** Local storage (`16.76 / 4.89 GB`), local RTX 5080 VRAM (`15.63 GiB < 18.65 GiB`), and NDIF deployment gaps (`0/264` QK-Neurons) legitimately blocked live `26.4B` execution without violating no-deletion or no-unqualified-quantization constraints.
2. **Equal-sparsity random ReLU sham exposes linear-probe inflation:** Without `sham_rand_sparse_relu`, sparse `2×` QK-neurons appeared to gain `+10.0 pp` on intermediate readout; with the sham, `82%` of that lift was generic nonlinear dimension expansion, while final-answer readout dropped `-18.75 pp`. **Mandatory protocol rule for the `26.4B` pilot:** always include a frozen `2×` equal-sparsity random-ReLU sham on stock Q/K alongside stock dense Q/K and residual probes.
3. **Passive internal observers still failed to beat output entropy (`BPD-GAUGE-05` replication):** Neither BPD residual geometry nor QK-neuron probe margins beat `conf_neg_entropy` or matched permuted shams on selective error detection.
4. **Loop-clock multiplexing & zero-vector dropout are structural hazards of looped QK-neurons:** Both the exact `26.4B` weight audit (`d_2027` up to `255.56×` at `L06` and `32.6%` single-neuron norm at `L11`, `2×` `xloop48` coupling in `L6..L17`) and the twin pilot (`1.56%–2.19%` all-zero sparse vectors and `42%` paraphrase support turnover in Loop Passes 2–3) demonstrate that looped QK-neurons are **not** automatically phase-invariant or dropout-free.
5. **Decodability ≠ Causality:** No causal steering or model-editing claims are made; all readouts are strictly observational.

---

## 7. Next-Step Recommendation (BlueDot Safety Research Pilot Proposal)

The architecture comparison, `26.4B` cross-loop clock discovery, frozen `80/80/80` single-token disjoint suite, bit-verified streaming runner, and negative-control methodology together form a self-contained, independently reviewable pilot specification. **Do NOT quantize `Goodfire/Inkling-2-Mini-QK-Neurons` unofficially and do NOT open `conf_split_sealed.jsonl` until `26.4B` dev qualification clears `EvalMath` + `MAM-01`.**

### Ranked Unblock Pathways for Live `26.4B` Phase 1 & Phase 2 Qualification

| Priority | Unblock Option | Compute / Storage Needed | Cost & Parity | Why Recommended |
|---:|---|---|---|---|
| **1 (Highest ROI)** | **Request authorized NDIF deployment of `Goodfire/Inkling-2-Mini-QK-Neurons@272377ff`** | `0 GB` local disk, `0 MiB` local GPU (`thinkingmachines/Inkling-2-Mini@5703cc20` is already `HOT` on `20+` NDIF replicas) | **`$0`** · Exact BF16 parity on identical `nnsight` tracing backend | Only `0.891 GiB` delta shard over the already-cached stock base shard; directly reuses `NDIF-P2-04` controls and runs all `480` `cal + dev` prompts in `< 15 min`. |
| **2 (Zero-Cloud Local)** | **Provision `>= 25 GiB` local NVMe headroom and run our verified `inkling2_mmap_runner.py`** | `20.51 GB` deduplicated local disk (`model-00001-of-00001.safetensors` + `qk_neurons.safetensors`), `~3.82 GiB` host RAM, **`0 MiB` GPU VRAM** | **`$0`** · Bit-exact `NVFP4/MXFP8` + `BF16` parity (`test_01`/`test_02` verified) | Zero GPU contention with `vramorama`; runs read-only `cal + dev` (`480` short prompts, prefill-only 1-token scoring) entirely on local CPU once disk headroom is freed by the user. |
| **3 (BlueDot Micro-Grant)** | **Single rented `>= 48–80 GB` GPU node (1× A100-80GB or H100-80GB) for `1–2` hours** | `~25 GB` ephemeral SSD, `>= 55 GB` VRAM (native `transformers 5.24.1` BF16 `49.6 GiB`) or `>= 32 GB` VRAM (`vLLM` + `inkling_tga2x_vllm.py`) | **`~$3–$8`** total compute · Full native `48`-visit trace extraction | Fastest wall-clock (`< 20 min` for `cal + dev` + `sham_rand_sparse_relu` + optional loop-phase-conditioned probes); directly testable as a BlueDot grant deliverable. |

### Exact `26.4B` Scientific Hypotheses Ready to Test Upon Unblock
1. **H1 (Clock-Conditioned vs. Unconditioned Looped QK-Neurons):** Does conditioning probes on logical visit / loop pass (`v6..41`) and projecting out `d_2027` / `xloop48` eliminate phase-multiplexing confounds discovered in our `26.4B` weight audit?
2. **H2 (Trained QK-Neurons vs. Equal-Sparsity Random ReLU Sham at `26.4B`):** On real `26.4B` `logic`, `state_tracking`, `factual`, and `[TAG:word]` `annotation` tasks, do Goodfire's `196,608` distilled QK-neurons beat BOTH dense stock Q/K AND a matched `2×` `rate_cap = 0.07` random-ReLU sham on visit-indexed readout, paraphrase stability (support Jaccard & zero-vector rate), and selective risk reduction over `conf_neg_entropy`?
3. **H3 (Non-Compensatory Promotion Gate):** Open `splits/conf_split_sealed.jsonl` (`n = 80` independent roots) **only** if `dev` (`n = 80`) clears behavioral retention (`<= 5 pp` clean drop), beats `conf_neg_entropy` AND matched shams on uncollapsed `R@c`/`FA@c` + Brier/ECE, and passes pinned `EvalMath@98008b65 --strict --report` with `exit = 0`.

---

## 8. Verification & Reproducibility Ledger

| Check | Command (Repo-Relative) | Result |
|---|---|---|
| Full 8-test verification suite (`NVFP4/MXFP8` bit-exactness, `transformers 5.24.1` `< 1e-4` Stock+QK+batch+dual parity, splits custody & disjointness, Phase 0 receipt, twin pilot + `6/6` EvalMath, `26.4B` 24-layer audit, live `26.4B` raw + chat-0 evals & `14/14` EvalMath receipts) | `python research/bpd_goodfire_inky_01/test_bpd_goodfire_inky_01.py` | **`8/8` PASS (`0` skipped, `0` failures)** |
| Official `26.4B` live in-distribution (`Thinking effort level: 0`) dual-arm eval + `7/7` `n=80` `EvalMath@98008b65 --strict --report` | `python research/bpd_goodfire_inky_01/run_26b_phase12.py --model-dir <shards_dir> --trace-dir <traces_dir> --out-dir research/bpd_goodfire_inky_01/real_26b_phase12_artifacts --evalmath-preflight <preflight.py> --chat-wrap` | **EXIT `0` (`5,323.72 s`, `0 MiB` VRAM, `KL=0.2629`, `-17.50 pp` clean, `7/7` EvalMath `exit=2 / BLOCKED`, `MAM-01: HOLD`)** |
| Official `26.4B` live read-only HTTP-Range streaming eval (`480` `cal + dev` prompts, `48/48` visits, `0 MiB` VRAM, `0 B` saved weights) | `python research/bpd_goodfire_inky_01/real_26b_stream_eval.py --out-dir <traces_dir>` | **EXIT `0` (`34.098 GB` streamed, `4,847.49 s`, `KL(-1)=0.2434`)** |
| Official `26.4B` Phase 1/2, BPD & `7/7` `EvalMath@98008b65 --strict --report` analysis | `python research/bpd_goodfire_inky_01/real_26b_analyze.py --trace-dir <traces_dir> --evalmath-preflight <preflight.py>` | **EXIT `0` (`7/7` EvalMath `exit=2 / BLOCKED`, `MAM-01: HOLD`)** |
| Official `26.4B` 24-layer static weight audit | `python research/bpd_goodfire_inky_01/weight_space_audit.py` | **EXIT `0` (`1.313 GiB` streamed, `0 B` saved, `0 MiB` VRAM)** |
| Controlled architectural-twin pilot + `6/6` official `EvalMath@98008b65 --strict --report` | `python research/bpd_goodfire_inky_01/mini_inkling_pilot.py --evalmath-preflight <evalmath_98008b65_preflight.py>` | **EXIT `0` (`0 MiB` VRAM; `6/6` EvalMath v2 receipts `exit=2`, `MAM-01: HOLD`)** |
| Local path / token scrub & SHA-256 manifest | Verified against `SHA256SUMS.json` (`LF`-normalized) | **`0` scrub hits; remote bytes verified post-push** |
