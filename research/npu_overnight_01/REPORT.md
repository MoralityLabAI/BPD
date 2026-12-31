# NPU-OVERNIGHT-01 Campaign Report

## Operational Summary & Resource Contract

- **Campaign Status:** `COMPLETED` (`2026-12-30T17:01:28Z` -> `2026-12-31T03:01:38Z`)
- **Wall Clock:** `10.00 h` across `60` weighted slices (`35426.8 s` measured NPU service, `98.4%` NPU duty cycle)
- **Measured NPU Service Split:** Track A **`74.44%`** (`26370.1 s`) vs Track B **`25.56%`** (`9056.6 s`) — target `75% / 25%`
- **RAM High-Water Mark (`GUARDED_HOST_PRESSURE`):** `47.10 / 47.12 GB` host used (external host RAM pressure briefly pushed system available RAM to **`0.01 GB`** < `2.00 GB` floor while campaign process RSS remained bounded at peak **`6917.4 MB`**; `MemoryDiskWatchdog` triggered `14` clean `OOMGuardTriggered` pauses + `3` adaptive batch shrinks with 0 crashes, 0 corrupted shards, and 0 OOM-mislabeled eval failures; ended at `9.84 GB` available)
- **Disk Headroom:** min free **`6.37 GB`** >= `2.00 GB` floor (`compressed_npz=True`)
- **Discrete GPU VRAM:** **`0.0 MiB`** (`cuda_initialized=False`, `nvidia-smi` PID hits `[]`)
- **Paid Compute:** **`$0.00`** | **Sealed Reserve Reads:** **`0`** | **H100 Launch Executed:** **`False`**

## Track A — CentiBeige -> NanBeholder Corpus Foundry (75%)

- **Pinned Native BF16 Source:** `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d` (`P0 R22^2 C0 + InterLoopRMSNorm`)
- **XDNA2 NPU Runtime:** `xdna2_deli_q4_1_v1` (manifest SHA `99a70a187286c75c`, transparent Q4_1-from-BF16 disclosure)
- **BPD #474 68 B Codec (`f199d47a1799`):** codec SHA `458d9ecaacbf1870`, Pythagoras max fp16 err `0.000433`, `90.35x` compression
- **BPD #477 `pos_scalar` EBR Gate (`b981a86046de`):** checkpoint SHA `7a648010c0c764e8`, `g_eff=0.121685`, `0%` negative channels
- **Strict Separate Totals:**
  - Source tokens: **`1,750,084`** (`66.4 tok/NPU-s`)
  - Complete visits (6 Centipede coda sites/token): **`10,500,504`** (`398.2 vis/NPU-s`, `0.525%` of 2B-visit target)
  - 68 B wire patches (`64 B + 4 B` sidecar): **`10,500,504`** (equivalent 256-BF16 observer patches: `126,006,048`)
  - Genuine verifier-bound causal labels (`#477` live Loop-1 replay): **`2,707`**
  - Flushed atomic shards: **`59`** (`656.36 MB` total)
  - 50M `P2(R6)^2 C2` Pretraining Manifest: `manifests/nanbeholder_50m_p2r6x2c2_manifest.json` (`ready=True`)

| Environment | Trajectories (van/ebr) | Source Tokens | Complete Visits | 68B Patches | Causal Labels | Vanilla P1 Acc | #477 EBR P1 Acc | Causal Flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stagecraft` | 924 (462v / 462e) | 183,582 | 1,101,492 | 1,101,492 | 462 | 57.1% | 74.5% | 88 |
| `theysing` | 914 (463v / 451e) | 350,976 | 2,105,856 | 2,105,856 | 451 | 25.3% | 19.7% | 38 |
| `prime_envs` | 914 (463v / 451e) | 286,550 | 1,719,300 | 1,719,300 | 451 | 42.3% | 43.7% | 13 |
| `retrieval_compaction` | 914 (463v / 451e) | 345,501 | 2,073,006 | 2,073,006 | 451 | 32.6% | 41.2% | 41 |
| `annotation` | 906 (459v / 447e) | 237,107 | 1,422,642 | 1,422,642 | 447 | 45.3% | 42.3% | 32 |
| `accounting` | 902 (457v / 445e) | 346,368 | 2,078,208 | 2,078,208 | 445 | 20.1% | 17.3% | 11 |

**Track A Empirical Signal:** The Stagecraft-trained BPD #477 `pos_scalar` EBR gate delivered **`+17.3 pp`** on in-domain `stagecraft` (`74.5%` vs `57.1%`, `88` flips) and transferred **`+8.6 pp`** zero-shot onto `retrieval_compaction` (`41.2%` vs `32.6%`, `41` flips), with neutral `+1.3 pp` on `prime_envs` and mild out-of-domain drift (`-2.8` to `-5.5 pp`) on `accounting`, `annotation`, and `theysing` — confirming the value of preserving matched vanilla controls alongside verifier-bound causal labels across every domain.

## Track B — DataGoblin Qualification: Latest vs Parent vs H100 BF16 (25%)

- **Base Model:** `s1_500m_rem_2k_final_step11344 (TiedAleph 500M schedule r=2 s=1)` (`cca5dc2d35a6c2d7`)
- **Latest Banked Checkpoint:** `aleph_sft_scale_04_v2_h100_final.safetensors` (`1e386535dd061e4a`)
- **Direct Parent Checkpoint:** `aleph_sft_scale_03_muon_final.safetensors` (`55e17d86c94d3a5c`) (lineage verified: `init_adapter_sha256 == parent_sha256` = `True`)
- **Precision Note:** Q4_1 base + Q8_0 embed + FP32 norms on XDNA2 NPU + exact FP32 per-slot rank-16 LoRA deltas (`scale=2.0`); truncation (`T`), tool-budget exhaustion (`B`), and OOM guards (`O`) are tracked separately from clean model failures.

| Suite | Pillar | Parent (NPU) | Latest (NPU) | Paired Delta (L-P) | Latest H100 BF16 Ref | Flags (T=Trunc / B=ToolCap / O=OOM) |
|---|---|---|---|---|---|---|
| `blimp_300` | retention | 251/300 (83.7%) | 253/300 (84.3%) | +0.7pp (p=0.754) | 255/300 (85.0%) | L:0T/0B/0O | P:0T/0B/0O |
| `nl_custody_gate_v1` | custody | 34/80 (42.5%) | 42/80 (52.5%) | +10.0pp (p=0.039) | 47/80 (58.8%) | L:0T/0B/0O | P:0T/0B/0O |
| `mrmb_dev_18` | mrmb | 15/18 (83.3%) | 14/18 (77.8%) | -5.6pp (p=1.000) | 15/18 (83.3%) | L:3T/0B/0O | P:2T/0B/0O |
| `distillbench_dev_16` | annotation | 4/16 (25.0%) | 10/16 (62.5%) | +37.5pp (p=0.031) | 13/16 (81.2%) | L:0T/0B/0O | P:0T/0B/0O |
| `lmcb_dev_16` | retention | 12/16 (75.0%) | 12/16 (75.0%) | +0.0pp (p=1.000) | 12/16 (75.0%) | L:0T/0B/0O | P:0T/0B/0O |
| `account_inky_dev_8` | accounting | 0/8 (0.0%) | 0/8 (0.0%) | +0.0pp (p=1.000) | 1/8 (12.5%) | L:0T/0B/0O | P:2T/0B/0O |
| `practice_dev_14` | terminal | 7/14 (50.0%) | 9/14 (64.3%) | +14.3pp (p=0.625) | 9/14 (64.3%) | L:0T/4B/0O | P:0T/6B/0O |

**Track B Qualification Notes:**
- **Significant gains over parent on XDNA2 NPU:** `distillbench_dev_16` (`+37.5 pp`, McNemar `p=0.031`) and `nl_custody_gate_v1` (`+10.0 pp`, `p=0.039`).
- **Terminal & retention parity with H100 BF16:** `practice_dev_14` completed **`14/14` paired** (with the final 9 parent items completed in a clean `+22.1 min` XDNA2 NPU addendum, `0 MiB` GPU): Latest achieved **`9/14` (`64.3%`)** vs Parent **`7/14` (`50.0%`)** (**`+14.3 pp`**, `3` wins / `1` loss, `p=0.625`), matching Latest H100 BF16 exactly (`9/14`, `0.0 pp` Q4_1 drop vs `-21.4 pp` Q4_1 drop on Parent `10/14 -> 7/14`), with `98.3%` vs `92.2%` valid tool calls (`1` vs `5` invalid) and `4/5` Latest misses + `6/7` Parent misses explicitly flagged `TOOL_BUDGET_EXHAUSTED` (only `1` clean failure each). `lmcb_dev_16` matched H100 BF16 (`12/16 = 75.0%`); `blimp_300` tracked within `-0.7 pp` (`84.3%` vs `85.0%`).
- **Explicit truncation & accounting diagnostics:** On `mrmb_dev_18`, `3/4` Latest misses and `2/3` Parent misses were `TRUNCATED_AT_CAP` (`max_new=256`); untruncated pass rates were `93.3%` vs `93.8%`. On `account_inky_dev_8` (`max_new=512`), Latest improved schema parse (`62.5% -> 100.0%`), `action_exact` (`50.0% -> 87.5%`), and eliminated both parent truncations (`2T -> 0T`), though strict full-close remained `0/8` on Q4_1 NPU (vs `1/8` on H100 BF16).
- **Wall-clock cutoff:** Remaining queued suites (`tb2_harbor_5`, `hs2_val_*`, BPB suites, and Tier 2/3 extensions) remain cleanly resumable from atomic per-item JSONL checkpoints.
