# Hardware Compatibility & Scheduling Manifest (`NB-SPHERE-ENERGY-01`)

> **Execution Status:** `DRY_RUN_COMPATIBILITY_SPEC_ONLY` — Zero GPU training, zero live-checkpoint compute, and zero paid cloud compute are authorized or executed in `NB-SPHERE-ENERGY-01`. All Stage A verification runs strictly on frozen CPU fixtures (`0 MiB` discrete GPU VRAM).

## 1. Local Target Hardware Envelope

| Accelerator / Host | Measured / Verified Spec | Role in Prospective Stage B (If Authorized) |
|---|---|---|
| **AMD Ryzen AI XDNA2 NPU (`aie2p`)** | 32 AIE2P cores, `0 MiB` discrete GPU VRAM, `< 1` CPU core (`Dexy-s-NPU-Runners`) | **Primary inference & read-only `DeliHookBus` observer engine** for `Nanbeige 4.3-3B` (`45/45` sites at `loops=2`) and `Dory 1.0-4B` (`last_loop` / `per_loop`) |
| **NVIDIA RTX 5080 Laptop GPU** | `16,003 MiB` VRAM, `80W` default / `102W` enforced limit, managed by `vramorama 0.16.1` | BF16 exact-parity Stage B inference (`10–11 GiB` lease), `Dory 2.0-4B` BF16 comparator (`11 GiB` lease), or Stage-1 frozen-base adapter pilots (`14 GiB` lease, unauthorized here) |
| **Host CPU + RAM** | AMD Ryzen AI 9 365 (10C/20T), `47.1 GiB` system RAM | Stage A CPU fixtures (executed here), BF16 CPU exact reference (`GAUGE-05` style), and EBR algorithmic board baseline |
| **80 GiB Workstation / Cloud GPU** | `>= 80 GiB` HBM (NOT authorized in this goal) | Required only for full unfrozen BF16 AdamW training of `4.17B` `Nanbeige 4.3-3B` (`~64.5 GiB`) or from-scratch `P2b` nGPT |

## 2. Model-by-Backend Compatibility Matrix

| Model / Proposal | Exact Pinned Revision | XDNA2 NPU (`0 MiB` VRAM) | RTX 5080 `16 GiB` (`vramorama`) | CPU Reference (`47 GiB` RAM) | Backend Parity / Caveat |
|---|---|---:|---:|---:|---|
| **`Nanbeige 4.3-3B`** (Arms A–D frozen) | `1839e48b` | **YES** (`2.83 GB` `Q4_1` via `convert nanbeige4.3` or direct `Q4_K_M.gguf`, `61 tok/s @ l=2`, `45/45` hooks) | **YES** (`9.16 GiB` peak @ `S=2048`, lease `11G`) | **YES** (`~10 GiB` RAM, `GAUGE-05` `0.0` batch-vs-B1 diff) | Convert `4.3-3B` (`rope_theta=120M`) explicitly; do NOT conflate with local `4.2-3B` (`rope_theta=70M`)! |
| **`Dory 1.0-4B`** (nGPT comparator) | `ee517dd3` | **YES** (`2.64 GB` pre-converted `dory-1.0-4b-npu`, `--mode mechinterp`) | **YES** (`8.40 GiB` peak `last_loop`, lease `10G`) | **YES** (`~9.5 GiB` RAM) | Native `last_loop` KV cache bounds memory across `R in {1,2,4}` |
| **`Dory 2.0-4B`** (GDP+Attn comparator) | `d6a003a0` | **NO** *(GDP Householder-3 + loop-cond kernels not yet ported)* | **YES** (`8.80 GiB` peak `last_loop`, lease `11G`) | **YES** (`~10 GiB` RAM) | Documented NPU fallback to GPU BF16 (`vramorama`) or CPU |
| **`EBR`** (Algorithmic CSP ref) | `5036bda8` | **NO** *(requires `dE/dz` autograd & 2nd-order `create_graph=True`)* | **YES** (`< 2 GiB`, `1.9M` params) | **YES** (sub-GB) | Fixed-board algorithmic CSPs only; not an LLM checkpoint |
| **Proposals `P1 / P2a / P3 / P4`** *(Stage-1 frozen-base adapters)* | *Review only* | Inference only after merge | `10.1–13.4 GiB` (`14G` lease, **UNAUTHORIZED**) | Slow | Full unfrozen AdamW needs `~64.5 GiB` (**DOES NOT FIT 16 GiB**) |
| **Proposal `P2b`** *(Scratch nGPT)* | *Review only* | After conversion | **NO** *(multi-trillion-token pretrain)* | **NO** | Requires multi-GPU cluster (**UNAUTHORIZED**) |

## 3. Mandatory `vramorama` & `npu_deli` Discipline

- Inspect `vramorama ps`, `vramorama power`, and `vramorama leases` before scheduling any GPU job.
- Schedule every future authorized GPU job with attached `vramorama run --vram <SIZE> --owner <LABEL> --max-commit 92 --guard-power 60 --restart 3` (adding `--pending-secs 3600` for WSL2 `vmwp.exe` jobs and `--after <TARGET> --after-quiet 120` behind unqueued holders).
- Never use `--detach`, WMI, or Task Scheduler; never kill foreign sessions' GPU processes.
- See machine-readable templates in [`vramorama_gpu_manifest.json`](vramorama_gpu_manifest.json) and [`npu_deli_manifest.json`](npu_deli_manifest.json).
