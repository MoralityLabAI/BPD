# `NB-EBR-PT-01` — VRAMorama Lease Estimate & Zero-Spill Compute Plan

> **Authorization Status:** `PRE_COMPUTE_SPECIFICATION_ONLY` — `0` GPU hours, `0 MiB` VRAM, and `\$0.00` paid compute committed in this package. All Stage-B commands below require explicit human authorization before launch.

## 1. Live Host Contention Snapshot (`vramorama 0.16.1`, `2026-12-25 23:33 UTC+8`)

| Resource | Observed State | Operational Consequence |
|---|---|---|
| **RTX 5080 Laptop GPU (`16,003 MiB`)** | `15,512 MiB` in use (`0 MiB` free), **`5,378 MiB` spilled to system RAM**, `3` Windows GPU resets in past `24h` | **NEVER launch an unqueued GPU job right now.** Use XDNA2 NPU / CPU for zero-VRAM runs, or queue strictly via `vramorama run --after-quiet 120 --max-commit 92 --guard-power 60 --restart 3`. |
| **AMD Ryzen AI XDNA2 NPU (`aie2p`)** | `0 MiB` discrete GPU VRAM, `< 1` CPU core (`Dexy-s-NPU-Runners`, `DeliHookBus` 45/45 sites) | Preferred Phase 1A feature extractor for frozen `Nanbeige 4.3-3B` (once converted via `npu_deli.cli convert nanbeige4.3`). |
| **Host CPU + RAM** | AMD Ryzen AI 9 365 (10C/20T), `47.1 GiB` RAM | Runs CPU reference AND Phase 2 decoupled observer training (`1.61M` params on cached features) at `0 MiB` GPU VRAM! |

---

## 2. Itemized Two-Phase Decoupled Compute & Lease Estimate

Because frozen `Nanbeige 4.3-3B` (`4.17B` params, `7.77 GiB` BF16) never receives weight gradients in `NB-EBR-PT-01`, we **decouple** feature extraction from observer post-training (`192` active Stage-B roots = `768` plays; `sealed_confirm_64` strictly untouched):

| Phase | Workload | Peak VRAM | `vramorama` Lease | Disk Cache | Est. Wall Time | Est. GPU-Hrs |
|---|---|---:|---|---:|---:|---:|
| **Phase 1A** *(Preferred)* | Frozen `Nanbeige 4.3-3B` (`Q4_1` XDNA2 NPU, `loops=2`, `DeliHookBus`) feature cache (`768` plays) | **`0 MiB`** | None needed (`NPU`) | `207.6 MB` | `~6.5 min` | **`0.000`** |
| **Phase 1B** *(BF16 Exact Parity)* | Frozen `Nanbeige 4.3-3B` BF16 (`1839e48b`) feature cache (`768` plays, `batch=4`, `no_grad`) | `9.12 GiB` | `--vram 11G --max-commit 92 --guard-power 60 --restart 3 --after-quiet 120` | `207.6 MB` | `~4.5 min` | `0.075` |
| **Phase 2** *(Decoupled Training)* | All `4` matched controls (`ctrl0` `20p`, `ctrl1/2/3` `1.61M` params each) × `3` seeds (`12` runs, `30` epochs, closed-form analytic $\nabla_z E$) | **`0 MiB`** *(CPU)* / `0.65 GiB` *(GPU)* | None *(CPU)* or `--vram 2G` *(GPU)* | `< 20 MB` ckpts | `~6.0 min` *(CPU)* / `~0.8 min` *(GPU)* | `0.000`–`0.013` |
| **Total Conditional Stage B** | **Full decoupled qualification (NPU+CPU vs BF16 GPU)** | `0`–`9.12 GiB` | `11G` + `2G` *(only if GPU path chosen)* | `~230 MB` | **`~5–13 min`** | **`0.000`–`0.088`** |
| **Phase 3** *(BLOCKED)* | Coupled feedback / unfrozen backbone (`64.5 GiB` full BF16 AdamW does NOT fit RTX 5080) | `11.4`–`64.5 GiB` | **BLOCKED** | — | — | **UNAUTHORIZED** |

---

## 3. Mandatory `vramorama` Rules Before Any Future GPU Launch

1. Inspect `vramorama ps`, `vramorama power`, and `vramorama leases` first; never kill foreign sessions' GPU jobs.
2. Always run attached (no `--detach`, no WMI, no Task Scheduler) so Modern Standby wake-lock and Job Object cleanup remain active.
3. For WSL2 CUDA runs (`wsl.exe -d <distro> ...`), pass `--pending-secs 3600` (or `vramorama tag`/`renew`) so `vmwp.exe` allocations stay reserved.
4. Machine-readable templates: [`vramorama_lease_estimate.json`](vramorama_lease_estimate.json).
