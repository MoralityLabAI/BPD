# NPU-DELI-BPD: ANE-Inspired Deli-Sliced AMD XDNA2 NPU Runner & Looped-Transformer MechInterp (`Dory 1.0-4B` & `Nanbeige 4.2-3B`)

**Evidence class:** `DEVELOPMENT_ONLY` pretrained fixed-checkpoint task-root study (`64` independent minimal-pair prompt roots per model, matched physical L2 dose, exact sphere/RMS-preserving tangent interventions, matched Haar-rotated shams, pinned `EvalMath` preflight). **Zero sealed cohorts touched** (`ARG-03-N`, `NC09`, `AMM03..AMM09R1` strictly untouched).

---

## Core Idea: Translating ANE "Deli-Slicing" to AMD Ryzen AI XDNA2 for BPD

Apple Neural Engine (ANE) reverse-engineering work (`maderix/ANE`, `Orion`, `ANEMLL`) established that fixed-function NPUs with small on-chip SRAM and opaque monolithic compilers can be turned into transparent, hookable mechanistic-interpretability engines by **deli-slicing** transformers into thin, shape-reusable hardware primitives communicating via zero-copy shared buffers (`IOSurface` on ANE $\leftrightarrow$ **XRT Buffer Objects `xrt::bo`** on AMD XDNA2).

This package implements that exact pattern on **AMD Ryzen AI XDNA2 (Strix Point `aie2p`, 32 AIE cores)** using FastFlowLM's shape-agnostic signed kernels (`dequant.xclbin` + `mm.xclbin`) through a lightweight C++ bridge (`runner/native/xdna2_deli_npu.dll`):

1. **Zero-Recompilation Deli-Slicing:** Across all `289` matrices of **Dory 1.0-4B** (`nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16`) and all `155` matrices of **Nanbeige 4.2-3B** (`Nanbeige/Nanbeige4.2-3B`), every projection dimension is an exact multiple of `512 × 128`, requiring only **5–6 cached AIE2P ELF micro-programs** per model — reused across all layers and all recurrent loops $\tau = 0, \dots, T-1$.
2. **RAM-Resident Weights, `0 MiB` Discrete GPU VRAM:** Each model streams directly from HuggingFace Hub via 16-worker HTTP Range requests into compact `Q4_1` + `Q8_0` (`2.64 GB` Dory, `2.83 GB` Nanbeige — no 8 GB BF16 intermediate files), loading resident XRT BOs in **`1.77–2.10 s`** in system RAM with **`0 MiB` discrete GPU VRAM delta**.
3. **Sub-Layer & Loop-Boundary Hook Bus + Deli-Slice Checkpointing:** Between every NPU projection/layer/loop dispatch, the residual stream sits in host-accessible memory for exact capture, norm/sphere-preserving patching, dark-fiber projection, and **prefix/coda slice checkpointing** — cutting 8-layer Coda causal dose-frontier sweeps across 64 roots × 4 arms to **`15.7–19.3 s` per dose** (`~10–19×` faster than CPU full passes, and `~40–60×` faster with deli-slice checkpointing).

## Key Findings Summary (see [`RESULTS.md`](RESULTS.md))

| Metric (Live AMD Strix Point XDNA2 NPU) | `Dory 1.0-4B` (nGPT `I-R-O` looped) | `Nanbeige 4.2-3B` (RMSNorm `[L22]^T` looped) |
|---|---|---|
| Full-vocab zero-hook parity (NPU vs CPU `Q4_1`) | `cos = 0.999749`, `KL = 0.00011`, `top5 = 5/5` | `cos = 0.998062`, `KL = 0.000855`, `top5 = 5/5` |
| 256-tok batched NPU vs CPU throughput | `48.57` vs `5.03 tok/s` (**`9.66×`**), `0 MiB` VRAM | `65.69` vs `3.44 tok/s` (**`19.11×`**), `0 MiB` VRAM |
| Elastic loops `T=1, 2, 3, 4` accuracy (`n=16`) | `100% / 100% / 100% / 100%` (fixed-point `cos=0.99999`) | `93.8% / 100% / 87.5% / 62.5%` (two-phase `cos=0.128`) |
| Single-token `loop_exit(tau=0)` patch (before Loop 1) | `dp = +0.0090` (`2/55` flips) — **repaired by Loop 1** | `dp = +0.0002` (`1/58` flips) — **repaired by Loop 1** |
| 8-Layer Coda (`0.35R`): Pure Dark Fiber vs Pure Visible vs Sham | `+0.6919` (`50/55`) vs `+0.7895` (`55/55`) vs `|0.2237|` (`12/55`) | **`+0.4059` (`28/58`) vs `+0.0352` (`4/58`, `11.5×` weaker!) vs `|0.0281|` (`0/58`)** |
| Pinned `EvalMath` preflight (64 roots, 95/95 sham bound) | `0.05R`: Dark `+0.1879 > 0.1122` floor (`348` worlds for `80%` power); `REDESIGN_OR_PILOT_ONLY` at `g=128` | **`0.15R`: `READY_FOR_CONFIRMATION`** (`+0.1253 > 0.0927` floor, `116 <= 128` worlds; dev planning only) |
| Live `INK-BPD-06` (`factor_flow.py`) closure error | `output = 6.94e-18`, `block = 5.55e-17` | `output = 7.99e-15`, `block = 2.27e-13` |

## Quickstart

```powershell
# 1. Point to extracted FastFlowLM v1.0.14 Windows bundle & model storage directory
$env:NPU_DELI_FLM_DIR = "path\to\flm-bin\extracted"
$env:NPU_DELI_MODELS_DIR = "path\to\npu-models"

# 2. Build the native XDNA2 deli-slice C++ bridge (MSVC x64 BuildTools)
cmd /c mechinterp\bpd\experiments\npu_deli_looped\runner\native\build.cmd

# 3. Run unit tests (CPU-only, includes INK-BPD-06 factor_flow.py integration check)
$env:PYTHONPATH = ".;mechinterp\bpd\experiments\npu_deli_looped\runner"
python -m pytest mechinterp\bpd\experiments\npu_deli_looped\runner\tests\test_deli_math.py -v

# 4. Stream-convert official HuggingFace weights -> compact Q4_1/Q8_0 (~2.6-2.8 GB each)
python -m npu_deli.cli convert all

# 5. Run interactive NPU generation or full Studies 0-3 + EvalMath BPD suite
python -m npu_deli.cli generate dory --prompt "The capital of France is" --loops 2
python -m npu_deli.cli bpd-study all --out-dir results/
```

## Files

- [`RESULTS.md`](RESULTS.md) — Complete experimental report, architectural analysis, and EvalMath receipts.
- [`results/dory_bpd_npu_study.json`](results/dory_bpd_npu_study.json) — Raw Study 0–3 + 5-dose frontier JSON receipt for `Dory 1.0-4B`.
- [`results/nanbeige_bpd_npu_study.json`](results/nanbeige_bpd_npu_study.json) — Raw Study 0–3 + 5-dose frontier JSON receipt for `Nanbeige 4.2-3B`.
- [`runner/`](runner/) — Complete source of the AMD XDNA2 deli-sliced NPU bridge, streaming Q4_1 converter, `DoryNPURunner`, `NanbeigeNPURunner`, `DeliHookBus`, and BPD/EvalMath experiment harness.
