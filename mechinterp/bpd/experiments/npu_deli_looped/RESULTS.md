# NPU-DELI-BPD Results: Deli-Sliced AMD XDNA2 Mechanistic Interpretability on `Dory 1.0-4B` and `Nanbeige 4.2-3B`

**Date:** 2026-12-02  
**Hardware:** AMD Ryzen AI 9 365 (`NPU Strix`, XDNA2 `aie2p`, 32 AIE cores, XRT `2.19.0`, 48 GB system RAM; discrete RTX 5080 held idle at `0 MiB` VRAM delta).  
**Evidence Class:** `DEVELOPMENT_ONLY` pretrained fixed-checkpoint task-root study (`n = 64` independent minimal-pair prompt roots nested within each pretrained checkpoint). Zero confirmation cohorts generated; **all sealed BPD cohorts (`ARG-03-N`, `NC09`, `AMM03..AMM09R1`) remain strictly untouched**.  
**Receipts:** [`results/dory_bpd_npu_study.json`](results/dory_bpd_npu_study.json), [`results/nanbeige_bpd_npu_study.json`](results/nanbeige_bpd_npu_study.json).

---

## 1. Architectural Bridge: ANE Deli-Slicing $\rightarrow$ AMD XDNA2 NPU

| Design Axis | Apple Neural Engine (ANE: `maderix/ANE`, `Orion`, `ANEMLL`) | AMD Ryzen AI XDNA2 Deli-Slicer (`xdna2_deli_npu.dll`) |
|---|---|---|
| Hardware primitive | Per-layer / per-op MIL compiled programs (`1×1` conv) | Shape-agnostic signed AIE2P `dequant.xclbin` (`Q4_1→BF16`) + `mm.xclbin` (`BF16×BF16`, optional fused `SiLU`) |
| Zero-copy shared tensor transport | `IOSurface` buffers shared between CPU & ANE | Host-mapped XRT Buffer Objects (`xrt::bo`) shared between CPU & XDNA2 AIE array |
| Compilation amortization | Per-layer delta compilation / static shape buckets | Only 5–6 unique `(M, K, N)` ELF micro-programs compiled once per model, reused across all layers & loops |
| Weight sharing on looped models | Single weight buffer re-dispatched per loop | Single resident `Q4_1` XRT BO per physical weight matrix in system RAM (`~2.3 GB`), reused across all $\tau = 0 \dots T-1$ |
| MechInterp hook surface | Intercept/patch host buffers between ANE slice calls | `DeliHookBus` between every linear/layer/loop dispatch + exact `DoryInputCheckpoint` / `NanbeigeLoopCheckpoint` / 8-layer Coda replay |

### Streaming Conversion & Resident NPU Footprint

Both official HuggingFace BF16 checkpoints were streamed directly via 16-worker HTTP Range requests into compact `Q4_1` (2D matrices, `5 bits/weight`) + per-32-group `Q8_0` (embeddings) + `FP32` (1D norms/scales), writing zero 8 GB BF16 intermediates to disk:

| Model | Source Checkpoint | BF16 Streamed | On-Disk NPU Checkpoint | `Q4_1` Matrices | Mean `Q4_1` Rel-L2 | Resident BO Load Time |
|---|---|---:|---:|---:|---:|---:|
| **Dory 1.0-4B** | `nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16` | `7.95 GB` | **`2.64 GB`** | `289` | `0.08096` | `2.10 s` |
| **Nanbeige 4.2-3B** | `Nanbeige/Nanbeige4.2-3B` | `8.34 GB` | **`2.83 GB`** | `155` | `0.07878` | `1.77 s` |

---

## 2. Study 0: Full-Vocab Zero-Hook Native Parity & Hardware Efficiency

Per [`INK-BPD-06/PROTOCOL.md`](../inkling_component_flow/PROTOCOL.md), full-vocabulary zero-hook native parity between the AMD XDNA2 NPU runner (`use_npu=True`) and exact PyTorch CPU dequantized execution (`use_npu=False`) on identical `Q4_1` weights preceded all causal experiments:

| Metric | `Dory 1.0-4B` (`V = 131,072`) | `Nanbeige 4.2-3B` (`V = 166,144`) |
|---|---|---|
| Full-vocab logit cosine (NPU vs CPU `Q4_1`) | **`0.999749`** | **`0.998062`** |
| Full-vocab KL divergence $D_{\text{KL}}(p_{\text{CPU}} \| p_{\text{NPU}})$ | **`0.000110` nats** | **`0.000855` nats** |
| Greedy Top-1 match / Top-5 overlap | **`True`** (`' Paris'`) / **`5/5`** | **`True`** (`'Paris'`) / **`5/5`** |
| 256-token batched forward (AMD XDNA2 NPU) | **`5.270 s` (`48.57 tok/s`)** | **`3.897 s` (`65.69 tok/s`)** |
| 256-token batched forward (PyTorch CPU ref) | `50.926 s` (`5.03 tok/s`) | `74.487 s` (`3.44 tok/s`) |
| **Measured NPU vs. CPU wall-clock speedup** | **`9.66×`** | **`19.11×`** |
| Discrete GPU (`nvidia-smi`) VRAM before $\rightarrow$ after | `14 MiB → 14 MiB` (**`0 MiB` delta**) | `14 MiB → 14 MiB` (**`0 MiB` delta**) |
| Total live XDNA2 kernel dispatches (`dequant + mm`) | `46,464` (`+` Study 2B/2C) | `55,552` |
| Greedy NPU generation (`"The capital of France is"`) | `" Paris. The capital of Germany is Berlin. The capital of"` | `"Paris.\n</think>\n\nHere are a few ways to"` |

Combined with 8-layer deli-slice checkpointing (Study 2C), a full **64-root $\times$ 4-arm (`256`-trajectory) matched-dose causal sweep executes in `15.7–19.3 s` on the laptop NPU** — enabling interactive BPD dose-frontier and sham-tail calibration completely off the discrete GPU.

---

## 3. Study 1: Elastic Loops ($T = 1..4$) & Dark-Fiber Observable Quotient (`LOOPSCOPE-03`)

Evaluating `n = 16` diverse minimal-pair prompts across elastic loop counts $T \in \{1, 2, 3, 4\}$ while decomposing each `loop_exit` state $h_\tau$ onto the top-64 `lm_head` SVD visible subspace $P_{\text{vis}}$ vs. orthogonal dark fiber $R_\tau = h_\tau (I - P_{\text{vis}})$:

| Model | Loop $\tau$ | Native Acc at $T=\tau+1$ | Direct Logit-Lens Acc | State Radius $\|h_\tau\|_2$ | Dark-Fiber Energy $\|R_\tau\|^2 / \|h_\tau\|^2$ | Cosine $\cos(h_\tau, h_{\tau-1})$ |
|---|---:|---:|---:|---:|---:|---:|
| **Dory 1.0-4B** (nGPT `I-R-O`) | `0` | `100.0%` | `56.2%` | `3.885 ± 0.057` | `96.38%` | — |
| | `1` | `100.0%` | `56.2%` | `3.904 ± 0.055` | `96.39%` | **`0.99991`** |
| | `2` | `100.0%` | `56.2%` | `3.908 ± 0.059` | `96.40%` | **`0.99999`** |
| | `3` | `100.0%` | `56.2%` | `3.903 ± 0.054` | `96.40%` | **`1.00000`** |
| **Nanbeige 4.2-3B** (RMSNorm `[L22]^T`) | `0` | `93.75%` | `93.8%` | `33.613 ± 1.330` | `94.21%` | — |
| | `1` | **`100.0%`** | **`100.0%`** | **`182.067 ± 14.463`** | `94.22%` | **`0.12766`** |
| | `2` | `87.5%` | `81.2%` | `201.723 ± 19.934` | `93.64%` | `0.75972` |
| | `3` | `62.5%` | `56.2%` | `188.261 ± 19.551` | `94.46%` | `0.82286` |

**Mechanistic contrast:**
1. **Dory 1.0-4B** exhibits a tight hypersphere fixed-point attractor ($\cos(h_1, h_2) = 0.99999$, constant norm `~3.90` driven by learned nGPT outlier `lambda_2` channels before `L2Norm` projects back onto $\mathbb{S}^{2559}$), maintaining `100%` OOD stability through $T = 4$. Crucially, direct logit-lens decoding at `loop_exit` is near chance (`56.2%`), while the 8-layer Output Coda `O` decodes that `96.4%`-dark state to `100.0%`.
2. **Nanbeige 4.2-3B** exhibits a **two-phase non-contractive loop**: Loop 0 $\rightarrow$ Loop 1 rotates the representation nearly orthogonally ($\cos = 0.1277$) with a **`5.4×` norm expansion** (`33.6 → 182.1`), boosting accuracy from `93.75% → 100.0%` at trained $T = 2$ before drifting OOD at $T = 3, 4$.

---

## 4. Study 2, 2B & 2C: 64-Root Causal Dark-Fiber Interventions, Loop Repair, & EvalMath Preflight

Across **64 structurally independent minimal-pair prompt roots**, every arm received an **identical physical L2 tangent dose** with **exact norm/sphere preservation** (`max_rel_radius_drift <= 0.0033` in BF16 on Dory; `0.0000–0.0018` on Nanbeige; verified in JSON receipts). `Pure Dark Fiber` directions were explicitly orthogonalized against **both** the top-64 `lm_head` SVD basis $Q_{\text{vis}}$ **and** each root's exact `(clean_ans, donor_ans)` unembedding rows so direct logit-lens perturbation equals zero.

### A. Single-Token `loop_exit(tau=0)` Repair vs. 8-Layer Coda Boundary (`0.35R` Matched Dose)

| Model & Intervention Site | Clean Base | Full Donor $\Delta p$ (Flips) | **Pure Dark Fiber** $\Delta p$ (Flips) | Pure Visible $\Delta p$ (Flips) | Matched Haar Sham $|\Delta p|$ (Flips) |
|---|---:|---:|---:|---:|---:|
| **Dory** `loop_exit(tau=0)` (before Loop 1 + input reinj.) | `55/64` | `+0.0090` (`2/55`) | `+0.0031` (`1/55`) | `+0.0123` (`3/55`) | `0.0245` (`0/55`) |
| **Dory** 8-Layer Coda `O` (`loop_exit(tau=1)`) | `55/64` | **`+0.7719` (`54/55`)** | **`+0.6919` (`50/55`)** | **`+0.7895` (`55/55`)** | `0.2237` (`12/55`) |
| **Nanbeige** `loop_exit(tau=0)` (before Loop 1) | `58/64` | `+0.0002` (`1/58`) | `-0.0018` (`1/58`) | `+0.0203` (`0/58`) | `0.0285` (`0/58`) |
| **Nanbeige** 8-Layer Coda (`L13 → L14..21`, loop 1) | `58/64` | **`+0.4066` (`27/58`)** | **`+0.4059` (`28/58`)** | `+0.0352` (`4/58`) | `0.0281` (`0/58`) |

**Two core BPD findings confirmed on real 3B–4B pretrained looped models:**
1. **Universal Loop-1 Re-Read Repair (`tau=0`):** Single-token perturbations at `loop_exit(tau=0)` are almost completely erased in **both** Dory (`dp = +0.0090`, `2/55` flips; input reinjection + clean KV attention) and Nanbeige (`dp = +0.0002`, `1/58` flips; clean KV attention across 22 layers of Loop 1).
2. **Architecture-Specific Dark-Fiber Causal Dominance at the 8-Layer Coda:**
   - In **Nanbeige 4.2-3B**, causal steering into the final 8 layers is **99.8% Dark-Fiber mediated**: Pure Dark Fiber delivers `+0.4059` (`28/58` flips) vs. Full Donor `+0.4066` (`27/58`), while dose-matched Pure Visible delivers only `+0.0352` (`4/58` — **`11.5×` weaker**!) and matched Haar shams produce **`0/58` flips**.
   - In **Dory 1.0-4B**, both Pure Dark Fiber (`+0.6919`, `50/55` flips) and Pure Visible (`+0.7895`, `55/55` flips) strongly steer the dedicated Output Block `O` (`Dark/Vis = 0.88`), while large-angle Haar shams are noticeably more disruptive (`12/55` flips at `0.35R`), motivating fine dose-frontier calibration below.

### B. Deli-Sliced 5-Point Dose Frontier & Pinned `EvalMath` Preflight (`Study 2C`)

Swept via 8-layer deli-slice replay (`15.7–19.3 s` per 64-root $\times$ 4-arm dose on AMD XDNA2 NPU), evaluated by pinned `EvalMath` `preflight.py` (`SHA-256 c2621a79...`, `alpha=0.05`, `m=3`, `g=128`, `min_effect=0.05`, `target=0.15`, `q=0.95`, `conf=0.95`):

| Model | Dose | Time | Dark Fiber $\Delta p$ (Flips) | Visible $\Delta p$ (Flips) | Sham $|\Delta p|$ (Flips) | 95/95 Sham Floor | Pinned `EvalMath` Verdict (Dark Fiber) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Dory 1.0-4B** | `0.05R` | `15.8 s` | `+0.1879` (`14/55`) | `+0.2590` (`21/55`) | `0.0131` (`0/55`) | `0.1122` | `REDESIGN_OR_PILOT_ONLY` (clears floor & target; `req=348 > 128`) |
| | `0.10R` | `16.3 s` | `+0.4823` (`36/55`) | `+0.5556` (`43/55`) | `0.0398` (`1/55`) | `0.3861` | `REDESIGN_OR_PILOT_ONLY` (effect > floor; `target 0.15 < floor`) |
| | `0.15R` | `17.9 s` | **`+0.6245` (`46/55`)** | `+0.7477` (`54/55`) | `0.0674` (`2/55`) | `0.4214` | `REDESIGN_OR_PILOT_ONLY` (peak `+0.203` over floor; `target < floor`) |
| | `0.25R` | `15.7 s` | `+0.6813` (`49/55`) | `+0.7784` (`54/55`) | `0.1990` (`12/55`) | `0.9553` | `REDESIGN_OR_PILOT_ONLY` (sham worst-case tail explodes) |
| | `0.35R` | `18.0 s` | `+0.6919` (`50/55`) | `+0.7895` (`55/55`) | `0.2237` (`12/55`) | `0.9897` | `REDESIGN_OR_PILOT_ONLY` (sham worst-case tail explodes) |
| **Nanbeige 4.2-3B** | `0.05R` | `19.3 s` | `+0.0179` (`1/58`) | `+0.0012` (`0/58`) | `0.0061` (`0/58`) | `0.0491` | `REDESIGN_OR_PILOT_ONLY` (sub-threshold dose) |
| | `0.10R` | `16.8 s` | `+0.0529` (`3/58`) | `+0.0034` (`0/58`) | `0.0077` (`0/58`) | `0.0567` | `REDESIGN_OR_PILOT_ONLY` (`mean 0.0529 < floor 0.0567`) |
| | **`0.15R`** | **`16.9 s`** | **`+0.1253` (`7/58`)** | `+0.0076` (`2/58`) | **`0.0116` (`0/58`)** | **`0.0927`** | **`READY_FOR_CONFIRMATION`** (`req=116 <= 128`; dev planning only) |
| | `0.25R` | `17.1 s` | `+0.3182` (`20/58`) | `+0.0170` (`3/58`) | `0.0172` (`0/58`) | `0.1879` | `REDESIGN_OR_PILOT_ONLY` (`mean +0.318 > floor`; `target 0.15 < floor`) |
| | `0.35R` | `17.0 s` | **`+0.4059` (`28/58`)** | `+0.0352` (`4/58`) | `0.0281` (`0/58`) | `0.1846` | `REDESIGN_OR_PILOT_ONLY` (`mean +0.406 > floor`; `target 0.15 < floor`) |

> **Scope & Seal Note:** `READY_FOR_CONFIRMATION` on Nanbeige `0.15R` is strictly a **planning verdict for fresh task-prompt roots within this pretrained checkpoint** (`independent_unit = "task_prompt_root_within_pretrained_checkpoint"`), not a confirmation claim and not a cross-checkpoint generalization claim. No confirmation run was executed and no release manifest was issued.

---

## 5. Study 3: Live `INK-BPD-06` (`factor_flow.py`) Integration on Pretrained Loop Captures

We wired live NPU deli-slice captures from both pretrained looped checkpoints directly into BPD's existing [`mechinterp/bpd/experiments/inkling_component_flow/factor_flow.py`](../inkling_component_flow/factor_flow.py) using a rank-16 SVD `TiedComponentLinear` on the final recurrent `mlp.down_proj` writing into next-loop `self_attn.q_proj` (`Q_row0..Q_row3`):

| Model | Writer $\rightarrow$ Next-Loop Reader | Native Output Closure Err | Factor Block Closure Err | Finite Patch Message Decomp Err | Top Comp (`d_gap`) | Clean vs Donor Activation |
|---|---|---:|---:|---:|---|---:|
| **Dory 1.0-4B** | `L27.mlp.down_proj` ($\tau=0$) $\rightarrow$ `L8.self_attn.q_proj` ($\tau=1$) | **`6.94e-18`** | **`5.55e-17`** | **`2.75e-15`** | `c0` (`+0.00086`) | `-0.132` vs `-0.127` |
| **Nanbeige 4.2-3B** | `L21.mlp.down_proj` ($\tau=0$) $\rightarrow$ `L0.self_attn.q_proj` ($\tau=1$) | **`7.99e-15`** | **`2.27e-13`** | **`7.69e-15`** | `c3` (`+0.00009`) | `-8.113` vs `-8.392` |

---

## 6. Takeaways for Advancing BPD Experiments Efficiently on Local NPUs

1. **Deli-slicing unlocks full BPD research on local 3B–4B pretrained looped models at `0 MiB` GPU VRAM:** `9.66×–19.11×` batched NPU speedup plus `~5×–7×` Coda slice checkpointing makes 64-root dose-frontier & Haar-sham calibration sweeps run in **`~16 s` per dose** without touching the discrete GPU.
2. **Highest-leverage next BPD experiments enabled immediately by this runner:**
   - **All-token Loop-0 KV patching vs. single-token Loop-0 patching** to separate KV-re-read repair from Dory's explicit `input_hidden_states` reinjection.
   - **Prospective registered `0.15R` & `0.25R` Nanbeige 4.2-3B Dark-Fiber confirmation study** on a freshly generated, SHA-locked 128-root held-out prompt cohort (with `target_effect` preregistered above the calibrated 95/95 sham floor).
   - **BPD `TiedComponentLinear` training on real pretrained looped layers** using NPU-accelerated clean/corrupted trajectory collection to test transient vs. sustaining component schedules across Dory (`nGPT`) vs. Nanbeige (`RMSNorm`).
