# Pinned Architecture Comparison: `thinkingmachines/Inkling-2-Mini` vs. `Goodfire/Inkling-2-Mini-QK-Neurons`

**Campaign:** `BPD-GOODFIRE-INKY-01`
**Evidence Classes (`EvalMath CLV-01`):**
- File/config/loader comparison: `exact_engineering_and_artifact_audit`
- 24-layer weight-space telemetry: `exact_static_weight_telemetry_official_26b` (`0 B` persisted model weights, `0 MiB` GPU VRAM, `1.313 GiB` streamed layer-by-layer via HTTP Range from pinned HuggingFace revisions)

---

## 1. Pinned Artifact & License Verification

| Attribute | Stock Control (`thinkingmachines/Inkling-2-Mini`) | Modified Arm (`Goodfire/Inkling-2-Mini-QK-Neurons`) |
|---|---|---|
| **Pinned HF Revision** | `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c` | `272377ffb77459d7a369b01a90b8f3e68657ed00` (`cap7_2x_patkl8k_opd`) |
| **Release Timestamp** | `2026-11-20` | `2026-12-23T18:52:09Z` |
| **License / Access** | Apache-2.0 (+ Thinking Machines Model AUP), `gated: false` | Apache-2.0, `gated: false` |
| **Total Repo Size** | `20,191,645,553 B` (`18.805 GiB`, `15` files) | `21,148,314,631 B` (`19.696 GiB`, `17` files) |
| **Base Weight Shard** | `model-00001-of-00001.safetensors` (`19,526,019,168 B` = `18.185 GiB`) | **Bit-for-bit identical** (same LFS SHA-256 `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`) |
| **Delta Weight File** | None | `qk_neurons.safetensors` (`956,707,376 B` = `912.39 MiB`, `BF16`, `144` tensors, `478,347,264` params, LFS SHA-256 `a11dc8f0f66ef98c9e60aaa6fd549e503d0407eb69c5ce6f994f5a7aa8118f80`) |
| **Custom Loader Code** | Native `transformers 5.24.1` (`Inkling2LoopForConditionalGeneration`) | Requires `trust_remote_code=True` (`modeling_inkling2_loop_qk_neurons.py`, `6,005 B`) or vLLM patch (`inkling_tga2x_vllm.py`, `3,985 B`) |
| **Base Shard Precision** | `20.38B` `NVFP4` (L0–L19 experts) + `4.08B` `MXFP8` (L20–L23 experts) + `1.93B` `BF16` + `248K` `F32` | Identical base shard + `478.35M` `BF16` folded Q/K neurons |
| **`transformers 5.24.1` RAM** | **`49.15 GiB`** (`Inkling2LoopDequantizeExperts` dequantizes all 26.39B to BF16) | **`49.62 GiB`** (net `+0.47 GiB` BF16 over stock after replacing `q_proj.linear`/`k_proj.linear`) |
| **Native Compressed Footprint** | `18.185 GiB` (exceeds 16 GB RTX 5080 VRAM; upstream recommends `>= 32 GB`) | `18.654 GiB` (exceeds 16 GB RTX 5080 VRAM; `0%` KV-cache overhead) |
| **Hosted Endpoints (`2026-12-24`)** | NDIF `RUNNING/HOT` (`20+` replicas); HF DeepInfra/PrimeIntellect (text-only) | **NONE** (`0/264` NDIF deployments; `{}` HF Inference Providers; no public Goodfire endpoint) |

---

## 2. Shared LSA / Looped-Block-AttnRes Backbone vs. Modified Q/K Attention Interface

Both checkpoints share an **identical frozen backbone** (`d_model = 2,304`, `24` physical layers, `48` logical layer calls, `24` Q heads / `8` KV heads 3:1 GQA, `head_dim = 128`, `128` MoE experts with top-8 SiTU routing, `vocab = 200,058` unpadded / `201,024` padded):

| LSA Architectural Interface | Physical Layers | Logical Visits | Attention Type | Frozen in QK-Neurons? |
|---|---|---|---|---|
| **Block 1 (Prelude)** | `L0..L5` | `v0..v5` (`1` pass) | SWA `1024` (`L0..L4`), Global (`L5`) | All non-Q/K weights **frozen**; `q_proj.linear` & `k_proj.linear` **replaced** |
| **Block 2 (Looped Core)** | `L6..L11` | `v6..11` (P1), `v18..23` (P2), `v30..35` (P3) | SWA `1024` (`L6..L10`), Global (`L11`) | All non-Q/K weights **frozen**; Q/K neurons **shared across 3 passes** (visit-pooled `rate_cap=0.07`) |
| **Block 3 (Looped Core)** | `L12..L17` | `v12..17` (P1), `v24..29` (P2), `v36..41` (P3) | SWA `1024` (`L12..L16`), Global (`L17`) | All non-Q/K weights **frozen**; Q/K neurons **shared across 3 passes** (visit-pooled `rate_cap=0.07`) |
| **Block 4 (Coda)** | `L18..L23` | `v42..v47` (`1` pass) | SWA `1024` (`L18..L22`), Global (`L23`) | All non-Q/K weights **frozen**; `q_proj.linear` & `k_proj.linear` **replaced** |
| **Depth-wise Block AttnRes (`56` readers)** | All 24 layers + output | Every visit | Softmax mix over RMS-normalized block sums $\hat v_0, \dots, \hat v_i$ | **Strictly frozen** (`model.llm.attn_res.*`) |
| **Cross-Loop Attention (`48` readers) & Rank-64 Gates** | `L6..L17` (`Q, K, V, MoE`) | Passes 2 & 3 (`v18..v41`) | Softmax mix over previous pass $[\hat v_2^{[t-1]}, \hat v_3^{[t-1]}]$ + `(1 - tanh(F z))x + tanh(G z)m` | **Strictly frozen** (`middle_cycle_cross_pass_*`, `controllers.*`) |
| **Post-Q/K Attention Ops & OV Circuit** | All 24 layers | All 48 visits | `sconv` (`k=4`, dynamic on Global), `ScaledL2Clip`, `LogScale`, `RelPosBias`, `sink_proj`, `V`, sigmoid-gated `O` | **Strictly frozen** |

### Exact Mathematical Replacement in `Goodfire/Inkling-2-Mini-QK-Neurons`
- **Stock:** $q_t = W_Q x_t \in \mathbb{R}^{24 \times 128}$, $k_s = W_K x_s \in \mathbb{R}^{8 \times 128}$ (rotationally unprivileged linear basis; `226.49M` params across 24 physical layers).
- **QK-Neurons (`tga2x_split_sign_ica_relu`):** Each head gets $M = 256$ ReLU neurons (`6,144` Q and `2,048` K per physical layer; `196,608` physical / `393,216` logical Q+K neurons; `478.35M` params -> `+251.86M`, `+0.97%` total text params, `+11.5%` active non-embedding params, `0%` KV-cache overhead):
  $$z^Q_a(t) = \mathrm{ReLU}(\langle w^Q_a, x_t\rangle + b^Q_a), \quad q_t = \sum_{a=1}^{256} z^Q_a(t)\, d^Q_a$$
  (identically for $k_s$, with training-time K-pinning and gains algebraically folded into `qk_neurons.safetensors`, zero decoder bias, and zero linear skip wire).

---

## 3. Exact Official `26.4B` Static Weight-Space Audit (`real_26b_weight_audit.json`)

Streaming all 24 physical layers (`576` Q heads, `192` K heads; `1.313 GiB` streamed, `0 B` saved weights, `0 MiB` GPU VRAM) reveals **three major structural discoveries** directly affecting BPD measurement design:

| LSA Region (`24` physical layers) | Q/K Grassmann Stock Coverage | Q/K Orth. Leak Outside Stock | Q/K Enc. Eff. Rank (`st → gf`) | Dec. Q/K Eff. Rank (`/128`) & Bilinear QK Rank | Q/K Antipodal `min_cos` (`% < -0.9`) | `d_2027` Q Energy (`gf / st`) | `d_2027` K Energy (`gf / st`) | `xloop48` Span Q/K (`st → gf`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prelude `B1` (`L0..L5`, 1 pass)** | `0.292 / 0.384` | **`71.3% / 65.2%`** | `119→185` / `123→187` | `53.6 / 59.1` (`27.7`) | `-0.334 / -0.334` (`0.0%`) | `1.13×` | `1.03×` | `2.14→2.38%` / `2.24→2.43%` |
| **Looped Core `B2` (`L6..L11`, 3 passes)** | `0.330 / 0.406` | **`60.0% / 53.0%`** | `119→115` / `122→119` | `40.9 / 60.4` (`31.2`) | `-0.449 / -0.389` (`0.08%`) | **`7.42×`** | **`25.76×`** | **`2.03→4.26%`** / **`2.12→4.19%`** |
| **Looped Core `B3` (`L12..L17`, 3 passes)** | `0.330 / 0.405` | **`60.0% / 51.4%`** | `114→112` / `120→113` | `44.2 / 59.1` (`29.0`) | `-0.414 / -0.384` (`0.0%`) | **`4.06×`** | **`13.31×`** | **`2.14→4.28%`** / **`2.27→4.14%`** |
| **Coda `B4` (`L18..L23`, 1 pass)** | `0.299 / 0.402` | **`67.5% / 51.3%`** | `111→148` / `116→130` | `43.7 / 66.9` (`29.0`) | `-0.390 / -0.345` (`0.0%`) | `2.82×` | `2.13×` | `2.25→2.83%` / `2.43→3.06%` |
| **All 24 Layers** | **`0.313 / 0.399`** | **`64.7% / 55.2%`** | `116→140` / `120→137` | **`45.6 / 61.4` (`29.2`)** | `-0.397 / -0.363` (`0.02%`) | **`3.56×`** | **`8.48×`** | **`2.14→3.43%`** / **`2.27→3.46%`** |

*(Baselines verified directly on official stock `5703cc20`: isotropic single coordinate `1/2304 = 0.000434`; isotropic `xloop48` span = `2.083%`; isotropic `reader104` span = `4.514%`; frozen `xloop48` readers themselves carry `0.00783` on `d_2027` = `18.0×` isotropic, independently reproducing Goodfire Nov 2026 in exact weight space.)*

### Mechanistic Takeaways From Official `26.4B` Weights
1. **Not a pure basis rotation of stock attention:** Across all 24 layers, **`64.7%` (Q) and `55.2%` (K)** of Goodfire's encoder weight energy lies strictly orthogonal to stock `Inkling-2-Mini`'s `128`-D query/key row space (Grassmann coverage only `0.313` Q / `0.399` K), with `99.97%` of initial antipodal split-sign pairs broken (`cos < -0.9` drops from `100%` at init to `0.019%` Q / `0.033%` K) and bilinear Q–K effective rank compressed to **`29.2 / 128`**.
2. **Sharp loop-boundary eavesdropping on the frozen cross-loop clock (`d_2027` & `xloop48`):**
   - Outside the looped core (`L0..L5`), `d_2027` weight energy matches stock (`1.13×` Q, `1.03×` K).
   - At exact loop entry **`L06`**, `d_2027` energy jumps to **`10.79×` (Q)** and **`255.56×` (K)** stock! Across the 12 looped layers (`L6..L17`), K-neuron `d_2027` energy is **`25.76×` (B2) / `13.31×` (B3)** stock — peaking at global layer **`L11`** (`2.50%` of the entire layer's K encoder norm on one coordinate, `75.68×` stock, with a single K-neuron placing **`32.6%`** of its entire `2,304`-D norm on `d_2027`!) and **`L14`** (`30.4%` single K-neuron, `12.9%` single Q-neuron).
   - Simultaneously, Q and K encoder energy inside the frozen `48`-vector cross-loop reader span (`xloop48`) doubles across the looped core (`2.03%→4.26%` Q, `2.12%→4.19%` K; total `104`-reader span `4.28%→8.32%`), while encoder effective rank drops *below* stock in `L6..L17` (unlike Prelude/Coda where effective rank expands `+34%–55%`).
3. **Direct implication for BPD Phase 1/2:** Because weight-shared looped QK-neurons exploit the frozen cross-loop clock (`d_2027` + `xloop48`) to multiplex firing across Passes 1, 2, and 3 under visit-pooled `rate_cap = 0.07`, any safety observer or probe on looped QK-neurons **must explicitly index visits and condition on loop phase** to avoid mistaking cross-loop clock multiplexing for task-semantic features.
