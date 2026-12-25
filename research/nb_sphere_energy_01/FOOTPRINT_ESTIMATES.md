# Parameter, FLOP, and Memory Footprint Estimates (`NB-SPHERE-ENERGY-01`)

All upstream parameter counts below are verified directly against pinned Hugging Face safetensors indices/headers (`0`-byte discrepancy). Reproducible calculator: [`src/footprint_estimator.py`](src/footprint_estimator.py) · Machine-readable receipt: [`receipts/footprint_audit.json`](receipts/footprint_audit.json).

---

## 1. Upstream Recurrent Checkpoints (Exact Safetensors-Verified)

| Model (Pinned Commit) | Total Params | Non-Embed / Non-Head Params | BF16 Weight Bytes (`GiB`) | Local `Q4_1` NPU Est. (`GB`) | Effective Depth | KV Cache Mode | KV Cache @ `S=2048` / `8192` (`GiB`) | Prefill FLOPs/tok (`S=2048`) | BF16 Infer Peak (`S=2048`) | RTX 5080 `16G` BF16 Infer / Full Train |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|
| **`Nanbeige 4.3-3B` (`l=2`)** `1839e48b` | `4,169,800,704` | `3,149,011,968` | `8,339,601,408` (`7.77`) | `2.83` | `44` (`22×2`) | `per_loop` | `0.344` / `1.375` | `14.72 GFLOPs` | `8.91 GiB` | **YES** / **NO** (`~64.5 GiB`) |
| **`Nanbeige 4.3-3B` (`l=4` elastic)** `1839e48b` | `4,169,800,704` | `3,149,011,968` | `8,339,601,408` (`7.77`) | `2.83` | `88` (`22×4`) | `per_loop` | `0.688` / `2.750` | `28.43 GFLOPs` | `9.25 GiB` | **YES** / **NO** |
| **`Dory 1.0-4B` (`l=2`, `last_loop`)** `ee517dd3` | `3,975,229,440` | `3,304,009,728` | `7,950,458,880` (`7.40`) | `2.64` | `112` (`16+40×2+16`) | `last_loop` | `0.172` / `0.383` | `11.53 GFLOPs` | `8.38 GiB` | **YES** / **NO** |
| **`Dory 1.0-4B` (`l=2`, `per_loop`)** `ee517dd3` | `3,975,229,440` | `3,304,009,728` | `7,950,458,880` (`7.40`) | `2.64` | `112` (`16+40×2+16`) | `per_loop` | `0.268` / `0.596` | `11.84 GFLOPs` | `8.47 GiB` | **YES** / **NO** |
| **`Dory 2.0-4B` (`l=4`, `last_loop`)** `d6a003a0` | `4,116,202,816` *(incl. `155.63M` loop cond)* | `3,310,896,448` | `8,232,405,632` (`7.67`) | `~2.75` *(no NPU kernel yet)* | `124` (`14+24×4+14`) | `last_loop` + GDP fixed state | `0.056` / `0.197` | `16.65 GFLOPs` | `8.52 GiB` | **YES** / **NO** |
| **`EBR` Algorithmic Ref** `5036bda8` | `~1,852,416` (`9×9` Sudoku) | `~1,846,784` | `3.53 MiB` | N/A *(autograd)* | `2 × 84` microsteps | Board self-attn (`S=81`) | `< 1 MiB` | `~0.16 GFLOPs/board/step` (`~13.5 GFLOPs` max 84 steps) | `< 1 GiB` | **YES** / **YES** *(board CSP only)* |

### Analytical Verification of `Nanbeige 4.3-3B` (`diff = 0` bytes vs. HF `model.safetensors.index.json`)
- `embed_tokens` (`166,144 × 3,072`): `510,394,368`
- `lm_head` (untied, `166,144 × 3,072`): `510,394,368`
- Per-layer (`× 22` physical layers):
  - Attention GQA (`48Q/8KV`, `head_dim=128`): `q (18,874,368) + k (3,145,728) + v (3,145,728) + o (18,874,368) = 44,040,192`
  - SwiGLU MLP (`3 × 3,072 × 10,752`): `99,090,432`
  - RMSNorms (`2 × 3,072`): `6,144`
  - Layer total: `143,136,768` (`22 × 143,136,768 = 3,149,008,896`)
- `model.norm`: `3,072`
- **Total:** `4,169,800,704` params × `2` bytes (`BF16`) = **`8,339,601,408` bytes** (HF index `total_size = 8,339,601,408`, **`diff = 0`**).

---

## 2. Frozen-Weight Experimental Arms (`Arms A–D`) Overheads

All four arms share ONE frozen `Nanbeige 4.3-3B` forward pass (`30.15 TFLOPs` prefill at `S = 2048` tokens, `0` trainable parameters). Observer FLOP overhead is under **`0.00003%`** of the frozen base pass:

| Experimental Arm | Trainable Params | Calibration Buffer (`Bytes`) | Per-Item Capture Trace (`Bytes`, FP32 last-token) | Observer FLOPs / Root | FLOPs Overhead vs. Base Prefill (`S=2048`) |
|---|---:|---:|---:|---:|---:|
| **Arm A (`arm_a_native_two_pass`)** | `0` | `12,416` (`12.1 KiB`) | `24,576` (`24.0 KiB`, 2 exits) | `676,864` | `0.000002%` |
| **Arm B (`arm_b_spherical_observer`)** | `0` | `197,168` (`192.5 KiB`) | `565,248` (`552.0 KiB`, 44 visits + 2 exits) | `5,376,896` | `0.000018%` |
| **Arm C (`arm_c_energy_observer`)** | `0` | `64,864` (`63.3 KiB`) | `565,248` (`552.0 KiB`) | `1,436,528` | `0.000005%` |
| **Arm D (`arm_d_combined_meta_coda`)** | `0` | `274,704` (`268.3 KiB`) | `565,248` (`552.0 KiB`, shared trace) | `7,492,288` | `0.000025%` |

*Note on real hardware latency:* While FLOPs overhead is negligible (`< 3×10⁻⁵ %`), wall-clock hook capture overhead on CPU/NPU comes from Python/memory-copy dispatch across 44 layer hooks (consistent with `GAUGE-05`'s measured `30.25 ms/root` = `0.72%` on BF16 CPU and `23.57 ms/root` = `6.25%` on XDNA2 NPU).

---

## 3. Prospective Nested-Loop Proposals (`P1–P4`, Review Only — Unauthorized)

| Proposal | Added Trainable Params | `%` of Base `4.17B` | Est. Stage-1 Train VRAM (Frozen Base + FP32 Adapter AdamW) | Fits RTX 5080 `16 GiB`? |
|---|---:|---:|---:|---|
| **`P1` (`loop_conditioned_coda`)** | `45,027,328` | `1.080%` | `10.64 GiB` | Yes (`14G` lease, frozen base only) |
| **`P2a` (`tangent_spherical_adapters`)** | `4,460,544` | `0.107%` | `10.03 GiB` | Yes (`14G` lease, frozen base only) |
| **`P2b` (`scratch_ngpt_nested_loop`)** | `3,975,229,440` | `95.334%` | `71.24 GiB` *(full pretrain)* | **NO** |
| **`P3` (`ebr_coda_refiner`)** | `4,523,520` | `0.108%` | `11.33 GiB` *(incl. 2nd-order graph)* | Yes (`14G` lease, frozen base only) |
| **`P4` (`bpd_dual_timescale_meta_coda`)** | `8,658,432` | `0.208%` | `10.10 GiB` | Yes (`14G` lease, frozen base only) |
