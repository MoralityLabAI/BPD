# BPD-THETA-02: Functional Weight-Space Programming on Neon RTX 3050

- **Repository / Branch**: `MoralityLabAI/BPD` · `research/bpd-theta02-functional` · Draft PR #355
- **Base Commit**: `f1c0643560928f2f859a79f0de45b9b71df64fdb`
- **Hardware**: Local Neon NVIDIA GeForce RTX 3050 Laptop GPU (4,096 MiB VRAM, FP32 numerical reference, VRAMorama 3,072 MiB lease, `< 3.3 GiB` cap, `< 80°C` target / `84.5°C` hard thermal stop, zero cloud compute, zero RTX 5080 usage, zero network downloads)
- **Status**: Native engineering verification **PASS** (Phase A); recurrent model zoo & component-wise functional reconstruction **COMPLETE** (Phases B–C); 12-fit / 12-dev BPD-guided latent optimization **COMPLETE — PRIMARY GATE NEGATIVE** (Phase D); 5-gym multi-depth weightprint atlas & controls **COMPLETE — CONTROL-EXPOSED NEGATIVE** (Phase E); compactification frontier, specialist decoder, and strict EvalMath preflight **COMPLETE — CONFIRMATION BLOCKED** (Phase F).
- **Confirmation Sealing**: `confirmation_authorized = false`. Zero historic sealed cohorts (`ARG-03`, `NC09`, `AMM03–11`, `FSI04`) were opened or modified.

---

## Executive Summary & Preserved Negative Provenance

This study tested whether a **functional objective** with **Behavioral Perturbation Decomposition (BPD)** causal coordinate selection can preserve and edit recurrent reasoning circuits (`y = D(C^r(P(x)))`) through frozen pretrained **Theta-200M** (`weightspacelabs/theta-200M`, MIT license), moving beyond the preserved **PR #326** negative geometry result (`Theta` translated gradient capture **2.25%** vs `Random` **2.90%** vs `Fit-only PCA` **45.73%** on 12 one-block roots).

**Headline Empirical Conclusions:**
1. **Native Theta-200M works reliably on 4 GB VRAM under CPU encoder offload** (`104.8M` encoder on CPU, `111.4M` decoder on GPU; peak `1,019–1,875 MiB` allocated/used VRAM across all phases), passing all Phase A deterministic, full-head parity (`max_abs = 0.0`), 2-step finite-difference gradient (`rel_err = 0.0325 <= 0.05`), and exact matched-dose bisection checks (`rel_frob` gap `4.67e-7`).
2. **Severe component asymmetry and weight-MSE decoupling in Lane C reconstruction**: On `sudoku_4x4_d48`, compressing only the recurrent core (`95.1%` of weights, leaving `5.2 KB` Prelude+Coda untouched) retains **`92.58%`** exact accuracy (vs `50.78%` full-model raw Theta; `+41.8 pp` gain from Prelude bypass). On native **7M Sudoku TRM** (`gaoxin492`, `yagizdevre`), weight-MSE strongly decouples from strict board accuracy: Prelude SVD (`2.18%` / `1.70%` weight error) collapses BOTH checkpoints to **`0.0%`** exact board accuracy while Prelude INT4 (`9.40%` error, `4.3×` worse MSE) retains **`100.0%` / `91.67%`**, and Coda raw Theta (`45.67%` / `41.77%` weight error) retains **`100.0%` / `83.33%`** while Coda SVD (`33.56%` / `28.30%` error) collapses to **`0.0%`**. However, on the full 6.82M TRM core, raw Theta (`65.5%` / `64.4%` error) collapses to `0.0%`, whereas INT4 (`3.4 MB`, zero shared decoder) retains **`100.0%` / `91.67%`**.
3. **Phase D primary contrast fails the +10 pp mechanism threshold decisively**: Across **12 disjoint fit roots** and **12 fresh independent development roots** on `sudoku_4x4` (`k = 16` canonical paired-channel coordinates, 10 steps, exact realized `rel_frob = 0.01000`), BPD-selected anchored Theta achieves **`17.19%`** (`-0.13 pp` vs base `17.32%`, `1.24 pp` clean corruption) versus strongest anchored Theta control `theta_anchored_magnitude` (`17.12%`): paired contrast **`+0.0651 pp`** (`95%` root bootstrap CI **`[-0.5208, +0.6510] pp`**, `4+/3-/5=`, exact sign test `p = 1.0000`). Both **fit-only PCA** (`18.03%`, `+0.72 pp`, `1.04 pp` corruption, `0.34s`) and **TinyLoRA** (`17.90%`, `+0.59 pp`, `0.98 pp` corruption, `0 B` decoder) outperform anchored Theta-BPD (`-0.85 pp`, `95% CI [-1.63, -0.07] pp`) at `~550×` lower charged compute.
4. **Mechanistic root cause (uniform layer diffusion)**: Per-tensor displacement logs reveal that anchored Theta diffuses the `0.01` budget nearly uniformly across all core matrices (`0.0112–0.0124`) plus RMSNorm weights (`0.0045`), driving `2.3×` higher off-manifold per-loop state drift (`0.0236 -> 0.0310`) than fit-only PCA (`0.0106 -> 0.0188`), which concentrates `2×` more energy (`0.0216`) onto the recurrent input-injection gate (`core.inj_proj.weight`).
5. **Phase E controls refute reusable cross-root Theta weightprints**: Across all 5 benign gyms and depths `r = 1, 2, 4, 8, 16`, high apparent cross-root dynamic cosine similarity (`0.9525–0.9946`) is matched identically by shuffled-coordinate (`0.9485–0.9927`), wrong-task (`0.9587–0.9963`), magnitude-matched random (`0.9734–0.9896`), and wrong-model (`0.9872–0.9947`) controls — proving the signature is generic architectural depth amplification (`1.94×–2.81×` drift from `r=1` to `r=16`), not reusable task-specific latent semantics.
6. **EvalMath strict preflight returns `BLOCKED` (`exit_code = 2`, `verdict = TARGET_BELOW_EFFECT_FLOOR`, `compute_allocation_verdict = REDESIGN_INTERVENTION`)**. A naive flattened MLP specialist decoder (`33.6×` smaller than Theta) fails zero-shot cross-root reconstruction (`0.94–0.96` rel error vs Theta's `0.116–0.123`) due to unaligned hidden-unit permutations, indicating that any future **BPD-THETA-03** specialist recurrent decoder must be **permutation-equivariant / token-local** or trained on aligned deltas around a shared base checkpoint.

> **Epistemic boundary**: Any successful compressed representation (e.g., `sudoku_4x4` Core-only raw Theta at `92.58%`, or single-matrix TRM `o_proj` 10-step MSE at `83.33%`) establishes only a **construction-dependent upper bound** under that decoder and loop budget. Failed compression or adaptation under frozen Theta-200M or a naive MLP specialist decoder does **not** establish a mathematical lower bound on the intrinsic latent dimension of recurrent reasoning circuits.

---

## 1. Theta Native Compatibility

### 1.1 Audited Local Inventory & Code Pin

All checkpoints were audited locally from pre-provisioned Neon storage with SHA-256 verification (`receipts/CHECKPOINT_MANIFEST.json`); no network downloads occurred. Upstream Theta source code matches pin `4c77ccff3332889664bd60f9fd81ff9ac7562998` with the audited `ThetaConfig.has_no_defaults_at_init = True` serialization compatibility flag (`theta_adapter.py`).

| Asset | Role | Bytes | SHA-256 (prefix) | Status |
|---|---|---:|---|---|
| `weightspacelabs/theta-200M` (`model.safetensors`, MIT) | Frozen weight autoencoder (`216,198,784` params: `104,780,160` enc + `111,418,624` dec) | 864,820,232 | `b0cf54a40876` | Verified |
| Theta published LAPE store (`lape.safetensors`) | Published exact-name LAPE lookup | 1,628,102,752 | `cec11468762c` | Verified |
| `Qwen/Qwen3-Embedding-0.6B` (`model.safetensors`) | Local LAPE name encoder | 1,191,586,416 | `0437e45c9456` | Verified |
| PR #326 LAPE ridge bridge (`bridge.npz`) | Frozen `0.6B -> 8B` LAPE projection | 4,207,850 | `455535911cad` | Verified |
| `gaoxin492` 7M Sudoku TRM (`gaoxin-step_21700`) | Native recurrent checkpoint (`6,829,570` params) | 27,323,701 | `932b5e0df4e9` | Verified |
| `yagizdevre` 7M Sudoku TRM (`yagiz-model.pt`) | Independent 7M TRM checkpoint (`6,829,570` params) | 27,323,701 | `d67723394a7f` | Verified |
| `LoopedTransformers` tied checkpoints (`seed251/263/277`) | Local compact looped control (`298,706` params, 60 tensors) | 1,237,755 each | `06dff9c7e01f` | Verified |
| Pretrained GPT-2 small | Transformer control | — | — | **Missing locally (blocker)** — mitigated with trained `UntiedTransformerControl` |
| Standalone Baby Goblin weights | Compact recurrent target | — | — | **Missing locally (blocker)** — audited local `LoopedTransformers` instead |

### 1.2 Phase A Engineering Verification (`receipts/phase_a/phase_a_receipt.json`)

The Stage 0 CPU smoke script (`smoke.py`) replayed cleanly (`8/8` checks `PASS`, `scientific_units = 0`, `theta_loaded = false`). Native Theta-200M verification passed every Phase A gate under VRAMorama lease `7a6e92d7` (`engineering_pass = true`, `max_temp = 83.0°C`, `max_vram = 1,633 MiB`):

| Verification Check | Measured Value | Gate | Outcome |
|---|---:|---:|---|
| Deterministic encode & decode (repeated runs) | Exact (`true` / `true`) | Bit-exact | **PASS** |
| Differentiable detokenizer vs upstream `to_state_dict` | `max_abs = 0.0` | `== 0.0` | **PASS** |
| Anchored init identity `W(z0) = W0 + (G(z0) - G(z0))` | Bit-identical (`true`) | Exact FP32 | **PASS** |
| Full-head logits & per-loop state trajectory parity | `max_abs = 0.0` / `0.0` | `== 0.0` | **PASS** |
| Frozen Theta decoder & base model `.grad` check | `None` / `None` | `is None` | **PASS** |
| 2-step central FD vs VJP (`eps = 0.02, 0.01`, 4 random dirs) | `0.032536` (`half_step = 0.035810`) | `<= 0.05` | **PASS** |
| Matched nonlinear dose bisection (`target = 0.01`, 2 dirs) | `0.01000016` & `0.01000062` (gap `4.67e-7`) | `<= 5e-3` rel | **PASS** |
| CPU vs CUDA FP32 decode parity | `max_abs = 1.79e-6`, `rel_l2 = 9.44e-7` | `<= 1e-4` | **PASS** |
| CUDA FP16 / BF16 vs FP32 parity (audited separately) | FP16 `rel_l2 = 0.00146`; BF16 `0.00950` (finite) | Audit only | FP32 kept as reference |
| Unpadded vs upstream 2048-padded raw recon (`642` tokens) | `0.116689` (unpadded) vs `0.232309` (padded-2048) | Audit | **Upstream padding doubles error** |
| LAPE conditioning sensitivity (auto vs wrong / shuffled) | Wrong shifts decode `10.04%` (`err 0.1576`); Shuffled `5.12%` (`err 0.1293`) | Non-degenerate | **PASS** |

### 1.3 Native Offload & Token-Scaling Benchmarks (`phase_a_receipt.json`)

Offloading Theta's frozen `104.8M`-param encoder to CPU saves **`~400 MiB`** VRAM (`1,019 MiB` vs `1,418 MiB` peak allocated at `642` tokens) at the cost of a one-time `1.03s` CPU encode (`63 ms` on GPU), while keeping FP32 decoder forward (`68 ms`) and forward+backward (`195 ms`) fast on RTX 3050:

| Configuration / Token Count | Params Encoded | Forward (ms) | Fwd + Bwd (ms) | Peak Allocated VRAM (MiB) |
|---|---:|---:|---:|---:|
| Offload (`642` synthetic tokens) | 45,184 | 68.0 | 195.0 | 1,019.15 |
| Full GPU (`642` synthetic tokens) | 45,184 | 166.7 | 211.0 | 1,417.95 |
| Offload scaling: `64` tokens | 16,384 | 70.5 | 141.0 | 550.92 |
| Offload scaling: `256` tokens | 65,536 | 23.0 | 110.0 | 689.64 |
| Offload scaling: `512` tokens | 131,072 | 47.0 | 172.0 | 899.29 |
| Offload scaling: `1,024` tokens | 262,144 | 227.0 | 203.0 | 1,435.60 |

**Critical structural finding — the Theta padding trap**: Theta uses fixed `tokensize = 256` (`16×16` weight tiles) mapped to `128`-channel latents. Narrow tensors (`d_model = 48` synthetic recurrent cores, `25,440` params) suffer **`79.38%` zero-padding**, inflating raw latent storage to `61,696` floats (`246.8 KB`, a `2.42×` **expansion** over `101.8 KB` raw weights before even counting the `445.7 MB` decoder!). By contrast, wide matrices (`d_model = 512` in 7M Sudoku TRM Core, `6,815,744` params across 8 matrices) achieve **`0.0%` padding** (`26,624` tokens across 13 windows of 2,048) and exact `2.0×` raw latent compression (`3,407,872` floats).

---

## 2. Reconstruction Fidelity by Recurrent Component

All Phase B & C evaluations ran under VRAMorama lease `e9f8a8fb` (`max_temp = 82.0°C`, `max_vram = 1,875 MiB`, `peak_rss = 6.06 GB`, `receipts/phase_bc/phase_bc_receipt.json`).

### 2.1 Synthetic Recurrent Zoo (`y = D(C^r(P(x)))`) & Untied Transformer Control

Seven trained models (`5` benign gyms at `d_model=48`, wide `pointer_chasing_wide_d128`, and 4-layer `UntiedTransformerControl`) yielded **`n = 202`** matched compression measurements. Across all `202` measurements, weight reconstruction error correlates only moderately with strict exact-accuracy retention (**Pearson `r = -0.5599`**, **Spearman `rho = -0.5959`**), and mean per-loop activation drift similarly yields **Pearson `r = -0.5059`** (**Spearman `rho = -0.5244`**) — demonstrating that low Frobenius weight error does not reliably predict discrete recurrent circuit preservation.

#### Core-Only Theta Refinement Comparison (All 7 Zoo Models)

| Model | Orig Exact | Raw Theta Err / Acc | 10-Step MSE Err / Acc | 10-Step Func Err / Acc | 10-Step BPD-Func Err / Acc |
|---|---:|---:|---:|---:|---:|
| `sudoku_4x4_d48` | **95.31%** | `0.1066` / **92.58%** | `0.1054` / **92.58%** | `0.2838` / 27.73% | `0.5456` / 0.00% |
| `storyworld_transitions_d48` | **59.38%** | `0.1193` / **60.16%** | `0.0821` / 59.77% | `0.4352` / 55.08% | `0.2478` / **62.50%** |
| `pointer_chasing_d48` | **43.36%** | `0.1242` / 40.62% | `0.0777` / **44.53%** | `0.4766` / 42.97% | `0.2285` / 41.80% |
| `pointer_chasing_wide_d128` | **35.94%** | `0.2696` / 35.16% | `0.2507` / **35.55%** | `0.4333` / 34.77% | `0.3286` / 34.38% |
| `pointer_chasing_untied_ctrl` | **32.81%** | `0.0915` / 32.03% | `0.1122` / 28.52% | `0.3335` / 37.50% | `0.3560` / **37.89%** |
| `boolean_world_repair_d48` | **17.97%** | `0.1374` / 5.47% | `0.0787` / **9.38%** | `0.5592` / 0.78% | `0.7076` / 0.78% |
| `modular_arithmetic_d48` | **12.11%** | `0.1239` / 10.94% | `0.0901` / **12.11%** | `0.3437` / 7.81% | `0.3082` / 7.03% |

#### Component Sensitivity on `sudoku_4x4_d48` (Orig: `95.31%` exact, `99.39%` cell, `106.96 KB` FP32)

| Component Encoded | % Model Weights | Retained Bypass | Raw Theta | 2× SVD | INT8 | INT4 | INT2 | RandProj 2× |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prelude (`P`)** | 3.9% (`4.2 KB`) | `102.7 KB` | **1.17%** | 0.00% | 95.70% | 83.20% | 0.00% | 0.00% |
| **Core (`C`)** | 95.1% (`101.8 KB`) | `5.2 KB` | **92.58%** | 58.20% | 95.31% | 89.06% | 0.00% | 0.00% |
| **Coda (`D`)** | 0.9% (`1.0 KB`) | `106.0 KB` | **95.31%** | 0.00% | 95.31% | 94.92% | 94.53% | 0.78% |
| **All (`P+C+D`)** | 100.0% (`107.0 KB`) | `0 B` | **50.78%** | 0.00% | 95.31% | 73.05% | 0.00% | 0.00% |

**Key takeaway**: Retaining just **`5.2 KB`** (`4.9%` of weights) for Prelude and Coda boosts raw Theta exact accuracy on `sudoku_4x4_d48` from `50.78%` to **`92.58%` (`+41.80 pp`)**, decisively beating equal-ratio SVD (`58.20%`) and INT4 (`89.06%`). Conversely, unregularized 10-step functional latent refinement (`lr = 0.06` across all `61,696` latent coordinates) overshoots discrete Sudoku attractors (`92.58% -> 27.73%`), while BPD trajectory regularization helps smooth continuous/state-transition tasks (`storyworld`: `55.08% -> 62.50%`) but exacerbates overshoot on sharp discrete constraints (`sudoku_4x4`).

### 2.2 Native 7M Sudoku TRM Checkpoints (`gaoxin492` & `yagizdevre`) & Local `LoopedTransformers`

Both pretrained 7M TRM checkpoints (`6,829,570` params, `27.32 MB` FP32) passed exact functional-override parity against `PureSudokuTRM` (`max_abs = 2.67e-5` on `gaoxin492`, `2.29e-5` on `yagizdevre`) and were evaluated on 12 collision-audited fresh 9×9 Sudoku puzzles (`horizon = 8`, `144` effective recurrent layers; orig board exact **`100.0%`** on `gaoxin492` and **`91.67%`** on `yagizdevre`):

| TRM Component (% Params) | Method | `gaoxin492` Board / Blank / W-Err | `yagizdevre` Board / Blank / W-Err |
|---|---|---:|---:|
| **Prelude (`0.1%`, `28.7 KB`)** | Raw Theta | `0.0%` / `12.4%` / `0.297` | `0.0%` / `11.7%` / `0.307` |
| | 2× SVD | **`0.0%`** / `35.0%` / **`0.022`** | **`0.0%`** / `33.0%` / **`0.017`** |
| | INT4 | **`100.0%`** / `100.0%` / **`0.094`** | **`91.67%`** / `99.3%` / **`0.094`** |
| **Coda (`0.1%`, `26.6 KB`)** | Raw Theta | **`100.0%`** / `100.0%` / **`0.457`** | **`83.33%`** / `97.1%` / **`0.418`** |
| | 2× SVD | **`0.0%`** / `77.0%` / **`0.336`** | **`0.0%`** / `64.6%` / **`0.283`** |
| | INT4 | `100.0%` / `100.0%` / `0.093` | `91.67%` / `98.1%` / `0.100` |
| **Core (`99.8%`, `27.26 MB`)** | Raw Theta (all 8 mats) | `0.0%` / `13.8%` / `0.655` | `0.0%` / `10.9%` / `0.644` |
| | 2× SVD | **`100.0%`** / `100.0%` / `0.319` | **`83.33%`** / `96.1%` / `0.078` |
| | INT4 (`3.4 MB`, no dec) | **`100.0%`** / `100.0%` / `0.286` | **`91.67%`** / `99.8%` / `0.378` |
| **Single Core Mat (`o_proj`)** | Raw Theta | **`75.0%`** / `92.9%` / `0.648` | — |
| | Theta 10-step MSE | **`83.33%`** (`10/12`) / `93.9%` / `0.615` | — |
| | Theta 10-step Func | `0.0%` / `45.2%` / `0.695` | — |

**Flagship Weight-MSE Decoupling Finding**: On TRM Prelude, SVD achieves `4.3×–5.5×` **lower** Frobenius error (`1.7%–2.2%`) than INT4 (`9.4%`) yet destroys **`100%`** of boards, whereas INT4 preserves **`100.0%` / `91.67%`**! On TRM Coda, raw Theta has **`1.36×–1.48×` worse** Frobenius error (`41.8%–45.7%`) than SVD (`28.3%–33.6%`) yet preserves **`100.0%` / `83.33%`** while SVD collapses to **`0.0%`**! On local `LoopedTransformers` `seed251` (`298,706` params), Core raw Theta (`0.157` err) similarly beats 2× SVD (`0.624` err) and INT4 (`0.186` err) in raw Frobenius error despite `58.3%` token padding.

---

## 3. BPD versus PCA and TinyLoRA

Phase D (`receipts/phase_d/phase_d_receipt.json`, `root_ledger.json` SHA `ffb0656597bb300d`) locked **12 disjoint fit roots** (`BPD-THETA-02-new:phase_d_sudoku_4x4:fit:r000..r011`) and **12 fresh independent development roots** (`dev:r000..r011`) on the uniquely-solvable `sudoku_4x4` repair task (`clean = 5` blanks, `repair = 8` blanks; base dev mean `67.12%` clean exact, `17.32%` repair exact). All arms edited the **exact same 8 recurrent core tensors**, used the **exact same 64-coordinate canonical paired-channel candidate bank** (Theta arms), matched `k = 16` trainable coordinates and `10` optimizer steps (plus separate wall-clock time-matched arms), and delivered exact realized relative Frobenius displacement **`0.01000`**.

### 3.1 Fit-Only BPD Selection vs Gradient & Magnitude (`fit_only_bpd_atlas.json`)

Fit-only BPD screening across 12 fit roots × 64 channels cost **`2,208.83 s`** (vs **`0.016 s`** for fit-only PCA SVD) and locked BPD top-16 `[5, 56, 47, 27, 32, 50, 9, 2, 31, 21, 43, 49, 63, 33, 45, 38]`. BPD overlapped only **3/16** with fit-pooled Gradient top-16 and **3/16** with Magnitude top-16: BPD systematically selected low-corruption, late-loop channels (e.g., `ch 5`: `0.39%` clean corruption, `1.34×` late/early drift) while rejecting high-gradient channels that corrupted clean boards (e.g., `ch 11`: ranked 8th by gradient, 62nd by BPD due to `1.04%` clean corruption and `0.041` loop drift).

### 3.2 Complete 17-Arm Development Table (12 Independent Dev Roots, Realized Dose = `0.01000`)

| Arm | Regime | Trainable `k` | Repair Exact (`mean ± std`) | Delta vs Base (pp) | Clean Corruption (mean / max pp) | Charged Time / Root (s) |
|---|---|---:|---:|---:|---:|---:|
| **`theta_anchored_bpd` (Primary)** | Step-matched | 16 | `17.19% ± 12.69%` | `-0.13` | `1.24 / 3.91` | `188.87` (`4.80` opt + `184.07` fit) |
| `theta_anchored_magnitude` (Strongest Theta Ctrl) | Step-matched | 16 | `17.12% ± 12.44%` | `-0.20` | `1.24 / 3.91` | `5.00` |
| `theta_anchored_shuffled` (Matched Sham) | Step-matched | 16 | `17.12% ± 12.35%` | `-0.20` | `1.50 / 3.91` | `4.86` |
| `theta_anchored_wrong_lape` (Metadata Sham) | Step-matched | 16 | `17.12% ± 12.78%` | `-0.20` | `1.17 / 3.91` | `5.05` |
| `theta_anchored_gradient` | Step-matched | 16 | `16.86% ± 12.19%` | `-0.46` | `1.43 / 4.69` | `5.58` |
| `theta_linearized_bpd` (Tangent Jacobian) | Step-matched | 16 | `17.06% ± 12.57%` | `-0.26` | `1.30 / 3.91` | `12.36` |
| `theta_linearized_gradient` (Tangent Jacobian) | Step-matched | 16 | `16.93% ± 12.04%` | `-0.39` | `1.56 / 3.91` | `12.29` |
| **`pca_fit_only_step_matched`** | Step-matched | **16** | **`18.03% ± 13.08%`** | **`+0.72`** | **`1.04 / 2.34`** | **`0.34`** |
| `pca_fit_only_time_matched` | Time-matched | 16 | `17.90% ± 13.05%` | `+0.59` | `1.30 / 3.91` | `4.82` |
| **`tinylora_step_matched`** | Step-matched | **16** | **`17.90% ± 12.85%`** | **`+0.59`** | **`0.98 / 3.12`** | **`0.35`** |
| `tinylora_time_matched` | Time-matched | 16 | `17.84% ± 13.02%` | `+0.52` | **`0.65 / 2.34`** | `4.82` |
| `random_orthonormal` | Step-matched | 16 | `17.38% ± 12.43%` | `+0.07` | `0.85 / 2.34` | `0.36` |
| `direct_weight_coords_step_matched` | Step-matched | 16 | `17.84% ± 12.97%` | `+0.52` | **6.38 / 14.06** (FAIL) | `0.40` |
| `direct_weight_coords_time_matched` | Time-matched | 16 | `17.77% ± 12.70%` | `+0.46` | `1.43 / 4.69` | `4.82` |
| `standard_lora_rank1` (A+B counted) | Step-matched | 816 | `17.71% ± 13.28%` | `+0.39` | `1.24 / 3.91` | `0.36` |
| `dense_adamw_ceiling_step_matched` (Uncapped `k`) | Step-matched | 25,440 | `15.76% ± 11.44%` | `-1.56` | **15.04 / 21.88** | `0.35` |
| `dense_adamw_ceiling_time_matched` (Uncapped `k`) | Time-matched | 25,440 | `16.93% ± 12.39%` | `-0.39` | **9.70 / 18.75** | `4.82` |

### 3.3 Registered Primary & Secondary Paired Contrasts

| Paired Contrast (12 Fresh Independent Dev Roots) | Mean Effect (pp) | 95% Root Bootstrap CI (pp) | Wins (`+ / - / =`) | Two-Sided Sign Test `p` |
|---|---:|---:|---:|---:|
| **Primary**: `theta_anchored_bpd - theta_anchored_magnitude` | **`+0.0651`** | **`[-0.5208, +0.6510]`** | `4 / 3 / 5` | `1.0000` |
| `theta_anchored_bpd - theta_anchored_gradient` | `+0.3255` | `[-0.1302, +0.9114]` | `4 / 2 / 6` | `0.6875` |
| `theta_anchored_bpd - theta_anchored_shuffled` | `+0.0651` | `[-0.4557, +0.5859]` | `3 / 3 / 6` | `1.0000` |
| `theta_anchored_bpd - theta_linearized_bpd` | `+0.1302` | `[-0.1302, +0.3906]` | `3 / 1 / 8` | `0.6250` |
| **Secondary**: `theta_anchored_bpd - pca_fit_only_step_matched` | **`-0.8464`** | **`[-1.6277, -0.0651]`** | `2 / 7 / 3` | `0.1797` |
| **Secondary**: `theta_anchored_bpd - tinylora_step_matched` | **`-0.7162`** | `[-1.6277, +0.0651]` | `2 / 6 / 4` | `0.2891` |

**Mechanistic diagnosis**: At identical `0.01000` aggregate relative Frobenius displacement, `pca_fit_only` concentrates **`0.0216`** onto `core.inj_proj.weight` and **`0.0149`** onto `core.qkv_proj.weight` while barely touching `norm1/norm2` (`0.0022/0.0010`), keeping per-loop state displacement small (`0.0106 -> 0.0188`). `tinylora` touches zero RMSNorm weights (`0.0000`) and achieves the smallest per-loop drift (`0.0090 -> 0.0163`) and lowest time-matched corruption (`0.65 pp`). In contrast, **anchored Theta** (both BPD and shuffled) smears displacement almost uniformly across every matrix (`0.0112–0.0124`) AND RMSNorm (`0.0045`), doubling per-loop state drift (`0.0236 -> 0.0310`) into off-manifold noise.

**Conditional 7M Sudoku TRM Lane A Check (`gaoxin492`, `layers.0.o_proj.weight`)**: Base dev accuracy on 8 fresh 28-clue puzzles was `87.5%` board exact (`95.68%` cell). On the 4 disjoint fit puzzles, `gaoxin492` already achieved exact `0.0` FP32 cross-entropy loss across all 6 steps (`grad_norm = 0.0`, `dz_norm = 0.0`), so all 3 arms (`grad16`, `mag16`, `shuf16`) **failed closed cleanly** (`FAILED_DOSE_DELIVERY_CLOSED: invalid latent direction for matched dose`) rather than rescaling zero-signal noise.

---

## 4. Causal Weightprint Atlas

Phase E (`receipts/phase_ef/phase_ef_receipt.json`) trained 2 independent model roots (`root_a`, `root_b`) per task across all **5 benign reasoning gyms**, tracked clean computational trajectories across recurrence depths **`r = 1, 2, 4, 8, 16`**, probed strided canonical Theta coordinates (`[0, 10, 21, 32, 43, 54]`) at matched `rel_frob = 0.02` linking static weight-energy distribution (`Attn / MLP / Inj` and `z0` channel norm) to dynamic activation trajectories, and tested cross-root transfer against all four mandatory controls:

| Gym | `root_a` Acc (`r=1,2,4,8,16`) | Contraction `r=1 -> 16` | Drift Amp `r=16/r=1` | Same-Ch Dyn Cos (`a->b`) | Shuffled Ctrl Cos | Wrong-Task Ctrl Cos | Mag-Rand Ctrl Cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pointer_chasing` | `37.5 / 35.4 / 41.7 / 40.6 / 33.3%` | `1.00 -> 0.072` | `2.29×` | `0.9842` | `0.9874` | `0.9882` | `0.9896` |
| `sudoku_4x4` | `0.0 / 0.0 / 5.2 / 3.1 / 1.0%` | `1.00 -> 0.049` | `2.81×` | `0.9946` | `0.9915` | `0.9851` | `0.9858` |
| `boolean_world_repair` | `27.1 / 49.0 / 61.5 / 62.5 / 55.2%` | `1.00 -> 0.049` | `1.94×` | `0.9525` | `0.9485` | `0.9587` | `0.9734` |
| `modular_arithmetic` | `13.5 / 10.4 / 11.5 / 12.5 / 11.5%` | `1.00 -> 0.066` | `2.58×` | `0.9832` | `0.9794` | `0.9951` | `0.9827` |
| `storyworld_transitions` | `16.7 / 9.4 / 34.4 / 17.7 / 17.7%` | `1.00 -> 0.079` | `2.63×` | `0.9923` | `0.9927` | `0.9963` | `0.9758` |
| **Mean across 5 gyms** | Peak at trained `r = 4` | `1.00 -> 0.063` | **`2.45×`** | **`0.9814`** | **`0.9799`** | **`0.9847`** | **`0.9815`** |

**Wrong-Model Controls** (`pointer_chasing` top-3 weightprint channels evaluated on other tasks):
- `pointer_chasing -> boolean_world_repair`: dynamic cos **`0.9932`**, static layer cos **`0.9841`**
- `pointer_chasing -> sudoku_4x4`: dynamic cos **`0.9872`**, static layer cos **`0.9955`**
- `pointer_chasing -> modular_arithmetic`: dynamic cos **`0.9947`**, static layer cos **`0.9998`**

**Weightprint Verdict (Static vs Dynamic Bridge)**: Without controls, `0.981` cross-root cosine similarity looks misleadingly like universal circuit transfer. All four mandatory controls (`shuffled = 0.980`, `wrong_task = 0.985`, `mag_rand = 0.982`, `wrong_model = 0.992`) match or exceed same-channel transfer! Static-to-dynamic correlation between `z0` channel norm and `r=4` state drift is weak-to-moderate (`+0.14` to `+0.46`). Thus, frozen Theta-200M's latent coordinates do **not** encode reusable task-specific reasoning operators across independently trained recurrent roots; they inject nearly isotropic static layer energy (`same_stat = 0.998–1.000`) whose dynamic trajectory is governed by the host recurrent block's depth-amplification law (`1.94×–2.81×` drift growth across `r = 1 -> 16`).

---

## 5. Compactification Frontier

Phase F (`receipts/phase_ef/phase_ef_receipt.json`) swept trainable coordinate budgets **`k = 4, 16, 64`** and recurrence depths **`r = 1, 2, 4, 8, 16`**, and trained a **Specialist Recurrent Weight Decoder** (`SpecialistRecurrentDecoder`: `25440 -> 128 -> 64 -> 128 -> 25440`, `3,315,521` decoder params = **`13.26 MB` FP32**, **`33.61×` smaller** than Theta-200M's `445.67 MB` decoder; trained in `1.30s` on 8 disjoint `sudoku_4x4` fit roots).

### 5.1 Coordinate Budget Frontier (`k = 4, 16, 64`, 3 Fresh Dev Roots, Dose = `0.01`)

> **Honest floor caveat**: Because Phase F's 3 fresh dev roots were trained for 85 CPU epochs to stay inside the 6-hour wall-clock bound (vs 110 epochs in Phase D), their clean exact accuracy (`0.8%–4.7%`) sat below the discrete exact-board repair threshold (`0.0%` base repair exact across all 3 roots). Exact-board accuracy is therefore flat at `0.00%` across `k = 4, 16, 64`, while clean corruption, continuous cross-entropy, latency, and storage scale sharply across methods. Converged `k = 16` strict-verifier evidence (`17.32%` base repair) is provided by Phase D's 12 dev roots (Section 3.2).

| Method | `k = 4` Corr / Time | `k = 16` Corr / Time | `k = 64` Corr / Time | Shared Decoder (FP32) | Latent Bytes (`k=4/16/64`) |
|---|---:|---:|---:|---:|---:|
| `theta_anchored_bpd` | `0.78 pp` / `2.94 s` | `0.52 pp` / `2.93 s` | `0.52 pp` / `3.28 s` | `445.67 MB` | `16 / 64 / 256 B` |
| `theta_anchored_shuffled` | `0.52 pp` / `2.67 s` | `0.52 pp` / `2.87 s` | `0.52 pp` / `3.01 s` | `445.67 MB` | `16 / 64 / 256 B` |
| `specialist_anchored_decoder` | `0.26 pp` / `0.35 s` | `0.26 pp` / `0.45 s` | **`0.00 pp`** / `0.36 s` | **`13.26 MB`** (`33.6×` smaller) | `16 / 64 / 256 B` |
| `pca_fit_only` | `0.00 pp` / `0.36 s` | `0.00 pp` / `0.41 s` | `0.26 pp` / `0.34 s` | `0.41 / 1.63 / 6.51 MB` | `16 / 64 / 256 B` |
| `tinylora` | `0.00 pp` / `0.34 s` | `0.26 pp` / `0.40 s` | `0.26 pp` / `0.36 s` | **`0 B`** (PRNG seed) | `16 / 64 / 256 B` |

### 5.2 Recurrence as a Separate Compute Dimension (`r = 1, 2, 4, 8, 16`)

Mean repair cross-entropy (`CE`) and contraction across Phase F dev roots for `baseline_unmodified` vs `theta_anchored_bpd` at `k = 4, 16, 64`:
- **`r = 1`**: `base CE = 0.7337` | `k=4: 0.7396` | `k=16: 0.7385` | `k=64: 0.7389` (contraction `1.000`)
- **`r = 2`**: `base CE = 0.7339` | `k=4: 0.7315` | `k=16: 0.7312` | `k=64: 0.7307` (contraction `0.333`)
- **`r = 4` (trained optimum)**: `base CE = 0.6742` | `k=4: 0.6728` | `k=16: 0.6713` | `k=64: 0.6704` (contraction `0.194`) — monotonic CE reduction with `k`, while recurrence depth `r = 2 -> 4` delivers **`-0.060` nats** (`15×` larger CE gain than expanding `k = 4 -> 64`!).
- **`r = 8 / 16` (extrapolation overshoot)**: `base CE = 0.9171 / 1.1942` (`k=64: 0.9124 / 1.1904`, contraction `0.125 / 0.070`). Recurrence depth is a non-monotonic compute axis: unregularized extra loops beyond the training horizon degrade logits even as state norms contract.

### 5.3 Specialist Recurrent Decoder vs General-Purpose Theta-200M (Lane C)

In Lane C zero-shot reconstruction on the 3 unseen Phase F dev roots:
- **Naive MLP `SpecialistRecurrentDecoder` (`64` floats, `13.26 MB` decoder, `0–16 ms` decode)**: **`94.3%–96.0%`** relative weight error, **`0.0%`** clean exact accuracy — fails completely across independently initialized roots because a flattened MLP cannot account for arbitrary hidden-neuron permutation symmetries between independent training seeds.
- **Frozen `Theta-200M` (`61,696` floats, `445.67 MB` decoder, `390–484 ms` decode)**: **`11.6%–12.3%`** relative weight error (`~8×` lower error than the MLP specialist) because Theta's token-local `16×16` attention architecture generalizes zero-shot without requiring cross-root neuron alignment.
- **Anchored Lane A trade-off**: When anchored around `W0`, the specialist decoder is **`8.2×` faster** (`0.36s` vs `2.93–3.28s`), **`33.6×` smaller** (`13.26 MB` vs `445.67 MB`), and lower-corruption (`0.00–0.26 pp` vs `0.52–0.78 pp`).

---

## 6. Total Compute and Storage Economics

All shared decoder bytes, retained bypass bytes, and fit-only selection overhead are charged explicitly; `W0`-dependent anchored deltas are **never** counted as Lane C compression.

### 6.1 Amortized Lane C Storage Economics (7M Sudoku TRM Core: `27.26 MB` core + `55.3 KB` P+D bypass)

| Compression Scheme | Per-Model Stored | Shared Decoder | Total at `N=1` | Amortized `N=10` | Amortized `N=100` | `gaoxin492` Board Acc |
|---|---:|---:|---:|---:|---:|---:|
| Uncompressed FP32 Baseline | `27.32 MB` | `0 B` | `27.32 MB` | `27.32 MB` | `27.32 MB` | **100.0%** |
| **INT4 Core Quantization** | **`3.47 MB`** | **`0 B`** | **`3.47 MB`** | **`3.47 MB`** | **`3.47 MB`** | **100.0%** (`yagiz 91.7%`) |
| **2× Core SVD (FP32)** | **`13.69 MB`** | **`0 B`** | **`13.69 MB`** | **`13.69 MB`** | **`13.69 MB`** | **100.0%** (`yagiz 83.3%`) |
| Theta-200M Core (FP32 lat + FP32 dec) | `13.69 MB` | `445.67 MB` | `459.36 MB` | `58.26 MB` | `18.14 MB` | **0.0%** (all 8 mats) |
| Theta-200M Core (FP16 lat + FP16 dec) | `6.87 MB` | `222.84 MB` | `229.71 MB` | `29.16 MB` | `9.10 MB` | — (FP32 ref) |

**Economic break-even**: Even if Theta-200M preserved 100% of TRM core accuracy (which it does not — `0.0%` across all 8 core matrices), amortizing its `445.67 MB` FP32 decoder only breaks even against raw `27.32 MB` FP32 checkpoints at **`N >= 33` distinct checkpoints** (`N >= 11` in FP16), and **never** breaks even against INT4 (`3.47 MB`, `100.0%` accuracy, zero decoder overhead). For narrow `d_model=48` models (`107 KB`), Theta's padding trap makes per-model latent storage alone (`246.8 KB`) `2.3×` larger than the uncompressed model.

### 6.2 Lane A Compute Economics & Hardware Telemetry Receipts

| Phase | VRAMorama Lease | Peak VRAM (MiB) | Max GPU Temp (°C) | Peak RSS (GB) | Key Wall-Clock Cost |
|---|---|---:|---:|---:|---|
| Phase A (Native Verify) | `7a6e92d7` | 1,633 | 83.0 | —* | `68 ms` dec fwd / `195 ms` fwd+bwd |
| Phases B–C (Zoo + TRM + LDT) | `e9f8a8fb` | 1,875 | 82.0 | 6.39 | Full zoo + 2× 7M TRM + LDT |
| Phase D (12 Fit + 12 Dev + TRM) | `6c2a7732` / `fdbb4054` | 1,781 | 84.0** | 2.86 | BPD fit `2,208.8s` vs PCA fit `0.016s`; Theta opt `4.8s` vs PCA/TinyLoRA `0.35s` |
| Phases E–F (5 Gyms + Frontier + EvalMath) | `a0a2a0e5` | 1,185 | 83.0 | 2.75 | Specialist train `1.30s`; Spec opt `0.36s` vs Theta `3.0s` |

*\*Windows RSS helper was fixed to `K32GetProcessMemoryInfo` immediately after Phase A (documented in `hardware.py`).*
*\*\*Preserved failed-run receipts: 8 thermal hard-stops (`84–86°C` during unpaced bursts before adding `decode_pace_seconds=0.18` and CPU base training) and 1 CUDA OOM (`3.20 GiB` cap on un-checkpointed 144-layer TRM prelude backprop before adding `grad_last_only=True`) are retained verbatim in `receipts/phase_*/phase_*_run*_{thermal_stop,oom}_telemetry.jsonl` plus the `85.0°C` TRM stop entry in `phase_d_telemetry.jsonl`.*

---

## 7. EvalMath Verdict and Next Experiment

### 7.1 Pinned EvalMath Strict Preflight (`receipts/phase_ef/evalmath_preflight_12dev.json`)

Executed verbatim via `EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py --pilot evalmath_pilot_12dev.json --out evalmath_preflight_12dev.json --report --strict`:

- **`exit_code`**: **`2`**
- **`schema`**: `EvalMath/mechinterp-power-report/v2`
- **`verdict`**: **`TARGET_BELOW_EFFECT_FLOOR`**
- **`statistical_gate`**: **`BLOCKED`**
- **`confirmation_authorized`**: **`false`**
- **`pilot_observation`**: **`PILOT_EFFECT_BELOW_FLOOR`**
- **`compute_allocation_verdict`**: **`REDESIGN_INTERVENTION`** (`compute_allocation_reason: "effect_not_resolvable"`)
- **Pilot Metrics**: `pilot_worlds = 12`, `mean_pilot_effect = 0.00065075` (`+0.0651 pp`), `pilot_world_sigma = 0.010773` (`1.08 pp`), `observed_worst_sham = 0.023437` (`2.34 pp`), `mechanistic_variation_floor = 0.10`, `approx_resolvable_effect = 0.104357` (`10.44 pp`)
- **All Gate Reasons**:
  1. `sham_quantile_uncalibrated` (0 of 59 external independent matched-sham calibration roots run within the 6-hour bound)
  2. `target_below_mechanistic_variation_floor`
  3. `pilot_effect_not_above_mechanistic_variation_floor`
  4. `confirmation_underpowered`
- **Next Action**: *"Choose a scientifically justified resolvable contrast or improve the measurement instrument."*

### 7.2 Should `BPD-THETA-03` Be Registered?

**No — NOT as a frozen Theta-200M scaling study or a naive flattened MLP specialist decoder.** Both our Phase D primary contrast (`+0.0651 pp`, beaten by fit-only PCA and TinyLoRA) and Phase E controls (`same = 0.981` vs `shuffled = 0.980`, `wrong_task = 0.985`, `mag_rand = 0.982`) falsify the hypothesis that frozen general-purpose Theta-200M's latent channels expose reusable, editable recurrent reasoning coordinates.

**Recommended Conditional Path for Future `BPD-THETA-03` (DataGoblin / Recurrent Weight-Space Programming):**
Only register `BPD-THETA-03` after redesigning the weight-space representation around the three concrete mechanisms discovered here:
1. **Layer-localized / gate-targeted coordinates (bypass Prelude & RMSNorm)**: Concentrate editable coordinates on recurrent core routing/injection gates (`inj_proj`, `qkv_proj`) and leave Prelude and RMSNorm untouched — matching why fit-only PCA and TinyLoRA achieved `2×` lower activation drift and higher repair gain at `0 B – 1.6 MB` storage.
2. **Permutation-equivariant or delta-manifold specialist decoder**: Replace the naive flattened MLP (which failed cross-root Lane C at `95%` error) with either a **token-local / permutation-equivariant recurrent weight autoencoder** OR a **delta-manifold decoder anchored to a single shared pretrained base checkpoint** (eliminating cross-root permutation mismatch completely).
3. **High-headroom, non-saturated repair benchmark + 59-root sham calibration**: Use tasks where dense or rank-matched baselines first demonstrate `>= +15–20 pp` recoverable repair headroom (unlike saturated `gaoxin492` TRM at `0.0` fit loss or high-variance 12-root `sudoku_4x4` at `0.01` dose), and run 59 independent sham calibration roots before any EvalMath confirmation request.

---

## Reproducibility Commands

All commands run from the worktree root with `PYTHONPATH` pointing to the repository, upstream Theta `4c77ccff`, and PR #326 runtime overlay, using the local CUDA Python 3.12.5 (`torch 2.10.0+cu128`) environment under VRAMorama `3072M` lease:

```powershell
# Stage 0: CPU engineering fixture replay (8/8 PASS)
python research/bpd_foundations/theta02_functional/smoke.py

# Automated unit + receipt invariant tests
python -m unittest -v research.bpd_foundations.theta02_functional.test_theta02

# Phase A: Native Theta-200M verification & benchmarks
vramorama run --vram 3072M --enforce-vram 256 --settle 3 --owner bpd-theta02-phase-a -- python -m research.bpd_foundations.theta02_functional.phase_a_verify --out-dir research/bpd_foundations/theta02_functional/receipts/phase_a --cache-dir <cache> --device cuda

# Phases B & C: Recurrent model zoo, 7M Sudoku TRM, LDT, and functional reconstruction
vramorama run --vram 3072M --enforce-vram 256 --settle 3 --owner bpd-theta02-phase-bc -- python -m research.bpd_foundations.theta02_functional.phase_bc_reconstruct --out-dir research/bpd_foundations/theta02_functional/receipts/phase_bc --cache-dir <cache> --device cuda

# Phase D: 12-fit / 12-dev BPD latent optimization (17 arms) + TRM Lane A
vramorama run --vram 3072M --enforce-vram 256 --settle 3 --owner bpd-theta02-phase-d -- python -m research.bpd_foundations.theta02_functional.phase_d_bpd_latent --out-dir research/bpd_foundations/theta02_functional/receipts/phase_d --cache-dir <cache> --device cuda --n-fit 12 --n-dev 12 --n-sham 0 --k 16 --steps 10 --dose 0.01 --task sudoku_4x4 --skip-local-bpd

# Phases E & F: 5-gym weightprint atlas, compactification frontier (k=4,16,64), Specialist Decoder & EvalMath
vramorama run --vram 3072M --enforce-vram 256 --settle 3 --owner bpd-theta02-phase-ef -- python -m research.bpd_foundations.theta02_functional.phase_ef_atlas_frontier --out-dir research/bpd_foundations/theta02_functional/receipts/phase_ef --cache-dir <cache> --phase-d-receipt research/bpd_foundations/theta02_functional/receipts/phase_d/phase_d_receipt.json --device cuda
```
