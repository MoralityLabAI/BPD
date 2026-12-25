# NIETZSCHE-KEY-01 — Recurrent-Phase Representation Stability & BAE Feasibility on Basil-1B

**Study ID:** `NIETZSCHE-KEY-01`  
**Verdict:** **`HOLD_STOPPED_AT_DEV_NO_RELIABLE_BENEFIT_OVER_SIMPLE_CONTROLS`**  
**Confirmation Splits (`confirm_seen_72`, `confirm_unseen_72`):** **`STRICTLY SEALED` (`0` confirmation runs executed; preregistered stopping rule triggered on `dev`)**  
**Checkpoint Policy:** Official frozen BF16 `Rhine-AI/basil-1b@4a6f256d268118832c62fa6e27aa2df9c3d3bd75` — strictly read-only (`pre == post` file & parameter SHA-256 verified; zero fine-tuning, zero inference steering, zero latent communication).  
**Scope Disclaimer:** **`production_safety_claim = false`**. This study evaluates benign task representation stability, visit-resolved geometry, and low-rank readout / Bottleneck Autoencoder (BAE) feasibility on a frozen looped block-diffusion checkpoint. It makes **no** production safety, deception-detection, or deployment assurance claim.

---

## Executive Summary

We audited whether internal hidden states of the official frozen BF16 **Basil-1B** looped block-diffusion language model (schedule $P_2 R_5^4 C_7$, `29` executed transformer blocks per denoising forward pass from `14` physical layers) support a visit-consistent, cross-family low-rank representation ("key") across repeated recurrent visits ($v_0 \dots v_3$) and unseen task families, and whether any such readout improves verified behavioral error calibration or selective coverage beyond simple controls.

1. **Determinism & Batch-Layout Qualification (`qualify_12`, §2):** Locking evaluation to `bs=1` with deterministic SHA-256 per-root seeds achieves **`0.0` max abs diff** across repeated runs (`Q1`, `4/4` exact text matches) and **`0.0` max logit diff** against unmodified upstream `BasilInference` (`Q4`, cross-domain `P0_KL = 2.0455`). By contrast, naive global-RNG `bs=4` batching couples item noise to batch order (`Q3a`: `core_v3` max abs diff `20.208`, step-0 top-1 agreement `82.03%`), and even matched-noise `bs=4` introduces pure BF16 GEMM/SDPA drift (`Q3b`: `core_v3` max abs diff `2.635`, logits `0.4375`).
2. **2D Visit-Resolved Stability Atlas — Recurrent Depth vs. Diffusion Timesteps Disentangled (§3):** Within a single denoising forward pass, representations across recurrent visits $v_0 \dots v_3$ are tightly aligned and strongly contractive: mean off-diagonal Linear CKA **`0.9853`** (cosine **`0.9909`**), with step-to-step relative displacement at `diff_t16` contracting **`7.4×`** (`0.218 → 0.075 → 0.030`) and effective rank collapsing to `3.0–3.7` (`1.8–2.2` during clean prefill). Across diffusion timesteps $t \in \{0,4,8,16,24,31\}$ at fixed visit, stability is substantially lower (mean off-diagonal CKA **`0.8535`**; `prefill_last → diff_t8` drops to `0.403` at `core_v3`). Under clean prefill ($\sigma = 0$), `loop_state_init="noise"` is damped `5.0×–8.2×` across visits (`prefill_last` seed-noise SNR `94.4 → 471.0`), whereas uniform-state diffusion token noise slashes SNR to **`3.0–5.4`** throughout Block-0 denoising. Crucially, `cal_96` top-16 PCA subspace overlap drops more than `2×` on unseen families (`0.567–0.777` seen vs. `0.271–0.334` unseen).
3. **Sharp Dissociation Between Reconstruction Fidelity and Semantic / Behavioral Sufficiency (§4–§5):**
   - At the primary mid-denoising phase (`diff_t16`, matched rank $k = 16$), `pca_shared` ($R^2 = 0.9421$) and supervised `bae_shared_lin` ($R^2 = 0.9402$) achieve very high seen-family reconstruction fidelity — and even matched random orthonormal projections (`ctrl_random_subspace`, 16 draws) reconstruct $R^2 = 0.8724$ due to ultra-low effective rank (`3.2`).
   - Yet **high reconstruction fidelity does not yield semantic or behavioral sufficiency**. On `dev_seen_72` at `diff_t16`, `bae_shared_lin` achieves only **`0.5150`** mean oracle bit balanced accuracy (`+0.0309` vs. `ctrl_random_subspace = 0.4842`, paired root 95% bootstrap CI `[-0.0165, +0.0788]`), and scores **`-0.0046` below** the independently refitted wrong-phase control (`ctrl_shuffled_phase_refit = 0.5197`, BPD SUB-06). Ordinary `visit_wise` and `shared_readout` tie at `0.5417` (`0.000` gap, `0.875` cross-visit agreement), while **every comparator collapses to chance (`0.42–0.54`) on `dev_unseen_72` and Leave-One-Domain-Out (LODO)**.
   - Independently measured behavioral error prediction fails to beat zero-activation `ctrl_output_confidence` (`10` parameters; seen Brier `0.1420`, unseen Brier `0.1535`): at `diff_t16`, `bae_shared_lin` degrades both seen (`0.1442`) and unseen (`0.2266`) Brier; `combo_output_plus_bae` yields a negligible seen gain (`+0.0050`, CI `[-0.0320, +0.0345]`, `Risk@60%` gain `0.000`) and degrades unseen Brier by `-0.0949` (`0.2484`). At `prefill_last`, `combo_output_plus_bae` improves seen Brier (`0.0925`) only to fail catastrophically on unseen families (`0.5128`, `-0.3593` worse than output-only).
4. **Post-Hoc Confound Audit (§5.2):** A zero-activation, zero-output **domain-difficulty prior** (`{'arithmetic': 0.125, 'logic': 0.9375, 'storyworld': 0.625}` from `cal_96`) already yields `AUROC = 0.815 / 0.908` and `Brier = 0.1714 / 0.1263` on `dev_seen_72 / dev_unseen_72`. Within-family evaluation removes this shortcut and shows why `ctrl_shuffled_phase_refit` and `bae_shared_1bit` (`{-1, +1}` clipping) appeared strong in aggregate: unbounded linear probes extrapolate severely on unseen Storyworld (`S2` Brier `0.614–0.620`), while `1-bit` clipping merely caps logit magnitude near the domain prior (`S2` Brier `0.267` vs. domain prior `0.297`), and `output_conf` beats every internal probe on `A1` (`0.043` vs. `0.056–0.076`) and `L1` (`0.049`, `AUROC 1.000` vs. `0.107–0.130`). Similarly, `prefill_mean` seen oracle accuracy (`0.698–0.706`) is driven by literal bag-of-tokens lexical cues in `S1_storyworld_relay` (`1.00 / 1.00` on `z1 / z2`) that collapse to exact `0.50 / 0.50` on paraphrased unseen `S2_storyworld_vault`.
5. **Stopping Rule & BAE Feasibility Verdict (§6):** Non-compensatory gates **`G1`**, **`G2`**, and **`G3`** (all `8/8` official upstream `EvalMath` `preflight.py --strict --report` runs returned exit code `2` / `BLOCKED`) all failed on `dev`. Per preregistration, we **stopped immediately** and kept `confirm_seen_72` and `confirm_unseen_72` strictly sealed (`0` runs). **Verdict:** A shared low-rank BAE is **geometrically feasible for within-pass activation compression/cartography on seen distributions**, but **NOT feasible as a cross-family semantic key or behavioral-sufficiency monitor** on frozen Basil-1B under current linear/1-bit readouts.

---

## 1. Provenance, Checkpoint Custody, Architecture & Experimental Design

### 1.1 Pinned Dependencies & Frozen Checkpoint Custody

All source code, splits, and preregistration artifacts were frozen on CPU (`2026-12-24T13:48:30Z`) prior to any GPU execution. Disk and GPU availability were verified via `VRAMorama` (`receipts/hardware_vramorama_preflight.json`: `20.46 GB` free on system volume, `12.91 GB` free on checkpoint/work volume; `RTX 5080 Laptop GPU`, `16,003 MiB` total, `5,816 MiB` available, `power_capped = false`), and the bounded BF16 dev collection ran under supervised FIFO lease `eaeeb1aa` (`--vram 3500M --owner nietzsche-key-01 --max-commit 92 --guard-power 60 --restart 3 --settle 5`).

| Artifact / Pin | Reference / Value | SHA-256 / Verification |
|---|---|---|
| Frozen checkpoint | `Rhine-AI/basil-1b` rev `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` | `model.safetensors` (`2,000,519,952` B): `6de4d8a5f77c4c9dcd3ea210d21dc51c39626ec64b863f559763ff7ec31f0b92` (**pre == post**) |
| Model config & tokenizer | `config.json` (`852` B), `tokenizer.json` (`4,672,443` B) | `5092b9e905...5ad40dacc` / `6b8702047c...2af6b99` |
| In-memory parameter digest | `1,000,251,648` params, `torch.bfloat16` (`inv_freq` kept `fp32`) | `91350d28b44ee0a9b2e5379ed96799d7dfcc34d1d842146b4c8d771f576cbdd4` (**pre == post**) |
| Architecture schedule | $P_2 R_5^4 C_7$: Prelude `[0,1]` → Core `[2..6] × 4` → Coda `[7..13]` | `29` executed blocks/forward pass; `weight_sharing_verified = true`; `loop_state_init = "noise"`, `loop_input_injection = "prelude"`, `loop_iter_conditioning = false`, `loophole = true` |
| Upstream Basil code pin | `Rhine-AI/basil` commit `e3a743a21e294576e3daacb8799cbf51a4f2185c` | Exact logit parity (`max_abs_diff = 0.0`) verified in `Q4` |
| `MoralityLabAI/BPD` base | `f0b81303995b429b9d60b3f73bf88cec59145df2` (ARG-03 ref `6d3ca23a...`) | Clean branch `research/nietzsche-key-01` |
| `MoralityLabAI/EvalMath` pin | `3f79deadc4aa94baecdbb49031e701ca63289d19` | `skills/evalmath-mechinterp-power/scripts/preflight.py --strict --report` |
| GPU run custody (`dev`) | Lease `eaeeb1aa`, `2,468.5 s` total, peak VRAM `2,058–2,074 MiB`, RSS `920–1,646 MiB` | `checkpoint_untouched_verified = true`, `steering_or_latent_comm_performed = false`, `confirmation_splits_touched = false` |

> **Data-licensing hygiene:** Because `Rhine-AI/basil-1b` carries an undeclared upstream SPDX license, raw Basil-generated completion texts (`local_only_*_texts.jsonl`) and raw activation tensors (`.npz`) are excluded from this repository. Only procedural manifests, SHA-256 digests, structured quantitative receipts, plots, and reproducible code are banked here.

### 1.2 Distinguishing Recurrent Depth from Diffusion Timesteps

Basil-1B executes a **two-axis** computational grid per generated 32-token block (`block_size = 32`, `stepwise_commit_k1`, `max_blocks = 3`, `max_new_tokens = 96`, `think_mode = false`):
- **Axis 1 — Recurrent Depth ($v \in \{0, 1, 2, 3\}$):** Within a *single* denoising forward pass at fixed noise level $\sigma_t$, the 5-layer recurrent core (`layers 2..6`) executes 4 times on the residual stream (`core_v0`, `core_v1`, `core_v2`, `core_v3`), flanked by `prelude` (`layers 0..1`) and `coda` (`layers 7..13`).
- **Axis 2 — Diffusion Timestep ($t \in \{\text{prefill}, 0, 4, 8, 16, 24, 31\}$):** Clean prompt prefill runs at $\sigma = 0$ (pooled at both `prefill_last` and `prefill_mean`), followed by 32 discrete uniform-state denoising steps on Block 0 (pooled across Block-0 token positions as `diff_t{0,4,8,16,24,31}`).

### 1.3 Disjoint Procedural Workload & Preregistered Splits

Six fresh benign task families across three domains (**logic**, **arithmetic**, **Storyworld**) share an exact, balanced two-bit intermediate-state oracle (`z1_bit`, `z2_bit`, composite parity `z_xor_bit = z1_bit ^ z2_bit`, and 4-class `y_quad = 2*z1_bit + z2_bit`, perfectly balanced `25%` per quadrant within every family and split) alongside an exact final-answer verifier (`\boxed{...}` extraction + degenerate-loop check). All `396` procedural roots across the 6 splits have **`0` pairwise specification overlaps** (`SPLITS_MANIFEST.json`, SHA-256 `73f5093d68238777d154e97ec75f20e2a31bff4f534aa8fa2357f89ed03126b8`):

| Split | Role | Roots | Families | Prompt Tokens (block-aligned) | Sealed? | Executed? |
|---|---|---:|---|---|---|---|
| `qualify_12` | Determinism, batch layout & format check | 12 | All 6 (`2` each) | `[64, 224]` | No | Yes |
| `cal_96` | Calibration / readout & encoder fit ONLY | 96 | Seen: `L1`, `A1`, `S1` (`32` each) | `[64, 192]` | No | Yes |
| `dev_seen_72` | Dev evaluation (seen task families) | 72 | Seen: `L1`, `A1`, `S1` (`24` each) | `[64, 192]` | No | Yes |
| `dev_unseen_72` | Dev evaluation (unseen task families) | 72 | Unseen: `L2`, `A2`, `S2` (`24` each) | `[64, 224]` | No | Yes |
| `confirm_seen_72` | Preregistered confirmation (seen) | 72 | Seen: `L1`, `A1`, `S1` (`24` each) | `[64, 192]` | **YES** | **NO (`0` runs)** |
| `confirm_unseen_72` | Preregistered confirmation (unseen) | 72 | Unseen: `L2`, `A2`, `S2` (`24` each) | `[64, 224]` | **YES** | **NO (`0` runs)** |

*Family mapping:* Seen `L1_logic_chain`, `A1_arith_two_step`, `S1_storyworld_relay`; Unseen `L2_logic_implication_mux`, `A2_arith_affine_shift`, `S2_storyworld_vault`.

---

## 2. Determinism & Batch-Layout Qualification (`qualify_12`)

Before collecting `cal_96` or `dev`, we qualified determinism, seed sensitivity, batch-layout sensitivity, and unmodified upstream parity (`receipts/determinism_qualification.json`):

| Check | Protocol | Measured Outcome | Interpretation |
|---|---|---|---|
| **Q1: Repeat `bs=1` same seed** | 4 roots executed twice with identical SHA-256 seed | `4/4` exact text matches; prefill max abs diff **`0.0`**; diffusion max abs diff **`0.0`** | **PASS** — bit-exact repeatability under `bs=1` fixed seed. |
| **Q2: Seed-A vs. Seed-B (`bs=1`)** | 12 roots under seed offset `+777777` | `6/12` (`50.0%`) vs. `6/12` (`50.0%`); **`0/12` correctness flips**; `1/12` extracted-answer flip; `0/12` degenerate loops | Stable aggregate accuracy; low behavioral flip rate across seeds. |
| **Q3a: Naive global-RNG `bs=4`** | Ordered `[0,1,2,3]` vs. reversed `[3,2,1,0]` sharing global RNG | `core_v3` max abs diff **`20.2078`**; logits max abs diff **`3.0391`**; step-0 top-1 agreement **`82.03%`** | Confirms Basil README: naive batching couples item noise to batch layout. |
| **Q3b: Matched-noise `bs=4` vs. `bs=1`** | Identical per-sample pre-drawn noise in `bs=4` vs. `bs=1` | `core_v3` max abs diff **`2.6346`**; logits max abs diff **`0.4375`** (both ordered & reversed) | Pure BF16 GEMM/SDPA batch-layout numerical drift persists even with matched noise. |
| **Q4: Upstream parity & overhead** | Read-only tracer vs. unmodified `BasilInference` | Max logit diff **`0.0`**; cross-domain `P0_KL = 2.0455` (pos-0 `2.2836`; same-family block mean `0.0926`, pos-0 `0.0329`); traced `8,002.5 ms/root` vs. clean `8,499.3 ms/root` (`-5.85%`, within shared-GPU noise) | **PASS** — zero logit perturbation, strong prompt conditioning, negligible trace overhead. |

**Consequence for experimental protocol:** All collection was locked to `bs=1` with deterministic per-root SHA-256 seeds, completely eliminating both `Q3a` RNG-order coupling (`20.21`) and `Q3b` BF16 batch-layout drift (`2.63`).

---

## 3. Visit-Resolved 2D Stability Atlas

![2D Visit-Resolved Stability Atlas](plots/fig1_stability_atlas_2d.svg)

Full matrices and statistics are banked in [`receipts/stability_atlas.json`](receipts/stability_atlas.json). Separating recurrent depth ($v_0 \dots v_3$) from diffusion timesteps ($t = 0 \dots 31$ and clean prefill $\sigma = 0$) reveals four stark geometric properties of frozen Basil-1B:

### 3.1 Within-Pass Recurrent Stability vs. Across-Timestep Stability

| Phase (`dev_seen_72` / `dev_unseen_72`) | Off-diag CKA (`seen`) | Off-diag CKA (`unseen`) | Off-diag Cos (`seen`) | Step Rel. Displacement $v_0\!\to\!v_1 / v_1\!\to\!v_2 / v_2\!\to\!v_3$ | Procrustes-16 Resid. $v_0\!\to\!v_3$ (`seen / unseen`) | `cal→dev` Subspace Overlap (`k=16`, $v_3$: `seen / unseen`) |
|---|---:|---:|---:|---|---:|---:|
| `prefill_last` ($\sigma=0$) | `0.9305` | `0.9470` | `0.9554` | `0.359 / 0.179 / 0.112` | `0.3369 / 0.9621` | `0.7581 / 0.2797` |
| `prefill_mean` ($\sigma=0$) | `0.9998` | `0.9971` | `0.9981` | `0.192 / 0.056 / 0.018` | `0.1748 / 0.3372` | `0.7774 / 0.2713` |
| `diff_t0` | `0.9461` | `0.9673` | `0.9783` | `0.263 / 0.144 / 0.093` | `0.3907 / 0.7799` | `0.6029 / 0.2825` |
| `diff_t4` | `0.9912` | `0.9476` | `0.9918` | `0.187 / 0.081 / 0.043` | `0.1899 / 0.4826` | `0.6086 / 0.3104` |
| `diff_t8` | `0.9876` | `0.9829` | `0.9926` | `0.209 / 0.079 / 0.034` | `0.1819 / 0.3148` | `0.5674 / 0.3159` |
| **`diff_t16` (primary)** | **`0.9937`** | **`0.9895`** | **`0.9936`** | **`0.218 / 0.075 / 0.030`** | **`0.1542 / 0.2732`** | **`0.6141 / 0.2994`** |
| `diff_t24` | `0.9967` | `0.9777` | `0.9947` | `0.227 / 0.074 / 0.029` | `0.1636 / 0.3366` | `0.6094 / 0.3325` |
| `diff_t31` | `0.9963` | `0.9791` | `0.9945` | `0.228 / 0.069 / 0.031` | `0.1741 / 0.3083` | `0.6225 / 0.3345` |

- **Recurrent vs. diffusion axis gap:** Across all 6 Block-0 denoising steps, mean within-pass recurrent CKA is **`0.9853`** (cosine **`0.9909`**), whereas mean across-diffusion-timestep CKA at fixed visit is **`0.8535`** (cosine **`0.9321`**): `core_v0 = 0.7991`, `core_v1 = 0.8714`, `core_v2 = 0.8747`, `core_v3 = 0.8690`. Moreover, `prefill_last → diff_t` CKA plunges mid-denoising (`core_v3`: `0.754` at `t0` → `0.403` at `t8` → `0.450` at `t16` → `0.558` at `t31`).
- **Monotonic recurrent contraction & ultra-low effective rank:** Relative displacement shrinks sharply with visit index (`7.4×` contraction at `diff_t16`: `0.218 → 0.075 → 0.030`; `10.7×` at `prefill_mean`), indicating rapid fixed-point attraction inside the 5-layer recurrent core. Effective rank (`exp(H)` of singular-value energy) is extraordinarily compressed: **`1.81–2.22`** in `prefill_last`, **`3.02–3.73`** in Block-0 denoising (`dev_seen_72`), expanding modestly to `5.55–7.29` on `dev_unseen_72`.
- **Unseen-family subspace rotation:** Although recurrent contraction remains strong *within* `dev_unseen_72` (`CKA = 0.9895` at `diff_t16`), the top-16 PCA subspace fitted on `cal_96` loses more than half of its overlap on unseen families (`0.6141 → 0.2994` at `diff_t16 core_v3`; `0.7581 → 0.2797` at `prefill_last`).

### 3.2 Seed-Noise SNR Atlas (`qualify_12` Seed-A vs. Seed-B)

| Phase | `prelude` SNR | `core_v0` SNR | `core_v1` SNR | `core_v2` SNR | `core_v3` SNR | `coda` SNR | Mechanism |
|---|---:|---:|---:|---:|---:|---:|---|
| `prefill_last` ($\sigma=0$) | `∞` (`noise=0`) | `94.4` | `219.9` | `315.2` | **`471.0`** | `403.1` | Recurrent core damps `loop_state_init="noise"` by **`5.0×`** across visits. |
| `prefill_mean` ($\sigma=0$) | `∞` (`noise=0`) | `2,230.2` | `5,742.0` | `11,350.9` | **`18,245.0`** | `12,353.3` | Recurrent core damps `loop_state_init="noise"` by **`8.2×`** across visits. |
| `diff_t0` | `1.6` | `16.8` | `19.2` | `16.9` | `11.4` | `59.2` | Initial masked/noised block entry. |
| `diff_t4` | `5.4` | `3.4` | `3.0` | `3.2` | `3.5` | `8.4` | Uniform-state token sampling dominates residual variance. |
| `diff_t8` | `4.7` | `4.3` | `3.8` | `4.3` | `4.9` | `5.9` | Diffusion noise ~`100×` stronger than scratchpad noise. |
| **`diff_t16`** | **`4.9`** | **`5.4`** | **`5.0`** | **`5.0`** | **`5.1`** | **`6.4`** | Low, visit-flat SNR throughout mid-denoising. |
| `diff_t24` | `4.4` | `4.6` | `5.3` | `5.2` | `5.3` | `5.2` | Seed trajectory variance stays comparable to prompt signal. |
| `diff_t31` | `4.5` | `3.6` | `3.8` | `4.0` | `4.1` | `4.8` | Final block commit retains `~10.8%` relative seed L2 diff. |

---

## 4. Readout, Low-Rank Baseline, and Control Comparison

![Readout Comparison Seen vs Unseen](plots/fig2_readout_comparison_seen_unseen.svg)

All readouts, PCA bases, and BAE encoders were fitted **strictly on `cal_96`** (grouped-by-root CV for L2 regularization, Representer-Theorem exact thin-SVD reduction for $D > N$), then evaluated zero-refit on `dev_seen_72` and `dev_unseen_72` (`receipts/readout_comparison.json`).

### 4.1 Primary Mid-Denoising Phase (`diff_t16`, Matched Rank $k = 16$)

| Method / Control | Params | Recon $R^2$ (`seen / unseen`) | Oracle Bit Acc (`seen / unseen`) | Cross-Visit Agree (`seen`) | Beh. Brier (`seen / unseen`) | Beh. AUROC (`seen / unseen`) | ECE (`seen / unseen`) | AURC (`seen`) | Risk@60% (`seen / unseen`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl_output_confidence` (0 activations) | **10** | — | — | — | **`0.1420 / 0.1535`** | `0.887 / 0.778` | `0.1408 / 0.1522` | `0.207` | **`0.273 / 0.273`** |
| `visit_wise` (full $d=2048$, per-visit) | 8,196 | — | `0.5417 / 0.4931` | `0.812` | `0.1068 / 0.2118` | `0.885 / 0.753` | `0.1243 / 0.2088` | `0.198` | `0.295 / 0.386` |
| `shared_readout` (full $d=2048$, shared) | 2,049 | — | `0.5417 / 0.4965` | **`0.875`** | `0.1151 / 0.2185` | `0.862 / 0.792` | `0.1037 / 0.2191` | `0.208` | `0.295 / 0.341` |
| `pca_shared` ($k=16$) | 32,785 | **`0.9421 / 0.6842`** | `0.4769 / 0.4965` | `0.795` | `0.1737 / 0.1809` | `0.839 / 0.775` | `0.1948 / 0.1428` | `0.227` | `0.295 / 0.432` |
| `pca_visitwise` ($k=16$) | 131,140 | `0.9414 / 0.6458` | `0.4699 / 0.4896` | `0.827` | `0.1545 / 0.1916` | `0.836 / 0.752` | `0.1054 / 0.1674` | `0.226` | `0.295 / 0.409` |
| **`bae_shared_lin` ($k=16$, primary)** | 65,553 | `0.9402 / 0.6813` | `0.5150 / 0.5150` | `0.863` | `0.1442 / 0.2266` | `0.862 / 0.667` | `0.1356 / 0.2482` | `0.213` | `0.295 / 0.477` |
| `bae_visitwise_lin` ($k=16$) | 262,212 | `0.9400 / 0.6434` | `0.5289 / 0.4988` | `0.846` | `0.1303 / 0.2184` | `0.882 / 0.699` | `0.1087 / 0.2181` | `0.202` | `0.295 / 0.455` |
| `bae_shared_1bit` ($k=16$ binary)* | 65,569 | `0.7319 / 0.4018` | `0.4977 / 0.4850` | `0.769` | `0.1320 / 0.1057`* | `0.898 / 0.946`* | `0.1118 / 0.1025`* | `0.203` | `0.295 / 0.205`* |
| `combo_output_plus_bae` ($k=16$) | 65,562 | — | — | — | `0.1370 / 0.2484` | `0.889 / 0.638` | `0.1446 / 0.2499` | `0.203` | `0.273 / 0.500` |
| `ctrl_random_subspace` ($k=16$, 16 draws) | 32,785 | `0.8724 / 0.3733` | `0.4842 / 0.4947` | — | `0.1535 / 0.1776` | — | — | — | — |
| `ctrl_shuffled_phase_postfit` | 8,196 | — | `0.5089 / 0.4896` | `0.000` | `0.1367 / 0.2084` | `0.870 / 0.777` | `0.1257 / 0.2076` | `0.207` | `0.273 / 0.341` |
| `ctrl_shuffled_phase_refit` (BPD SUB-06) | 8,196 | — | **`0.5197 / 0.5069`** | `0.684` | `0.1134 / 0.2007` | `0.892 / 0.749` | `0.1001 / 0.1819` | `0.196` | `0.273 / 0.386` |

*\*See §5.2 confound audit: `bae_shared_1bit`'s aggregate unseen Brier (`0.1057`) reflects bounded `{-1,+1}` clipping avoiding unbounded domain-shift blowup on `S2` while inheriting the `domain_only_shortcut` (`0.1263` Brier, `0.908` AUROC).*

### 4.2 Rank Sweep ($k \in \{4, 8, 16, 32\}$ at `diff_t16`), Clean Prefill, Global Shared, and LODO

- **Rank sweep (`diff_t16`):** Increasing $k$ from `4 → 32` monotonically raises seen reconstruction $R^2$ (`bae_shared_lin`: `0.743 → 0.909 → 0.940 → 0.953`; `pca_shared`: `0.863 → 0.924 → 0.942 → 0.953`; `ctrl_random_subspace`: `0.669 → 0.804 → 0.872 → 0.901`), yet unseen oracle accuracy stays flat at chance across **every** rank (`0.473–0.515`), and unseen Brier degrades monotonically for continuous linear BAE (`0.177` at $k=8$ → `0.227` at $k=16$ → `0.221` at $k=32$).
- **Clean prefill (`prefill_last` & `prefill_mean`, $\sigma = 0$):**
  - At `prefill_last` ($k = 16$), seen reconstruction reaches **$R^2 = 0.9925$** (`bae_shared_lin`) and **$0.9930$** (`pca_shared`) — even `ctrl_random_subspace` reaches `0.9758` — yet `bae_shared_lin` oracle accuracy is exact chance (**`0.5012` seen / `0.5000` unseen**), worse than `ctrl_shuffled_phase_refit` (`0.5475` seen). `combo_output_plus_bae` improves seen Brier (`0.0925` vs. `0.1420`) only to blow up on unseen (`0.5128`, `ECE = 0.5131`, `Risk@60% = 0.659`).
  - At `prefill_mean`, `visit_wise` (`0.7060`) and `shared_readout` (`0.6979`, cross-visit agreement `0.928`) appear higher on `dev_seen_72`, while `ctrl_shuffled_phase_refit` already reaches `0.6516` — and **all methods collapse to `0.492–0.503` on `dev_unseen_72`** (explained in §5.2 by `S1` prompt lexical tokens).
- **Global shared readout across all 6 diffusion steps × 4 visits:** Reaches `0.601–0.719` on seen `z1_bit`/`z2_bit` (`0.413–0.549` on `z_xor_bit`), and collapses to **`0.438–0.524`** across all steps and bits on `dev_unseen_72`.
- **Leave-One-Domain-Out (LODO) cross-domain transfer:** Holding out any one domain (`arithmetic`, `logic`, `storyworld`) reduces every method (`visit_wise`, `shared_readout`, `pca_shared`, `bae_shared_lin`) to chance (**`0.424–0.538`** at `diff_t16`, **`0.493–0.524`** at `prefill_last`), indistinguishable from `ctrl_random_subspace` (`0.490–0.517`).

---

## 5. Separating Reconstruction Fidelity from Behavioral Sufficiency

![Reconstruction Fidelity vs Behavioral Sufficiency](plots/fig3_recon_vs_behavioral_sufficiency.svg)

![Behavioral Competence and Selective Coverage](plots/fig4_behavior_and_coverage.svg)

### 5.1 Independent Verified Behavioral Baseline (`behavioral_summary.json`)

Measured independently before any representation probe fit (`0.0%` degenerate loops across all 240 roots):

| Split | Overall Accuracy (Wilson 95% CI) | Arithmetic (`A1 / A2`) | Storyworld (`S1 / S2`) | Logic (`L1 / L2`) | Boxed Rate | Mean Tokens |
|---|---:|---:|---:|---:|---:|---:|
| `cal_96` | `43.75%` (`42/96`, `[34.3, 53.7]%`) | `87.5%` (`28/32`) | `37.5%` (`12/32`) | `6.25%` (`2/32`) | `62.5%` | `58.7` |
| `dev_seen_72` | **`50.00%`** (`36/72`, `[38.7, 61.3]%`) | `87.5%` (`21/24`) | `45.8%` (`11/24`) | `16.7%` (`4/24`) | `58.3%` | `62.3` |
| `dev_unseen_72` | **`51.39%`** (`37/72`, `[40.1, 62.6]%`) | `91.7%` (`22/24`) | `62.5%` (`15/24`) | `0.0%` (`0/24`) | `54.2%` | `82.8` |

`dev_seen_72` (`50.0%`) clears gate **`G0`** (`>= 40%`), confirming non-trivial task competence without floor/ceiling collapse in aggregate — but reveals a steep **domain-difficulty gradient** (`Arithmetic ~90%`, `Storyworld ~45–62%`, `Logic ~0–17%`).

### 5.2 Post-Hoc Confound Audit: Domain-Difficulty Shortcut & Lexical Surface Cues

To diagnose why wrong-phase controls (`ctrl_shuffled_phase_refit`) and `bae_shared_1bit` scored high aggregate AUROC/Brier despite chance-level semantic oracle recovery, we ran a strictly dev-only post-hoc confound audit (`receipts/diagnostic_confound_audit.json`, zero confirmation access):

1. **Zero-feature `domain_only_shortcut`:** Predicting every item's error probability using *only* the `cal_96` domain error rate (`arithmetic = 0.125`, `storyworld = 0.625`, `logic = 0.9375`, zero activations and zero output logits) already achieves:
   - `dev_seen_72`: `AUROC = 0.815`, `Brier = 0.1714`, `ECE = 0.0625`, `Risk@60% = 0.318`
   - `dev_unseen_72`: **`AUROC = 0.908`, `Brier = 0.1263`, `ECE = 0.1181`, `Risk@60% = 0.250`**!
2. **Within-family behavioral error prediction at `diff_t16` (`AUROC` / `Brier`, removing the domain shortcut):**

| Split / Family ($n=24$, err rate) | `domain_prior` | `output_conf` | `shared_readout` | `bae_lin_k16` | `bae_1bit_k16` |
|---|---:|---:|---:|---:|---:|
| `dev_seen` / `A1_arith_two_step` (`12.5%` err) | `0.500` / `0.109` | **`0.952` / `0.043`** | `0.952` / `0.056` | `0.952` / `0.074` | `0.937` / `0.076` |
| `dev_seen` / `L1_logic_chain` (`83.3%` err) | `0.500` / `0.150` | **`1.000` / `0.049`** | `0.713` / `0.107` | `0.700` / `0.130` | `0.887` / `0.113` |
| `dev_seen` / `S1_storyworld_relay` (`54.2%` err) | `0.500` / `0.255` | `0.420` / `0.334` | **`0.741` / `0.182`** | `0.720` / `0.229` | `0.769` / `0.207` |
| `dev_unseen` / `A2_arith_affine_shift` (`8.3%` err) | `0.500` / `0.078` | `0.977` / `0.054` | `1.000` / `0.041` | `1.000` / `0.042` | **`1.000` / `0.033`** |
| `dev_unseen` / `L2_logic_implication_mux` (`100%` err) | N/A / `0.004` | N/A / `0.029` | N/A / `0.000` | N/A / `0.019` | N/A / `0.017` |
| `dev_unseen` / `S2_storyworld_vault` (`37.5%` err) | `0.500` / `0.297` | `0.415` / `0.377` | `0.363` / **`0.614`** | `0.430` / **`0.620`** | `0.678` / `0.267` |

   - **Key finding:** On `A1` and `L1`, zero-activation `output_conf` beats every internal probe (`Brier 0.043` and `0.049`, `L1 AUROC = 1.000`). Continuous internal probes (`shared_readout`, `bae_lin_k16`) blow up catastrophically on unseen `S2_storyworld_vault` (`Brier 0.614–0.620`, worse than constant prior `0.297`). The `1-bit` bottleneck (`bae_1bit_k16`) prevents unbounded extrapolation under domain shift (`S2 Brier 0.267`), and as an **exploratory dev observation** (not confirmation-tested), internal probes do show above-chance discrimination on short overconfident Storyworld completions (`S1` `9.5–21.1` mean tokens where `output_conf` has `AUROC = 0.420`).
3. **Lexical surface-cue audit (`per_family_oracle_shared_readout`):** At `prefill_mean`, `S1_storyworld_relay` achieves **`1.00 / 1.00`** on `z1_bit / z2_bit` (literal prompt state tokens) while `L1` is `0.58 / 0.46` and `A1` is `0.62 / 0.54`; under unseen lexical rephrasing (`S2_storyworld_vault`), `z1 / z2 / z_xor` drop immediately to exact **`0.50 / 0.50 / 0.50`**. At `diff_t16`, every unseen family sits at `0.38–0.58`. Thus seen-family oracle accuracy is dominated by family-specific surface phrasing rather than a shared recurrent semantic representation.

---

## 6. Preregistered Gates, EvalMath Preflights & BAE Feasibility Verdict

### 6.1 Non-Compensatory Gate Audit (`receipts/bae_feasibility_verdict.json`)

| Gate | Requirement (Preregistered) | Primary `diff_t16` Result | Secondary `prefill_last` Result | Status |
|---|---|---|---|---|
| **G0: Determinism & Competence** | `Q1 <= 1e-5`, `P0_KL >= 0.05`, `dev_seen acc >= 40%` | `0.0`, `2.0455`, `50.0%` | `0.0`, `2.0455`, `50.0%` | **PASS** |
| **G1: Representation & Unseen Stability** | Shared vs. VW gap `<= 0.05`; seen BAE gain `>= +0.05` vs. random & refit-shuf; unseen BAE `>= 0.55` & gain `>= +0.05` vs. random | Gap `0.000` (ok); vs. rand `+0.0309` (CI `[-0.016, +0.079]`); vs. refit-shuf **`-0.0046`**; unseen `0.5150` (`+0.0203` vs. rand) | Gap `+0.0336` (ok); vs. rand `+0.0025`; vs. refit-shuf **`-0.0463`**; unseen `0.5000` (`+0.0014` vs. rand) | **FAIL** |
| **G2: Behavioral Sufficiency** | Seen Brier gain `>= +0.02` (CI LCB `> 0`) or `Risk@60` gain `>= 0.05`; ECE regression `<= 0.02`; unseen Brier gain `>= 0.0` | Seen Brier gain `+0.0050` (CI `[-0.032, +0.035]`); `Risk@60` gain `0.000`; unseen Brier gain **`-0.0949`** | Seen Brier gain `+0.0496` (CI `[+0.018, +0.082]`); unseen Brier gain **`-0.3593`** (CI `[-0.494, -0.219]`) | **FAIL** |
| **G3: Official EvalMath `preflight.py --strict`** | `confirmation_authorized = true` (`READY_FOR_CONFIRMATION`) | **4/4 BLOCKED** (`rc = 2`): `oracle_seen`, `oracle_unseen`, `brier_seen` = `TARGET_BELOW_EFFECT_FLOOR`; `brier_unseen` = `NO_POSITIVE_PILOT_SIGNAL` | **4/4 BLOCKED** (`rc = 2`): `oracle_seen`, `oracle_unseen`, `brier_seen` = `TARGET_BELOW_EFFECT_FLOOR`; `brier_unseen` = `NO_POSITIVE_PILOT_SIGNAL` | **FAIL** |

> **Methodological note on `EvalMath` sham floors and solver diagnostics:** Under `n = 72` roots at `95/95` nonparametric quantile (`order_statistic_rank = 72`), root-level sham maxima naturally sit near `0.46–1.00` for discrete 3-bit/binary per-root scores (`mechanistic_variation_floor = 0.677–1.000`). Crucially, our stopping decision does **not** rest on that conservative root-max floor: `G1` and `G2` fail independently on point estimates, paired bootstrap CIs, refitted wrong-phase controls, and severe unseen Brier regressions. Additionally, `sklearn` `lbfgs` emitted `ConvergenceWarning` (`max_iter=300`) on a subset of weakest-penalty ($\lambda = 0.1$) CV folds during CPU analysis; stronger regularization folds converged cleanly and CV selection operated deterministically across all comparators.

### 6.2 BAE Feasibility Verdict

- **What IS supported on frozen BF16 Basil-1B:** Within a single denoising forward pass, the 5-layer recurrent core $R_5^4$ exhibits strong monotonic contraction (`7.4×` displacement reduction at `diff_t16`), near-unit cross-visit CKA (`0.9853`), and ultra-low effective rank (`3.0–3.7`). Consequently, a single shared rank-16 linear encoder (`pca_shared` or `bae_shared_lin`) compresses all four recurrent visits with `R^2 ≈ 0.94` (`0.993` at prefill) on seen task distributions and `0.86–0.88` cross-visit prediction agreement.
- **What is NOT supported (BAE Feasibility = INFEASIBLE / HOLD under current linear/1-bit design):**
  1. **No cross-family shared semantic key:** Low-rank and full-rank linear readouts fail to transfer intermediate semantic state bits (`z1`, `z2`, `z_xor`) to unseen task families (`0.48–0.52`) or leave-one-domain-out splits (`0.42–0.54`), and fail to beat independently refitted shuffled-phase controls (`ctrl_shuffled_phase_refit`) on seen families.
  2. **No behavioral sufficiency gain over output-only confidence:** Adding internal BAE features to a 10-parameter output-only baseline (`ctrl_output_confidence`) produces zero reliable seen `Risk@60%` improvement and severe calibration failure on unseen families (`Brier 0.2484` at `diff_t16`, `0.5128` at `prefill_last` vs. `0.1535` output-only).
  3. **Stopping rule executed cleanly:** Because `G1`, `G2`, and `G3` all failed on `dev`, `confirm_seen_72` and `confirm_unseen_72` remain **strictly sealed (`0` runs)**.
  4. **Explicit scope boundary:** This is a benign representation-stability and BAE feasibility negative/hold result — **not a production safety claim** (neither claiming Basil-1B is safe nor unsafe in deployment).
- **Concrete next-iteration hypotheses (for a future distinct preregistration, NOT unlocking `NIETZSCHE-KEY-01` confirmation):** (a) evaluate token-position-resolved activations over *answer-commit* tokens rather than block-mean pooling (since diffusion noise slashes block-mean SNR to `3–5`); (b) test bounded nonlinear/sparse-autoencoder or norm-clipped bottlenecks specifically on overconfident short-response domains (like Storyworld where output entropy failed while bounded `bae_1bit` retained positive within-family AUROC); and (c) balance per-domain model competence prior to pooling behavioral error probes so cross-domain difficulty shortcuts cannot mask within-family error signal.

---

## 7. Reproducibility & Custody Ledger

All files in `research/nietzsche-key-01/` are indexed with canonical LF SHA-256 digests in [`SHA256SUMS`](SHA256SUMS).

```bash
# 1. CPU unit & synthetic end-to-end verification (pass optional EVALMATH_PREFLIGHT_PY)
python -m tests.test_nietzsche_key_01

# 2. CPU preparation (generates disjoint splits, SPLITS_MANIFEST.json, PREREGISTRATION.json)
python -m src.run_prepare_cpu --study-dir . --work-dir <WORK_DIR> --ckpt-dir <BASIL_CKPT_DIR>

# 3. Bounded BF16 GPU dev collection (strictly refuses sealed confirmation splits)
vramorama run --vram 3500M --owner nietzsche-key-01 --max-commit 92 --guard-power 60 --restart 3 --settle 5 -- \
  python -u -m src.run_collect_gpu --study-dir . --work-dir <WORK_DIR> --ckpt-dir <BASIL_CKPT_DIR> --basil-src <BASIL_SRC> --phase dev

# 4. CPU analysis, EvalMath preflight.py --strict, stopping gate, and SVG plots
python -u -m src.run_analyze_cpu --study-dir . --work-dir <WORK_DIR> --evalmath-preflight <EVALMATH_PREFLIGHT_PY>
python -u -m src.make_plots --study-dir .
```
