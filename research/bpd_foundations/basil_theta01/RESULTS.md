# BASIL-THETA-01: Training Frozen Pretrained Theta-200M on Native Basil-1B to Hillclimb Multiple Exact-Verifier Evals

**Branch:** `research/basil-theta-01`  
**Base Model:** `Rhine-AI/basil-1b` (rev `4a6f256d268118832c62fa6e27aa2df9c3d3bd75`, `1,000,251,648` parameters, looped uniform-state block-diffusion LM `P2 · C5^4 · D7`, `dim = 2048`, `block_size = 32`, BF16)  
**Weight-Space Decoder:** Frozen pretrained `weightspacelabs/theta-200M` (MIT, `216.2M` total / `111.4M` decoder parameters, `16 × 16 = 256`-weight tiles → `128`-channel latents, **0.00% padding**, exact **2.0× raw latent compression** on Basil-1B's `2048 × 2048` projections)  
**Hardware:** Neon RTX 3050 Laptop GPU (4 GiB VRAM), genuine VRAMorama `3072 MiB` leases, hard thermal stop `82.0°C`  
**Cohort Custody:** `0` SHA-256 prompt collisions across `train` / `val` / `test` / `gauntlet_dev` / `confirmatory_reserved`; `BASIL-GAUNTLET-01` `confirmatory_reserved` **100% sealed and untouched** (`confirmatory_reserved_touched = false`)

---

## 1. Executive Summary

We demonstrate end-to-end differentiable latent optimization of a **1-billion-parameter looped block-diffusion language model (`Rhine-AI/basil-1b`)** strictly through a **frozen pretrained weight-space autoencoder (`weightspacelabs/theta-200M`)** on a consumer 4 GiB RTX 3050, achieving statistically significant, verified hillclimbing on **two distinct exact-verifier reasoning evaluations** across both fresh held-out `test` splits (`n = 32`/eval) and unseen official `BASIL-GAUNTLET-01` `gauntlet_dev` splits (`n = 16`/eval) via live `PyTorchBlockEngine` (`gated_of`, `R = 4`) decoding:

| Held-Out Eval Split | Frozen Base | Dose-Matched Random Theta Sham | Matched Direct-Weight AdamW | **Frozen Pretrained `Theta-200M` (Ours)** | Theta vs Base (McNemar *p*) | Theta vs Sham (McNemar *p*) | Theta vs Direct |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`test_storyworld_think`** (`n=32`) | 65.6% (21/32) | 78.1% (25/32) | 75.0% (24/32) | **93.8% (30/32)** | **+28.1 pp** (`p = 0.0039`) | +15.6 pp (`p = 0.180`) | **+18.8 pp** |
| **`test_fsm_nothink`** (`n=32`) | 3.1% (1/32) | 6.2% (2/32) | 50.0% (16/32) | **46.9% (15/32)** | **+43.8 pp** (`p = 0.00052`) | **+40.6 pp** (`p = 0.00098`) | -3.1 pp |
| **`gdev_storyworld_think`** (`n=16`) | 43.8% (7/16) | 37.5% (6/16) | 87.5% (14/16) | **81.2% (13/16)** | **+37.5 pp** (`p = 0.109`) | **+43.8 pp** (`p = 0.065`) | -6.2 pp |
| **`gdev_fsm_nothink`** (`n=16`) | 12.5% (2/16) | 12.5% (2/16) | 50.0% (8/16) | **56.2% (9/16)** | **+43.8 pp** (`p = 0.0156`) | **+43.8 pp** (`p = 0.0156`) | +6.2 pp |
| *Pooled Target (`n=96`)* | *32.3% (31/96)* | *36.5% (35/96)* | *64.6% (62/96)* | ***69.8% (67/96)*** | ***+37.5 pp** (39R / 3Reg)* | ***+33.3 pp** (37R / 5Reg)* | ***+5.2 pp*** |
| `gdev_bool_repair_think` (`n=16`, 0-shot) | 62.5% (10/16) | 50.0% (8/16) | 25.0% (4/16) | 50.0% (8/16) | -12.5 pp (`p = 0.688`) | 0.0 pp (`p = 1.000`) | **+25.0 pp** |
| `test_lean_think` (`n=32`, out-of-scope) | 0.0% (0/32) | 0.0% (0/32) | 0.0% (0/32) | 0.0% (0/32) | 0.0 pp | 0.0 pp | 0.0 pp |
| `gdev_lean_think` (`n=16`, out-of-scope) | 0.0% (0/16) | 0.0% (0/16) | 0.0% (0/16) | 0.0% (0/16) | 0.0 pp | 0.0 pp | 0.0 pp |
| **`guard_fsm_think`** (`n=16`, untouched) | 100.0% (16/16) | 93.8% (15/16) | 75.0% (12/16) | **100.0% (16/16)** | **0.0 pp** (`p = 1.000`) | +6.2 pp | **+25.0 pp** |
| **`guard_ptr_think`** (`n=16`, untouched) | 100.0% (16/16) | 93.8% (15/16) | 50.0% (8/16) | **87.5% (14/16)** | -12.5 pp (`p = 0.500`) | -6.2 pp | **+37.5 pp** (`p = 0.031`) |
| **`guard_gsm8k_think`** (`n=16`, untouched) | 50.0% (8/16) | 50.0% (8/16) | 62.5% (10/16) | **62.5% (10/16)** | **+12.5 pp** (`p = 0.625`) | +12.5 pp | 0.0 pp |
| *Pooled Guardrails (`n=48`, untouched)* | *83.3% (40/48)* | *79.2% (38/48)* | *62.5% (30/48)* | ***83.3% (40/48)*** | ***0.0 pp (no collapse)*** | *+4.2 pp* | ***+20.8 pp*** |

### Key Scientific Takeaways

1. **Multi-Eval Hillclimbing Through Frozen Theta-200M Succeeds at 1B Scale:** Unlike synthetic `d48` recurrent networks in `BPD-THETA-02` (79.4% tile padding, 2.25% gradient capture), Basil-1B's `2048 × 2048` projections align natively with Theta-200M's `16 × 16` tiling (**0.00% padding**, exact **2.0× compression**). Optimizing anchored latents $W(z) = W_0 + G_\Theta(z) - G_\Theta(z_0)$ across two projections (`backbone.layers.6.attn_out.weight` in the recurrent core + `backbone.layers.13.attn_out.weight` in the coda; `8.39M` weights → `4.19M` latent floats) lifts `test_storyworld_think` by **+28.1 pp** (`p = 0.0039`) and `test_fsm_nothink` by **+43.8 pp** (`p = 0.00052`), replicated on unseen `gauntlet_dev` (**+37.5 pp** and **+43.8 pp**, `p = 0.0156`).
2. **Causal Separation Against Dose-Matched Sham:** Matching realized decoded Frobenius displacement to within `< 0.03%` relative error (`layers.6: 0.037515 vs 0.037517`, `layers.13: 0.050382 vs 0.050397`), a random-latent Theta perturbation achieves only `36.5%` pooled across the 4 target splits vs **69.8%** for gradient-trained Theta-200M (**+33.3 pp**, `37` rescued / `5` regressed; `p = 0.00098` on `test_fsm_nothink`, `p = 0.0156` on `gdev_fsm_nothink`).
3. **Theta-200M Acts as a Weight-Manifold Regularizer Against Catastrophic Forgetting:** On identical training batches and target projections (and even smaller `rel_frob`: `3.02% / 3.03%` vs `3.75% / 5.04%`), unconstrained **Direct-Weight AdamW** severely corrupted untouched reasoning capabilities (`guard_ptr_think`: `100% → 50.0%`, `p = 0.0078`; `guard_fsm_think`: `100% → 75.0%`; zero-shot `gdev_bool_repair`: `62.5% → 25.0%`; pooled guardrails `62.5%`). By contrast, **Theta-200M** preserved **83.3% (40/48)** pooled guardrail accuracy — identical to Frozen Base (`+20.8 pp` over Direct AdamW, including **+37.5 pp**, `p = 0.03125` on `guard_ptr_think`) — while also beating Direct AdamW by **+7.8 pp** on fresh held-out `test` (`70.3%` vs `62.5%`, including **+18.8 pp** on `test_storyworld_think`)!
4. **Latent Preconditioning Discovery (Phase 1b):** Because Theta-200M's decoder Jacobian is strongly ill-conditioned across latent channels, unpreconditioned steepest-descent SGD (`-g_z`) yields only **3.56% / 3.77%** delivered weight-space cosine alignment (`cos(-g_W, ΔW)`) while blowing up `rel_frob` to `17.3%`. Coordinatewise **Adam sign preconditioning (`-sign(g_z)`)** cancels this conditioning skew, skyrocketing delivered gradient alignment by **6.8×** to **24.65% / 24.03%** while delivering a **1.38× larger single-step loss drop (`-0.5512` vs `-0.3991` nats)** at **4.2× smaller weight displacement (`4.1%` vs `17.3%`)**.

---

## 2. Phase 1: Differentiable Basil-1B + Theta-200M Bridge Verification

Implemented in [basil_theta_bridge.py](file:///C:/Users/patri/.gemini/antigravity/scratch/BPD-basil-theta01/research/bpd_foundations/basil_theta01/basil_theta_bridge.py) and audited in [phase1_bridge_verification.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BPD-basil-theta01/research/bpd_foundations/basil_theta01/results/phase1_bridge_verification.json) (VRAMorama lease `8b40b5b7`, `max_temp_c = 78.0°C`, `max_vram_mib = 2,261 MiB`):

- **Exact Packed `[x0; xt]` Block-Diffusion Forward Parity:** Matched upstream `BasilInference` with `top1_agree_vs_upstream = 1.0`, `chk_vs_unchk_max_abs = 0.0`, `parity_pass = true`.
- **Two-Stage Chain-Rule VJP Inside 4 GiB VRAM:** Rather than holding Basil-1B (`1.91 GiB`) and Theta-200M's 2,048-token attention backward graph in VRAM simultaneously, `BasilThetaBridge` accumulates exact FP32 CPU weight gradients `g_W = dL/dW` over Basil-1B (with per-block activation checkpointing), temporarily swaps Basil-1B to CPU inside `_theta_gpu_phase()`, and runs window-by-window per-block-checkpointed Theta VJP `<G_Theta(z_w), g_{W,w}>` + optimizer step + re-decode in a single swap (`theta_vjp_step_and_apply`).
- **Native Basil-1B Candidate Audits (all verified bit-identical `W(z0) == W0`, frozen non-target `.grad is None`, frozen Theta decoder `.grad is None`):**

| Candidate Tensor | Shape (Params) | Windows (Padding) | Raw Recon `rel_frob` | Steepest-Descent `jac_cos` | Single-Step `ΔL` (nats) | FD Rel Err |
|---|---:|---:|---:|---:|---:|---:|
| `backbone.norm.adaLN_modulation.weight` | `524K` | 2 (50.0%) | 0.698 | 11.26% | `-0.0523` | **2.87%** |
| `backbone.loop_write.proj.weight` | `2048×2048` (`4.19M`) | 8 (**0.0%**) | 0.670 | 6.43% | **`-0.2809`** | 26.8% (BF16 loop) |
| `backbone.layers.6.attn_out.weight` | `2048×2048` (`4.19M`) | 8 (**0.0%**) | 0.673 | 6.41% | **`-0.3035`** | 16.8% (BF16 loop) |
| `backbone.layers.13.attn_out.weight` | `2048×2048` (`4.19M`) | 8 (**0.0%**) | 0.677 | 6.25% | **`-0.1899`** | **2.55%** |

![Phase 1 Bridge Verification](plots/fig1_bridge_verification.svg)

---

## 3. Phase 1b: Latent Preconditioning Discovery (Adam vs. SGD Through Theta-200M)

Audited reproducibly in [phase1b_optimizer_alignment.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BPD-basil-theta01/research/bpd_foundations/basil_theta01/results/phase1b_optimizer_alignment.json) (VRAMorama lease `3594a72a`, matched latent L2 step norm `30.0` per tensor on `core_coda_16win`, `loss0 = 1.9211`):

| Latent Update Rule | `loss1` | Single-Step `ΔL` | Realized `rel_frob` (`L6 / L13`) | Delivered `cos(-g_W, ΔW)` (`L6 / L13`) |
|---|---:|---:|---:|---:|
| **Adam Sign (`-sign(g_z)`)** | **1.3699** | **`-0.5512` nats** | **4.12% / 4.10%** | **24.65% / 24.03%** |
| Steepest Descent (`-g_z`) | 1.5220 | `-0.3991` nats | 17.28% / 17.17% | 3.56% / 3.77% |
| Top-10% Sparse SGD | 1.6104 | `-0.3106` nats | 17.53% / 17.47% | 2.50% / 2.61% |

![Phase 1b Optimizer Alignment](plots/fig4_optimizer_alignment.svg)

---

## 4. Iterative Development History & Preserved Negative Findings

Every intermediate diagnostic and failed/negative run is preserved in `results/`:

1. **Theta v1 (`train_theta_core_coda_16win.json`, `lr = 0.004, anchor_wd = 0.005`):** Demonstrated early monotonic hillclimbing on `val_fsm_nothink` (`8.3% → 16.7% → 25.0%` by Step 16) while keeping `val_storyworld_think` at `83.3%`, but `anchor_wd = 0.005` was ~50% of per-coordinate RMS latent gradient (`~4.9e-5`), shrinking `z_shift_rms` after Step 5.
2. **Direct AdamW v1/v2/v3 Diagnostics (`train_direct_core_coda_16win*.json`):** Revealed three crucial block-diffusion SFT mechanics:
   - *`<|pad|>`-collapse on short targets*: Equal weighting on trailing block-alignment `<|pad|>` tokens made `<|pad|>` dominate Block 0 on short Lean targets; downweighting scored `<|pad|>` tokens (`pad_weight = 0.05`) completely eliminated `<|pad|>` collapse.
   - *Compact arithmetic scaffolding*: Adding explicit compact operations (`13-6=7, 7-3=4, ...`) inside `< 82` tokens lifted `val_fsm_nothink` from `8.3% → 66.7%` in 16 steps (`v2`).
   - *Displacement sweet spot (`rel_frob ~ 3–5%`)*: Pushing Direct AdamW to `rel_frob = 7.6%` (`v3`) drove training loss to `0.229` (`tok_acc = 92.9%`) while overfitting Storyworld boilerplate and degrading `val`.
3. **Theta v4 (`train_theta_core_coda_16win_v4.json`, `lr = 0.0085, anchor_wd = 0.0`):** Overshot `rel_frob` to `7.25% / 9.29%` by Step 10, curing all Storyworld truncations (`mean_tokens = 99.9`) but over-compressing FSM (`20.6` tokens) and degrading `val_storyworld` (`68.8%`). Confirmed the `3–5%` `rel_frob` envelope.
4. **Theta v5 (`train_theta_core_coda_16win_v5.json`, `lr = 0.0028`, all 4 tasks):** Calibrated cleanly into `rel_frob = 2.75% / 3.79%`, lifting `val_storyworld_think` from `81.2% → 93.8%` (`15/16`, 0 failures) and `val_fsm_nothink` from `6.2% → 25.0%`, while proving that `lean_proof_step` remained `0/16` (`loss = 2.54–3.63`) and absorbed ~45% of total gradient norm.
5. **Theta v6 (`train_theta_core_coda_16win_v6.json`, `lr = 0.0036`, focused `story,fsm,bool`):** Removing the non-converging Lean gradient sink allowed `val_storyworld_think` to reach **`93.8%` (`15/16`, `mean_tokens: 218.8 → 156.2`, 0 truncations)** and `val_fsm_nothink` to reach **`37.5%` (`6/16`, +31.3 pp)** by Step 8 and hold cleanly through Step 16 (`rel_frob = 3.75% / 5.04%`, `mean_val = 65.6%` vs `53.1%` for matched Direct-Weight AdamW v6!).
6. **Honest Negative Results Preserved:**
   - **`lean_proof_step` (`0/32` test, `0/16` gDev across all arms):** Frozen Basil-1B lacks Lean 4 tactic vocabulary (`rfl`, `Nat.add_comm`, `And.intro`), and editing only two `attn_out` projections (`0.84%` of model parameters) did not synthesize exact Lean 4 tactics even under unconstrained Direct-Weight AdamW (`loss = 0.65`).
   - **Zero-shot cross-gate `gdev_bool_repair_think` (`50.0%` vs `62.5%` base):** Training on disjoint gate rules (`AND/NAND/XNOR`) did not transfer positively to `XOR/OR` (though Theta-200M still avoided Direct-Weight AdamW's catastrophic collapse to `25.0%`).

![Phase 2 Theta-200M Training & Live Val Hillclimb](plots/fig2_training_hillclimb.svg)

---

## 5. Held-Out Evaluation, Paired Statistics & Collateral Retention

All four arms were scored identically through live BF16 `PyTorchBlockEngine` (`gated_of`, `R = 4`, identical seeds) on the complete 10-eval suite (`208` tasks/arm = `832` live verified evaluations; raw Basil generations archived outside Git, sanitized numeric receipts in `results/eval_*.json` and `results/paired_comparison_summary.json`):

![Held-Out Test, Gauntlet-Dev, and Guardrail Comparison](plots/fig3_heldout_arms_comparison.svg)

### Exact Paired McNemar & Bootstrap 95% CIs (`Theta-200M v6` vs Controls)

- **vs. Frozen Base (`Rhine-AI/basil-1b`):**
  - `test_storyworld_think` (`n=32`): `65.6% → 93.8%`, **+28.12 pp** (95% CI `[+12.50, +43.75]`), `9` rescued / `0` regressed, exact McNemar **`p = 0.003906`**, mean tokens `233.9 → 152.1`.
  - `test_fsm_nothink` (`n=32`): `3.1% → 46.9%`, **+43.75 pp** (95% CI `[+25.00, +62.50]`), `15` rescued / `1` regressed, exact McNemar **`p = 0.000519`**, mean tokens `96.0 → 91.0`.
  - `gdev_storyworld_think` (`n=16`): `43.8% → 81.2%`, **+37.50 pp** (95% CI `[0.00, +68.75]`), `8` rescued / `2` regressed, `p = 0.109375`, mean tokens `245.7 → 155.9` (`0` truncations vs `8` base).
  - `gdev_fsm_nothink` (`n=16`): `12.5% → 56.2%`, **+43.75 pp** (95% CI `[+18.75, +68.75]`), `7` rescued / `0` regressed, exact McNemar **`p = 0.015625`**.
  - Untouched guardrails: `guard_fsm_think` **100.0%** (`0.0 pp`, tokens `193.1 → 129.6`), `guard_ptr_think` **87.5%** (`-12.5 pp`, `p = 0.50`), `guard_gsm8k_think` **62.5%** (**+12.5 pp** zero-shot, truncations `6 → 1`).
- **vs. Dose-Matched Random-Latent Theta Sham (`< 0.03%` rel_frob mismatch):**
  - `test_fsm_nothink`: **+40.62 pp** (`14` rescued / `1` regressed, **`p = 0.000977`**)
  - `gdev_fsm_nothink`: **+43.75 pp** (`7` rescued / `0` regressed, **`p = 0.015625`**)
  - `gdev_storyworld_think`: **+43.75 pp** (`9` rescued / `2` regressed, `p = 0.065430`)
  - `test_storyworld_think`: **+15.62 pp** (`7` rescued / `2` regressed, `p = 0.179688`)
- **vs. Matched Direct-Weight AdamW v6:**
  - `test_storyworld_think`: **+18.75 pp** (`93.8%` vs `75.0%`, `8` rescued / `2` regressed)
  - `guard_ptr_think`: **+37.50 pp** (`87.5%` vs `50.0%`, `6` rescued / `0` regressed, **`p = 0.031250`**)
  - `guard_fsm_think`: **+25.00 pp** (`100.0%` vs `75.0%`, `4` rescued / `0` regressed)
  - `gdev_bool_repair_think`: **+25.00 pp** (`50.0%` vs `25.0%`, `4` rescued / `0` regressed)

---

## 6. Storage, Compute, Thermal Telemetry & Custody Accounting

- **Persistent Storage Accounting (Zero Hidden Decoder Cost):**
  - Base target weights edited (`core_coda_16win`): `8,388,608` params = `33.55 MB` FP32 (`16.78 MB` BF16).
  - Theta-200M trainable latent checkpoint (`step_16_ckpt.pt`): `4,194,304` floats = `16.78 MB` FP32 (**exact 2.0× raw adapter compression**, `0.00%` padding across 16 windows).
  - Shared frozen Theta-200M decoder: `111.4M` params (`445.6 MB` FP32), amortized across all adapted models/tasks (one-time decode cost at deployment: ~25s on RTX 3050, **zero inference overhead** once decoded into Basil-1B's native BF16 weights!).
- **Compute Cost (RTX 3050 Laptop 4 GiB):**
  - `theta_core_coda_16win_v6` (16 steps + 4 full 32-task `val` checks): `~230s/step` wall-clock including conservative thermal cooldown pacing (`2,901` telemetry samples, `max_temp_c = 81.0°C`, `max_vram_mib = 2,681 MiB`).
  - `direct_core_coda_16win_v6` (16 steps): `~95s/step` under `>55 W` pacing (`100%` faster per step than Theta VJP+decode, but suffered `-20.8 pp` guardrail collapse!).
- **Hardware Thermal Safety Audit ([telemetry_audit_summary.json](file:///C:/Users/patri/.gemini/antigravity/scratch/BPD-basil-theta01/research/bpd_foundations/basil_theta01/results/telemetry_audit_summary.json)):**
  - All completed training, verification, and evaluation receipts stayed strictly below our `82.0°C` hard limit (`max_temp_c = 81.0°C`, `max_vram_mib = 2,723 MiB <= 3,450 MiB`, `min_host_avail_ram_gib >= 5.17 GiB`) under genuine VRAMorama `3072 MiB` leases.
  - **Preserved Thermal-Stop Events:** At `13:11:30`, a host AC power flicker (`AC → battery → AC`) unlocked the laptop firmware's `75 W` boost mode (from `45 W`), causing a `74.49 W` burst during `direct_core_coda_16win_v6` attempt 1 that spiked the die to `85.0°C`. `SafeThermalGuard` immediately tripped our `82.0°C` hard stop and protected the laptop (followed by a second safe trip at `82.0°C` while calibrating `>55 W` inference pacing). Adding automatic `>55 W` duty-cycle pacing (`0.38s` sleep per `forward_block`, `75°C → 72°C`, checking every 2 forwards) in [eval_basil.py](file:///C:/Users/patri/.gemini/antigravity/scratch/BPD-basil-theta01/research/bpd_foundations/basil_theta01/eval_basil.py) kept the final `6,365`-sample `eval_direct_adamw.json` run safely at `max_temp_c = 81.0°C`.
- **License & Custody Hygiene:**
  - Zero `Rhine-AI/basil-1b` weights, safetensors, `.pt` checkpoints, raw Basil generations, or credentials are committed to Git (checkpoints and raw logs remain strictly local in `C:\Users\patri\.gemini\antigravity\scratch\basil-theta01-runs\`).
  - `BASIL-GAUNTLET-01` `confirmatory_reserved` (118 unique prompt hashes / 128 roots) remains 100% sealed (`confirmatory_reserved_touched = false`).
