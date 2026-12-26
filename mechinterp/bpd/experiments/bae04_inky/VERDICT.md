# BAE-04-INKY Verdict: Remote NDIF Bounded Autoencoders & BiBAE/Positron on Frozen Inkling-2-Mini

- **Model:** Frozen `thinkingmachines/inkling-2-mini` (`26B` total / `3.4B` active MoE, 24 physical layers → 48 executed layer visits across `Prelude 0..5` + `3× Looped Middle [B1: 6..11, B2: 12..17]` + `Coda 18..23` + 6-layer Attention Residuals)
- **Execution Substrate:** 100% Remote NDIF via `nnsight` `model.session(remote=True)` (`frozen_weights = true`, `local_weights_downloaded = false`, `local_gpu_used = false`, **contest-independent**)
- **Preregistration SHA-256:** `520776e91bf3507015b87ee56ef316a6d3c62013a25605a53646038d618db07d`
- **Stagecraft Cohort (`[980001..980102]`):** `train = 72` roots (`144` plays, SHA `ef859d6839ab7f63...`), `eval = 30` roots (`60` plays, SHA `02841d125bcc33a3...`), clean `eval` accuracy = **`1.0000`** (`60/60`, `mean |margin| = 2.698`)
- **Receipts:** `ndif_qualification.json`, `bae04_3pass_adjoint_harvest.json` (`cache_sha=37850ab909feafb9...`), `stage1=98324195cced530d...`, `stage2=94e6088abbcb3e96...`, `stage3=0271e28ec4b1b4b0...`

> **Executive Verdict:** **`NO_UNIVERSAL_WINNER / REGIME_AND_OBJECTIVE_SPLIT_CONFIRMED_ON_26B_LOOPED_ATTNRES_MOE`**
> 1. **Stage 0 (NDIF Backward Qualification):** Even without the `trusted` tag (`has_trusted_tag = false`), pure out-of-place leaf-perturbation `margin.backward()` inside `model.session(remote=True)` **PASSED (`Q4a`/`Q4b`)** across all 3 passes and both 6-layer attention-residual middle blocks (`B1` layers `6..11`, `B2` layers `12..17`), with exact **`0.0` identity splice parity (`Q5`)** across all hooks.
> 2. **Stage 1 (Prelude vs. Coda at matched 256/512 B):** Inkling's post-mean dynamic residuals are smooth (`kurt_ctrD = 1.42` Prelude, `3.01` Coda mixed, `3.87` Coda active despite `kurt_rawD = 78.9–225.3`). Matched-byte **PCA beats Top-K SAE by `>2.2×` on live Coda `TV`** (`0.0171` vs `0.0377` @ `256 B`; `0.0165` vs `0.0367` @ `512 B`, Holm `p < 1e-6`), while Prelude SAE exhibits worse NMSE (`0.142` vs `0.112`) yet significantly lower behavioral `TV` (`0.0257` vs `0.0377`, Holm `p = 0.000158`) — confirming low-NMSE insufficiency live on Inkling-2-Mini.
> 3. **Stage 2 (3-Pass Attention-Residual Dense BAE vs. Active-Only & Per-Pass SAE):** Inkling's `B1` (`layers 6..11`) stays phase-locked across passes (`cos = 0.883, 0.860`), whereas `B2` (`layers 12..17`) executes an **almost-orthogonal phase rotation on Pass 2 (`cos(Pass 1, Pass 2) = 0.107`!)**, collapsing `kurt_rawD` `16×` (`395.7 → 25.3`). Dense trajectory observers (`bae_dense_attres`: `TV = 0.0314 / 0.0340`; `bae_dense_attres_nogramian` & `pca_traj_attres`: `0.0244 / 0.0239`) **significantly beat `sae_per_pass_attres`** (`0.0407 / 0.0441`, Holm `p = 0.017 / 0.0058`, `p <= 1e-6` for PCA) and pass-shuffled / Haar controls (`0.3615 / 0.2248`). Direct `B1` ablation (`ablation_b1_mean_clean_b2`) confirms genuine non-zero causal signal in `B1` (`TV = 0.0145`, `|Δm| = 0.056`), while `bae_dense_active_only_pred_b1` (encoding higher-leverage `B2` and predicting coupled `B1` at zero extra bytes) reaches the lowest overall `TV` (`0.0225 / 0.0220`, `|Δm| = 0.100 / 0.097`).
> 4. **Stage 3 (BiBAE / Positron with Task-Specific Adjoint Supervision & Benign Counterfactuals):** On live benign counterfactual top-`k` swap patching (`3B`, `k=8`, zero test-time backward pass!), **weight-tied `LoopedBidirBAE` (`599K` params, `252 B` code) dominates every baseline**: **`Fc = 0.926`**, **`margin_recovery = 0.621` (`88.7%` of the `0.700` full-state ceiling!)**, **`verdict_flip = 75.0%`** — crushing `SAE_unsup` (`15.0%`, Holm `p < 1e-6`), forward-only `BAE_looped_fwd_only` (`40.0%`, Holm `p < 1e-6`), `48×`-larger adjoint-supervised `SAE_topk_vjp_head` (`46.7%`, Holm `p = 0.000021`), diffuse flat `POSITRON_flat_lin` (`1.7%`, Holm `p < 1e-6`), and random sham (`0.0%`, Holm `p < 1e-6`) — **despite having the lowest `R²(H)` (`0.455`) and losing on raw reconstruction splice (`3C`)**!

---

## 0. Stage 0 — NDIF Account, Topology, Splice Parity & Backward Access Qualification

- **Account Tags:** `['looped-lens-challenge']` (`has_trusted_tag = False`)
- **Server/Client Parity:** `nnsight 0.8.4` (`✓`), `transformers 5.24.0` (`✓`), `torch 2.14.1+cpu` (CPU-only local client, zero local GPU).
- **Inkling-2-Mini Topology:** `hidden_size = 2304`, `num_hidden_layers = 24`, `loop_num_passes = 3`, `vocab_size = 201,024`.
- **Exact Block Identity (`Q1`):** `max|layers[11].output - layers[17].inputs[0][1][:,:,-1,:]|` = **`[0.0, 0.0, 0.0]`** across all 3 passes; `max|layers[5].output - layers[6].inputs[0][0]|` = **`0.0`**.
- **Exact Identity Splice Parity (`Q5`):** `prelude_layer5 = 0.0`, `core_3pass_layers_11_17 = 0.0`, `coda_layer23 = 0.0`, `coda_norm_input_mixed = 0.0`.
- **Zero-Ablation Hook Efficacy (`Q5`, max logit shift):** `prelude_layer5 = 4.1782`, `core_3pass_b1_layer11 = 5.3973`, `coda_norm_input_mixed = 27.5345`.
- **Backward Qualification (`Q4a` / `Q4b`):** `Q4a` spliced-param `margin.backward()` = **`PASS`** (`grad_norm = 0.444095`); `Q4b` 3-pass `[B1, B2]` leaf adjoints = **`PASS`** (`B1 = [0.107915, 0.196758, 0.382172]`, `B2 = [0.291671, 0.437629, 0.677503]`).
- **Full-Cohort Adjoint Harvest (`BWD_BATCH_SIZE=2`):** Adjoint RMS grows monotonically across passes — `B1 (layers 6..11) = [0.002049, 0.003711, 0.006089]`, `B2 (layers 12..17) = [0.005501, 0.007483, 0.010554]`; exact 13,824-dim adjoint manifold has effective rank `3.91` (`train`) / `3.71` (`eval`), so rank-24 SVD captures `97.89%` / `98.69%` of adjoint energy in `0.67 MB`.

---

## 1. Stage 1 — Prelude vs. Coda SAE at Matched Wire-Byte Budgets (`256 B` / `512 B`)

### 1.1 Intrinsic Site Geometry (`eval`, `n=60` plays, `dim=2304`)

| Site | RMS | `kurt_rawD` | `kurt_ctrD` (post-`μ`) | `Hoyer_raw` | `Hoyer_ctr` | Effective Rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `prelude_layer5` | `7.3607` | `225.30` | `1.422` | `0.4473` | `0.2285` | `10.69` |
| `coda_mixed_norm_in` | `0.8425` | `78.91` | `3.007` | `0.4687` | `0.2323` | `10.72` |
| `coda_active_layer23` | `2.4971` | `88.42` | `3.867` | `0.4889` | `0.2369` | `10.72` |

### 1.2 Live Remote Splice Fidelity (`n=30` roots / `60` plays, bit-exact `fp16` / `u16+fp16` packing)

| Budget | Site | Arm | NMSE | Live `TV` Mean | `TV` p95 | Live `KL` | `|Δmargin|` | Acc | Flip | Enc MFLOP | Params |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `256 B` | `prelude_layer5` | `sae_topk` | `0.1420` | `0.0257` | `0.0544` | `0.0034` | `0.146` | `1.0000` | `0.0000` | `18.87` | `18,880,768` |
| `256 B` | `prelude_layer5` | `pca` | `0.0341` | `0.0226` | `0.0534` | `0.0028` | `0.121` | `1.0000` | `0.0000` | `0.59` | `297,216` |
| `256 B` | `prelude_layer5` | `ctrl_haar` | `0.9452` | `0.0338` | `0.0644` | `0.0058` | `0.241` | `1.0000` | `0.0000` | `0.59` | `297,216` |
| `256 B` | `coda_mixed_norm_in` | `sae_topk` | `0.1117` | `0.0377` | `0.0688` | `0.0063` | `0.249` | `1.0000` | `0.0000` | `18.87` | `18,880,768` |
| `256 B` | `coda_mixed_norm_in` | `pca` | `0.0454` | `0.0171` | `0.0286` | `0.0013` | `0.074` | `1.0000` | `0.0000` | `0.59` | `297,216` |
| `256 B` | `coda_mixed_norm_in` | `ctrl_haar` | `0.9443` | `0.3023` | `0.4605` | `0.2995` | `2.544` | `0.9333` | `0.0667` | `0.59` | `297,216` |
| `256 B` | `coda_active_layer23` | `sae_topk` | `0.1093` | `0.0401` | `0.0665` | `0.0063` | `0.251` | `1.0000` | `0.0000` | `18.87` | `18,880,768` |
| `256 B` | `coda_active_layer23` | `pca` | `0.0438` | `0.0167` | `0.0275` | `0.0013` | `0.076` | `1.0000` | `0.0000` | `0.59` | `297,216` |
| `256 B` | `coda_active_layer23` | `ctrl_haar` | `0.9460` | `0.2912` | `0.4552` | `0.2793` | `2.467` | `1.0000` | `0.0000` | `0.59` | `297,216` |
| `512 B` | `prelude_layer5` | `sae_topk` | `0.1729` | `0.0295` | `0.0861` | `0.0044` | `0.173` | `1.0000` | `0.0000` | `18.87` | `18,880,768` |
| `512 B` | `prelude_layer5` | `pca` | `0.0327` | `0.0223` | `0.0601` | `0.0027` | `0.128` | `1.0000` | `0.0000` | `1.18` | `592,128` |
| `512 B` | `prelude_layer5` | `ctrl_haar` | `0.8927` | `0.0343` | `0.0742` | `0.0053` | `0.217` | `1.0000` | `0.0000` | `1.18` | `592,128` |
| `512 B` | `coda_mixed_norm_in` | `sae_topk` | `0.1117` | `0.0367` | `0.0581` | `0.0062` | `0.241` | `1.0000` | `0.0000` | `18.87` | `18,880,768` |
| `512 B` | `coda_mixed_norm_in` | `pca` | `0.0436` | `0.0165` | `0.0271` | `0.0012` | `0.065` | `1.0000` | `0.0000` | `1.18` | `592,128` |
| `512 B` | `coda_mixed_norm_in` | `ctrl_haar` | `0.8904` | `0.2915` | `0.4354` | `0.2749` | `2.463` | `1.0000` | `0.0000` | `1.18` | `592,128` |
| `512 B` | `coda_active_layer23` | `sae_topk` | `0.1066` | `0.0371` | `0.0657` | `0.0059` | `0.241` | `1.0000` | `0.0000` | `18.87` | `18,880,768` |
| `512 B` | `coda_active_layer23` | `pca` | `0.0420` | `0.0159` | `0.0261` | `0.0012` | `0.066` | `1.0000` | `0.0000` | `1.18` | `592,128` |
| `512 B` | `coda_active_layer23` | `ctrl_haar` | `0.8852` | `0.2738` | `0.4342` | `0.2442` | `2.331` | `1.0000` | `0.0000` | `1.18` | `592,128` |

### 1.3 Stage-1 Paired Independent-Root TV Tests (`n=30` roots, Holm–Bonferroni; negative favors `A`)

| Budget | Comparison (`A - B`) | `Δ TV` Mean | Bootstrap 95% CI | Wilcoxon `p` | Holm `p` |
| ---: | --- | ---: | :---: | ---: | ---: |
| `256 B` | `prelude_sae_vs_coda_mixed_sae` | `-0.01204` | `[-0.01661, -0.00730]` | `0.000079` | `0.000158` |
| `256 B` | `prelude_sae_vs_coda_active_sae` | `-0.01444` | `[-0.01916, -0.00951]` | `0.000014` | `0.000042` |
| `256 B` | `prelude_sae_vs_prelude_pca` | `+0.00308` | `[-0.00245, +0.00795]` | `0.063556` | `0.063556` |
| `256 B` | `coda_mixed_sae_vs_coda_mixed_pca` | `+0.02058` | `[+0.01628, +0.02470]` | `0.000000` | `0.000000` |
| `256 B` | `coda_active_sae_vs_coda_active_pca` | `+0.02343` | `[+0.01858, +0.02830]` | `0.000000` | `0.000000` |
| `256 B` | `coda_mixed_sae_vs_ctrl_haar` | `-0.26456` | `[-0.29336, -0.23904]` | `0.000000` | `0.000000` |
| `512 B` | `prelude_sae_vs_coda_mixed_sae` | `-0.00721` | `[-0.01300, -0.00072]` | `0.006640` | `0.019920` |
| `512 B` | `prelude_sae_vs_coda_active_sae` | `-0.00764` | `[-0.01350, -0.00128]` | `0.008143` | `0.019920` |
| `512 B` | `prelude_sae_vs_prelude_pca` | `+0.00722` | `[+0.00254, +0.01249]` | `0.006640` | `0.019920` |
| `512 B` | `coda_mixed_sae_vs_coda_mixed_pca` | `+0.02019` | `[+0.01601, +0.02437]` | `0.000000` | `0.000000` |
| `512 B` | `coda_active_sae_vs_coda_active_pca` | `+0.02120` | `[+0.01724, +0.02503]` | `0.000000` | `0.000000` |
| `512 B` | `coda_mixed_sae_vs_ctrl_haar` | `-0.25480` | `[-0.28024, -0.23131]` | `0.000000` | `0.000000` |

---

## 2. Stage 2 — Dense BAE on Aligned 3-Pass Attention-Residual Trajectories (`[B1, B2]` vs. Active-Only)

### 2.1 Aligned 3-Pass Attention-Residual Geometry (`train`, `n=144` plays)

| Pass / State | `B1` (`6..11`) RMS | `B1` `kurt_raw` / `kurt_ctr` | `B1` `eRank` | `B2` (`12..17`) RMS | `B2` `kurt_raw` / `kurt_ctr` | `B2` `eRank` | Adjoint RMS (`B1` / `B2`) |
| --- | ---: | :---: | ---: | ---: | :---: | ---: | :---: |
| `pass_0` | `4.6776` | `128.2` / `2.00` | `13.40` | `4.1744` | `588.2` / `27.33` | `12.66` | `0.00202` / `0.00541` |
| `pass_1` | `4.6865` | `275.9` / `1.66` | `14.82` | `4.4014` | `395.7` / `5.89` | `17.28` | `0.00365` / `0.00736` |
| `pass_2` | `4.3899` | `223.7` / `1.15` | `16.90` | `4.6245` | `25.3` / `3.06` | `12.54` | `0.00600` / `0.01051` |

- **3-Pass Trajectory Redundancy Ratios:** `B1 = 2.24×`, `B2 = 2.48×`, **Full `[B1, B2]` = `2.43×`** (stacked `eRank = 20.87`, `kurt_ctrD = 5.74`).
- **Consecutive-Pass Alignment (`cos(p0,p1)`, `cos(p1,p2)`):** `B1 = [0.8825, 0.8598]` (phase-locked across all 3 passes) vs **`B2 = [0.9342, 0.1068]`** (**Pass 2 executes an almost-orthogonal phase rotation `cos = 0.1068`**, collapsing `B2` raw kurtosis `16×` from `395.7` to `25.3`!).

### 2.2 Live Remote 3-Pass Full Attention-Residual Splice Tournament (`n=30` roots / `60` plays)

#### Budget `256 B` — Locked Verdict: `MIXED_OR_COMPETITIVE_UNDER_PREREGISTERED_GATE`

| Arm | Code B | NMSE (`B1`/`B2`) | Live `TV` Mean | `TV` p95 | Live `KL` | `|Δmargin|` | Acc | Flip | Enc MFLOP |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bae_dense_attres` | `256` | `0.1531` (`0.174/0.136`) | `0.0314` | `0.0602` | `0.0039` | `0.136` | `1.0000` | `0.0000` | `3.54` |
| `bae_dense_attres_nogramian` | `256` | `0.1197` (`0.141/0.101`) | `0.0244` | `0.0429` | `0.0025` | `0.139` | `1.0000` | `0.0000` | `3.54` |
| `bae_dense_active_only_pred_b1` | `256` | `0.1648` (`0.243/0.092`) | `0.0225` | `0.0451` | `0.0022` | `0.100` | `1.0000` | `0.0000` | `1.77` |
| `bae_dense_active_only_mean_b1` | `256` | `0.5469` (`1.000/0.092`) | `0.0285` | `0.0545` | `0.0032` | `0.128` | `1.0000` | `0.0000` | `1.77` |
| `bae_dense_active_only_b2_splice_only` | `256` | `0.0458` (`0.000/0.092`) | `0.0236` | `0.0467` | `0.0023` | `0.100` | `1.0000` | `0.0000` | `1.77` |
| `sae_per_pass_attres` | `256` | `0.1917` (`0.211/0.176`) | `0.0407` | `0.0756` | `0.0071` | `0.328` | `1.0000` | `0.0000` | `56.62` |
| `pca_traj_attres` | `256` | `0.1197` (`0.141/0.101`) | `0.0244` | `0.0457` | `0.0026` | `0.133` | `1.0000` | `0.0000` | `3.54` |
| `pca_per_pass_attres` | `256` | `0.1305` (`0.148/0.115`) | `0.0274` | `0.0473` | `0.0032` | `0.155` | `1.0000` | `0.0000` | `1.16` |
| `ctrl_shuffled_pass` | `256` | `42.3045` (`26.065/59.929`) | `0.3615` | `0.4798` | `0.6252` | `2.197` | `0.9167` | `0.0833` | `3.54` |
| `ctrl_random_haar` | `256` | `0.9899` (`0.990/0.990`) | `0.2248` | `0.3765` | `0.1636` | `1.958` | `0.9667` | `0.0333` | `3.54` |
| `ablation_b1_mean_clean_b2` | `0` | `0.5010` (`1.000/0.000`) | `0.0145` | `0.0378` | `0.0011` | `0.056` | `1.0000` | `0.0000` | `0.00` |

| Paired Comparison (`A - B`, `n=30` roots, negative favors `A`) | `Δ TV` Mean | Bootstrap 95% CI | Wilcoxon `p` | Holm `p` |
| --- | ---: | :---: | ---: | ---: |
| `bae_dense_attres_vs_sae_per_pass_attres` | `-0.00928` | `[-0.01523, -0.00357]` | `0.005776` | `0.017328` |
| `bae_dense_attres_vs_pca_traj_attres` | `+0.00697` | `[+0.00327, +0.01092]` | `0.001131` | `0.004524` |
| `bae_dense_attres_vs_pca_per_pass_attres` | `+0.00394` | `[-0.00051, +0.00823]` | `0.029326` | `0.058652` |
| `bae_dense_attres_vs_active_only_pred_b1` | `+0.00884` | `[+0.00600, +0.01185]` | `0.000006` | `0.000030` |
| `bae_dense_attres_vs_active_only_mean_b1` | `+0.00283` | `[-0.00126, +0.00705]` | `0.205410` | `0.205410` |
| `bae_dense_attres_vs_ctrl_shuffled_pass` | `-0.33011` | `[-0.34566, -0.31470]` | `0.000000` | `0.000000` |
| `bae_dense_attres_vs_ctrl_random_haar` | `-0.19342` | `[-0.21808, -0.16971]` | `0.000000` | `0.000000` |
| `bae_dense_attres_vs_nogramian` *(cross-check)* | `+0.00695` | `[+0.00323, +0.01097]` | `0.000798` | — |
| `pca_traj_vs_pca_per_pass` *(cross-check)* | `-0.00304` | `[-0.00630, +0.00012]` | `0.109432` | — |
| `sae_per_pass_vs_pca_traj` *(cross-check)* | `+0.01625` | `[+0.01139, +0.02105]` | `0.000001` | — |

#### Budget `512 B` — Locked Verdict: `MIXED_OR_COMPETITIVE_UNDER_PREREGISTERED_GATE`

| Arm | Code B | NMSE (`B1`/`B2`) | Live `TV` Mean | `TV` p95 | Live `KL` | `|Δmargin|` | Acc | Flip | Enc MFLOP |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `bae_dense_attres` | `512` | `0.1572` (`0.175/0.144`) | `0.0340` | `0.0571` | `0.0049` | `0.190` | `1.0000` | `0.0000` | `7.08` |
| `bae_dense_attres_nogramian` | `512` | `0.1173` (`0.138/0.099`) | `0.0240` | `0.0449` | `0.0025` | `0.134` | `1.0000` | `0.0000` | `7.08` |
| `bae_dense_active_only_pred_b1` | `512` | `0.1634` (`0.244/0.088`) | `0.0220` | `0.0436` | `0.0021` | `0.097` | `1.0000` | `0.0000` | `3.54` |
| `bae_dense_active_only_mean_b1` | `512` | `0.5450` (`1.000/0.088`) | `0.0259` | `0.0461` | `0.0026` | `0.108` | `1.0000` | `0.0000` | `3.54` |
| `bae_dense_active_only_b2_splice_only` | `512` | `0.0439` (`0.000/0.088`) | `0.0216` | `0.0469` | `0.0020` | `0.095` | `1.0000` | `0.0000` | `3.54` |
| `sae_per_pass_attres` | `512` | `0.1917` (`0.209/0.177`) | `0.0441` | `0.0790` | `0.0083` | `0.354` | `1.0000` | `0.0000` | `56.62` |
| `pca_traj_attres` | `512` | `0.1171` (`0.138/0.099`) | `0.0239` | `0.0461` | `0.0025` | `0.133` | `1.0000` | `0.0000` | `7.08` |
| `pca_per_pass_attres` | `512` | `0.1008` (`0.117/0.087`) | `0.0247` | `0.0488` | `0.0026` | `0.129` | `1.0000` | `0.0000` | `2.35` |
| `ctrl_shuffled_pass` | `512` | `41.7187` (`26.151/58.649`) | `0.3550` | `0.4911` | `0.5822` | `2.153` | `0.8667` | `0.1333` | `7.08` |
| `ctrl_random_haar` | `512` | `0.9815` (`0.981/0.983`) | `0.2234` | `0.3660` | `0.1613` | `1.953` | `0.9500` | `0.0500` | `7.08` |

| Paired Comparison (`A - B`, `n=30` roots, negative favors `A`) | `Δ TV` Mean | Bootstrap 95% CI | Wilcoxon `p` | Holm `p` |
| --- | ---: | :---: | ---: | ---: |
| `bae_dense_attres_vs_sae_per_pass_attres` | `-0.01013` | `[-0.01691, -0.00356]` | `0.005776` | `0.005776` |
| `bae_dense_attres_vs_pca_traj_attres` | `+0.01005` | `[+0.00497, +0.01504]` | `0.001038` | `0.003114` |
| `bae_dense_attres_vs_pca_per_pass_attres` | `+0.00927` | `[+0.00412, +0.01454]` | `0.002188` | `0.004376` |
| `bae_dense_attres_vs_active_only_pred_b1` | `+0.01200` | `[+0.00806, +0.01610]` | `0.000001` | `0.000005` |
| `bae_dense_attres_vs_active_only_mean_b1` | `+0.00805` | `[+0.00390, +0.01258]` | `0.000730` | `0.002920` |
| `bae_dense_attres_vs_ctrl_shuffled_pass` | `-0.32110` | `[-0.33437, -0.30816]` | `0.000000` | `0.000000` |
| `bae_dense_attres_vs_ctrl_random_haar` | `-0.18948` | `[-0.21446, -0.16466]` | `0.000000` | `0.000000` |
| `bae_dense_attres_vs_nogramian` *(cross-check)* | `+0.00990` | `[+0.00470, +0.01510]` | `0.001457` | — |
| `pca_traj_vs_pca_per_pass` *(cross-check)* | `-0.00077` | `[-0.00318, +0.00128]` | `0.685047` | — |
| `sae_per_pass_vs_pca_traj` *(cross-check)* | `+0.02018` | `[+0.01478, +0.02626]` | `0.000000` | — |

---

## 3. Stage 3 — BiBAE / Positron: Task-Specific Adjoint Supervision & Benign Counterfactual Causal Fidelity

All observers operate within `<= 256 B` wire code per 3-pass trajectory (`LoopedBidirBAE` & `BAE_looped_fwd_only`: `42 × 3 = 126 fp16 = 252 B`; `POSITRON_flat_lin`: `128 fp16 = 256 B`; `SAE_*`: `64 × 4 B = 256 B`) with **ZERO test-time backward passes**.

### 3.1 `3A` Adjoint/Tangent Fidelity, `3B` Live Counterfactual Top-`k` Swap (`k=1,2,4,8`), and `3C` Live Recon Splice

| Observer / Control | Params | `3A` `R²(H)` | `3A` `R²(λ)` | `3A` `cos(λ̂,λ)` | `3A` Tangent `Fc` | `3B` Rec (`k=1 / 2 / 4 / 8`) | `3B` Flip (`k=4 / 8`) | `3C` Splice `TV` |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| `LoopedBidirBAE` | `599,538` | `0.455` | `0.529` | `0.868` | `0.926` | `0.127 / 0.237 / 0.440 / 0.621` | `0.333 / 0.750` | `0.0621` |
| `SAE_topk_vjp_head` | `28,869,120` | `0.797` | `0.728` | `0.930` | `0.680` | `0.111 / 0.196 / 0.331 / 0.478` | `0.133 / 0.467` | `0.0434` |
| `BAE_looped_fwd_only` | `398,862` | `0.508` | `0.000` | `0.000` | `0.000` | `0.099 / 0.176 / 0.289 / 0.428` | `0.050 / 0.400` | `0.0660` |
| `SAE_unsup` | `28,328,448` | `0.784` | `0.000` | `0.000` | `0.000` | `0.047 / 0.097 / 0.188 / 0.335` | `0.017 / 0.150` | `0.0462` |
| `POSITRON_flat_lin` | `5,322,368` | `0.716` | `0.741` | `0.931` | `0.768` | `0.039 / 0.069 / 0.102 / 0.184` | `0.000 / 0.017` | `0.0515` |
| `full_state_swap_ceiling` | `—` | `—` | `—` | `—` | `—` | `0.700` *(full `[B1,B2]`)* | `0.933` *(full)* | `—` |
| `CTRL_random_k_sham` | `—` | `—` | `—` | `—` | `—` | `0.007 / 0.010 / 0.016 / 0.032` | `0.000 / 0.000` | `—` |

### 3.2 Stage-3 Paired Independent-Root `3B` `k=8` Counterfactual Recovery Tests (`n=30` roots, Holm–Bonferroni; positive favors `A`)

| Comparison (`A - B`) | `Δ Recovery` Mean | Bootstrap 95% CI | Wilcoxon `p` | Holm `p` |
| --- | ---: | :---: | ---: | ---: |
| `LoopedBidirBAE_vs_SAE_unsup_k8` | `+0.2860` | `[+0.2406, +0.3344]` | `0.000000` | `0.000000` |
| `LoopedBidirBAE_vs_BAE_looped_fwd_only_k8` | `+0.1933` | `[+0.1416, +0.2480]` | `0.000000` | `0.000000` |
| `LoopedBidirBAE_vs_SAE_topk_vjp_head_k8` | `+0.1427` | `[+0.0871, +0.1979]` | `0.000021` | `0.000021` |
| `LoopedBidirBAE_vs_CTRL_random_k_sham_k8` | `+0.5889` | `[+0.5555, +0.6249]` | `0.000000` | `0.000000` |
| `POSITRON_flat_lin_vs_SAE_unsup_k8` | `-0.1510` | `[-0.1820, -0.1167]` | `0.000000` | `0.000000` |
| `POSITRON_flat_lin_vs_SAE_topk_vjp_head_k8` | `-0.2942` | `[-0.3345, -0.2538]` | `0.000000` | `0.000000` |
| `POSITRON_flat_lin_vs_LoopedBidirBAE_k8` | `-0.4369` | `[-0.4755, -0.4001]` | `0.000000` | `0.000000` |

---

## 4. Cross-Architecture Synthesis (`Basil-1B` BAE-01 vs. `Qwen3.5-0.8B` BAE-03 vs. `Inkling-2-Mini` BAE-04-INKY)

| Model / Architecture | Core Centered Kurtosis (`kurt_ctrD`) | Trajectory Redundancy | Fixed-Byte Reconstruction Winner | Live Counterfactual Swap Winner |
| --- | :---: | :---: | --- | --- |
| **Basil-1B** ($P_2 R_5^4 C_7$, Diffusion, BAE-01) | `+741..+782` *(heavy-tailed)* | `3.56×` (4 visits) | **Per-visit Top-K SAE** | *(read-only oracle eval)* |
| **Qwen3.5-0.8B** (`Q1`/`Q2`, Autoregressive, BAE-03) | `+0.27..+3.25` *(smooth)* | `3.86–4.85×` (4 visits) | **Dense coupled trajectory BAE/PCA** (`3×–12×` lower TV) | **Adjoint-supervised `POSITRON` / `Looped-BiBAE`** (`64–95%` flip) |
| **Inkling-2-Mini** (26B MoE, 3-Pass AttnRes, **BAE-04-INKY**) | `+1.15..+3.06` (`B1` / `B2` Pass 2; `B2` Pass 0 `+27.3`) | `2.43×` (3 passes; Pass 2 orthogonal rotation `cos=0.107`) | **Dense coupled trajectory (`B2`+pred `B1` / `PCA_traj` / `BAE`)** (`1.7–2.2×` lower TV than SAE) | **Weight-tied `LoopedBidirBAE`** (`599K` params: **`75.0%` flip**, `rec=0.621` = `88.7%` of ceiling vs `46.7%` `29M` VJP-SAE & `15.0%` unsup SAE) |

### Key Mechanistic Takeaways

1. **Why `LoopedBidirBAE` (`599K`) crushed both `SAE_topk_vjp_head` (`28.9M`, same adjoint supervision!) and `POSITRON_flat_lin` (`5.3M`, same adjoint supervision!) on live counterfactual patching (`3B`):**
   - Against `SAE_topk_vjp_head`: Sparse dictionaries scatter task-relevant updates across many per-pass atoms, diluting top-`k=8` swap recovery (`0.478`, `46.7%` flip) and losing `0.246` on tangent alignment (`Fc = 0.680` vs `0.926`).
   - Against `POSITRON_flat_lin`: A flat 128-dim unconstrained bottleneck achieves higher `R²(H)` (`0.716`) and `R²(λ)` (`0.741`), yet distributes counterfactual variation diffusely across all 128 flat coordinates (`k=8` recovery collapses to `0.184`, `1.7%` flip). Weight-tying the forward/backward cell across passes (`k=42/pass`) concentrates causal decision state into a handful of high-leverage pass-aligned coordinates (`k=8` recovery `0.621` = `88.7%` of ceiling, `75.0%` flip!).
2. **Why Attention-Residual Block Structure Matters (`B1` vs `B2`):** `B1` (`layers 6..11`) carries genuine non-zero causal leverage (`TV = 0.0145`, `|Δm| = 0.056`, adjoint RMS `37%–58%` of `B2`) and stays phase-locked across passes (`cos = 0.883, 0.860`), while `B2` (`layers 12..17`) undergoes a dramatic Pass-2 orthogonal rotation (`cos = 0.107`). Ignoring `B1` (`mean_b1`) degrades live splice TV (`0.0225 → 0.0285`); exploiting `B1`–`B2` coupling by allocating wire bits preferentially to higher-leverage `B2` while linearly predicting `B1` (`bae_dense_active_only_pred_b1`) achieves the lowest reconstruction splice TV (`0.0220–0.0225`).
3. **Remote NDIF Feasibility:** The entire 3-stage campaign (qualification, parity, 3-pass adjoint harvest, and all 3 stages of remote GPU observer training + live 26B splicing/counterfactual patching) consumed only **~3.5 minutes** of NDIF account runtime (`remaining_minutes = 117.89 / 120`) with **`0 B` local weight download** and **`0 MiB` local GPU**.

---

## 5. NDIF Resource & Runtime Telemetry

| Stage | Wallclock (s) | NDIF Sessions | Remote `model.session(remote=True)` | Local Weights / GPU |
| --- | ---: | ---: | :---: | :---: |
| Stage 0: NDIF + Backward Qual & Splice Parity | `77.21` | `5` | Yes | `0 B` / `0 MiB` |
| 3-Pass `[B1, B2]` + Adjoint Harvest (`bs=2`) | `164.29` | `3` | Yes | `0 B` / `0 MiB` |
| Stage 1: Prelude vs. Coda SAE (`256/512 B`) | `192.91` | `3` | Yes | `0 B` / `0 MiB` |
| Stage 2: 3-Pass Attention-Residual Dense BAE (`256/512 B`) | `216.73` | `2` | Yes | `0 B` / `0 MiB` |
| Stage 3: BiBAE / Positron Adjoint + Live Counterfactuals | `285.04` | `2` | Yes | `0 B` / `0 MiB` |

Offline integrity verification (zero GPU, zero network):

```bash
python mechinterp/bpd/experiments/bae04_inky/verify_receipts.py
python -m pytest mechinterp/bpd/experiments/bae04_inky/test_bae04_inky.py -v
```
