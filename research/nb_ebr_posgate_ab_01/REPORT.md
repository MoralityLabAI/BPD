# `NB-EBR-POSGATE-AB-01` — Positive-Gate A/B Evaluation on Frozen BF16 `Nanbeige/Nanbeige4.3-3B`

**Overall Verdict:** **`POS_SCALAR_WIN_CONFIRMED / POS_DIAG_INSUFFICIENT / DARK_FIBER_SADDLE_CURVATURE_DISCOVERED`**

- **Hypothesis Tested (Direct Empirical Follow-Up to BPD #468):** BPD #468 (`NB-EBR-GLN-TRANSIENT-01`) discovered that trained Riemannian EBR grafts (`NB-EBR-GRAFT-01`) suffered `2.11×–2.68×` higher Henrici non-normality, `3.04×–4.80×` higher $\Psi_8$, `0%` contractivity, and `100%` outer Lyapunov energy rebound *solely* because their unconstrained per-channel gate `tanh(gamma_vec)` learned `~50%` negative channels — and predicted via frozen-weight counterfactual (`Stage 3`) that enforcing a strictly positive isotropic scalar gate would restore contractivity, near-normality, and monotone outer energy descent.
- **Strict 1-Factor BF16 A/B Protocol:** Trained **6 new positive-gate arms** (`3` treatments × `2` regimes: `all_regimes` and zero-shot OOD `ood_n1n3_to_n4`) on **real frozen unquantized BF16 `Nanbeige/Nanbeige4.3-3B`** (`4.17B` frozen params, `$0.00` cloud spend, local RTX 5080 strictly scheduled via `vramorama`) at **exact matched `NB-EBR-GRAFT-01` hyperparameters** (`seed = 42`, `epochs = 3`, `grad_accum = 8`, `d_energy = 384`, `num_steps = 3`, Riemannian Riesz factor `d = 3072`, `Muon + AdamW`, bias-corrected `EMA`), then executed the exact **`#468` CPU-only dynamical audit (`0.0 MiB` VRAM, `torch_cuda_initialized = false`)** across **all 12 active checkpoints** (`6` baseline signed/MLP controls + `6` positive-gate treatments) on all `400` real `nb43` `dev` plays (`100` independent roots, `2,000` paired bootstraps + Wilcoxon + Holm–Bonferroni).
- **Headline Outcome:**
  1. **B1 (`arm2b_ebr_lm_only__pos_scalar`, 1 scalar param — `3,071` fewer params!) is a clean Pareto breakthrough:**
     - **In-Distribution (`all_regimes`, `192` unseen plays):** **`100.00%`** accuracy (`96/96` rewrite pairs), **`dev` NLL = `0.0003`** (**`10×` lower than `arm1_mlp` `0.0030`**, **`61×` lower than signed `arm2b` `0.0184`**), `Canary-40 = 90.0% (36/40)` with **`mean KL = 0.00947`** (**`2.23×` lower than signed `arm2b`**, **`3.29×` lower than `arm1_mlp`**; **`max KL = 0.1359`**, **`3.22×–5.07×` lower**).
     - **Zero-Shot OOD (`ood_n1n3_to_n4`, `48` unseen `N4` prose plays):** **`95.83%`** (`46/48`, Author A `100.0%`, Author B `91.67%`, `0` regressions), **best zero-shot `N4` NLL of any arm (`0.1485` vs `arm1_mlp` `0.1727`, signed `arm2b` `0.2055`)**, **`26.6%` lower `cal`-Platt Brier** (`0.0590 → 0.0433`), **restores emergent unsupervised `raw_-E` OOD error AUROC from `0.2609` → `0.8913` (`+0.6304`, `cal`-Platt Brier `0.0401`)**, and cuts Retention Canary KL to **`0.00505`** (**`2.55×` lower than signed `arm2b`**, **`3.56×` lower than `arm1_mlp`**; **`max KL = 0.0601`**, **`4.77×–7.27×` lower**).
     - **Data-Manifold Stability & Outer Lyapunov Descent (`400` `nb43` `dev` plays, `pH = 0.0070`):** **`100.0%` (`400/400`) strict contractivity** ($\rho(J_{32}) = 0.9928 / 0.9947 < 1$ vs `0.0%` signed), **`8.1×–8.8×` lower relative Schur shear `rShD`** (`0.0892 / 0.0817` vs `0.7204 / 0.7219`; `8.4×–9.2×` below `arm1_mlp`), **Kreiss overshoot `< 1.0`** (`0.9932 / 0.9949`, ZERO transient amplification, beating `arm1_mlp` `1.0102 / 1.0066`), and **`0.0%` outer Lyapunov energy rebound** (`100.0%` strictly monotone descent, $\Delta E_8 = -1.096 / -0.827$, contracting steps $s_8/s_1 = 0.836 / 0.900$ vs `100.0%` rebound/climb for signed EBR).
  2. **B2 (`arm2b_ebr_lm_only__pos_diag`, `3,072` positive diagonal params) proves positivity alone is insufficient:** It eliminates `100%` of energy rebound (`0.0%`) and cuts `rShD` `2.3×–2.5×`, but `59.2%` of coordinates drift to `raw_gamma < 0` (`g_i ≈ 3e-6`), silencing half the residual channel space and degrading unseen accuracy (`97.40%` in-dist, `-2.60 pp`; `87.50%` OOD `N4`, `-8.33 pp`).
  3. **B1 on Auxiliary-Loss Arm (`arm2_interpass_ebr__pos_scalar`):** Lifts in-dist `99.48% → 100.00%` (`NLL 0.0315 → 0.0037`), lifts zero-shot OOD `N4` **`89.58% → 93.75%` (`+4.17 pp`, Author B `+8.33 pp`)**, halves Canary KL (`0.0243 → 0.0106`; `0.0127 → 0.0064`), and eliminates `100%` of outer energy rebound — while honestly confirming that `arm2`'s `0.70`-weight auxiliary loss remains inferior to pure LM-only `arm2b__pos_scalar` on `N4` accuracy (`93.75%` vs `95.83%`), Canary-40 accuracy (`87.5%` vs `90.0%`), and `raw_-E` error alignment (`0.370` vs `0.891`).
  4. **Honest New Dynamical Finding Caught Only by Real Training:** While `pos_scalar` cuts absolute `U32` Henrici $\Delta_F$ `20%–28%` vs signed EBR (`pH = 0.0070`), it remains `1.6×–2.0×` above `arm1_mlp` because trained `pos_scalar` learns a `2.1×–2.2×` larger gate (`0.100–0.134`) and `6×` larger contractive sensitivity $\|J_\Delta\|_F$. Simultaneously, ambient $\Psi_8$ jumps from `0.11–0.32` to `7.68–19.04` — **NOT** from orbit divergence (`true_drift8 = 7.15–7.76 < 8.0`, `s8/s1 = 0.836–0.997 < 1.0`, `100%` monotone energy drop) and **NOT** from non-normal shear (`W32 rShD = 0.067–0.098`, `ovC = 1.004–1.008`), but because trained `pos_scalar` places initial states $h_0$ on a **near-symmetric concave dark-fiber decision ridge** (`W32@h0 eig_re_max = 1.59–1.80`, relaxing to `1.12` at $h_8$) whose *linearized* extrapolation diverges (`lin_drift8 = 12.7–21.9×`) while the true nonlinear orbit contracts into its energy basin.

---

## 1. Exact Gate Parameterization & Experimental Contract

### 1.1 Smooth Strictly-Positive Gate (`smooth_positive_ramp`)

In `NB-EBR-GRAFT-01`, `MuonAdamWOptimizer` (`lr_adam = 1.5e-3`, cosine decay + 10% warmup over `180` / `135` steps) has a total maximum Adam parameter displacement of `0.1472` (`all_regimes`) and `0.1105` (`ood_n1n3_to_n4`), and trained signed gates settled at `gamma_rms = 0.047–0.061`. Any heavily shifted exponential gate (`sigmoid(s - 7)`) would starve under this step budget or risk dead-gate underflow below Adam's `1e-8` if pushed negative during early random-init steps.

We therefore use the exact cancellation-free **smooth hyperbolic positive ramp** with $\epsilon = 2 \times 10^{-4}$:
$$
p_\epsilon(\gamma) = \frac{\gamma + \sqrt{\gamma^2 + 4\epsilon^2}}{2} = \begin{cases} \frac{1}{2}\!\left(\gamma + \sqrt{\gamma^2 + 4\epsilon^2}\right), & \gamma \ge 0, \\[4pt] \frac{2\epsilon^2}{\sqrt{\gamma^2 + 4\epsilon^2} - \gamma}, & \gamma < 0, \end{cases}
\qquad g(\gamma) = \tanh\!\big(p_\epsilon(\gamma)\big) \in (0, 1).
$$

- **Strict positivity & boundedness:** $0 < g(\gamma) < 1$ for every $\gamma \in \mathbb{R}$ (`0.0%` negative channels guaranteed mathematically).
- **Strict monotonicity & smooth step-0 gradient:** $g'(\gamma) > 0$ everywhere, $g(0) = \tanh(2\times 10^{-4}) \approx 2\times 10^{-4}$ (verified on live BF16 `Nanbeige4.3-3B`: `rel_dh = 0.000097`, `max_logit_diff = 0.25` = 1 BF16 ULP, `pred_match_arm0 = True`), and $g'(0) = 0.5$.
- **Zero Adam budget theft & dead-gate immunity:** For $\gamma \ge 0.01$, $g(\gamma)$ matches $\tanh(\gamma)$ to $< 4 \times 10^{-6}$ with slope $\approx \operatorname{sech}^2(\gamma)$; even at $\gamma = -0.15$, $g'(-0.15) = 1.8 \times 10^{-6} \gg 10^{-8}$ (`180×` above Adam's `eps`).

| Arm Variant | Gate Parameterization | Gate Params | Total Trainable Params | Positivity ($D \succ 0$) | Isotropy ($D = cI$) |
|---|---|---:|---:|:---:|:---:|
| **Control A (`signed_diag`)** | $g_i = \tanh(\gamma_i) \in (-1, 1)$ (reused `NB-EBR-GRAFT-01`) | `3,072` | `2,511,109` | No (`~50%` neg) | No |
| **Treatment B1 (`pos_scalar`)** | $g = \tanh(p_\epsilon(\gamma)) \in (0, 1)$ broadcast to $d = 3072$ | **`1`** | **`2,508,038`** (`-3,071`) | **Yes (`100%` pos)** | **Yes** |
| **Treatment B2 (`pos_diag`)** | $g_i = \tanh(p_\epsilon(\gamma_i)) \in (0, 1)$ per channel | `3,072` | `2,511,109` | **Yes (`100%` pos)** | No |

### 1.2 Custody, Governance & Compute Accounting

| Governance Check | Verified Value |
|---|---|
| BF16 Training Compute | Local RTX 5080 Laptop GPU strictly via `vramorama` (`8,652–8,730 MiB` peak reserved, `$0.00` cloud spend) |
| Post-Training `#468` Dynamical Audit | Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch_cuda_initialized = false`, `0.0 MiB` VRAM, `644.74 s`) |
| Sealed Cohort Custody | `nb_ebr_pt_01_sealed_confirm_64` (`sha256: 8c04eb74...`) `accessed = false`; `blc17_sealed_72_overlap = 0`; `protected_sealed_reserves_reads = 0` (`13` `PROTECTED_SEALED_RESERVES_13` + `sealed_cohort_exclusions.json` + `nb43_full_confirm_confirm.npz` mechanically blocked) |
| Artifact & Path Hygiene | `.pt` weights stored outside Git with SHA-256 recorded in receipts; automated local-path scrubber verified `0` matches across all committed JSON/MD/PY/TXT files |

---

## 2. BF16 Task, Zero-Shot OOD, Calibration & Retention A/B Results

### 2.1 Stage 1 — In-Distribution Stagecraft (`all_regimes`: `480` Train / `96` Cal / `192` `dev_unseen`, `seed = 42`)

Sources: [`receipt_all_regimes_posgate_seed42.json`](receipts/receipt_all_regimes_posgate_seed42.json) vs. baseline [`receipt_all_regimes_riem_seed42.json`](../nb_ebr_graft_01/receipts/receipt_all_regimes_riem_seed42.json).

| Arm (`all_regimes`, BF16) | Gate Mode (`rms` / `% neg`) | `dev` Acc (`192`) | `Rew` Both-OK (`96`) | `dev` NLL | `cal`-Platt Brier | `shuffle_ctx` Acc (`NLL`) | Canary-40 Acc (`36/40`) | Canary Mean KL (`max`) | `cal` / `dev` `raw_-E` AUROC | `cal` `p_conv` AUROC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_frozen_base` | none (`0.000 / —`) | `72.40%` | `50.00%` | `0.7638` | `0.1979` | — | `90.0%` | `0.00000` (`0.000`) | `0.500 / 0.500` | `0.500` |
| `arm1_ordinary_interpass_mlp` | `signed_diag` (`0.0703 / 48.9%`) | **`100.00%`** | **`100.00%`** | `0.0030` | `0.0000` | `100.00%` (`0.0095`) | `90.0%` | `0.03119` (`0.688`) | — | — |
| `arm2b_ebr_lm_only` *(Control A)* | `signed_diag` (`0.0549 / 50.7%`) | **`100.00%`** | **`100.00%`** | `0.0184` | `0.0004` | `97.92%` (`0.0451`) | `90.0%` | `0.02116` (`0.437`) | `0.884 / —`* | `0.379` |
| **`arm2b_ebr_lm_only` *(B1)*** | **`pos_scalar` (`0.1217 / 0.0%`)** | **`100.00%`** | **`100.00%`** | **`0.0003`** | **`0.0000`** | **`100.00%` (`0.0064`)** | **`90.0%`** | **`0.00947` (`0.136`)** | `— / —`* | `—`* |
| `arm2b_ebr_lm_only` *(B2)* | `pos_diag` (`0.0488 / 0.0%`) | `97.40%` | `94.79%` | `0.0664` | `0.0138` | `95.83%` (`0.1205`) | `90.0%` | **`0.00944`** (`0.158`) | `0.718 / 0.696` | `0.335` |
| `arm2_interpass_ebr` *(Control A)* | `signed_diag` (`0.0611 / 51.6%`) | `99.48%` | `98.96%` | `0.0315` | `0.0033` | `97.92%` (`0.0595`) | `90.0%` | `0.02427` (`0.518`) | `0.011 / 0.021` | `0.990` |
| **`arm2_interpass_ebr` *(B1)*** | **`pos_scalar` (`0.1337 / 0.0%`)** | **`100.00%`** | **`100.00%`** | **`0.0037`** | **`0.0000`** | `98.96%` (`0.0265`) | **`90.0%`** | **`0.01063` (`0.210`)** | `0.011 / —`* | `0.990` |

*\*`—` indicates 100.0% accuracy (`0` errors on split), where binary error AUROC is undefined. Disabling the gate (`disable_gate=True`) reverts every arm identically to `72.40%` (`NLL = 0.7638`).*

### 2.2 Stage 2 — Zero-Shot Cross-Regime OOD Stress Test (`ood_n1n3_to_n4`: Train/Cal `N1–N3` ONLY → Test Unseen `N4` Prose, `seed = 42`)

Sources: [`receipt_ood_n1n3_to_n4_posgate_seed42.json`](receipts/receipt_ood_n1n3_to_n4_posgate_seed42.json) vs. baseline [`receipt_ood_n1n3_to_n4_riem_seed42.json`](../nb_ebr_graft_01/receipts/receipt_ood_n1n3_to_n4_riem_seed42.json).

| Arm (`Train N1–N3 ONLY` → `Test N4`) | Gate Mode (`rms` / `% neg`) | Zero-Shot `N4` Acc (`48`) | Author A / Author B (`24/24`) | `N4` Rew Both-OK (`24`) | `N4` NLL | `cal`-Platt `N4` Brier (`conf` / `raw_-E`) | `N4` AUROC (`conf` / `raw_-E` / `p_conv`) | Canary-40 Acc | Canary Mean KL (`max`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_frozen_base` | none (`0.000 / —`) | `85.42%` | `100.0% / 70.8%` | `70.83%` | `0.5815` | `0.1604` / — | `0.463` / — / — | `90.0%` | `0.00000` (`0.000`) |
| `arm1_ordinary_interpass_mlp` | `signed_diag` (`0.0621 / 49.3%`) | **`97.92%`** (`47/48`) | `100.0% /` **`95.8%`** | **`95.83%`** | `0.1727` | **`0.0168`** / — | **`1.000`** / — / — | `90.0%` | `0.01798` (`0.437`) |
| `arm2b_ebr_lm_only` *(Control A)* | `signed_diag` (`0.0470 / 49.7%`) | `95.83%` (`46/48`) | `100.0% / 91.7%` | `91.67%` | `0.2055` | `0.0590 / 0.0400` | `0.957 / 0.261 / 0.696` | `90.0%` | `0.01285` (`0.287`) |
| **`arm2b_ebr_lm_only` *(B1)*** | **`pos_scalar` (`0.0997 / 0.0%`)** | **`95.83%`** (`46/48`, `0` reg) | `100.0% / 91.7%` | `91.67%` | **`0.1485`** | **`0.0433 / 0.0401`** | `0.924 /` **`0.891`** `/ 0.348` | **`90.0%`** | **`0.00505` (`0.060`)** |
| `arm2b_ebr_lm_only` *(B2)* | `pos_diag` (`0.0401 / 0.0%`) | `87.50%` (`42/48`) | `100.0% / 75.0%` | `75.00%` | `0.2869` | `0.0971 / 0.1162` | `0.913 / 0.722 / 0.643` | `87.5%` | `0.01012` (`0.219`) |
| `arm2_interpass_ebr` *(Control A)* | `signed_diag` (`0.0514 / 50.2%`) | `89.58%` (`43/48`) | `100.0% / 79.2%` | `79.17%` | `0.2485` | `0.0597 / 0.0971` | `0.944 / 0.102 /` **`0.809`** | `87.5%` | `0.01268` (`0.287`) |
| **`arm2_interpass_ebr` *(B1)*** | **`pos_scalar` (`0.1064 / 0.0%`)** | **`93.75%`** (`45/48`, **`+4.17 pp`**) | `100.0% /` **`87.5%`** | **`87.50%`** | `0.2238` | `0.0878 / 0.0590` | `0.896 / 0.370 / 0.637` | `87.5%` | **`0.00637` (`0.082`)** |

**Key Task & Calibration Takeaways:**
- **`pos_scalar` unlocks simultaneous accuracy/NLL AND retention wins:** On `arm2b`, removing 3,071 signed gate parameters slashes in-dist NLL **`61×`** (`0.0184 → 0.0003`), beats even `arm1_mlp` on zero-shot `N4` NLL (`0.1485` vs `0.1727`), achieves **`0` regressions** on `N4`, cuts Canary-40 mean KL **`2.23×–2.55×`** vs signed `arm2b` (**`3.29×–3.56×`** vs `arm1_mlp`), and cuts Canary-40 **max KL `3.22×–7.27×`** (`0.0601` vs `0.4374` OOD)!
- **Emergent unsupervised energy error detection restored on `arm2b__pos_scalar`:** With zero auxiliary energy loss, `raw_-E` AUROC jumps from `0.2609` (inverted) to **`0.8913`** on zero-shot unseen `N4` prose (`0.8429` on `N1–N3` `cal`), yielding `cal`-Platt `raw_-E` Brier **`0.0401`** (beating `native_conf` `0.0433`).
- **Why `pos_diag` underperforms (`-2.60 pp` in-dist, `-8.33 pp` OOD):** In `pos_diag`, `59.15%` of the 3,072 channels drift to `raw_gamma < 0` and saturate near `3e-6`, silencing more than half of the coordinates and starving effective gate RMS (`0.0401` vs `0.0997` for `pos_scalar`).
- **Honest verdict on `arm2` auxiliary loss:** Fixing the signed gate recovers `+4.17 pp` OOD accuracy (`89.58% → 93.75%`) and halves KL drift (`0.0127 → 0.0064`), confirming part of `arm2`'s OOD deficit came from gate sign-flips — but the remaining `-2.08 pp` gap vs `arm2b__pos_scalar`, `87.5%` Canary-40 accuracy, and `cal` `raw_-E` inversion (`0.000–0.011`) stem directly from `arm2`'s `0.70`-weight online auxiliary losses starving negative energy examples once `train_acc > 95%`.

---

## 3. Exact `#468` CPU Dynamical Audit Across All 12 Active Checkpoints (`400` `nb43` `dev` Plays, `100` Roots)

Source: [`receipts/nb_ebr_posgate_ab_01_receipt.json`](receipts/nb_ebr_posgate_ab_01_receipt.json) (`CUDA_VISIBLE_DEVICES=""`, `0.0 MiB` VRAM, exact vectorized analytic JVPs verified `< 1e-12` vs `torch.func.jvp` in `float64`, `2,000` paired root bootstraps + Wilcoxon + Holm–Bonferroni).

### 3.1 Master 12-Checkpoint Dynamical Comparison Table (`k = 32` PCA, `W32` Dark-Fiber, `8`-Step Orbits & Outer Energy)

| Checkpoint (`Regime / Arm / Gate`) | `k=32` $\rho(J)$ | `Ctr` ($\rho < 1$) | `k=32` Henrici $\Delta_F$ (`\|J_\Delta\|_F`) | `k=32` `rShD` / `asymD` | `k=32` Overshoot `ovC` | `W32` Dark-Fiber $\rho$ / `rShD` / `ovC` | $\Psi_8^{\text{amb}}$ | True `drift_8` / `s8/s1` | Outer $\Delta E_8$ | Outer Mono / Rebound / Climb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all` / `arm1_mlp` / `signed_diag` | `1.0011` | `0.0%` | `0.00587` (`0.0077`) | `0.7476 / 0.6958` | `1.0102` | `1.007 / 0.715 / 1.033` | `0.071` | `8.020 / 1.013` | — | — |
| `all` / `arm2b` / `signed_diag` | `1.0038` | `0.0%` | `0.01461` (`0.0198`) | `0.7204 / 0.6610` | `1.0233` | `1.035 / 0.681 / 1.089` | `0.320` | `8.043 / 1.032` | `+0.0096` | `0% / 100% / 100%` |
| **`all` / `arm2b` / `pos_scalar`** | **`0.9928`** | **`100.0%`** | **`0.01170`** (`0.1300`) | **`0.0892 / 0.0694`** | **`0.9932`** | `1.802 /` **`0.071 / 1.008`** | `19.040` | **`7.280 / 0.836`** | **`-1.0958`** | **`100% / 0% / 0%`** |
| `all` / `arm2b` / `pos_diag` | `0.9986` | `88.7%` | `0.01106` (`0.0375`) | `0.2903 / 0.2384` | `1.0047` | `1.227 / 0.108 / 1.007` | `1.316` | `7.474 / 0.862` | `-0.3448` | **`100% / 0% / 0%`** |
| `all` / `arm2` / `signed_diag` | `1.0030` | `0.0%` | `0.01239` (`0.0163`) | `0.7439 / 0.6547` | `1.0245` | `1.020 / 0.737 / 1.084` | `0.215` | `8.070 / 1.034` | `+0.0192` | `0% / 100% / 100%` |
| **`all` / `arm2` / `pos_scalar`** | **`0.9949`** | **`100.0%`** | **`0.00944`** (`0.0955`) | **`0.0985 / 0.0730`** | **`0.9952`** | `1.780 /` **`0.098 / 1.004`** | `17.431` | **`7.153 / 0.870`** | **`-0.9573`** | **`100% / 0% / 0%`** |
| `ood` / `arm1_mlp` / `signed_diag` | `1.0008` | `0.0%` | `0.00420` (`0.0055`) | `0.7481 / 0.6962` | `1.0066` | `1.005 / 0.721 / 1.033` | `0.036` | `7.997 / 1.003` | — | — |
| `ood` / `arm2b` / `signed_diag` | `1.0027` | `0.0%` | `0.01125` (`0.0152`) | `0.7219 / 0.6514` | `1.0195` | `1.033 / 0.678 / 1.050` | `0.171` | `8.087 / 1.033` | `+0.0130` | `0% / 100% / 100%` |
| **`ood` / `arm2b` / `pos_scalar`** | **`0.9947`** | **`100.0%`** | **`0.00811`** (`0.0986`) | **`0.0817 / 0.0601`** | **`0.9949`** | `1.588 /` **`0.067 / 1.007`** | `7.685` | **`7.571 / 0.900`** | **`-0.8272`** | **`100% / 0% / 0%`** |
| `ood` / `arm2b` / `pos_diag` | `0.9992` | `94.8%` | `0.00876` (`0.0278`) | `0.3096 / 0.2512` | `1.0036` | `1.194 / 0.100 / 1.006` | `0.810` | `7.692 / 0.918` | `-0.2339` | **`100% / 0% / 0%`** |
| `ood` / `arm2` / `signed_diag` | `1.0022` | `0.0%` | `0.00981` (`0.0130`) | `0.7395 / 0.6517` | `1.0160` | `1.019 / 0.735 / 1.064` | `0.110` | `8.118 / 1.038` | `+0.0143` | `0% / 100% / 100%` |
| **`ood` / `arm2` / `pos_scalar`** | **`0.9986`** | `62.7%` | **`0.00703`** (`0.0613`) | **`0.1143 / 0.0837`** | **`0.9990`** | `1.680 /` **`0.085 / 1.005`** | `13.287` | **`7.761 / 0.997`** | **`-0.5391`** | **`100% / 0% / 0%`** |

### 3.2 Paired Root-Cluster Statistical Contrasts (`100` Roots, `2,000` Bootstraps, Holm–Bonferroni)

Every single contrast below achieves **`pH = 0.0070`** across all `100` independent `nb43` `dev` roots:

| Contrast (`k = 32` Primary) | `Δ Henrici` (`Ratio`, Verdict) | `Δ rShD` (`Ratio`, Verdict) | `Δ rho` (Verdict) | `Δ Overshoot ovC` (Verdict) | `Δ s8/s1` (Verdict) | `Δ Outer ΔE_8` (Verdict) |
|---|---|---|---|---|---|---|
| `all`: `arm2b pos_scalar` vs `signed_diag` | **`-0.00291` (`0.80×` LOWER_SIG)** | **`-0.631` (`0.124×` LOWER_SIG)** | **`-0.0110` (LOWER_SIG)** | **`-0.0301` (LOWER_SIG)** | **`-0.196` (LOWER_SIG)** | **`-1.105` (LOWER_SIG)** |
| `all`: `arm2b pos_scalar` vs `pos_diag` | `+0.00063` (`1.06×` HIGHER_SIG) | **`-0.201` (`0.307×` LOWER_SIG)** | **`-0.0057` (LOWER_SIG)** | **`-0.0115` (LOWER_SIG)** | **`-0.026` (LOWER_SIG)** | **`-0.751` (LOWER_SIG)** |
| `all`: `arm2b pos_scalar` vs `arm1_mlp` | `+0.00582` (`1.99×` HIGHER_SIG) | **`-0.658` (`0.119×` LOWER_SIG)** | **`-0.0082` (LOWER_SIG)** | **`-0.0170` (LOWER_SIG)** | **`-0.177` (LOWER_SIG)** | **`-1.096` (LOWER_SIG)** |
| `all`: `arm2 pos_scalar` vs `signed_diag` | **`-0.00295` (`0.76×` LOWER_SIG)** | **`-0.645` (`0.132×` LOWER_SIG)** | **`-0.0081` (LOWER_SIG)** | **`-0.0293` (LOWER_SIG)** | **`-0.164` (LOWER_SIG)** | **`-0.977` (LOWER_SIG)** |
| `ood`: `arm2b pos_scalar` vs `signed_diag` | **`-0.00314` (`0.72×` LOWER_SIG)** | **`-0.640` (`0.113×` LOWER_SIG)** | **`-0.0080` (LOWER_SIG)** | **`-0.0246` (LOWER_SIG)** | **`-0.133` (LOWER_SIG)** | **`-0.840` (LOWER_SIG)** |
| `ood`: `arm2b pos_scalar` vs `pos_diag` | **`-0.00064` (`0.93×` LOWER_SIG)** | **`-0.228` (`0.264×` LOWER_SIG)** | **`-0.0044` (LOWER_SIG)** | **`-0.0086` (LOWER_SIG)** | **`-0.018` (LOWER_SIG)** | **`-0.593` (LOWER_SIG)** |
| `ood`: `arm2b pos_scalar` vs `arm1_mlp` | `+0.00391` (`1.93×` HIGHER_SIG) | **`-0.666` (`0.109×` LOWER_SIG)** | **`-0.0060` (LOWER_SIG)** | **`-0.0117` (LOWER_SIG)** | **`-0.103` (LOWER_SIG)** | **`-0.827` (LOWER_SIG)** |
| `ood`: `arm2 pos_scalar` vs `signed_diag` | **`-0.00278` (`0.72×` LOWER_SIG)** | **`-0.625` (`0.154×` LOWER_SIG)** | **`-0.0037` (LOWER_SIG)** | **`-0.0170` (LOWER_SIG)** | **`-0.041` (LOWER_SIG)** | **`-0.553` (LOWER_SIG)** |

### 3.3 Mechanistic Explanation of the Two Real-Training Surprises

1. **Why absolute `U32` Henrici $\Delta_F$ fell `20%–28%` vs signed EBR (rather than falling below `arm1_mlp` as in `#468`'s frozen-weight Stage-3 counterfactual):**
   In `#468`'s Stage-3 counterfactual, `pos_scalar` was evaluated at the *frozen* signed checkpoint's small gate magnitude (`~0.047–0.055`, $\|J_\Delta\|_F \approx 0.015\text{–}0.020$). When actually *trained* end-to-end with `pos_scalar`, EBR no longer wastes energy fighting sign-flipped channels, so Adam grows the single positive scalar gate **`2.1×–2.2×` larger** (`0.0997–0.1337`), raising the contractive Jacobian perturbation norm $\|J_\Delta\|_F$ by **`~6×`** (`0.099–0.130` vs `0.015–0.020` signed, `17×–18×` larger than `arm1_mlp` `0.0055–0.0077`). Because `rShD` $= \|N\|_F / \|J_\Delta\|_F$ collapses **`8.1×–8.8×`** (`0.72 → 0.082–0.089`), raw $\Delta_F$ still drops `20%–28%` below signed EBR — and **crucially, Kreiss transient overshoot `ovC` drops strictly below `1.0` (`0.993–0.999`)**, strictly outperforming `arm1_mlp` (`1.007–1.010`).
2. **Why ambient $\Psi_8$ jumped to `7.68–19.04` on `pos_scalar` (Dark-Fiber Saddle-Ridge Bifurcation, NOT Non-Normal Divergence):**
   On a 40-play diagnostic slice of `nb43` `dev`, decomposing $\Psi_8 = \|F^8(h_0) - h_8^{\text{lin}}\|_2 / \|\Delta h_0\|_2$ into true nonlinear drift vs. linearized tangent extrapolation reveals:
   - `all/arm2b__signed_diag`: `true_drift8 = 8.044×`, `lin_drift8 = 8.051×` (`Ψ_8 = 0.323`), `W32@h0 eig_re = [0.959, 1.033]`, `W32@h8 rho = 1.025` (nearly linear outward drift with energy climb!).
   - **`all/arm2b__pos_scalar`:** **`true_drift8 = 7.287×` (STRICTLY CONTRACTING, `s8/s1 = 0.836`, `100%` monotone energy drop!)**, `lin_drift8 = 21.900×` (`Ψ_8 = 18.505`), **`W32@h0 eig_re = [1.016, 1.795]` (`max_im = 0.0022`, `rShD_W32 = 0.071`, `ovC_W32 = 1.008` — near-symmetric real unstable ridge!)**, relaxing to **`W32@h8 rho = 1.124`** as the nonlinear trajectory drops off the concave dark-fiber decision ridge into its convex energy well!
   - **`ood/arm2b__pos_scalar`:** **`true_drift8 = 7.576×` (`s8/s1 = 0.900`)**, `lin_drift8 = 12.727×` (`Ψ_8 = 7.491`), `W32@h0 eig_re = [1.019, 1.588]` (`max_im = 0.0017`, `rShD_W32 = 0.067`) → **`W32@h8 rho = 1.122`**.
   - **Implication for BPD #459:** Discrete $p$-curvature $\Psi_p$ measures *nonlinear departure from initial-point linearization*, which mixes two opposite phenomena: non-normal shear divergence vs. **symmetric saddle-to-well convergence**. Pairing $\Psi_p$ with `rShD`, `ovC`, `s8/s1`, and outer $\Delta E_8$ cleanly separates the two!

### 3.4 Harder–Narasimhan, `distAt` & Dark-Fiber Geometry (BPD #460)

- **`pos_scalar` retains predominantly dark-fiber transport (`92.2%–95.0%` of $\|\Delta h\|_2^2$ in $U_{64}^\perp$)** while placing `3×` more coherent energy into the `U64` data manifold (`5.0%–7.8%` vs `2.1%–2.4%` for signed EBR) and bending the 4-variant Stagecraft world subspace `distAt(X_quad, F(X_quad))` **`3.5×–3.8×` harder** (`0.0592` / `0.0332` vs `0.0158` / `0.0094`) — directly explaining both its `61×` lower Stagecraft NLL and its `2.2×–3.6×` lower general-domain Canary-40 KL drift.
- Readout-direction (`True - False`) 1D energy fraction stays `< 0.06%` (`direct |Δm_P1| ≤ 0.059`), confirming steering operates cleanly through Loop 1 rather than brute-force Pass-1 logit bias.

### 3.5 `nb43` `dev` Multivariate Failure Probes (`500` Train → `100` Dev Roots, `2,000` Bootstraps)

| Probe (`nb43` `dev`, `100` Roots) | `terminal_failure` AUROC (`Δ`, `pH`) | `terminal_failure` `1-Br` (`Δ`, `pH`) | `premature_convergence` AUROC (`Δ`, `pH`) | `premature_convergence` `1-Br` (`Δ`, `pH`) |
|---|---|---|---|---|
| `BASE_PCA_V2` (`17` feats) | `0.9064` (ref) | `0.8838` (ref) | `0.9068` (ref) | `0.8852` (ref) |
| `BASE + DYN` (`all / arm2b / signed_diag`) | `0.9142` (`+0.0079`, `1.00` NULL) | **`0.8893` (`+0.0055`, `0.0004` WIN)** | `0.9117` (`+0.0049`, `1.00` NULL) | **`0.8898` (`+0.0047`, `0.0041` WIN)** |
| `BASE + DYN` (`all / arm2b / pos_scalar`) | `0.9108` (`+0.0045`, `1.00` NULL) | `0.8864` (`+0.0025`, `0.272` NULL) | `0.9091` (`+0.0022`, `1.00` NULL) | `0.8880` (`+0.0028`, `0.198` NULL) |
| `BASE + DYN` (`all / arm2b / pos_diag`) | `0.9079` (`+0.0016`, `1.00` NULL) | `0.8849` (`+0.0011`, `0.521` NULL) | `0.9065` (`-0.0003`, `1.00` NULL) | `0.8864` (`+0.0013`, `0.293` NULL) |
| `BASE + DYN` (`ood / arm2b / signed_diag`) | `0.9160` (`+0.0096`, `0.99` NULL) | **`0.8915` (`+0.0077`, `0.0129` WIN)** | `0.9163` (`+0.0094`, `1.00` NULL) | **`0.8928` (`+0.0076`, `0.0178` WIN)** |
| `BASE + DYN` (`ood / arm2b / pos_scalar`) | `0.9126` (`+0.0062`, `1.00` NULL) | `0.8878` (`+0.0040`, `0.100` NULL) | `0.9098` (`+0.0030`, `1.00` NULL) | `0.8889` (`+0.0038`, `0.177` NULL) |
| `BASE + DYN` (`ood / arm2b / pos_diag`) | `0.9089` (`+0.0025`, `1.00` NULL) | **`0.8896` (`+0.0058`, `0.0140` WIN)** | `0.9086` (`+0.0018`, `1.00` NULL) | **`0.8914` (`+0.0062`, `0.0132` WIN)** |
| `BASE + DYN` (`ood / arm2 / pos_scalar`) | `0.9023` (`-0.0041`, `1.00` NULL) | `0.8844` (`+0.0006`, `1.00` NULL) | `0.8989` (`-0.0079`, `0.465` NULL) | `0.8858` (`+0.0007`, `1.00` NULL) |

*Candid note:* Direct paired contrasts of `BASE+DYN` `pos_scalar` vs `signed_diag` are `NULL` on AUROC across all 4 regime/arm pairs (`pH = 1.00`) and `NULL` on `1 - Brier` for `3/4` pairs (`all/arm2b` `terminal_failure` borderline `Δ(1-Br) = -0.0029, pH = 0.0496`). Positive-gate `arm2b` slightly reduces cross-corpus `nb43` probe calibration gain relative to signed `arm2b` while delivering decisive gains on actual Stagecraft BF16 NLL, zero-shot `N4` `raw_-E` error detection, Canary-40 KL retention, and Lyapunov/Schur dynamical stability.

---

## 4. Deliverables & Replay

- **Training & CPU Dynamical Audit Engine:** [`src/posgate_graft_ab.py`](src/posgate_graft_ab.py)
- **CPU Test Suite (`9/9` PASS):** [`tests/test_nb_ebr_posgate_ab_01.py`](tests/test_nb_ebr_posgate_ab_01.py)
- **Per-Regime BF16 Receipts:** [`receipts/receipt_all_regimes_posgate_seed42.json`](receipts/receipt_all_regimes_posgate_seed42.json) · [`receipts/receipt_ood_n1n3_to_n4_posgate_seed42.json`](receipts/receipt_ood_n1n3_to_n4_posgate_seed42.json)
- **Master 12-Checkpoint CPU Dynamical Audit Receipt:** [`receipts/nb_ebr_posgate_ab_01_receipt.json`](receipts/nb_ebr_posgate_ab_01_receipt.json)
- **Executive Verdict:** [`VERDICT.md`](VERDICT.md)
- **Integrity Manifest:** [`SHA256SUMS.txt`](SHA256SUMS.txt)
