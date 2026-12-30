# `NB-EBR-GLN-TRANSIENT-01` — CPU-Only Non-Normal Transient & Discrete $p$-Curvature Audit of Real Trained `NB-EBR-GRAFT-01` BF16 Checkpoints

**Overall Verdict:** **`OUTER_GATED_HYPOTHESIS_REFUTED / INNER_SPHERE_CONFIRMED / SIGNED_PER_CHANNEL_GATE_SMOKING_GUN`**

- **Governance & Compute Accounting:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch_cuda_initialized = false`, **`0.0 MiB` GPU VRAM**, **`$0.0` paid compute**), `0` reads on all `13` `PROTECTED_SEALED_RESERVES_13` tokens, `0` reads on `sealed_cohort_exclusions.json` reserves (`blc17_sealed_72_evaluated = false`, `nb_ebr_pt_01_sealed_confirm_64` `accessed = false`), and `0` reads on `nb43_full_confirm_confirm.npz` (`protected_sealed_reserves_reads = 0`, `31` audited read-only input files).
- **Exact Scope:** All **9 real trained `NB-EBR-GRAFT-01` BF16 checkpoints** (`3 arms × 3 regimes`: `arm1_ordinary_interpass_mlp`, `arm2_interpass_ebr`, `arm2b_ebr_lm_only` across `all_euclid`, `all_riem`, `ood_riem`; transparently noting that `all_euclid` and `all_riem` share the byte-identical reused `arm1_ordinary_interpass_mlp` checkpoint `8b402fc81e5a...`, giving `8` distinct trained weight sets across the `3×3` matrix) audited on all **`400` real `Nanbeige4.3-3B` `nb43` `dev` plays (`100` independent roots)** via exact vectorized analytic forward-mode JVPs (verified `< 1e-12` vs `torch.func.jvp` in `float64`) and `8`-step unrolled orbits.
- **Headline Mechanistic Discovery (TGR #10 + BPD #459 + BPD #460):**
  1. **On the deployed gated inter-pass map $F_{\text{arm}}(h) = h + \tanh(\gamma_{\text{gate}}) \odot r_1 (z^{(K)} - z^{(0)})$, trained Riemannian EBR does *NOT* suppress non-normal shear — it exhibits `2.11×–2.68×` *HIGHER* Henrici non-normality, higher finite-horizon transient overshoot, and `3.04×–4.80×` *HIGHER* 8-step discrete $p$-curvature $\Psi_8$ than parameter-matched `arm1_ordinary_interpass_mlp` (`pH = 0.0050`, `2,000` paired root bootstraps).** Moreover, **100.0% (`400/400`)** of real `nb43` `dev` trajectories undergo **outer energy rebound and upward energy climb** ($E_\phi(h_8) > E_\phi(h_0)$) under all four trained Riemannian EBR outer maps!
  2. **The Architectural Smoking Gun (`5`-Stage Mechanistic Ablation):** EBR's ungated 3-step spherical descent core $z^{(0)} \mapsto z^{(3)}$ *is* genuinely near-normal (`rShD = 0.060–0.080`, `10×–16×` more symmetric than ungated MLP), strictly contractive on **`92.0%–100.0%`** of plays ($\rho = 0.926–0.967 < 1$), and **100.0% (`400/400`) monotone energy-descending**. The culprit is the unconstrained **signed per-channel gate `tanh(gamma_gate)`**, where **`48.4%–51.6%` of the 3,072 channels learned negative signs (`mean ≈ 0.000`)**. Left-multiplying a symmetric contraction by an indefinite sign-flipping diagonal matrix destroys symmetry (`rShD: 0.08–0.11 → 0.72–0.74`), destroys contractivity (`93%–100% → 0%`), inflates Henrici non-normality `2.6×–3.0×`, and turns outer Lyapunov descent into outer energy rebound.
  3. **Actionable 1-Line Fix Verified Counterfactually (`Stage 3`):** Replacing the signed per-channel gate with a **strictly positive isotropic scalar gate** on the exact trained weights immediately restores `93.0%–100.0%` strict contractivity ($\rho = 0.9970–0.9985 < 1$, zero transient amplification), cuts relative perturbation shear `7×–9×`, drops Henrici non-normality *below* `arm1_ordinary_interpass_mlp` (`0.0036–0.0056` vs `0.0042–0.0059`), and restores **100.0% (`400/400`) monotone outer Lyapunov energy descent**.
  4. **Dark-Fiber Transport Confirmed (BPD #460):** Across all 9 checkpoints, **`97.53%–98.00%`** of perturbation energy $\|\Delta h\|_2^2$ lands in the 3,008-dim dark orthogonal complement $U_{64}^\perp$ (`< 0.05%` on the frozen `True - False` readout fiber; direct Pass-1 logit shift `|Δm_P1| ≤ 0.015`). EBR cuts oblique Pythagorean interference by **`1.5×–3.2×`** relative to MLP while bending the 4-variant Stagecraft world subspace `distAt(X_quad, F(X_quad))` **`2.16×–3.67×` harder**.

---

## 1. Experimental Contract, Grounding & Governance

All diagnostics are grounded in `constantterm/gln` (`PCurvature/Defs.lean` `Sys.Flat` / discrete $p$-curvature BPD #459, TGR #10 real Schur non-normal transients, and BPD #460 Harder–Narasimhan slopes & gauge-invariant Grassmannian `distAt`) and executed strictly read-only on archived `Nanbeige4.3-3B` states (`nb43_full_train_dev_train.npz`: `2,000` plays / `500` roots for PCA/probe fitting; `nb43_full_train_dev_dev.npz`: `400` plays / `100` independent roots for evaluation; `frozen_readout_weights.npz`: exact frozen `lm_head_tf` and `norm_weight`).

| Verification Control | Verified Value | Details |
|---|---|---|
| Execution Device & VRAM | `cpu`, `0.0 MiB` VRAM, `torch_cuda_initialized = false` | `CUDA_VISIBLE_DEVICES=""` set before `import torch`; start & end assertions |
| Paid Compute / Sealed Reads | `$0.0`, `protected_sealed_reserves_reads = 0` | `PathAccessLedger` blocks all 13 `PROTECTED_SEALED_RESERVES_13` + `sealed_cohort_exclusions.json` (`18` tokens) + `*confirm*` / `*_sealed*` |
| Input Parity on `nb43` `dev` | `corr(RMSNorm(H_pre0), v2) = 0.999997`; `corr(v2 @ w_diff, margins[:,2]) = 0.999998` | Exact Pass-0 exit `v2 = p0_B22_norm` & mid-layer `v1 = p0_B14` |
| Train-Only PCA Basis $U_k$ | Variance explained: `k=16: 95.09%`, `k=32: 97.38%`, `k=64: 98.81%` | Strictly nested orthonormal `U_16 ⊂ U_32 ⊂ U_64` fitted on `train` `v2` only |
| Exact Analytic JVP Parity | `< 1e-15` vs `torch.func.jvp` (`float64`), `< 1e-7` vs central FD | `float64` JVP for scale-starved `all_euclid` EBR; `float32` JVP (`< 1e-6` vs `f64`) for active checkpoints; `float64` Schur/SVD/bootstrap |
| Exact Trained Forward Rule | `all_euclid` EBR evaluated at trained `grad_scale = 1.0`; `all_riem` & `ood_riem` at `grad_scale = 3072.0` | Reproduces exact recorded `NB-EBR-GRAFT-01` `rel_dh`, `theta_graft`, and `ΔE` scales on independent `nb43` states |
| Statistical Protocol | `2,000` cluster-valid paired root bootstraps (`seed = 20261230`), Wilcoxon signed-rank, Holm–Bonferroni | `100` independent `dev` roots (`400` plays: `88` `terminal_failure`, `85` `premature_convergence`) |
| Runtime & Integrity | `1,021.02 s` CPU wall time; `receipts/nb_ebr_gln_transient_01_receipt.json` (`340,785` B) | Automated path-scrub assertion (`0` local paths); `SHA256SUMS.txt` verified |

---

## 2. Question 1 — Exact Local Jacobian Non-Normality & Finite-Horizon Overshoot (TGR #10)

For every checkpoint, we compute the exact $64 \times 64$ projected Jacobian $J_{64}(h) = U_{64}^\top DF_{\text{arm}}(h) U_{64}$ on all `400` `dev` plays, yielding exact nested principal submatrices $J_k$ for $k \in \{16, 32, 64\}$, plus the secondary dark-fiber active Jacobian $J_{W_{32}}(h) = W_{32}^\top DF_{\text{arm}}(h) W_{32}$ on each arm's train-fitted top-32 perturbation SVD subspace. Because $J_F = I_k + J_\Delta$, real Schur decomposition $J_F = Q(D + N)Q^\top$ obeys exact shift invariance $\Delta_F(J_F) = \Delta_F(J_\Delta)$ and $\|N(J_F)\|_F = \|N(J_\Delta)\|_F$. We report both full-map relative shear $\|N\|_F / \|J_F\|_F$ and perturbation-intrinsic relative shear `rShD` $= \|N\|_F / \|J_\Delta\|_F$ alongside asymmetry `asymD` $= \|J_\Delta - J_\Delta^\top\|_F / (2\|J_\Delta\|_F)$.

### 2.1 Master 9-Checkpoint Jacobian Table (`400` `nb43` `dev` Plays, `k = 32` Primary & `k = 16 / 64 / W32`)

| Checkpoint (`Regime / Arm`) | `gate rms` (`% neg`) | `k=32` $\rho(J)$ | `k=32` $\|J\|_2$ | `k=32` Henrici $\Delta_F$ | `k=32` $\|N\|_F / \|J\|_F$ | `k=32` `rShD` / `asymD` | `k=32` $\max_{t\le 12}\|J^t\|_2$ | `k=32` Overshoot $\max\frac{\|J^t\|_2}{\max(1,\rho^t)}$ | `k=16` / `k=64` Henrici $\Delta_F$ | `W32` Dark-Fiber $\Delta_F$ / $\max\|J^t\|_2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`arm0_frozen_base`** *(exact ref)* | `0.0000` (`—`) | `1.0000` | `1.0000` | `0.00000` | `0.00000` | `—` | `1.0000` | `1.0000` | `0.00000 / 0.00000` | `0.00000 / 1.0000` |
| `all_euclid` / `arm1_mlp`* | `0.0703` (`48.9%`) | `1.0011` | `1.0019` | `0.00587` | `0.00102` | `0.7476 / 0.6958` | `1.0231` | `1.0102` | `0.00241 / 0.01278` | `0.03140 / 1.1215` |
| `all_euclid` / `arm2_ebr` (`s=1`) | `0.0958` (`48.9%`) | `1.0000` | `1.0000` | `0.00002` | `0.00000` | `0.7195 / 0.6554` | `1.0001` | `1.0000` | `0.00001 / 0.00003` | `0.00010 / 1.0004` |
| `all_euclid` / `arm2b_ebr_lm` (`s=1`) | `0.1417` (`50.5%`) | `1.0000` | `1.0000` | `0.00010` | `0.00002` | `0.7326 / 0.6889` | `1.0004` | `1.0002` | `0.00005 / 0.00021` | `0.00053 / 1.0024` |
| **`all_riem` / `arm1_mlp`*** | `0.0703` (`48.9%`) | `1.0011` | `1.0019` | **`0.00587`** | **`0.00102`** | `0.7476 / 0.6958` | **`1.0231`** | **`1.0102`** | `0.00241 / 0.01278` | `0.03140 / 1.1215` |
| **`all_riem` / `arm2_ebr`** | `0.0611` (`51.6%`) | `1.0030` | `1.0050` | **`0.01239`** | **`0.00215`** | `0.7439 / 0.6547` | **`1.0617`** | **`1.0245`** | `0.00595 / 0.02574` | `0.07522 / 1.3743` |
| **`all_riem` / `arm2b_ebr_lm`** | `0.0549` (`50.7%`) | `1.0038` | `1.0058` | **`0.01461`** | **`0.00252`** | `0.7204 / 0.6610` | **`1.0714`** | **`1.0233`** | `0.00653 / 0.03131` | `0.09183 / 1.6448` |
| **`ood_riem` / `arm1_mlp`** | `0.0621` (`49.3%`) | `1.0008` | `1.0013` | **`0.00420`** | **`0.00073`** | `0.7481 / 0.6962` | **`1.0157`** | **`1.0066`** | `0.00184 / 0.00916` | `0.02407 / 1.0927` |
| **`ood_riem` / `arm2_ebr`** | `0.0514` (`51.6%`) | `1.0022` | `1.0036` | **`0.00981`** | **`0.00170`** | `0.7395 / 0.6517` | **`1.0436`** | **`1.0160`** | `0.00468 / 0.02012` | `0.05714 / 1.3273` |
| **`ood_riem` / `arm2b_ebr_lm`** | `0.0470` (`51.4%`) | `1.0027` | `1.0044` | **`0.01125`** | **`0.00194`** | `0.7219 / 0.6514` | **`1.0536`** | **`1.0195`** | `0.00494 / 0.02406` | `0.07049 / 1.5510` |

*\*Note: `all_euclid/arm1_mlp` and `all_riem/arm1_mlp` are byte-identical reused checkpoints (`sha256: 8b402fc81e5a...`), as `OrdinaryInterPassMLP` has no Riemannian vs. Euclidean energy gradient. On `all_euclid` EBR checkpoints, counterfactual evaluation at `grad_scale = 3072.0` yields `Henrici = 0.01208` (`arm2`) and `0.02074` (`arm2b`), confirming their near-zero trained shear (`0.00002 / 0.00010`) is purely $O(1/d)$ gradient starvation.*

### 2.2 Paired Root-Cluster Arm Contrasts (`100` Roots, `2,000` Bootstraps, Holm–Bonferroni)

| Contrast (`k = 32` Primary) | `Δ Henrici` (`Ratio`, `pH`, Verdict) | `Δ Overshoot` (`pH`, Verdict) | `Δ rShD` (`pH`, Verdict) | `Δ Psi_8` (`Ratio`, `pH`, Verdict) |
|---|---|---|---|---|
| `all_riem`: `arm2_ebr` vs `arm1_mlp` | **`+0.00652` (`2.11×`, `0.0050` HIGHER_SIG)** | **`+0.01428` (`0.0050` HIGHER_SIG)** | `-0.00371` (`0.0050` LOWER_SIG) | **`+0.14448` (`3.04×`, `0.0050` HIGHER_SIG)** |
| `all_riem`: `arm2b_ebr_lm` vs `arm1_mlp` | **`+0.00874` (`2.49×`, `0.0050` HIGHER_SIG)** | **`+0.01311` (`0.0050` HIGHER_SIG)** | `-0.02721` (`0.0050` LOWER_SIG) | **`+0.24958` (`4.53×`, `0.0050` HIGHER_SIG)** |
| `all_riem`: `arm2b_ebr_lm` vs `arm2_ebr` | **`+0.00222` (`1.18×`, `0.0050` HIGHER_SIG)** | `-0.00117` (`0.0050` LOWER_SIG) | `-0.02351` (`0.0050` LOWER_SIG) | **`+0.10510` (`1.49×`, `0.0050` HIGHER_SIG)** |
| `ood_riem`: `arm2_ebr` vs `arm1_mlp` | **`+0.00561` (`2.34×`, `0.0050` HIGHER_SIG)** | **`+0.00941` (`0.0050` HIGHER_SIG)** | `-0.00856` (`0.0050` LOWER_SIG) | **`+0.07464` (`3.10×`, `0.0050` HIGHER_SIG)** |
| `ood_riem`: `arm2b_ebr_lm` vs `arm1_mlp` | **`+0.00705` (`2.68×`, `0.0050` HIGHER_SIG)** | **`+0.01298` (`0.0050` HIGHER_SIG)** | `-0.02616` (`0.0050` LOWER_SIG) | **`+0.13530` (`4.80×`, `0.0050` HIGHER_SIG)** |
| `ood_riem`: `arm2b_ebr_lm` vs `arm2_ebr` | **`+0.00144` (`1.15×`, `0.0050` HIGHER_SIG)** | **`+0.00356` (`0.0050` HIGHER_SIG)** | `-0.01760` (`0.0050` LOWER_SIG) | **`+0.06066` (`1.55×`, `0.0050` HIGHER_SIG)** |

**Context-Tap Robustness:** Repeating the `all_riem` `k=32` audit across four Loop-0 context choices (`v1 = p0_B14`, interpolated `0.5*(v0+v1)`, `v0 = p0_B07`, and `v2` self-context) preserves the exact strict ordering `arm1_mlp < arm2_ebr < arm2b_ebr_lm` in every case (`Henrici`: `0.0058–0.0059` vs `0.0102–0.0125` vs `0.0131–0.0156`).

### 2.3 The Architectural Smoking Gun — 5-Stage Mechanistic Symmetry-Breaking Ablation (`400` Plays, `k = 32`)

Why does a conservative Riemannian gradient-descent module exhibit `2.1×–2.7×` *higher* non-normal shear than an unconstrained MLP? Decomposing each trained EBR map stage-by-stage pins down the exact mechanism:

| Checkpoint & Stage (`k = 32`, `400` Plays) | $\rho(J)$ | $\|J\|_2$ | Henrici $\Delta_F$ | `rShD` ($\|N\|_F / \|J_\Delta\|_F$) | `asymD` | $\max_{t\le 12}\|J^t\|_2$ | Overshoot | Contractive ($\rho < 1$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`all_riem/arm2b` — Stage 0: Unconstrained 1-step** | `1.1066` | `1.1066` | **`0.00000`** | **`0.0000`** | **`0.0000`** | `3.3751` | `1.0000` | `0.0%` |
| **`all_riem/arm2b` — Stage 1: Spherical 1-step** | `1.0200` | `1.0200` | `0.01364` | `0.0358` | `0.0253` | `1.2709` | `1.0004` | `0.0%` |
| **`all_riem/arm2b` — Stage 2: Spherical 3-step (ungated)** | **`0.9429`** | **`0.9456`** | `0.09547` | **`0.0797`** | **`0.0568`** | **`0.9466`** | **`0.9458`** | **`98.5%`** |
| **`all_riem/arm2b` — Stage 3: Positive Isotropic Gate** | **`0.9973`** | **`0.9975`** | **`0.00562`** | **`0.1043`** | **`0.0790`** | **`0.9975`** | **`0.9975`** | **`98.8%`** |
| **`all_riem/arm2b` — Stage 4: Trained Signed Gate** | `1.0038` | `1.0058` | **`0.01461`** | **`0.7204`** | **`0.6610`** | `1.0714` | **`1.0233`** | **`0.0%`** |
| **`all_riem/arm2` — Stage 2: Spherical 3-step (ungated)** | **`0.9559`** | **`0.9575`** | `0.07504` | **`0.0798`** | **`0.0573`** | **`0.9636`** | **`0.9578`** | **`92.0%`** |
| **`all_riem/arm2` — Stage 3: Positive Isotropic Gate** | **`0.9977`** | **`0.9978`** | **`0.00480`** | **`0.1072`** | **`0.0829`** | **`0.9982`** | **`0.9979`** | **`93.0%`** |
| **`all_riem/arm2` — Stage 4: Trained Signed Gate** | `1.0030` | `1.0050` | **`0.01239`** | **`0.7439`** | **`0.6547`** | `1.0617` | **`1.0245`** | **`0.0%`** |
| **`ood_riem/arm2b` — Stage 3: Positive Isotropic Gate** | **`0.9970`** | **`0.9971`** | **`0.00377`** | **`0.0818`** | **`0.0619`** | **`0.9971`** | **`0.9971`** | **`100.0%`** |
| **`ood_riem/arm2b` — Stage 4: Trained Signed Gate** | `1.0027` | `1.0044` | **`0.01125`** | **`0.7219`** | **`0.6514`** | `1.0536` | **`1.0195`** | **`0.0%`** |
| *`all_riem/arm1_mlp` — Ungated MLP Core* | `1.0130` | `1.0229` | `0.07441` | `0.7630` | `0.7045` | `1.3101` | `1.1215` | `0.0%` |
| *`all_riem/arm1_mlp` — Trained Signed Gate* | `1.0011` | `1.0019` | `0.00587` | `0.7476` | `0.6958` | `1.0231` | `1.0102` | `0.0%` |

**Diagnosis:** Spherical projection, soft-bounding, and 3-step composition introduce only `6%–8%` relative Schur shear (`Stage 2`) while rendering the inner EBR core **strictly contractive on `92%–100%` of states**. In contrast, left-multiplying by the learned per-channel signed diagonal matrix $\operatorname{diag}(\tanh(\gamma_{\text{gate}}))$ (`~50%` negative channels) multiplies `rShD` by **`7×–9×`**, flips `contractive_frac` from **`93%–100%` to `0%`**, and inflates Henrici non-normality **`2.6×–3.0×`** — turning a genuinely normal contraction into a higher-shear operator than `OrdinaryInterPassMLP` because EBR's 3-step gradient flow also has a steeper local sensitivity norm $\|J_\Delta\|_F$ at matched 1-step displacement `rel_dh`.

---

## 3. Question 2 — Multi-Step Discrete $p$-Curvature & Iterated Orbit Divergence (BPD #459)

Unrolling every trained map $h_{t+1} = F_{\text{arm}}(h_t; h_{\text{mid}})$ for $p \in \{1, 2, 3, 4, 6, 8\}$ passes on all `400` `dev` states yields exact full 3072-dim ambient discrete $p$-curvature $\Psi_p^{\text{amb}}(h) = \|F^p(h) - (h + \sum_{j=0}^{p-1} (DF(h))^j (F(h)-h))\|_2 / (\|F(h)-h\|_2 + \epsilon)$, orbit bulge, step contraction, and outer vs. inner vs. isotropic-gate energy trajectories:

| Checkpoint | $\Psi_2^{\text{amb}}$ | $\Psi_4^{\text{amb}}$ | $\Psi_8^{\text{amb}}$ | Drift $\|h_8 - h_0\| / \|h_1 - h_0\|$ | Step Contraction $s_8/s_1$ | Outer $\Delta E_1$ / $\Delta E_8$ | Outer Monotone / Rebound / Climb | Inner Sphere $\Delta E_8$ (Mono / $s_8/s_1$) | Stage-3 Iso-Gate $\Delta E_8$ (Mono / Rebound) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_euclid/arm2_ebr` | `0.0000` | `0.0000` | `0.0000` | `8.000×` | `1.0000` | `-0.00001 / -0.00009` | `100% / 0% / 0%` | `-0.0093` (`100%` / `0.974`) | `-0.0024` (`100% / 0%`) |
| `all_euclid/arm2b_ebr_lm` | `0.0000` | `0.0000` | `0.0000` | `8.000×` | `1.0000` | `-0.00010 / -0.00083` | `100% / 0% / 0%` | `-0.1259` (`100%` / `1.001`) | `-0.0502` (`100% / 0%`) |
| **`all_riem/arm1_mlp`** | `0.0005` | `0.0072` | **`0.0707`** | `8.020×` | `1.0126` | — | — | — | — |
| **`all_riem/arm2_ebr`** | `0.0020` | `0.0260` | **`0.2152`** | `8.070×` | `1.0340` | **`+0.00097 / +0.01922`** | **`0% / 100% / 100%`** | **`-2.0965`** (`100%` / `0.599`) | **`-0.5801`** (`100% / 0%`) |
| **`all_riem/arm2b_ebr_lm`** | `0.0028` | `0.0372` | **`0.3203`** | `8.043×` | `1.0319` | **`-0.00019 / +0.00962`** | **`0% / 100% / 100%`** | **`-2.6041`** (`100%` / `0.682`) | **`-0.5172`** (`100% / 0%`) |
| **`ood_riem/arm1_mlp`** | `0.0003` | `0.0036` | **`0.0356`** | `7.997×` | `1.0031` | — | — | — | — |
| **`ood_riem/arm2_ebr`** | `0.0008` | `0.0112` | **`0.1102`** | `8.118×` | `1.0381` | **`+0.00111 / +0.01435`** | **`0% / 100% / 100%`** | **`-1.6117`** (`100%` / `0.638`) | **`-0.3271`** (`100% / 0%`) |
| **`ood_riem/arm2b_ebr_lm`** | `0.0013` | `0.0175` | **`0.1709`** | `8.087×` | `1.0331` | **`+0.00064 / +0.01297`** | **`0% / 100% / 100%`** | **`-2.4972`** (`100%` / `0.696`) | **`-0.4005`** (`100% / 0%`) |

**Apparent vs. True Fixed-Point Convergence:** All active deployed outer maps exhibit accelerating drift (`step_contraction_8 = 1.003–1.038`, `orbit_bulge_8 = 1.0000`, `drift = 8.00×–8.12×`) rather than fixed-point convergence. Crucially, on **400/400 plays** across all four Riemannian EBR checkpoints, the inner sphere converges cleanly (`step_contraction_8 = 0.599–0.696`, `ΔE_8 = -1.61 to -2.60`, `100%` monotone), **yet the actual gated output $h_1'$ climbs upward in $E_\phi$ (`100%` rebound & climb)** because half the channels of `tanh(gamma_gate)` flip the descent direction. Enforcing a non-negative scalar gate (`Stage 3`) immediately eliminates 100% of energy rebound (`monotone = 100%`, `rebound = 0%`).

---

## 4. Question 3 — Harder–Narasimhan Slopes, Gauge-Invariant `distAt` & Dark-Fiber Transfer (BPD #460)

| Checkpoint | `rel_dh` | Ambient $\Delta\deg$ | Oblique Pyth. Excess | `U32` HN $\Delta\text{gap}$ | `distAt` Rank-1 (`v2, F(v2)`) | `distAt` Pass-0 Span (`3v`) | `distAt` 4-Var Quad (`100` roots) | Readout 1D Frac (`× iso`) | Dark $U_{64}^\perp$ (`3008d`) Frac | Direct `|Δm_P1|` / `||DF w_ro||` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_euclid/arm2_ebr` | `0.00010` | `-0.00000` | `0.00003` | `-0.00001` | `0.00000` | `0.00000` | `0.00000` | `0.00009` (`0.28×`) | `97.53%` | `0.0000 / 1.00000` |
| `all_euclid/arm2b_ebr_lm` | `0.00055` | `-0.00001` | `0.00003` | `+0.00001` | `0.00000` | `0.00000` | `0.00000` | `0.00049` (`1.50×`) | `97.67%` | `0.0005 / 1.00001` |
| **`all_riem/arm1_mlp`** | `0.04031` | `+0.02751` | **`0.00781`** | `-0.01471` | `0.00325` | `0.00667` | **`0.00508`** | `0.00004` (`0.12×`) | **`97.59%`** | `0.0095 / 1.00001` |
| **`all_riem/arm2_ebr`** | `0.03855` | `+0.02526` | **`0.00241`** | `-0.01100` | `0.00297` | `0.00609` | **`0.01096`** | `0.00003` (`0.09×`) | **`97.88%`** | `0.0080 / 1.00074` |
| **`all_riem/arm2b_ebr_lm`** | `0.03914` | `+0.02623` | **`0.00263`** | `-0.00981` | `0.00307` | `0.00629` | **`0.01578`** | `0.00009` (`0.29×`) | **`97.83%`** | `0.0151 / 1.00052` |
| **`ood_riem/arm1_mlp`** | `0.02829` | `+0.01370` | **`0.00315`** | `-0.00411` | `0.00160` | `0.00329` | **`0.00257`** | `0.00013` (`0.38×`) | **`98.00%`** | `0.0129 / 1.00007` |
| **`ood_riem/arm2_ebr`** | `0.02910` | `+0.01443` | **`0.00158`** | `-0.00545` | `0.00168` | `0.00344` | **`0.00676`** | `0.00008` (`0.24×`) | **`97.67%`** | `0.0095 / 1.00067` |
| **`ood_riem/arm2b_ebr_lm`** | `0.03157` | `+0.01719` | **`0.00204`** | `-0.00760` | `0.00198` | `0.00406` | **`0.00943`** | `0.00009` (`0.26×`) | **`97.89%`** | `0.0113 / 1.00036` |

- **Pure Dark-Fiber Steering:** `97.6%–98.0%` of every active graft's displacement energy lands in the 3,008-dim orthogonal complement $U_{64}^\perp$ and `99.99%` is orthogonal to the frozen `True - False` readout direction (`0.09×–0.38×` depleted below random isotropic $1/3072$), altering Pass-1 logits by only `0.008–0.015`.
- **Two Orthogonal EBR vs. MLP Geometric Signatures:** Riemannian EBR reduces **oblique Pythagorean interference by `1.5×–3.2×`** (spherical tangent orthogonality) while increasing **4-variant world subspace bending `distAt(X_quad, F(X_quad))` by `2.16×–3.67×`** (state-dependent Jacobian curvature across paired `orig / flip / rewrite / flip_rewrite` worlds).

---

## 5. Question 4 — Correlation with Real `NB-EBR-GRAFT-01` Outcomes & `nb43` `dev` Failure Prediction

### 5.1 Cross-Tabulation Against Exact Recorded BF16 Task Outcomes

| Checkpoint | `H_k32` | `rShD` | `ovC` | `Psi_8` | `distAt_1` | Recorded `dev` Acc | `dev` NLL | Rew Both-OK | `cal`-Platt Brier | Canary-40 Acc | Canary Mean KL (`max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `all_euclid/arm2_ebr` | `0.00002` | `0.7195` | `1.0000` | `0.0000` | `0.00000` | `72.40%` | `0.7632` | `50.00%` | `0.1981` | `90.0%` | `0.00012` (`0.0016`) |
| `all_euclid/arm2b_ebr_lm` | `0.00010` | `0.7326` | `1.0002` | `0.0000` | `0.00000` | `71.88%` | `0.7390` | `48.96%` | `0.1981` | `90.0%` | `0.00011` (`0.0016`) |
| **`all_riem/arm1_mlp`** | `0.00587` | `0.7476` | `1.0102` | `0.0707` | `0.00325` | **`100.00%`** | **`0.0030`** | **`100.00%`** | **`0.0000`** | **`90.0%`** | `0.03119` (`0.6883`) |
| **`all_riem/arm2_ebr`** | `0.01239` | `0.7439` | `1.0245` | `0.2152` | `0.00297` | `99.48%` | `0.0315` | `98.96%` | `0.0033` | **`90.0%`** | `0.02427` (`0.5184`) |
| **`all_riem/arm2b_ebr_lm`** | `0.01461` | `0.7204` | `1.0233` | `0.3203` | `0.00307` | **`100.00%`** | `0.0184` | **`100.00%`** | `0.0004` | **`90.0%`** | **`0.02116`** (`0.4370`) |
| **`ood_riem/arm1_mlp`** | `0.00420` | `0.7481` | `1.0066` | `0.0356` | `0.00160` | **`97.92%`** | **`0.1727`** | **`95.83%`** | **`0.0168`** | **`90.0%`** | `0.01798` (`0.4374`) |
| **`ood_riem/arm2_ebr`** | `0.00981` | `0.7395` | `1.0160` | `0.1102` | `0.00168` | `89.58%` | `0.2485` | `79.17%` | `0.0597` | `87.5%` | **`0.01268`** (`0.2868`) |
| **`ood_riem/arm2b_ebr_lm`** | `0.01125` | `0.7219` | `1.0195` | `0.1709` | `0.00198` | `95.83%` | `0.2055` | `91.67%` | `0.0590` | **`90.0%`** | `0.01285` (`0.2868`) |

- **Cross-Arm Associations (honest small-$n$ disclosure: $n=9$ entries / $n=6$ active):**
  - `distAt(v2, F(v2))` (effective graft displacement) strongly tracks task accuracy (`ρ = +0.919, p = 0.0005` over 9; `ρ = +0.812, p = 0.0499` over active 6), lower NLL (`ρ = -0.950 / -0.829`), and Canary-40 KL drift (`ρ = +0.916 / +0.829`).
  - Within the 6 active checkpoints, absolute Henrici shear, overshoot, and $\Psi_8$ do **not** monotonically predict task accuracy or mean KL (`|ρ| ≤ 0.26, p ≥ 0.62`): `arm1` achieves the best accuracy & lowest Henrici shear (`0.0059 / 0.0042`) with higher Canary KL (`0.0312 / 0.0180`), while `arm2b` cuts Canary KL by `28.5%–32.2%` via smaller gate RMS (`0.0549 / 0.0470` vs `0.0703 / 0.0621`) and lower oblique interference despite harboring `2.49×–2.68×` higher Henrici shear.
  - Perturbation-intrinsic relative shear `rShD` positively associates with `canary40_max_kl` (`ρ = +0.768, p = 0.0157` over 9; `ρ = +0.638, p = 0.173` over active 6).

### 5.2 Per-Play `nb43` `dev` Failure & Premature-Convergence Prediction (`100` Roots, `2,000` Bootstraps)

1. **Zero-Shot 1D Per-Play AUROC (`dev`, `88` `terminal_failure`, `85` `premature_convergence`):**
   - `7/8` to `12/12` per-play dynamical features are Holm-significant (`pH ≤ 0.0060`) across every checkpoint! Top zero-shot 1D predictors:
     - `ood_riem/arm1_mlp` `max_Jt_norm_k32`: **`AUC = 0.7326` (`terminal_failure`) / `0.7536` (`premature_convergence`)** (`pH = 0.0040`)
     - `all_riem/arm2_ebr` `dist_at_rank1`: **`AUC = 0.7240` / `0.7360`** (`pH = 0.0060`)
     - `all_riem/arm1_mlp` `rel_schur_shear_k32`: **`AUC = 0.7183` / `0.7300`** (`pH = 0.0040`)
     - `ood_riem/arm2_ebr` `psi_ambient_p8`: **`AUC = 0.7065` / `0.7081`** (`pH = 0.0060`)
     - `ood_riem/arm2b_ebr_lm` `max_Jt_norm_k32`: `AUC = 0.2902 / 0.2850` (sign-inverted, `|AUC-0.5| = 0.215`, `pH = 0.0060`)
   - *Candid sign-orientation caveat:* Because grafts were trained on `BLC-21` Stagecraft without seeing `CENTIPEDE` `nb43` trajectories, 1D feature polarity can invert across architectures (`psi_ambient_p8` is positive on `ood_riem/arm2` `0.707`, inverted on `all_riem/arm1` `0.286`).

2. **Strict Train→Dev Multivariate Probes (`500` Train Roots → `100` Dev Roots, Zero Leakage):**

| Probe (`nb43` `dev`, `100` Roots) | `terminal_failure` `AUROC` (`Δ` vs `BASE`, `pH`) | `terminal_failure` `1-Br` (`Δ`, `pH`) | `premature_convergence` `AUROC` (`Δ`, `pH`) | `premature_convergence` `1-Br` (`Δ`, `pH`) |
|---|---|---|---|---|
| **`BASE_PCA_V2`** (`17` feats) | `0.9064` (ref) | `0.8838` (ref) | `0.9068` (ref) | `0.8852` (ref) |
| `DYN_ONLY` best (`ood_riem/arm2b_ebr_lm`, `16` feats) | `0.8094` (`-0.0970`, `0.006` LOSS) | `0.8585` (`-0.0253`, `<0.001`) | `0.8181` (`-0.0887`, `0.006` LOSS) | `0.8636` (`-0.0215`, `<0.001`) |
| `BASE + DYN` (`all_riem/arm1_mlp`) | `0.9109` (`+0.0046`, `0.374` NULL) | **`0.8889` (`+0.0051`, `0.0005` WIN)** | `0.9096` (`+0.0028`, `1.000` NULL) | **`0.8898` (`+0.0046`, `0.0011` WIN)** |
| `BASE + DYN` (`all_riem/arm2_ebr`) | `0.9081` (`+0.0018`, `0.689` NULL) | **`0.8881` (`+0.0043`, `0.0374` WIN)** | `0.9072` (`+0.0004`, `1.000` NULL) | **`0.8895` (`+0.0043`, `0.0353` WIN)** |
| `BASE + DYN` (`all_riem/arm2b_ebr_lm`) | `0.9142` (`+0.0079`, `0.284` NULL) | **`0.8893` (`+0.0055`, `0.0001` WIN)** | `0.9117` (`+0.0049`, `1.000` NULL) | **`0.8898` (`+0.0047`, `0.0011` WIN)** |
| `BASE + DYN` (`ood_riem/arm1_mlp`) | `0.9147` (`+0.0084`, `0.245` NULL) | **`0.8897` (`+0.0059`, `<0.0001` WIN)** | `0.9120` (`+0.0052`, `1.000` NULL) | **`0.8909` (`+0.0057`, `<0.0001` WIN)** |
| `BASE + DYN` (`ood_riem/arm2_ebr`) | `0.8956` (`-0.0107`, `0.144` NULL) | `0.8840` (`+0.0002`, `0.587` NULL) | `0.8921` (`-0.0147`, **`0.0300` LOSS**) | `0.8849` (`-0.0003`, `0.995` NULL) |
| **`BASE + DYN` (`ood_riem/arm2b_ebr_lm`)** | **`0.9160`** (`+0.0096`, `0.284` NULL) | **`0.8915` (`+0.0077`, `0.0028` WIN)** | **`0.9163`** (`+0.0094`, `0.450` NULL) | **`0.8928` (`+0.0076`, `0.0041` WIN)** |

**Honest Multivariate Takeaway:** Standalone graft dynamics (`AUC = 0.74–0.82`) do **not** replace raw Pass-0 PCA (`AUC = 0.906`). Adding graft dynamics to `BASE_PCA_V2` yields non-significant AUROC bumps (`+0.002` to `+0.010`, NULL; `-0.015` LOSS for `ood_riem/arm2`) **while producing statistically significant Holm-corrected calibration (`1 - Brier`) gains on `5/6` active checkpoints (`+0.0043` to `+0.0077`, `pH ≤ 0.037`)**, strongest for `ood_riem/arm2b_ebr_lm_only`.

---

## 6. Deliverables & Replay

- **Audit Engine:** [`src/ebr_gln_transient_audit.py`](src/ebr_gln_transient_audit.py)
- **CPU Test Suite (`10/10` PASS):** [`tests/test_nb_ebr_gln_transient_01.py`](tests/test_nb_ebr_gln_transient_01.py)
- **Full Verified Receipt:** [`receipts/nb_ebr_gln_transient_01_receipt.json`](receipts/nb_ebr_gln_transient_01_receipt.json)
- **Executive Verdict:** [`VERDICT.md`](VERDICT.md)
- **Integrity Manifest:** [`SHA256SUMS.txt`](SHA256SUMS.txt)
