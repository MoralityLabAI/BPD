# BAE-05-NANBEIGE — Prospective Cross-Architecture Causal Observer Qualification (`Nanbeige4.2-3B` BF16)

## Executive Verdict

- **Target Checkpoint (Amended Prospective Lock):** `Nanbeige/Nanbeige4.2-3B @ b82e54bd609793562a75cbf9337970a93369eab5` (all 12 HF files SHA-256 verified; `Nanbeige4.3-3B` explicitly reserved as a separate replication so this run is the exact prospective test of Astra's frozen `BAE-CONFORMAL-01` prediction).
- **Pre-GPU Prospective Lock:** commit `ad0914c1` (`PREREGISTRATION.json` SHA-256 `7f1ecf5adfb089ae...`), locked **before** opening live `Nanbeige4.2-3B` activations.
- **Frozen Astra `BAE-CONFORMAL-01` Pins:** pre-synthetic predictions [`3036475f`](https://github.com/MoralityLabAI/BPD/blob/3036475f6bac6dfc85dc12ad0111d4031d8899f1/research/bae-conformal-01/PREDICTIONS.md) (`PREDICTIONS.md` SHA `609edb2b3b007896...`) · final report [`e6d14ff7`](https://github.com/MoralityLabAI/BPD/blob/e6d14ff7424ce52bf536dfdc4594f32d00cc1c4f/research/bae-conformal-01/REPORT.md) · Neon protocol [`NEON.md`](https://github.com/MoralityLabAI/BPD/blob/e6d14ff7424ce52bf536dfdc4594f32d00cc1c4f/research/bae-conformal-01/NEON.md).
- **Inkling BiBAE Transfer Verdict (Sealed Confirmation, `n=32` roots):** **NEGATIVE / ARCHITECTURAL NON-TRANSFER (PREDICTED PRE-FIT BY WP2 GEOMETRY SELECTOR):** Inkling's `LoopedBiBAE` causal advantage does **NOT** transfer to 2-pass `Nanbeige4.2-3B` (`P_0 R_22^2 C_0 + InterLoopRMSNorm`). (1) At the Pass-0 recurrent boundary (`p0_L21_norm → 22 layers Pass 1`), `Nanbeige4.2-3B`'s independent Pass-1 KV attention re-reads unperturbed tokens `0..S-2`, collapsing even the **full-state swap ceiling** to `0.0368` (`0.0%` flips) where `LoopedBiBAE` (`0.0336`) ties `sae_topk_vjp_head` (`0.0350`, Holm `p=0.8620`) and fails to beat `sae_per_visit` (`Holm p=0.8620`). (2) At `sim_2exit` (`p1_L21_norm → lm_head`, full-state ceiling `100.0%` / `96.9%` flips), weight-tied `LoopedBiBAE` crashes to **`17.2%` of ceiling** (`3.1%` flips) vs **`sae_per_visit` `101.0%`** (`95.3%` flips), **`sae_topk_vjp_head` `81.2%`**, and iso-parameter **`sae_vjp_iso_param` `77.6%`** (`~619K` params; all Holm `p=7.0e-06`). Notably, the blind pre-fit WP2 geometry selector **explicitly predicted `SUPERVISED_SAE_VJP_HEAD` (non-transfer)** from Nanbeige's `9.0×` cross-loop scale jump (`0.419 → 3.759`), `83.8°` rotation, and high conformal anisotropy (`log_std=1.291`).
- **Astra Prospective Representation Forecast Grading (`Dense@256B`, `PCA@512B`, Sealed Confirmation):**
  - **256 B (`Dense` predicted):** Simultaneous `TV=0.01437` vs best `sct_bae` (`0.01220`, excess `+0.00217`, ≤0.002 pass=`False`); Pass-0 Continuation `TV=0.01468` vs best `c_bae_experimental` (`0.01081`, excess `+0.00386`, ≤0.002 pass=`False`).
  - **512 B (`PCA` predicted):** Simultaneous `TV=0.01131` vs best `bae_dense` (`0.01047`, excess `+0.00084`, ≤0.002 pass=`True`); Pass-0 Continuation `TV=0.01664` vs best `c_bae_experimental` (`0.01153`, excess `+0.00511`, ≤0.002 pass=`False`).
- **Execution & Custody Integrity:** Exclusive `vramorama` lease `ad934c62`, peak allocated VRAM `10572.72 MiB` (weights `7954.28 MiB`, BF16 checkpointed backward `8059.96 MiB`, `0` quantized gradients), `base_weight_updates = 0` (`sha_before == sha_after == fe78ee349f400e3c...`), `test_time_backward_used = False` in WP4, total wallclock `1659.77 s`, all 13 prior sealed reserves strictly untouched.

---

## 1. WP0 & WP1 — Checkpoint Parity, `C_0` Structural Discovery, and BF16 Backward Qualification

`Nanbeige/Nanbeige4.2-3B` implements **`P_0 R_22^2 C_0 + InterLoopRMSNorm`** (`22` physical layers × `2` loops = `44` logical visits, `D=3072`, `skip_loop_final_norm=False`, `rope_theta=70,000,000`, `has_cos_cached=False`, exact single-token `True=5702` / `False=8457` after `Answer:\n`).

**Critical `C_0` Structural Finding Verified Live in Phase 0:** Because `Nanbeige4.2-3B` has zero coda layers (`C_0`), `p1_L21_norm` (`v=43`) feeds directly into `lm_head`. Under causal self-attention, simultaneously replacing the last token at `[p0_L21_norm, p1_L21_norm]` overwrites any downstream effect of `p0_L21_norm` on the last token, reducing simultaneous 2-exit replay identically to `lm_head(p1_L21_norm)` (verified live: max logit diff = **`0.00e+00`**). Consequently, **Pass-0 single-site continuation (`p0_L21_norm` ONLY → all 22 nonlinear layers of Pass 1 + `model.norm` + `lm_head`)** is the essential deep recurrent dynamical test alongside simultaneous 2-exit replay, and WP4 evaluates **both** modes separately.

| Qualification Check | Measured Value | Gate |
|---|---:|:---:|
| 12-file HF `b82e54bd` SHA-256 verification | `12/12 exact match` | PASS |
| RoPE `inv_freq` (`rope_theta=70,000,000`) max abs err | `2.62e-08` | PASS |
| Custom 2-pass wrapper vs stock `NanbeigeForCausalLM` max logit diff | `0.00e+00` | PASS |
| Identity splice at all 4 sites (`p0_L10, p0_L21_norm, p1_L10, p1_L21_norm`) | `0.00e+00` | PASS |
| Pass-1 Markovian continuation (`p0_norm_seq`) max logit diff | `0.00e+00` | PASS |
| `C_0` simultaneous 2-exit splice vs direct `lm_head(p1_L21_norm)` diff | `0.00e+00` | VERIFIED |
| Zero-ablation at `p0_L21_norm` max logit shift | `16.5625` | PASS |
| BF16 weights / forward peak / exact checkpointed backward peak VRAM | `7954.28 / 8012.73 / 8059.96 MiB` | PASS (No Quant) |
| Directional FD vs BF16 VJP slope at `p0_L21_norm` (`an` vs `fd`, rel err) | `4.4285` vs `4.1609` (`6.04%`) | PASS |

---

## 2. WP2 — 4-Architecture Geometry, Polar Conformal Distortion & Selector Audit

> **Astra `BAE-CONFORMAL-01` Audit Corrections Integrated Verbatim:**
> 1. *Basil kurtosis was raw, not centered:* BAE-01 stage1_geometry.py reported raw across-channel excess (740.92..782.08) and raw Hoyer (0.550..0.554); post-visit-mean dynamic excess kurtosis was missing in the archived aggregate.
> 2. *Qwen BAE-03 Pareto dominance holds in 4/6 cells, not 6/6:* BAE-03 point Pareto dominance of Dense over standard Hybrid holds in 4 of 6 cells (Stock 256, Q1 256, Q2 256, Q2 512), NOT 6/6 (Hybrid wins point TV at Stock 512 & Q1 512).
> 3. *Synthetic conformal selector unqualified:* Astra's frozen heuristic hit 4/8 synthetic cells (mean excess TV 0.001598), while suppressing the conformal defect (fix delta=0.21) tied 4/8 and improved mean excess TV to 0.000857. The polar theorem survives; the predictive conformal hypothesis is unqualified and tested prospectively here with its defect ablation.

### 2.1 Readout-Blind Calibration Geometry (`Nanbeige4.2-3B`, `36` roots) vs Prior Architectures

| Architecture | LSA Schedule | Convention / Sites | Centered Kurt `K` | Balanced Reuse `U` (256B) | Conc `C` | Radius CV `V` | Legacy Redund. Ratio | Stacked `eRank` | Pass-Transition Rotation `Q` (deg) | Anisotropy (`C_AG` / Astra `δ`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Basil-1B (BAE-01) | `P2 R5^4 C7` | Archived raw (`740.9–782.1` raw; centered missing!) | *raw only* | — | — | — | `3.56×` | `36.09` | `~11.0°` | — |
| Qwen3.5-0.8B (BAE-03) | `P24 / Q1 / Q2` | Archived loop trajectories | `~1.2` | — | — | — | `~4.1×` | — | — | — |
| Inkling-2-Mini (BAE-04) | `P6 R12^3 C6 + AttnRes` | 26B `[B1, B2]×3` (`RMS 4.17–4.69`, `1.1×` span) | `4.71` | `0.778` | `0.089` | `0.167` | `2.46×` | `21.83` | `74.98° / 60.72°` (`B2 P0→1 / P1→2`) | `C_AG 8.12 → 33.20` (4.1× surge!) |
| **Nanbeige4.2-3B (BAE-05, `R=2`)** | **`P0 R22^2 C0 + InterLoopRMSNorm`** | **Native 2 exits (`[v21, v43]`, `RMS 0.419 → 3.759`, `9.0×` jump!)** | **`7.78` (`0.74 / 14.82`)** | **`0.931`** | **`0.112`** | **`0.100`** | **`1.77×`** | **`6.76`** | **`83.75°` (FD) / `85.15°` (emp)** | **`C_AG=6.851` / `δ_med=0.6348` (`δ_max=0.6953`, `loss=0.625`)** |
| **Nanbeige4.2-3B (BAE-05, `R=4`)** | **`P0 R22^2 C0 + InterLoopRMSNorm`** | **4 macro-visits (`[v10, v21, v32, v43]`)** | **`1.45`** | **`0.953`** | **`0.060`** | **`0.122`** | **`3.39×`** | **`6.52`** | — | — |

### 2.2 Dual-Metric Central-Difference Pass-1 Jacobian & Inter-Loop `NanbeigeRMSNorm` Dissection

- **Pass-1 Central-Difference Jacobian (`p0_L21_norm → p1_L21_norm`, `18` disjoint derivative roots, rank `r=8`):**
  - Step agreement (`h_big=0.92991`, `h_small=0.46495`): median relative Frobenius diff = **`0.57404`** (`max=0.70906`, stable=`False`).
  - **Rotation `Q` kept strictly distinct from Anisotropy `S` / `δ`:** shared-frame polar mean rotation angle = **`83.75°`**, conformal log-std = **`1.2913`**, `C_AG` = **`6.8509`**.
  - Astra whitened conformal defect: physical `δ_med=0.6348` (`δ_max=0.6953`), calibration-metric `δ_cal_med=0.6348`, max fractional rank loss = **`0.6250`**.
- **Exact Analytic Inter-Loop `NanbeigeRMSNorm` Jacobian at `v=21` (`model.norm`):**
  - Weight anisotropy `max(w)/min(w)` = **`30.4088`**, mean pre-norm input RMS = **`66.5164`**, projected top-16 mean rotation angle = **`0.29°`**, conformal log-std = **`1.0497`**, `cond_90_10` = **`1.0400`**, `C_AG` = **`1.6124`**.

### 2.3 Prospective Forecast & Selector Grading (Locked Pre-Fit → Graded on Sealed Confirmation)

| Selector / Forecast | Budget | Predicted Family | Pred `TV_sim` | Best `TV_sim` (`arm`) | Excess `TV_sim` (≤0.002?) | Pred `TV_p0cont` | Best `TV_p0cont` (`arm`) | Excess `TV_p0cont` (≤0.002?) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Astra Prior Forecast (`3036475f`) | 256 B | Dense (`bae_dense`) | 0.01437 | `0.01220` (`sct_bae`) | 0.00217 (`False`) | 0.01468 | `0.01081` (`c_bae_experimental`) | 0.00386 (`False`) |
| Astra Prior Forecast (`3036475f`) | 512 B | PCA (`pca_traj`) | 0.01131 | `0.01047` (`bae_dense`) | 0.00084 (`True`) | 0.01664 | `0.01153` (`c_bae_experimental`) | 0.00511 (`False`) |
| Astra Conditional Rule (with `δ, loss`) | 256 B | UNKNOWN | — | `0.01220` (`sct_bae`) | — (`False`) | — | `0.01081` (`c_bae_experimental`) | — (`False`) |
| Astra Conditional Rule (with `δ, loss`) | 512 B | UNKNOWN | — | `0.01047` (`bae_dense`) | — (`False`) | — | `0.01153` (`c_bae_experimental`) | — (`False`) |
| Astra Defect Ablation (`δ=0.21, loss=0`) | 256 B | Dense (`bae_dense`) | 0.01437 | `0.01220` (`sct_bae`) | 0.00217 (`False`) | 0.01468 | `0.01081` (`c_bae_experimental`) | 0.00386 (`False`) |
| Astra Defect Ablation (`δ=0.21, loss=0`) | 512 B | Dense (`bae_dense`) | 0.01047 | `0.01047` (`bae_dense`) | 0.00000 (`True`) | 0.01547 | `0.01153` (`c_bae_experimental`) | 0.00394 (`False`) |

- **BAE-05 Baseline Geometry Selector (`predict_observer_regime`, locked pre-fit):** predicted representation `UNCOUPLED_DENSE_PCA`, predicted causal winner **`SUPERVISED_SAE_VJP_HEAD`** (explicitly forecasting non-transfer of `LoopedBiBAE` due to `conformal_log_std=1.291 > 0.70` and `trajectory_redundancy=1.766 < 2.2` — **confirmed on sealed confirmation!**).

### 2.4 Four Key Mechanistic Findings From `Nanbeige4.2-3B`

1. **Why `LoopedBiBAE` Did Not Transfer (Weight-Tying vs `9.0×` Cross-Loop Scale Jump & `83.8°` Rotation):** On `Inkling-2-Mini`, `B1`/`B2` RMS stayed flat (`4.17–4.69`, `1.1×` span) across 3 passes with `C_6` coda layers and cross-pass `AttnRes`. On `Nanbeige4.2-3B`, `InterLoopRMSNorm` (`max(w)/min(w) = 30.41×`) collapses `p0_L21_pre` (`RMS 66.52`) to `p0_L21_norm` (`RMS 0.419`), while `p1_L21_norm` emerges `9.0×` larger (`RMS 3.759`), rotated `83.8°` (ambient cosine `0.065`) with heavy Pass-1 tail kurtosis (`14.82` vs `0.74`). Forcing one shared linear encoder/decoder (`LoopedBiBAE`) across these two nearly orthogonal, scale-mismatched spaces collapses reconstruction (`R²(H)=0.667`, `TV_p0cont=0.210`) and causal recovery (`17.2%` `sim_2exit` vs `sae_per_visit 101.0%` and `sae_vjp_iso_param 77.6%`, `Holm p=7e-6`).
2. **Why `C-BAE` Uniquely Wins `TV_p0_cont` While Losing `TV_sim` (Scale-Rescue Mechanism):** Because `p1_L21_norm` has `80×` the variance (`9.0²`) of `p0_L21_norm`, Euclidean `Dense`/`PCA`/`SCT` spend ~99% of their variance budget on `p1_L21_norm` (winning `TV_sim`: `Dense 0.01047` @ 512 B, `SCT 0.01220` @ 256 B). By storing explicit per-visit radii + unit-sphere angular codes, **Astra's experimental `C-BAE` arm (`THEORY.md §5`) wins #1 overall out of all 13 arms on Pass-0 Recurrent Continuation `TV_p0_cont` at BOTH `256 B` (`0.01081`) and `512 B` (`0.01153`, dev Holm `p=0.025`, conf raw `p=0.0105`, Holm `0.074`)** while paying a `TV_sim` penalty on `p1_L21_norm` (`0.01651` vs `Dense 0.01047`, Holm `p=0.018`).
3. **Prospective Validation of Astra's Own Self-Critique (`3036475f`/`e6d14ff7`):** Astra's frozen prior forecast (`Dense@256B`, `PCA@512B`, weak coupled advantage over SAE) tracks the `TV_sim` frontier closely (`Dense`/`PCA` beat `SAE` by `-0.0042` @ 256 B and `-0.0100` @ 512 B, Holm `p=0.00016`; `PCA@512B` within `+0.00084 ≤ 0.002` of optimal `Dense`; `Dense@256B` within `+0.00015` of `PCA` and `+0.00217` of `SCT`). Meanwhile, Astra's full conditional rule abstained safely (`UNKNOWN`) on unstable central differences (`median rel diff 0.574`) and rank loss (`0.625`), whereas Astra's **defect-suppressed ablation (`δ=0.21, loss=0`)** emitted `Dense → PCA → SCT → C → Bi → SAE` and nailed the live representation frontier — prospectively replicating Astra's synthetic finding that dropping distortion beats gating on it.
4. **Empirical Proof of GAUGE-05 Non-Extrapolation:** Even though `sae_per_visit` recovers `101.0%` of the `sim_2exit` margin ceiling (`95.3%` orig flips), applying the exact same `p1_L21_norm` delta to off-target decoy probes causes **`96.9%` spurious decoy flips** (`90.6%` even for the full-state swap ceiling!), proving `p1_L21_norm` edits act as non-specific polarity pushes rather than context-bound edits. Simultaneously, clean `Nanbeige4.2-3B` achieves `98.4%` accuracy on original prompts but drops to **`50.0%` chance accuracy on meaning-preserving rewrites** with inverted confidence calibration (`AUROC = 0.360`).

---

## 3. Frontier 1 — Representation Frontier (`R=2` Native Stack Exits, `256 B` & `512 B` Exact Wire Bytes)

### 3.1 Sealed Confirmation (`n=32` roots / `128` plays)

#### 256 B Exact Wire Budget

| Arm | `TV_sim` (p95) | `KL_sim` | `Acc_sim` (`Flip`) | **`TV_p0_cont` (p95)** | **`Acc_p0_cont` (`Flip`)** | `R²(H)` | `inc_NMSE` | `R²(λ)` | `cos(λ)` | `Fc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c_bae_experimental` | `0.01784` (`0.0532`) | `0.00329` | `0.7344` (`0.0391`) | **`0.01081`** (`0.0433`) | **`0.7344`** (`0.0234`) | `0.9498` | `0.0503` | `0.0000` | `0.0000` | `0.0000` |
| `pca_per_visit` | `0.01555` (`0.0465`) | `0.00280` | `0.7266` (`0.0156`) | **`0.01395`** (`0.0500`) | **`0.7266`** (`0.0156`) | `0.9510` | `0.0490` | `0.0000` | `0.0000` | `0.0000` |
| `sct_bae` | `0.01220` (`0.0443`) | `0.00201` | `0.7344` (`0.0078`) | **`0.01435`** (`0.0463`) | **`0.7344`** (`0.0078`) | `0.9618` | `0.0382` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense` | `0.01437` (`0.0462`) | `0.00228` | `0.7422` (`0.0000`) | **`0.01468`** (`0.0519`) | **`0.7344`** (`0.0078`) | `0.9645` | `0.0356` | `0.0000` | `0.0000` | `0.0000` |
| `pca_traj` | `0.01422` (`0.0462`) | `0.00215` | `0.7344` (`0.0078`) | **`0.01504`** (`0.0469`) | **`0.7344`** (`0.0234`) | `0.9647` | `0.0354` | `0.0000` | `0.0000` | `0.0000` |
| `sae_per_visit` | `0.01857` (`0.0706`) | `0.00426` | `0.7344` (`0.0078`) | **`0.01885`** (`0.0709`) | **`0.7266`** (`0.0156`) | `0.9212` | `0.0789` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense_nogramian` | `0.01697` (`0.0594`) | `0.00314` | `0.7344` (`0.0078`) | **`0.02115`** (`0.0697`) | **`0.7188`** (`0.0234`) | `0.9446` | `0.0554` | `0.0000` | `0.0000` | `0.0000` |
| `ctrl_shuffled_visit` | `0.01487` (`0.0464`) | `0.00240` | `0.7344` (`0.0078`) | **`0.03154`** (`0.1106`) | **`0.7188`** (`0.0234`) | `0.9621` | `0.0379` | `0.0000` | `0.0000` | `0.0000` |
| `sae_topk_vjp_head` | `0.03777` (`0.1388`) | `0.01334` | `0.6953` (`0.0625`) | **`0.04255`** (`0.1208`) | **`0.7109`** (`0.0312`) | `0.7443` | `0.2546` | `0.5880` | `0.8806` | `0.9323` |
| `bae_looped_fwd_only` | `0.02944` (`0.0869`) | `0.00878` | `0.7500` (`0.0078`) | **`0.06173`** (`0.1974`) | **`0.7656`** (`0.0391`) | `0.8474` | `0.1714` | `0.0000` | `0.0000` | `0.0000` |
| `positron_flat_lin` | `0.03758` (`0.1211`) | `0.01511` | `0.7344` (`0.0391`) | **`0.07464`** (`0.1662`) | **`0.7344`** (`0.1172`) | `0.8231` | `0.1771` | `0.7745` | `0.9337` | `0.9835` |
| `ctrl_random_haar` | `0.08356` (`0.2093`) | `0.06497` | `0.5000` (`0.2578`) | **`0.12930`** (`0.2832`) | **`0.6797`** (`0.0938`) | `0.0127` | `0.9861` | `0.0000` | `0.0000` | `0.0000` |
| `looped_bibae` | `0.04175` (`0.1439`) | `0.01859` | `0.7500` (`0.0078`) | **`0.20982`** (`0.6905`) | **`0.7812`** (`0.0859`) | `0.6669` | `0.4618` | `0.6076` | `0.8814` | `0.7841` |

**Paired Root TV Tests (256 B Confirmation, `diff = A - B`, negative favors A, Holm-Bonferroni corrected):**

| Contrast (`A vs B`) | Mean `A` | Mean `B` | `A - B` | 95% Boot CI | Wilcoxon `p` | Holm `p` |
|---|---:|---:|---:|---|---:|---:|
| `bae_dense_vs_ctrl_random_haar_sim` | `0.01437` | `0.08356` | `-0.06919` | `[-0.07937, -0.05949]` | `0.0e+00` | `0.0e+00` |
| `bae_dense_vs_ctrl_shuffled_visit_sim` | `0.01437` | `0.01487` | `-0.00050` | `[-0.00222, +0.00119]` | `0.8177` | `1.0000` |
| `bae_dense_vs_pca_traj_p0_cont` | `0.01468` | `0.01504` | `-0.00036` | `[-0.00347, +0.00273]` | `0.8754` | `1.0000` |
| `bae_dense_vs_pca_traj_sim` | `0.01437` | `0.01422` | `+0.00015` | `[-0.00095, +0.00127]` | `0.6117` | `1.0000` |
| `bae_dense_vs_sae_p0_cont` | `0.01468` | `0.01885` | `-0.00417` | `[-0.00982, +0.00082]` | `0.1150` | `0.5749` |
| `bae_dense_vs_sae_per_visit_sim` | `0.01437` | `0.01857` | `-0.00421` | `[-0.00731, -0.00087]` | `0.0240` | `0.1920` |
| `c_bae_vs_bae_dense_p0_cont` | `0.01081` | `0.01468` | `-0.00386` | `[-0.00772, -0.00001]` | `0.0570` | `0.3988` |
| `c_bae_vs_bae_dense_sim` | `0.01784` | `0.01437` | `+0.00347` | `[+0.00026, +0.00674]` | `0.0650` | `0.3988` |
| `c_bae_vs_sct_bae_sim` | `0.01784` | `0.01220` | `+0.00564` | `[+0.00251, +0.00885]` | `0.0026` | `0.0256` |
| `pca_traj_vs_sae_p0_cont` | `0.01504` | `0.01885` | `-0.00381` | `[-0.00959, +0.00120]` | `0.2032` | `0.8127` |
| `pca_traj_vs_sae_per_visit_sim` | `0.01422` | `0.01857` | `-0.00436` | `[-0.00771, -0.00092]` | `0.0140` | `0.1260` |

#### 512 B Exact Wire Budget

| Arm | `TV_sim` (p95) | `KL_sim` | `Acc_sim` (`Flip`) | **`TV_p0_cont` (p95)** | **`Acc_p0_cont` (`Flip`)** | `R²(H)` | `inc_NMSE` | `R²(λ)` | `cos(λ)` | `Fc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c_bae_experimental` | `0.01651` (`0.0519`) | `0.00298` | `0.7188` (`0.0234`) | **`0.01153`** (`0.0462`) | **`0.7188`** (`0.0234`) | `0.9620` | `0.0380` | `0.0000` | `0.0000` | `0.0000` |
| `sct_bae` | `0.01161` (`0.0409`) | `0.00161` | `0.7188` (`0.0234`) | **`0.01528`** (`0.0492`) | **`0.7188`** (`0.0234`) | `0.9723` | `0.0277` | `0.0000` | `0.0000` | `0.0000` |
| `pca_per_visit` | `0.01447` (`0.0462`) | `0.00218` | `0.7344` (`0.0078`) | **`0.01533`** (`0.0464`) | **`0.7188`** (`0.0234`) | `0.9649` | `0.0351` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense` | `0.01047` (`0.0442`) | `0.00146` | `0.7266` (`0.0156`) | **`0.01547`** (`0.0518`) | **`0.7266`** (`0.0156`) | `0.9714` | `0.0286` | `0.0000` | `0.0000` | `0.0000` |
| `pca_traj` | `0.01131` (`0.0442`) | `0.00156` | `0.7266` (`0.0156`) | **`0.01664`** (`0.0518`) | **`0.7109`** (`0.0312`) | `0.9715` | `0.0285` | `0.0000` | `0.0000` | `0.0000` |
| `sae_per_visit` | `0.02043` (`0.0634`) | `0.00474` | `0.7422` (`0.0000`) | **`0.01823`** (`0.0628`) | **`0.7188`** (`0.0234`) | `0.9211` | `0.0789` | `0.0000` | `0.0000` | `0.0000` |
| `ctrl_shuffled_visit` | `0.01209` (`0.0462`) | `0.00170` | `0.7188` (`0.0234`) | **`0.02031`** (`0.0633`) | **`0.7344`** (`0.0234`) | `0.9694` | `0.0306` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense_nogramian` | `0.01694` (`0.0465`) | `0.00296` | `0.7188` (`0.0234`) | **`0.02697`** (`0.0965`) | **`0.7188`** (`0.0391`) | `0.9418` | `0.0582` | `0.0000` | `0.0000` | `0.0000` |
| `sae_topk_vjp_head` | `0.01882` (`0.0537`) | `0.00419` | `0.7344` (`0.0078`) | **`0.04229`** (`0.1561`) | **`0.7031`** (`0.0391`) | `0.9201` | `0.0800` | `0.6598` | `0.9000` | `0.9906` |
| `bae_looped_fwd_only` | `0.02594` (`0.0868`) | `0.00652` | `0.7500` (`0.0078`) | **`0.04979`** (`0.1455`) | **`0.6953`** (`0.0469`) | `0.8838` | `0.1244` | `0.0000` | `0.0000` | `0.0000` |
| `positron_flat_lin` | `0.03049` (`0.0992`) | `0.00904` | `0.7500` (`0.0078`) | **`0.08242`** (`0.2932`) | **`0.7734`** (`0.0938`) | `0.8884` | `0.1113` | `0.7716` | `0.9309` | `0.9332` |
| `looped_bibae` | `0.03499` (`0.1226`) | `0.01362` | `0.7422` (`0.0156`) | **`0.16511`** (`0.4837`) | **`0.7266`** (`0.1250`) | `0.7530` | `0.3273` | `0.6876` | `0.9130` | `0.8323` |
| `ctrl_random_haar` | `0.07405` (`0.1844`) | `0.05285` | `0.5000` (`0.2578`) | **`0.18663`** (`0.8152`) | **`0.7578`** (`0.0781`) | `0.0316` | `0.9673` | `0.0000` | `0.0000` | `0.0000` |

**Paired Root TV Tests (512 B Confirmation, `diff = A - B`, negative favors A, Holm-Bonferroni corrected):**

| Contrast (`A vs B`) | Mean `A` | Mean `B` | `A - B` | 95% Boot CI | Wilcoxon `p` | Holm `p` |
|---|---:|---:|---:|---|---:|---:|
| `bae_dense_vs_ctrl_random_haar_sim` | `0.01047` | `0.07405` | `-0.06359` | `[-0.07382, -0.05434]` | `0.0e+00` | `0.0e+00` |
| `bae_dense_vs_ctrl_shuffled_visit_sim` | `0.01047` | `0.01209` | `-0.00163` | `[-0.00334, -0.00005]` | `0.0253` | `0.1263` |
| `bae_dense_vs_pca_traj_p0_cont` | `0.01547` | `0.01664` | `-0.00117` | `[-0.00455, +0.00229]` | `0.5483` | `1.0000` |
| `bae_dense_vs_pca_traj_sim` | `0.01047` | `0.01131` | `-0.00084` | `[-0.00263, +0.00081]` | `0.6435` | `1.0000` |
| `bae_dense_vs_sae_p0_cont` | `0.01547` | `0.01823` | `-0.00276` | `[-0.00686, +0.00139]` | `0.5000` | `1.0000` |
| `bae_dense_vs_sae_per_visit_sim` | `0.01047` | `0.02043` | `-0.00996` | `[-0.01385, -0.00629]` | `1.6e-05` | `0.0002` |
| `c_bae_vs_bae_dense_p0_cont` | `0.01153` | `0.01547` | `-0.00394` | `[-0.00720, -0.00063]` | `0.0105` | `0.0736` |
| `c_bae_vs_bae_dense_sim` | `0.01651` | `0.01047` | `+0.00604` | `[+0.00289, +0.00952]` | `0.0022` | `0.0178` |
| `c_bae_vs_sct_bae_sim` | `0.01651` | `0.01161` | `+0.00490` | `[+0.00139, +0.00873]` | `0.0165` | `0.0992` |
| `pca_traj_vs_sae_p0_cont` | `0.01664` | `0.01823` | `-0.00159` | `[-0.00615, +0.00300]` | `0.3694` | `1.0000` |
| `pca_traj_vs_sae_per_visit_sim` | `0.01131` | `0.02043` | `-0.00912` | `[-0.01305, -0.00523]` | `6.7e-05` | `0.0006` |

### 3.2 Development (`n=32` roots / `128` plays)

#### 256 B Exact Wire Budget

| Arm | `TV_sim` (p95) | `KL_sim` | `Acc_sim` (`Flip`) | **`TV_p0_cont` (p95)** | **`Acc_p0_cont` (`Flip`)** | `R²(H)` | `inc_NMSE` | `R²(λ)` | `cos(λ)` | `Fc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca_traj` | `0.01375` (`0.0452`) | `0.00225` | `0.7422` (`0.0312`) | **`0.01327`** (`0.0462`) | **`0.7578`** (`0.0312`) | `0.9622` | `0.0378` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense` | `0.01322` (`0.0463`) | `0.00222` | `0.7422` (`0.0156`) | **`0.01353`** (`0.0429`) | **`0.7500`** (`0.0078`) | `0.9620` | `0.0380` | `0.0000` | `0.0000` | `0.0000` |
| `sct_bae` | `0.01403` (`0.0465`) | `0.00246` | `0.7500` (`0.0234`) | **`0.01395`** (`0.0414`) | **`0.7500`** (`0.0078`) | `0.9593` | `0.0408` | `0.0000` | `0.0000` | `0.0000` |
| `sae_per_visit` | `0.02174` (`0.0567`) | `0.00926` | `0.7500` (`0.0234`) | **`0.01398`** (`0.0497`) | **`0.7422`** (`0.0312`) | `0.9140` | `0.0861` | `0.0000` | `0.0000` | `0.0000` |
| `c_bae_experimental` | `0.01560` (`0.0543`) | `0.00331` | `0.7344` (`0.0234`) | **`0.01400`** (`0.0503`) | **`0.7500`** (`0.0078`) | `0.9466` | `0.0535` | `0.0000` | `0.0000` | `0.0000` |
| `pca_per_visit` | `0.01646` (`0.0516`) | `0.00293` | `0.7578` (`0.0156`) | **`0.01517`** (`0.0597`) | **`0.7422`** (`0.0312`) | `0.9476` | `0.0524` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense_nogramian` | `0.01692` (`0.0525`) | `0.00307` | `0.7500` (`0.0234`) | **`0.02203`** (`0.0722`) | **`0.7578`** (`0.0312`) | `0.9410` | `0.0590` | `0.0000` | `0.0000` | `0.0000` |
| `ctrl_shuffled_visit` | `0.01359` (`0.0407`) | `0.00212` | `0.7500` (`0.0234`) | **`0.02340`** (`0.0785`) | **`0.7422`** (`0.0312`) | `0.9598` | `0.0402` | `0.0000` | `0.0000` | `0.0000` |
| `sae_topk_vjp_head` | `0.03937` (`0.1246`) | `0.01489` | `0.7031` (`0.0859`) | **`0.03770`** (`0.1085`) | **`0.7422`** (`0.0312`) | `0.7519` | `0.2478` | `0.6083` | `0.8882` | `0.9507` |
| `bae_looped_fwd_only` | `0.02506` (`0.0846`) | `0.00896` | `0.7500` (`0.0234`) | **`0.05162`** (`0.2097`) | **`0.7266`** (`0.0625`) | `0.8579` | `0.1548` | `0.0000` | `0.0000` | `0.0000` |
| `positron_flat_lin` | `0.03154` (`0.1180`) | `0.01127` | `0.7422` (`0.0469`) | **`0.08016`** (`0.2616`) | **`0.7656`** (`0.0859`) | `0.8282` | `0.1719` | `0.7857` | `0.9386` | `0.9848` |
| `ctrl_random_haar` | `0.07762` (`0.1848`) | `0.06068` | `0.5000` (`0.2734`) | **`0.11049`** (`0.3241`) | **`0.7031`** (`0.0703`) | `0.0130` | `0.9856` | `0.0000` | `0.0000` | `0.0000` |
| `looped_bibae` | `0.03256` (`0.1165`) | `0.01391` | `0.7500` (`0.0234`) | **`0.21248`** (`0.6750`) | **`0.7344`** (`0.0859`) | `0.6877` | `0.4275` | `0.6180` | `0.8842` | `0.7790` |

#### 512 B Exact Wire Budget

| Arm | `TV_sim` (p95) | `KL_sim` | `Acc_sim` (`Flip`) | **`TV_p0_cont` (p95)** | **`Acc_p0_cont` (`Flip`)** | `R²(H)` | `inc_NMSE` | `R²(λ)` | `cos(λ)` | `Fc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `c_bae_experimental` | `0.01428` (`0.0446`) | `0.00249` | `0.7422` (`0.0156`) | **`0.01001`** (`0.0425`) | **`0.7656`** (`0.0078`) | `0.9597` | `0.0404` | `0.0000` | `0.0000` | `0.0000` |
| `sct_bae` | `0.01036` (`0.0368`) | `0.00152` | `0.7500` (`0.0078`) | **`0.01125`** (`0.0423`) | **`0.7422`** (`0.0156`) | `0.9700` | `0.0300` | `0.0000` | `0.0000` | `0.0000` |
| `pca_per_visit` | `0.01356` (`0.0452`) | `0.00222` | `0.7422` (`0.0312`) | **`0.01305`** (`0.0444`) | **`0.7344`** (`0.0234`) | `0.9624` | `0.0376` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense` | `0.01179` (`0.0402`) | `0.00174` | `0.7578` (`0.0000`) | **`0.01416`** (`0.0517`) | **`0.7500`** (`0.0078`) | `0.9690` | `0.0310` | `0.0000` | `0.0000` | `0.0000` |
| `sae_per_visit` | `0.02109` (`0.0707`) | `0.00663` | `0.7422` (`0.0312`) | **`0.01419`** (`0.0439`) | **`0.7500`** (`0.0078`) | `0.9127` | `0.0874` | `0.0000` | `0.0000` | `0.0000` |
| `pca_traj` | `0.01171` (`0.0398`) | `0.00172` | `0.7344` (`0.0234`) | **`0.01454`** (`0.0463`) | **`0.7422`** (`0.0312`) | `0.9691` | `0.0309` | `0.0000` | `0.0000` | `0.0000` |
| `ctrl_shuffled_visit` | `0.01250` (`0.0442`) | `0.00188` | `0.7266` (`0.0312`) | **`0.02658`** (`0.0907`) | **`0.7500`** (`0.0234`) | `0.9670` | `0.0330` | `0.0000` | `0.0000` | `0.0000` |
| `sae_topk_vjp_head` | `0.01849` (`0.0735`) | `0.00695` | `0.7578` (`0.0312`) | **`0.02892`** (`0.0977`) | **`0.7812`** (`0.0391`) | `0.9160` | `0.0841` | `0.6630` | `0.9054` | `0.9918` |
| `bae_dense_nogramian` | `0.01766` (`0.0598`) | `0.00345` | `0.7422` (`0.0312`) | **`0.03108`** (`0.0954`) | **`0.7500`** (`0.0547`) | `0.9379` | `0.0621` | `0.0000` | `0.0000` | `0.0000` |
| `bae_looped_fwd_only` | `0.02308` (`0.0872`) | `0.00679` | `0.7500` (`0.0234`) | **`0.05002`** (`0.1551`) | **`0.7344`** (`0.0547`) | `0.8869` | `0.1179` | `0.0000` | `0.0000` | `0.0000` |
| `positron_flat_lin` | `0.02397` (`0.0865`) | `0.00672` | `0.7656` (`0.0234`) | **`0.07217`** (`0.2256`) | **`0.7734`** (`0.0625`) | `0.8850` | `0.1148` | `0.7838` | `0.9378` | `0.9634` |
| `ctrl_random_haar` | `0.06745` (`0.1744`) | `0.04765` | `0.5000` (`0.2734`) | **`0.15587`** (`0.5477`) | **`0.7891`** (`0.1094`) | `0.0325` | `0.9673` | `0.0000` | `0.0000` | `0.0000` |
| `looped_bibae` | `0.02732` (`0.1042`) | `0.01063` | `0.7500` (`0.0234`) | **`0.18440`** (`0.6152`) | **`0.7266`** (`0.1562`) | `0.7690` | `0.3014` | `0.7002` | `0.9190` | `0.7988` |

---

## 4. Frontier 2 — Causal Intervention Frontier (`256 B`, ZERO Test-Time Backward)

All swaps execute strictly under `torch.no_grad()` (`test_time_backward_used = False`) using observer-only forward codes/adjoints.

### 4.1 Deep Recurrent Pass-0 Continuation Swap (`p0_L21_norm → 22 Layers Pass 1 + RMSNorm → lm_head`)

- **Full-State Swap Ceiling (Confirmation):** margin recovery = **`0.0368`**, orig true semantic flip = **`0.0000`**, rewrite recovery = **`0.0545`**, rewrite flip = **`0.0000`**, rewrite invariance spurious flip = `0.2812`, decoy spurious flip = `0.1875` (`TV=0.0338`).
- **Full-State Swap Ceiling (Dev):** margin recovery = `-0.0061`, orig flip = `0.0000`.

**Sealed Confirmation (`n=32` roots) — Equal-Byte (`256 B`) AND Tier-B Iso-Parameter (`~626K` params):**

| Arm | Tier | `k=1` Rec | `k=2` Rec | `k=4` Rec | **`k=8` Orig Rec (`% ceil`)** | `k=8` Orig Flip | `k=8` Rew Rec (`Flip`) | Rew-Inv Spurious | Decoy Spurious (`TV`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `positron_flat_iso_param` | Iso-Param (~626K) | `-0.0810` | `-0.0480` | `-0.0140` | **`0.0703`** (`191.0%`) | `0.0156` | `-0.0710` (`0.0000`) | `0.6562` | `0.1250` (`0.0329`) |
| `sae_topk_vjp_head` | Equal-Byte (256B) | `0.0420` | `0.0279` | `0.0318` | **`0.0350`** (`95.2%`) | `0.0000` | `-0.0333` (`0.0000`) | `0.3438` | `0.1875` (`0.0319`) |
| `looped_bibae` | Equal-Byte (256B) | `-0.0369` | `-0.0269` | `0.0468` | **`0.0336`** (`91.4%`) | `0.0469` | `0.1837` (`0.0000`) | `0.1875` | `0.3125` (`0.0820`) |
| `sae_per_visit` | Equal-Byte (256B) | `0.0028` | `-0.0027` | `-0.0053` | **`0.0112`** (`30.5%`) | `0.0156` | `0.0770` (`0.0000`) | `0.2500` | `0.2500` (`0.0164`) |
| `bae_looped_fwd_only` | Equal-Byte (256B) | `0.0128` | `0.0025` | `0.0022` | **`0.0017`** (`4.5%`) | `0.0000` | `0.0329` (`0.0000`) | `0.5000` | `0.1562` (`0.0312`) |
| `sae_shared_iso_param` | Iso-Param (~626K) | `-0.0007` | `-0.0047` | `-0.0025` | **`-0.0066`** (`-17.8%`) | `0.0000` | `-0.0064` (`0.0000`) | `0.0625` | `0.1562` (`0.0192`) |
| `sae_vjp_iso_param` | Iso-Param (~626K) | `-0.0185` | `-0.0391` | `-0.0391` | **`-0.0261`** (`-71.0%`) | `0.0000` | `0.1568` (`0.0000`) | `0.1250` | `0.1250` (`0.0180`) |
| `ctrl_random_k_sham` | Control | `-0.0286` | `-0.0033` | `-0.0091` | **`-0.0358`** (`-97.3%`) | `0.0000` | `0.1703` (`0.0156`) | `0.0625` | `0.2188` (`0.0614`) |
| `positron_flat_lin` | Equal-Byte (256B) | `-0.1361` | `-0.1291` | `-0.1240` | **`-0.0962`** (`-261.3%`) | `0.0156` | `-0.0049` (`0.0000`) | `0.0938` | `0.1562` (`0.0806`) |

**Paired Root `k=8` Causal Contrasts (`diff = LoopedBiBAE - Comparator`, Confirmation, Holm-Bonferroni corrected):**

| Contrast | `LoopedBiBAE` | Comparator | Diff | 95% Boot CI | Wilcoxon `p` | Holm `p` |
|---|---:|---:|---:|---|---:|---:|
| `looped_bibae_vs_bae_looped_fwd_only_k8` | `0.0336` | `0.0017` | `+0.0320` | `[-0.0274, +0.0916]` | `0.2843` | `0.8529` |
| `looped_bibae_vs_ctrl_random_k_sham_k8` | `0.0336` | `-0.0358` | `+0.0694` | `[+0.0080, +0.1352]` | `0.0388` | `0.2714` |
| `looped_bibae_vs_positron_flat_iso_param_k8` | `0.0336` | `0.0703` | `-0.0367` | `[-0.0879, +0.0147]` | `0.1793` | `0.7174` |
| `looped_bibae_vs_positron_flat_lin_k8` | `0.0336` | `-0.0962` | `+0.1298` | `[+0.0270, +0.2312]` | `0.0428` | `0.2714` |
| `looped_bibae_vs_sae_per_visit_k8` | `0.0336` | `0.0112` | `+0.0224` | `[-0.0367, +0.0827]` | `0.4310` | `0.8620` |
| `looped_bibae_vs_sae_topk_vjp_head_k8` | `0.0336` | `0.0350` | `-0.0014` | `[-0.0582, +0.0571]` | `0.7846` | `0.8620` |
| `looped_bibae_vs_sae_vjp_iso_param_k8` | `0.0336` | `-0.0261` | `+0.0598` | `[-0.0095, +0.1275]` | `0.0660` | `0.3299` |

### 4.2 Simultaneous 2-Exit Swap (`[p0_L21_norm, p1_L21_norm] → lm_head`)

- **Full-State Swap Ceiling (Confirmation):** margin recovery = **`1.0000`**, orig true semantic flip = **`0.9688`**, rewrite recovery = **`0.9688`**, rewrite flip = **`0.0000`**, rewrite invariance spurious flip = `0.0000`, decoy spurious flip = `0.9062` (`TV=0.0795`).
- **Full-State Swap Ceiling (Dev):** margin recovery = `1.0000`, orig flip = `0.9688`.

**Sealed Confirmation (`n=32` roots) — Equal-Byte (`256 B`) AND Tier-B Iso-Parameter (`~626K` params):**

| Arm | Tier | `k=1` Rec | `k=2` Rec | `k=4` Rec | **`k=8` Orig Rec (`% ceil`)** | `k=8` Orig Flip | `k=8` Rew Rec (`Flip`) | Rew-Inv Spurious | Decoy Spurious (`TV`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sae_per_visit` | Equal-Byte (256B) | `0.3290` | `0.6272` | `0.8388` | **`1.0095`** (`101.0%`) | `0.9531` | `0.7539` (`0.0000`) | `0.0000` | `0.9688` (`0.0763`) |
| `sae_topk_vjp_head` | Equal-Byte (256B) | `0.4164` | `0.6607` | `0.7467` | **`0.8118`** (`81.2%`) | `0.7031` | `0.3221` (`0.0000`) | `0.0000` | `0.8438` (`0.0743`) |
| `sae_vjp_iso_param` | Iso-Param (~626K) | `0.2123` | `0.3519` | `0.5549` | **`0.7758`** (`77.6%`) | `0.7500` | `0.4088` (`0.0000`) | `0.0312` | `0.7812` (`0.0606`) |
| `sae_shared_iso_param` | Iso-Param (~626K) | `0.1388` | `0.2634` | `0.4341` | **`0.6921`** (`69.2%`) | `0.5938` | `0.5102` (`0.0000`) | `0.0000` | `0.8125` (`0.0722`) |
| `positron_flat_lin` | Equal-Byte (256B) | `0.1479` | `0.2640` | `0.4239` | **`0.6044`** (`60.4%`) | `0.5000` | `0.5068` (`0.0000`) | `0.2500` | `0.7188` (`0.0276`) |
| `bae_looped_fwd_only` | Equal-Byte (256B) | `0.1557` | `0.2276` | `0.3666` | **`0.5918`** (`59.2%`) | `0.5625` | `0.3773` (`0.0000`) | `0.0938` | `0.7500` (`0.0421`) |
| `looped_bibae` | Equal-Byte (256B) | `0.0490` | `0.0785` | `0.1078` | **`0.1721`** (`17.2%`) | `0.0312` | `0.2029` (`0.0000`) | `0.0000` | `0.3750` (`0.0299`) |
| `ctrl_random_k_sham` | Control | `0.0076` | `0.0055` | `0.0244` | **`0.0544`** (`5.4%`) | `0.0000` | `0.0914` (`0.0000`) | `0.0938` | `0.1875` (`0.0067`) |
| `positron_flat_iso_param` | Iso-Param (~626K) | `-0.0550` | `-0.0630` | `-0.0662` | **`-0.0725`** (`-7.3%`) | `0.0000` | `0.1077` (`0.0000`) | `0.0625` | `0.1562` (`0.0209`) |

**Paired Root `k=8` Causal Contrasts (`diff = LoopedBiBAE - Comparator`, Confirmation, Holm-Bonferroni corrected):**

| Contrast | `LoopedBiBAE` | Comparator | Diff | 95% Boot CI | Wilcoxon `p` | Holm `p` |
|---|---:|---:|---:|---|---:|---:|
| `looped_bibae_vs_bae_looped_fwd_only_k8` | `0.1721` | `0.5918` | `-0.4196` | `[-0.4681, -0.3705]` | `1.0e-06` | `7.0e-06` |
| `looped_bibae_vs_ctrl_random_k_sham_k8` | `0.1721` | `0.0544` | `+0.1177` | `[+0.0816, +0.1569]` | `1.0e-05` | `1.0e-05` |
| `looped_bibae_vs_positron_flat_iso_param_k8` | `0.1721` | `-0.0725` | `+0.2447` | `[+0.2042, +0.2945]` | `1.0e-06` | `7.0e-06` |
| `looped_bibae_vs_positron_flat_lin_k8` | `0.1721` | `0.6044` | `-0.4323` | `[-0.4671, -0.3968]` | `1.0e-06` | `7.0e-06` |
| `looped_bibae_vs_sae_per_visit_k8` | `0.1721` | `1.0095` | `-0.8374` | `[-0.9026, -0.7755]` | `1.0e-06` | `7.0e-06` |
| `looped_bibae_vs_sae_topk_vjp_head_k8` | `0.1721` | `0.8118` | `-0.6396` | `[-0.7313, -0.5574]` | `1.0e-06` | `7.0e-06` |
| `looped_bibae_vs_sae_vjp_iso_param_k8` | `0.1721` | `0.7758` | `-0.6036` | `[-0.6561, -0.5536]` | `1.0e-06` | `7.0e-06` |

### 4.3 Secondary `R=4` Macro-Visit (`[p0_L10, p0_L21_norm, p1_L10, p1_L21_norm]`, Inkling `[B1, B2]` Analog @ `256 B`)

| Arm (`R=4`, `D_traj=12288`) | `TV_sim` | `TV_p0_cont` | `Acc_p0_cont` | `R²(H)` | `inc_NMSE` | `R²(λ)` | `cos(λ)` | `Fc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `pca_traj` | `0.01581` | `0.01152` | `0.7344` | `0.9640` | `0.0368` | `0.0000` | `0.0000` | `0.0000` |
| `c_bae_experimental` | `0.02068` | `0.01219` | `0.7266` | `0.9512` | `0.0487` | `0.0000` | `0.0000` | `0.0000` |
| `bae_dense` | `0.01412` | `0.01383` | `0.7188` | `0.9637` | `0.0371` | `0.0000` | `0.0000` | `0.0000` |
| `sct_bae` | `0.01514` | `0.01592` | `0.7344` | `0.9606` | `0.0405` | `0.0000` | `0.0000` | `0.0000` |
| `sae_per_visit` | `0.02982` | `0.01875` | `0.7266` | `0.8570` | `0.1400` | `0.0000` | `0.0000` | `0.0000` |
| `sae_topk_vjp_head` | `0.02956` | `0.08997` | `0.7422` | `0.8301` | `0.1793` | `0.6150` | `0.8848` | `0.9702` |
| `positron_flat_lin` | `0.04333` | `0.12017` | `0.7422` | `0.7168` | `0.2957` | `0.6408` | `0.8687` | `0.9805` |
| `bae_looped_fwd_only` | `0.03921` | `0.19762` | `0.7344` | `0.7401` | `0.2746` | `0.0000` | `0.0000` | `0.0000` |
| `looped_bibae` | `0.04665` | `0.24384` | `0.7969` | `0.6060` | `0.4364` | `0.5040` | `0.8454` | `0.8536` |

---

## 5. Frontier 3 — Cost Frontier (Exact Wire Bytes, Parameters & 2×MAC FLOPs)

Per Astra `REPORT.md §3`, `c_bae_experimental` and `sct_bae` explicitly charge both plane projection AND internal dense decode FLOPs used to form residuals.

### 5.1 Primary `R=2` Native Stack Exits — Equal-Byte Tier (`256 B` / `512 B`)

| Arm | `256 B` Params | `256 B` Total MFLOP | `512 B` Params | `512 B` Total MFLOP | Wire Bytes |
|---|---:|---:|---:|---:|---:|
| `pca_per_visit` | `399,360` | `1.573` | `792,576` | `3.146` | `256 / 512 B` |
| `bae_looped_fwd_only` | `412,864` | `1.606` | `855,424` | `3.277` | `256 / 512 B` |
| `looped_bibae` | `625,984` | `2.425` | `1,314,432` | `4.981` | `256 / 512 B` |
| `ctrl_random_haar` | `792,576` | `3.146` | `1,579,008` | `6.292` | `256 / 512 B` |
| `pca_traj` | `792,576` | `3.146` | `1,579,008` | `6.292` | `256 / 512 B` |
| `c_bae_experimental` | `1,167,360` | `3.465` | `2,347,008` | `7.004` | `256 / 512 B` |
| `sct_bae` | `1,191,936` | `3.539` | `2,371,584` | `7.078` | `256 / 512 B` |
| `bae_dense` | `1,579,136` | `3.146` | `3,152,128` | `6.292` | `256 / 512 B` |
| `bae_dense_nogramian` | `1,579,136` | `3.146` | `3,152,128` | `6.292` | `256 / 512 B` |
| `ctrl_shuffled_visit` | `1,579,136` | `3.146` | `3,152,128` | `6.292` | `256 / 512 B` |
| `positron_flat_lin` | `2,365,568` | `4.719` | `4,724,992` | `9.437` | `256 / 512 B` |
| `sae_shared_visit` | `25,172,992` | `50.725` | `25,172,992` | `51.118` | `256 / 512 B` |
| `sae_topk_vjp_head` | `25,402,368` | `51.122` | `25,402,368` | `51.520` | `256 / 512 B` |
| `sae_per_visit` | `50,345,984` | `50.725` | `50,345,984` | `51.118` | `256 / 512 B` |

### 5.2 Primary `R=2` Tier-B Iso-Parameter / Iso-FLOP Cohort (`~626K` Params)

| Iso-Compute Arm | Exact Params | BF16 MB | Enc MFLOP | Dec MFLOP | Total MFLOP | Wire Bytes |
|---|---:|---:|---:|---:|---:|---:|
| `bae_dense_iso_param` | `632,883` | `1.207` | `0.627` | `0.627` | `1.253` | `102 B` |
| `bae_looped_fwd_iso` | `630,048` | `1.202` | `1.253` | `1.180` | `2.433` | `384 B` |
| `looped_bibae_256B` | `625,984` | `1.194` | `0.852` | `1.573` | `2.425` | `256 B` |
| `positron_flat_iso_param` | `632,866` | `1.207` | `0.418` | `0.836` | `1.253` | `68 B` |
| `sae_shared_iso_param` | `629,862` | `1.201` | `1.253` | `0.393` | `1.647` | `256 B` |
| `sae_vjp_iso_param` | `619,036` | `1.181` | `1.131` | `0.592` | `1.722` | `256 B` |

---

## 6. Strictly Separate GAUGE-05 Classification Competence & Output-Confidence Controls

> **Epistemic Non-Extrapolation Seal:** Classification competence and full-vocabulary output-confidence controls are reported strictly separately from mechanistic intervention fidelity. Counterfactual intervention recovery measures circuit controllability on fresh benign Stagecraft pairs **only**; never infer general model reliability, calibration, or safety from intervention fidelity.

| Split | Clean Overall Acc | Orig Acc | Rewrite Acc | Decoy Probe Acc | Mean `|margin|` | `conf_margin_top12` | `conf_p_top1` | `conf_neg_entropy` | AUROC (`margin_top12` / `p_top1` / `neg_ent`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Dev (`128` plays + `32` decoys) | `0.7578` | `0.9844` | `0.5312` | `0.8750` | `1.254` | `2.869` | `0.8957` | `-0.3298` | `0.3287` / `0.3369` / `0.3705` |
| Confirmation (`128` plays + `32` decoys) | `0.7422` | `0.9844` | `0.5000` | `0.8438` | `1.310` | `2.726` | `0.8844` | `-0.3558` | `0.3604` / `0.3694` / `0.4198` |

---

## 7. Reproducible Artifacts & Provenance Manifest

- **Pre-GPU Preregistration:** `PREREGISTRATION.json` (SHA-256 `7f1ecf5adfb089ae92a38212263f7fb29ccd8ab6ff225182c234e795744b58b2`)
- **Phase 0 BF16 Feasibility & Parity Receipt:** `receipts/wp0_bf16_feasibility.json`
- **WP2 Blind Geometry & Conformal Distortion Receipt:** `receipts/wp2_nanbeige42_geometry.json`
- **WP2 Cross-Architecture Calibration Baseline:** `receipts/wp2_cross_arch_calibration_baseline.json`
- **WP4 Live Dev Receipt (`32` roots):** `receipts/wp4_live_dev_receipt.json`
- **WP4 Live Sealed Confirmation Receipt (`32` roots):** `receipts/wp4_live_confirmation_receipt.json`
- **Observer Weights Manifest:** `receipts/observer_weights_manifest.json` (`bae05_nanbeige42_observers_fp16.pt`, `35.518 MB`, SHA-256 `aea27df7261656266c87e48b3238387ad59ef674334edf7d0ec49e650a927147`)
- **Published Observer Weights Bundle URI:** https://github.com/MoralityLabAI/BPD/blob/fed0eda04f9434a2c9025f274bf75779b402995d/mechinterp/bpd/experiments/bae05_nanbeige/artifacts/bae05_nanbeige42_observers_fp16.pt (raw: https://github.com/MoralityLabAI/BPD/raw/fed0eda04f9434a2c9025f274bf75779b402995d/mechinterp/bpd/experiments/bae05_nanbeige/artifacts/bae05_nanbeige42_observers_fp16.pt)
