# BEHOLDER-GLN-QUAL-01 Verdict: CPU-Only Qualification of `constantterm/gln` Diagnostics on Real Looped-Model Activation Banks

**Verdict:** **`CONDITIONAL_GO_FOR_COMPLEMENTARY_BEHOLDER_FEATURES / MIXED_CODEC_EXPLANATION / SMALL_N_AND_EVALMATH_HOLD`**
(`confirmation_authorized = false`, `gpu_vram_mib = 0.0`, `torch_cuda_initialized = false`, `paid_compute_usd = 0.0`, `protected_sealed_reserves_reads = 0`, `pytest = 8/8 PASS`)

**Pinned Integrity Anchors:**
- Base branch & blueprint: `BEHOLDER-HIVE-02 @ 1df4595bc3c46671ec05e2db5316c45136761ab5`
- Unmodified `evalmath_preflight.py`: exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` (`8/8` `nb43_dev` contrasts executed via strict CLI subprocess -> `8/8` `BLOCKED`)
- Real activation sources (`17` audited read-only files, `0` copies committed, `0/13` `PROTECTED_SEALED_RESERVES_13` reads, `0` `nietzsche_key_01_work/splits/confirm_*` reads):
  1. `Nanbeige4.3-3B` (`nb43`, `500/100/200` roots × `6` visits × `3072d` + exact frozen `lm_head_tf` & `norm_weight`)
  2. `Inkling-2-Mini` (`inky_ndif`, `64/32/48` roots × `6` visits × `2304d`, 3-pass NDIF)
  3. `Basil-1B` BF16 (`basil_1b`, `96/72/72` roots × `6` visits × `2048d` + `6×6` dual-clock `diff_block_mean`, strictly dev-only)
  4. `Dory 1.0-4B` (`dory_1.0_4b`, `12/16/16` quads × `4` visits × `2560d`, strictly dev-only)
  5. `Huginn-0125` (`huginn_0125`, `12/16/16` quads × `4` visits × `5280d`, strictly dev-only)
- `CENTIPEDE` `confirm` splits (`nb43_full_confirm_confirm.npz`, `inky_ndif_full_confirm.npz`) explicitly labeled **`EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`** (`confirmation_authorized = false`).

---

## 1. Direct Answer to the Core Question

> **Do the three `constantterm/gln` diagnostics (`GLN_PCURV` BPD #459, `GLN_NONNORMAL` TGR #10, `GLN_HNSLOPE` BPD #460) explain real model failures, apparent-vs-real convergence, and BAE compression losses better than PCA, Jacobian norms, and existing BAE/Beholder measures?**

**Yes — as complementary, gauge-invariant/dimensionless features on well-populated trajectories, OOD family shifts, cross-architecture transfer, and oblique `BiBAE_Positron` compression distortion; NO as standalone drop-in replacements for linear `PCA+Ridge` on single-model in-distribution tasks, readout-blind codec MSE/verdict-flip prediction, or tiny-N (`12`-quad) regimes.**

| Domain / Test | Primary Finding | Key Verified Metric (`Δ`, 95% Root-Cluster CI, Holm $p$) | Qualification Decision |
|---|---|---|---|
| **1. `Nanbeige4.3-3B` Failure & Apparent Convergence** (`dev N=100` / `confirm N=200` roots) | `BASE_ALL + GLN_TRIO` beats `BASE_ALL` on **12/12** target×split pairs (`WIN`); `PCA_RIDGE + GLN_TRIO` **breaks `BEHOLDER-HIVE-02`'s hardest single-model ceiling** `CTRL_cheap_pca_ridge` on `terminal_failure`, `premature_convergence`, & `early_v0_to_v2`! | `confirm terminal_failure`: `BASE+GLN` `0.9231 vs 0.8911` (`+0.0320`, `[+0.0225, +0.0407]`, `pH=0.0045` **WIN**); `PCA_RIDGE+GLN` `0.9623 vs 0.9478` (`+0.0145`, `[+0.0079, +0.0219]`, `pH=0.0045` **WIN**; `1-Br +0.0095`, `pH<1e-4` **WIN**) | **GO (Complementary Head / Feature Channel)** |
| **2. Early-Warning Before Pass 1 (`nb43` `v0..v2` / `v0..v4`)** | `GLN_NONNORMAL` beats `BASE_JACOBIAN` on both `v0..v4` (`+0.0351` dev / `+0.0278` confirm, `pH<=0.009`) and `v0..v2` (`+0.0326` confirm, `pH=0.0045`); `GLN_HNSLOPE` beats `BASE_PCA` on `v0..v2` (`+0.0737` dev / `+0.0545` confirm, `pH=0.0045`). | `confirm early_v0_to_v2`: `PCA_RIDGE+GLN` `0.9066 vs 0.8933` (`+0.0133`, `pH=0.032` **WIN**); `REF_output_confidence` only `0.6762`. | **GO (Early-Exit / Pass-0 Monitor)** |
| **3. Cross-Architecture Transfer (`NB43 3072d 2-pass -> INKY 2304d 3-pass`, 0 target labels)** | Standard baselines transfer near chance (`AUC 0.50–0.59`); dimensionless `GLN_HNSLOPE` & `GLN_TRIO` transfer strongly with **zero target labels** (`zero_shot_unsupervised_norm`). | `terminal_failure`: `GLN_TRIO` `0.7520` dev / `0.6680` cf (`GLN_HNSLOPE` `0.7447 / 0.7054`) vs `BASE_PCA` `0.5218 / 0.5061` (`+0.223/+0.199`, `pH=0.004` **WIN**); `premature_convergence`: `GLN_HNSLOPE` `0.7594 / 0.7527` (`+0.254/+0.248`, `pH=0.004` **WIN**). *(Caveat: `zero_shot_raw` needs target norm alignment for `GLN_NONNORMAL` Brier.)* | **STRONG GO (Multi-Arch Beholder-E Backbone)** |
| **4. `Basil-1B` OOD Unseen-Family Shift (`dev_unseen_72`, 72 roots)** | On `dev_seen_72`, `CTRL_cheap_pca_ridge` (`0.9282`) & `BASE_JACOBIAN` (`0.9012`) lead (dual-clock `GLN_NONNORMAL` ties at `0.9020`). On **OOD `dev_unseen_72`**, EVERY baseline collapses (`BASE_ALL 0.147–0.178`, `PCA_RIDGE 0.338`) while `GLN_HNSLOPE` (`0.821–0.839`) & `GLN_TRIO` (`0.721`, `1-Br 0.714`) survive! | `dev_unseen_72` prefill: `GLN_TRIO vs BASE_ALL` **`+0.5745`** (`[+0.392, +0.758]`, `pH=0.0045` **WIN**); `PCA_RIDGE+GLN vs PCA_RIDGE` **`+0.4232`** (`pH=0.0045` **WIN**). *(Caveat: `GLN_HNSLOPE` OOD threshold shifts; `ECE=0.514`.)* | **GO (OOD Shift Guard)** |
| **5. `Inkling-2-Mini` Small-N (`52` train roots)** | `BASE+GLN` wins on `terminal_failure` (`+0.0484`, `pH=0.027` dev; `1-Br +0.0076`, `pH=0.0008` cf) & `margin_regression` (`+0.0210`, `pH=0.048` dev), **but 343-feature concatenation overfits** on `premature_vs_resolve` & `early_v0_to_v4` (`LOSS` vs `BASE_BAE_EXISTING` & `PCA_RIDGE`). | `confirm premature_vs_resolve`: `PCA_RIDGE+GLN vs PCA_RIDGE` **`-0.0673`** (`pH=0.0045` **LOSS**). | **CONDITIONAL (Needs Feature Pruning / Selection at Small N)** |
| **6. Target Suite 2 — Real `64 B` Codec Causal TV Distortion (BPD #460)** | **Decisive WIN on oblique `BiBAE_Positron`** across both `nb43` and `inky` (where Pythagorean orthogonality breaks), **but MIXED / NULL / LOSS** on orthogonal readout-blind codecs (`PCA`, `SAE_topk`, `BAE_fwd`), and `BASE_JACOBIAN` dominates verdict-flip prediction (`AUC 0.78–0.90` vs `0.40–0.64`). | `BiBAE_Positron` `v5 TV`: `nb43 dev dRho=+0.1193` (`pH=0.0025` **WIN**), `inky dev dRho=+0.4587` (`pH=0.0025` **WIN**); **but** `inky BAE_fwd` `CODEC_GLN_HNSLOPE vs CODEC_RAW_MSE`: **`-0.3249`** (`pH=0.0025` **LOSS**). | **SCOPED GO (Oblique Codecs Only; Not Readout-Blind MSE Replacement)** |
| **7. `Dory 1.0-4B` & `Huginn-0125` (`12` train quads)** | **Honest Banked Negatives:** `Dory` overfits severely on `12` quads (`dev_unseen` `BASE+GLN vs BASE` `-0.1010`, `pH=0.048` **LOSS**); `Huginn` predicts `NO` on `100%` of probes (`AUC 0.42–0.59` across ALL 12 methods including `REF_output_confidence`). | `Dory dev_unseen all`: `dAUC=-0.1010` (`pH=0.048` **LOSS**); `Huginn` all contrasts **NULL** (`pH=1.00`). | **NO-GO / HOLD (Small-N & Degenerate Model Output Regime)** |
| **8. Target Suite 3 — Unmodified `EvalMath` & `MAM-02` 3D Frontier** | `MAM-02` certified 3D frontier on `nb43` is strictly **`['CTRL_cheap_pca_ridge', 'PCA_RIDGE_PLUS_GLN_TRIO']`** across 6/6 target×split runs (`+0.0145` AUC / `+0.0095` `1-Br` at `118 ms` vs `2.1 ms/root`). **`8/8` unmodified `evalmath_preflight.py` contrasts remain `BLOCKED`** (fit-seed sham floor `0.047–0.095` > per-root `1-Brier` effect `0.011–0.029`). | `evalmath_preflight`: `0/8 READY_FOR_REVIEW`, `8/8 BLOCKED`, `confirmation_authorized = false`. | **HOLD ON PAID/SEALED CONFIRMATION; SHIP AS LOW-COST CPU DIAGNOSTIC LAYER** |

---

## 2. Concrete Go / No-Go Recommendation for Beholder Integration

1. **DO integrate (immediate CPU engineering, `$0` GPU):**
   - Add a **compact, pruned dimensionless GLN feature head** (~20–30 curated scalars: `GLN_NONNORMAL` Schur shear ratio + transient bulge + `ACTI`, `GLN_PCURV` shear accumulation ratio `SAR` + 2-cell wall non-flatness, and `GLN_HNSLOPE` `distAt` + HN slope gap + oblique projection excess) alongside `64 B` `BiBAE_Positron` patches in **multi-architecture `Beholder-E`** (`NB43 -> INKY` zero-shot transfer `+16 to +25 pp AUROC` and `Basil` OOD unseen-family survival `+42 to +57 pp AUROC` directly address `BEHOLDER-HIVE-02`'s exact single-model linear limitation!).
   - Optimize extraction latency before production: `GLN_NONNORMAL` (`~22 ms/root`) and `GLN_PCURV` (`~27 ms/root`) run in chart space WITHOUT redundant `64 B` codec roundtrips; reusing the already-encoded `64 B` Beholder wire patches eliminates the `~90 ms` codec overhead inside `GLN_HNSLOPE`, bringing `PCA_RIDGE + pruned GLN` near `< 10 ms/root`.
   - Use `GLN_HNSLOPE`'s oblique interference excess (`|vol_tot - (vol_img + vol_ker)|`) & kernel degree specifically as a **runtime quality telemetry monitor for oblique `BiBAE_Positron` codecs** (where it beats raw MSE by `+0.06` to `+0.46` Spearman $\rho$, `pH <= 0.033`).
2. **DO NOT integrate / DO NOT overclaim:**
   - Do **NOT** dump all `154` unpruned GLN features into tiny-N single-model classifiers (`<= 52` roots / `12` quads), where L2 shrinkage alone fails to prevent overfitting (`Inkling premature_vs_resolve`, `Dory`).
   - Do **NOT** claim `GLN_HNSLOPE` replaces raw hidden MSE or Jacobian norms for orthogonal readout-blind codecs (`PCA`, `SAE_topk`, `BAE_fwd`) or verdict-flip prediction (`BASE_JACOBIAN` wins verdict flips `AUC 0.83–0.90`).
   - Do **NOT** unseal any of the 13 protected confirmation reserves or authorize paid H100 compute yet (`8/8` unmodified `evalmath_preflight.py` gates remain `BLOCKED`).
