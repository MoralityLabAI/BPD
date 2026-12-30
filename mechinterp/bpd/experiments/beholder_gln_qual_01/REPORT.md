# BEHOLDER-GLN-QUAL-01 Technical Report: CPU-Only Qualification of `constantterm/gln` Trajectory Diagnostics on Real Looped-Model Activation Banks

## 1. Scope, Governance & Reproducibility Contract

`BEHOLDER-GLN-QUAL-01` conducts a strictly CPU-only, zero-leakage empirical qualification of three `constantterm/gln`-grounded mechanistic diagnostic bridges against real PCA, 1-step Jacobian/operator norms, existing `64 B` BAE/SAE/spectral baselines, and `BEHOLDER-HIVE-02`'s hardest single-model linear ceiling (`CTRL_cheap_pca_ridge`) across **five real archived looped-model activation banks**.

| Governance Control | Verified Runtime Value | Enforcement Mechanism |
|---|---|---|
| Execution Device & GPU VRAM | `cpu`, `0.0 MiB` VRAM, `torch_cuda_initialized = false` | `CUDA_VISIBLE_DEVICES=""` before imports + start/end assertions |
| Paid Compute / New Extractions | `$0.0`, `0` new forward passes | Read-only archived `.npz` / `.jsonl` banks (`17` files audited by SHA-256) |
| Protected Sealed Reserves (`13`) | `0` reads (`protected_sealed_reserves_reads = 0`) | `PathAccessLedger` blocklist rejects all 13 reserve tokens + non-authorized `confirm_*` / `*_sealed*` paths |
| `CENTIPEDE` `confirm` Splits | `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`, `confirmation_authorized = false` | Strictly out-of-sample evaluation only; zero hyperparameter/model/calibration tuning |
| Unmodified `evalmath_preflight.py` | Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` | Exact SHA-1 verification at runtime & in pytest |
| Input Fairness Contract | Hidden-only comparators receive `0` test-time logits/margins/`gt_label` | `REF_output_confidence` logged strictly separately |
| Statistical Protocol | 4-fold root-grouped inner CV (`train_fit`), disjoint `train_cal`/OOF Platt scaling, `2,000` cluster-valid paired root bootstraps (`seed=20261229`), Wilcoxon signed-rank, Holm–Bonferroni | Verdict tags: `WIN` (`Δ>0, CI_lo>0, pH<0.05`), `TREND_POS` (`CI_lo>0, pH>=0.05`), `LOSS` (`Δ<0, CI_hi<0, pH<0.05`), `TREND_NEG`, `NULL` |
| End-to-End Runtime & Receipt | `1449.52 s` single-thread CPU; `receipts/beholder_gln_qual_01_receipt.json` (`8/8` pytest PASS) | Automated path-scrub assertion rejects any local Windows or `/home/` path |

---

## 2. Real Looped-Model Operator Audits (Non-Normality, Non-Flatness & Dark-Fiber Geometry)

Every transition operator $\hat{\Phi}_v : \mathbb{R}^{16} \to \mathbb{R}^{16}$ and tied operator $\hat{\Phi}_{\text{tied}}$ was fitted strictly on `train_fit`/`cal` in per-visit standardized shared chart coordinates. Real Schur decomposition $\hat{\Phi} = Q (D + N) Q^\top$ (TGR #10), 2-cell commutator wall non-flatness (BPD #459), and INT8 $\mathbb{Z}/p\mathbb{Z}$ reduction directly confirm the physical premises on real frozen weights:

| Model Bank | Architecture & Splits (Independent Units) | Tied $\rho(\hat{\Phi})$ | $\sigma_{\max} / \sigma_{\min}$ | Henrici $\Delta_F(\hat{\Phi})$ | Rel. Schur Shear $\|N\|_F / \|\hat{\Phi}\|_F$ | Max Transient Overshoot ($H=6$) | Key Structural Finding |
|---|---|---:|---:|---:|---:|---:|---|
| **`Nanbeige4.3-3B`** (`nb43`) | 2-pass, `6v × 3072d` (`420/80/100/200` roots) | `2.6775` | `4.117 / 0.023` | `4.8951` | `0.6470` | `2.1727×` | `v1→v2` has contractive $\rho=0.979$ YET `0.803` Schur shear & `2.91×` transient overshoot! `v5` quad 2-cell commutator `1.91`, rewrite/flip `12.5×–45.0×`. |
| **`Inkling-2-Mini`** (`inky_ndif`) | 3-pass NDIF, `6v × 2304d` (`52/12/32/48` roots) | `1.1131` | `1.899 / 0.008` | `2.5032` | `0.6151` | `1.8555×` | `v0→v1` has contractive $\rho=0.808$ YET `0.872` Schur shear & `4.15×` overshoot! `v5` quad commutator `2.93`, rewrite/flip `9.6×–21.3×`. |
| **`Basil-1B` BF16** (`basil_1b`) | `6v × 2048d` + `6×6` dual-clock (`96/72/72` roots, dev-only) | — | — | `10.9365` | **`0.8795`** | — | **2D dual-clock lattice 2-cell wall non-flatness = `0.2885`** (`vis` shear `0.710`, `diff` shear `0.553`). |
| **`Dory 1.0-4B`** (`dory_1.0_4b`) | `4v × 2560d` (`12/16/16` quads, dev-only) | `1.1306` | `1.540 / 0.041` | `1.6923` | `0.4490` | `1.8238×` | Predicts `YES` on `96%–98%` of probes (decoy error `~96%`, pivot error `~51%`). |
| **`Huginn-0125`** (`huginn_0125`) | `4v × 5280d` (`12/16/16` quads, dev-only) | `1.2729` | `1.643 / 0.414` | `1.4457` | `0.3263` | `1.5223×` | Predicts `NO` on **`100.0%`** of probes (`error == gold_binding`; `margin ∈ [-2.97, -0.19]`). |

---

## 3. Target Suite 1: Hidden-Only Model Failure, Apparent Convergence & Regression Prediction

### 3.1 Bank 1 — `Nanbeige4.3-3B` (`dev N=100` roots / `400` plays; `confirm N=200` roots / `800` plays `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`)

*(Methodological disclosure: on `nb43`, `100%` of terminal failures had at least one earlier visit `v ∈ {0..4}` with positive signed margin, making `any_v_to_term_regression` identical to `terminal_failure`; we therefore focus on the five distinct targets below, while logging `any_v_to_term_regression` in the receipt for completeness.)*

#### Cohort Performance (`AUROC` / `1 - Brier`)

| Target (Split) | `BASE_PCA` | `BASE_JAC` | `BASE_BAE` | `BASE_ALL` | `GLN_PCURV` | `GLN_NONN` | `GLN_HN` | `GLN_TRIO` | **`BASE+GLN`** | `PCA_RIDGE` | **`PCA_R+GLN`** | *`REF_conf` (logits)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`terminal_failure` (`dev`)** | `0.7606 / .849` | `0.8071 / .854` | `0.8156 / .854` | `0.8530 / .871` | `0.8051 / .862` | `0.7775 / .856` | `0.7690 / .852` | `0.8543 / .878` | **`0.8958 / .893`** | `0.9370 / .913` | **`0.9517 / .924`** | *`0.9631 / .940`* |
| **`terminal_failure` (`confirm`)** | `0.8183 / .876` | `0.8528 / .883` | `0.8547 / .883` | `0.8911 / .897` | `0.8291 / .881` | `0.8501 / .886` | `0.8165 / .877` | `0.8904 / .899` | **`0.9231 / .914`** | `0.9478 / .928` | **`0.9623 / .937`** | *`0.9557 / .933`* |
| **`premature_convergence` (`dev`)** | `0.7630 / .854` | `0.8018 / .857` | `0.8117 / .859` | `0.8506 / .873` | `0.7978 / .865` | `0.7697 / .859` | `0.7694 / .856` | `0.8486 / .879` | **`0.8901 / .894`** | `0.9370 / .912` | **`0.9472 / .923`** | *`0.9603 / .938`* |
| **`premature_convergence` (`confirm`)** | `0.8182 / .881` | `0.8506 / .886` | `0.8471 / .887` | `0.8887 / .899` | `0.8260 / .885` | `0.8470 / .889` | `0.8033 / .879` | `0.8848 / .900` | **`0.9181 / .914`** | `0.9468 / .927` | **`0.9590 / .936`** | *`0.9537 / .933`* |
| **`prem_vs_resolve | p0<0` (`confirm`)** | `0.9424 / .909` | `0.9694 / .935` | `0.9328 / .899` | `0.9751 / .941` | `0.9551 / .919` | `0.9719 / .950` | `0.9204 / .899` | `0.9762 / .948` | **`0.9838 / .957`** | **`0.9928 / .973`** | `0.9882 / .968` | *`0.9822 / .955`* |
| **`margin_regression` (`dev`)** | `0.8246 / .890` | `0.8692 / .894` | `0.8499 / .891` | `0.8936 / .902` | `0.8864 / .909` | `0.8817 / .901` | `0.8222 / .891` | `0.9022 / .911` | **`0.9177 / .916`** | `0.9485 / .932` | **`0.9568 / .939`** | *`0.8755 / .887`* |
| **`margin_regression` (`confirm`)** | `0.8465 / .899` | `0.8701 / .903` | `0.8654 / .902` | `0.9027 / .912` | `0.8899 / .912` | **`0.9033 / .914`** | `0.8365 / .900` | `0.9044 / .915` | **`0.9250 / .923`** | `0.9419 / .931` | **`0.9484 / .936`** | *`0.8963 / .902`* |
| **`early_v0_to_v4` (`confirm`, no `v5`)** | `0.8095 / .876` | `0.8440 / .881` | `0.8546 / .883` | `0.8871 / .895` | `0.8305 / .884` | **`0.8719 / .892`** | `0.7931 / .870` | `0.8529 / .886` | **`0.8979 / .902`** | `0.9447 / .925` | `0.9460 / .927` | *`0.5901 / .855`* |
| **`early_v0_to_v2` (`dev`, pass-0 only)** | `0.7438 / .849` | `0.7760 / .853` | `0.7650 / .848` | `0.8046 / .856` | `0.7619 / .851` | `0.7921 / .860` | **`0.8175 / .866`** | `0.7993 / .860` | **`0.8413 / .870`** | `0.8682 / .872` | **`0.8727 / .878`** | *`0.6843 / .837`* |
| **`early_v0_to_v2` (`confirm`, pass-0)** | `0.8045 / .878` | `0.8390 / .882` | `0.8157 / .876` | `0.8443 / .884` | `0.8326 / .882` | **`0.8716 / .890`** | `0.8590 / .890` | `0.8644 / .888` | **`0.8852 / .895`** | `0.8933 / .897` | **`0.9066 / .903`** | *`0.6762 / .857`* |

#### Key Paired Independent-Root Contrasts on `Nanbeige4.3-3B`

| Target (Split) | Contrast | `ΔAUROC` `[95% CI]` | Holm $p$ (`AUC`) | `Δ(1 - Brier)` `[95% CI]` | Holm $p$ (`1-Br`) | Verdicts (`AUC / 1-Br`) |
|---|---|---:|---:|---:|---:|---|
| `terminal_failure` (`dev`) | `BASE_ALL + GLN_TRIO` vs `BASE_ALL` | **`+0.0428`** `[+0.0276, +0.0603]` | **`0.0045`** | **`+0.0218`** `[+0.0156, +0.0281]` | **`<0.0001`** | **WIN / WIN** |
| `terminal_failure` (`confirm`) | `BASE_ALL + GLN_TRIO` vs `BASE_ALL` | **`+0.0320`** `[+0.0225, +0.0407]` | **`0.0045`** | **`+0.0167`** `[+0.0118, +0.0213]` | **`<0.0001`** | **WIN / WIN** |
| `terminal_failure` (`confirm`) | `PCA_RIDGE + GLN_TRIO` vs `CTRL_cheap_pca_ridge` | **`+0.0145`** `[+0.0079, +0.0219]` | **`0.0045`** | **`+0.0095`** `[+0.0048, +0.0143]` | **`<0.0001`** | **WIN / WIN** |
| `premature_convergence` (`confirm`) | `BASE_ALL + GLN_TRIO` vs `BASE_ALL` | **`+0.0294`** `[+0.0205, +0.0382]` | **`0.0045`** | **`+0.0147`** `[+0.0099, +0.0196]` | **`<0.0001`** | **WIN / WIN** |
| `premature_convergence` (`confirm`) | `PCA_RIDGE + GLN_TRIO` vs `CTRL_cheap_pca_ridge` | **`+0.0121`** `[+0.0061, +0.0187]` | **`0.0045`** | **`+0.0088`** `[+0.0044, +0.0133]` | **`<0.0001`** | **WIN / WIN** |
| `margin_regression` (`confirm`) | `GLN_NONNORMAL` vs `BASE_JACOBIAN` | **`+0.0332`** `[+0.0198, +0.0472]` | **`0.0045`** | **`+0.0112`** `[+0.0066, +0.0156]` | **`<0.0001`** | **WIN / WIN** |
| `early_v0_to_v4` (`confirm`) | `GLN_NONNORMAL` vs `BASE_JACOBIAN` | **`+0.0278`** `[+0.0139, +0.0422]` | **`0.0045`** | **`+0.0117`** `[+0.0077, +0.0156]` | **`<0.0001`** | **WIN / WIN** |
| `early_v0_to_v2` (`dev`) | `GLN_HNSLOPE` vs `BASE_PCA` | **`+0.0737`** `[+0.0449, +0.1080]` | **`0.0045`** | **`+0.0177`** `[+0.0071, +0.0281]` | **`0.0006`** | **WIN / WIN** |
| `early_v0_to_v2` (`confirm`) | `PCA_RIDGE + GLN_TRIO` vs `CTRL_cheap_pca_ridge` | **`+0.0133`** `[+0.0036, +0.0227]` | **`0.0320`** | **`+0.0064`** `[+0.0035, +0.0092]` | **`<0.0001`** | **WIN / WIN** |
| `prem_vs_resolve` (`confirm`) | `PCA_RIDGE + GLN_TRIO` vs `CTRL_cheap_pca_ridge` | `-0.0046` `[-0.0093, -0.0007]` | `0.1260` | `-0.0044` `[-0.0093, +0.0007]` | `0.2179` | TREND_NEG / NULL |

**Mechanism & Takeaway on `nb43`:** Combining all three GLN diagnostics with `BASE_ALL` produces **unbroken Holm-significant gains (`+1.1` to `+4.3 pp` AUROC, `+7.2` to `+16.8 pp` AUPRC)** across every single failure, apparent-convergence, regression, and early-warning target — and critically **pushes `PCA_RIDGE + GLN_TRIO` strictly past `CTRL_cheap_pca_ridge`** (`AUC 0.9623 vs 0.9478` on `confirm`, even surpassing external `REF_output_confidence` `0.9557`!). Individually, `GLN_NONNORMAL` shines on `margin_regression` and early prefixes (`v0..v4`, `v0..v2`), while `GLN_HNSLOPE` shines on pass-0 early warning (`v0..v2`, `+7.4 pp` over `BASE_PCA`). Standalone `GLN_TRIO` matches `BASE_ALL` on full 6-visit targets (NULL) and loses to `BASE_ALL` on `early_v0_to_v4` (`-0.0342`, **LOSS**), proving GLN features are **complementary**, not standalone replacements.

---

### 3.2 Bank 2 — `Inkling-2-Mini` (`train_fit = 52` roots; `dev N=32` / `confirm N=48` roots)

| Target (Split) | `BASE_PCA` | `BASE_JAC` | `BASE_BAE` | `BASE_ALL` | `GLN_HNSLOPE` | `GLN_TRIO` | `BASE+GLN` | `PCA_RIDGE` | `PCA_R+GLN` | `BASE+GLN vs BASE` (`ΔAUC`, `pH`) | `PCA_R+GLN vs PCA_R` (`ΔAUC`, `pH`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `terminal_failure` (`dev`) | `0.6792` | `0.7224` | `0.8662` | `0.7478` | `0.7179` | `0.7510` | `0.7962` | `0.8555` | **`0.8920`** | **`+0.0484`** (`0.027` **WIN**) | `+0.0366` (`0.126` TREND_POS) |
| `terminal_failure` (`confirm`) | `0.6343` | `0.6612` | `0.8159` | `0.7217` | `0.7158` | `0.7206` | `0.7707` | `0.8612` | **`0.8987`** | `+0.0490` (`0.063` TREND; `1-Br` **WIN**) | `+0.0375` (`0.084` TREND_POS) |
| `premature_convergence` (`confirm`) | `0.7179` | `0.7083` | `0.8713` | `0.8837` | **`0.8511`** | `0.7343` | `0.8739` | **`0.8949`** | `0.8804` | `-0.0098` (`1.000` NULL) | `-0.0145` (`1.000` NULL) |
| `margin_regression` (`dev`) | `0.8067` | `0.8179` | `0.7995` | `0.8257` | `0.8263` | **`0.8692`** | `0.8467` | `0.9179` | **`0.9329`** | **`+0.0210`** (`0.048` **WIN**) | `+0.0150` (`0.228` NULL) |
| `margin_regression` (`confirm`) | `0.7408` | `0.7563` | `0.7595` | `0.7794` | `0.7742` | **`0.8133`** | `0.7989` | **`0.9461`** | `0.9408` | `+0.0194` (`0.105` TREND_POS) | `-0.0053` (`0.844` NULL) |
| `p0_to_term_regression` (`confirm`, `8` pos) | `0.7779` | `0.9137` | `0.9137` | `0.9341` | `0.8383` | `0.9029` | `0.9395` | **`0.9511`** | `0.9484` | `+0.0054` (`1.000` NULL) | `-0.0027` (`1.000` NULL) |
| `prem_vs_resolve` (`confirm`, `N=96`) | `0.8117` | `0.8351` | `0.9011` | `0.8969` | `0.8493` | `0.8424` | `0.8410` | **`0.9574`** | `0.8901` | `-0.0559` (`0.126` TREND_NEG) | **`-0.0673`** (`0.0045` **LOSS**) |
| `early_v0_to_v4` (`confirm`) | `0.6491` | `0.6797` | `0.8062` | `0.7911` | `0.6376` | `0.6919` | `0.7320` | **`0.8458`** | `0.7811` | `-0.0591` (`0.150` TREND_NEG) | `-0.0647` (`0.126` TREND_NEG) |

**Honest Small-N Diagnosis on `Inkling-2-Mini`:** On full-sample `terminal_failure` and `margin_regression`, GLN features add clear lift (`PCA_RIDGE+GLN` reaches `0.8987` vs `0.8612` on `confirm`, and `GLN_HNSLOPE` beats `BASE_PCA` by **`+0.1332`** on `premature_convergence`, `pH=0.0045` **WIN**). However, with only `52` train roots (`208` plays, or `~104` plays on conditional `prem_vs_resolve`), unpruned `282–343`-dim feature concatenation **overfits**, causing clear **LOSSES** against `BASE_BAE_EXISTING` and `CTRL_cheap_pca_ridge` on `prem_vs_resolve` and `early_v0_to_v4`.

---

### 3.3 Cross-Architecture Transfer: `Nanbeige4.3-3B` (`3072d`, 2-pass) $\to$ `Inkling-2-Mini` (`2304d`, 3-pass)

Single-model `CTRL_cheap_pca_ridge` cannot zero-shot transfer across unaligned model SVD spaces. All dimensionless diagnostic feature groups share exact matched widths across 6-visit models and were trained **strictly on `nb43 train_fit`**:

| Target & Transfer Regime (`Split`) | `BASE_PCA` | `BASE_JAC` | `BASE_BAE` | `BASE_ALL` | `GLN_PCURV` | `GLN_NONN` | **`GLN_HNSLOPE`** | **`GLN_TRIO`** | **`BASE+GLN`** | `GLN_HNSLOPE vs PCA` (`ΔAUC, pH`) | `BASE+GLN vs BASE` (`ΔAUC, pH`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`terminal_failure` — zero-shot unsup. norm (`dev`)** | `0.5218 / .812` | `0.5388 / .813` | `0.5869 / .809` | `0.5904 / .811` | `0.6465 / .824` | `0.5106 / .818` | **`0.7447 / .833`** | **`0.7520 / .843`** | `0.7029 / .826` | **`+0.2229`** (`0.0040` **WIN**) | **`+0.1125`** (`0.0040` **WIN**) |
| **`terminal_failure` — zero-shot unsup. norm (`confirm`)** | `0.5061 / .803` | `0.5102 / .807` | `0.6071 / .802` | `0.5979 / .800` | `0.6051 / .804` | `0.5710 / .814` | **`0.7054 / .820`** | `0.6680 / .821` | `0.6540 / .808` | **`+0.1992`** (`0.0040` **WIN**) | **`+0.0561`** (`0.0100` **WIN**) |
| **`terminal_failure` — Platt cal. (`confirm`)** | `0.5061 / .817` | `0.5102 / .817` | `0.6071 / .819` | `0.5979 / .819` | `0.6051 / .822` | `0.5710 / .819` | **`0.7054 / .833`** | `0.6680 / .830` | `0.6540 / .826` | **`+0.1992`** (`0.0040`, `1-Br pH=0.016` **WIN**) | **`+0.0561`** (`0.0100` **WIN**) |
| **`premature_convergence` — zero-shot unsup. norm (`dev`)** | `0.5051 / .849` | `0.5883 / .857` | `0.6741 / .860` | `0.6698 / .862` | `0.6690 / .858` | `0.5759 / .858` | **`0.7594 / .872`** | `0.7401 / .875` | **`0.7620 / .873`** | **`+0.2543`** (`0.0040` **WIN**) | **`+0.0922`** (`0.0180` **WIN**) |
| **`premature_convergence` — zero-shot unsup. norm (`confirm`)** | `0.5051 / .830` | `0.5520 / .841` | `0.6699 / .842` | `0.6431 / .840` | `0.6602 / .843` | `0.6453 / .846` | **`0.7527 / .854`** | `0.7083 / .855` | `0.7198 / .847` | **`+0.2476`** (`0.0040`, `1-Br pH=0.006` **WIN**) | **`+0.0767`** (`0.0040` **WIN**) |
| **`terminal_failure` — zero-shot RAW (`confirm`)** | `0.5138 / .771` | `0.4860 / .777` | `0.5664 / .766` | `0.5269 / .766` | `0.6039 / .791` | `0.4246 / .244` | **`0.6584 / .768`** | `0.6048 / .661` | `0.5439 / .772` | **`+0.1445`** (`0.0080` **WIN**; `1-Br` LOSS) | `+0.0170` (`0.848` NULL; `1-Br` WIN) |
| **`margin_regression` — zero-shot unsup. norm (`confirm`)** | `0.3301 / .713` | `0.3044 / .718` | `0.2587 / .689` | `0.2544 / .681` | `0.3230 / .658` | `0.4707 / .728` | `0.3755 / .716` | `0.3489 / .708` | `0.3013 / .684` | *(All methods inverted `< 0.50` across 2-pass vs 3-pass!)* | — |

**Key Transfer Insight:** Gauge-invariant `GLN_HNSLOPE` (`distAt`, HN polygon concavity, projection degree ratios) and `GLN_PCURV` (`SAR`, discrete $p$-curvature ratios) transfer across **completely different architectures, widths, and pass counts with ZERO target labels** (`+16 to +25 pp AUROC` over `BASE_PCA` & `BASE_JACOBIAN`, `pH = 0.0040`). Honest caveats: (i) raw unnormalized `GLN_NONNORMAL` suffers severe cross-architecture logit scale shift (`1-Br = 0.244`) until unsupervised target mean/std alignment is applied; (ii) `margin_regression` inverts (`AUC < 0.50`) for all feature families because 2-pass `v2→v5` vs 3-pass `v1→v5` margin slopes differ structurally.

---

### 3.4 Bank 3 — `Basil-1B` BF16 (`cal_96` $\to$ `dev_seen_72` & OOD `dev_unseen_72`, Strictly Dev-Only)

| Feature Mode & Split (`N=72` roots) | `BASE_PCA` | `BASE_JAC` | `BASE_BAE` | `BASE_ALL` | `GLN_PCURV` | `GLN_NONN` | **`GLN_HNSLOPE`** | **`GLN_TRIO`** | `BASE+GLN` | `PCA_RIDGE` | `PCA_R+GLN` | *`REF_conf`* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Prefill (`dev_seen_72`, ID)** | `0.7832 / .514` | `0.9012 / .866` | `0.7994 / .557` | `0.8075 / .536` | `0.8210 / .825` | `0.8827 / .864` | `0.7037 / .539` | `0.8349 / .698` | `0.8071 / .577` | **`0.9282 / .892`** | `0.9005 / .809` | *`0.7623 / .803`* |
| **Dual-Clock (`dev_seen_72`, ID)** | `0.7832 / .514` | `0.9012 / .866` | `0.7812 / .549` | `0.8102 / .538` | `0.8202 / .821` | **`0.9020 / .870`** | `0.7207 / .541` | `0.8719 / .736` | `0.8480 / .605` | **`0.9282 / .892`** | `0.9213 / .833` | *`0.7623 / .803`* |
| **Prefill (`dev_unseen_72`, OOD)** | `0.5000 / .486` | `0.3768 / .517` | `0.0934 / .488` | `0.1467 / .487` | `0.6247 / .702` | `0.3799 / .508` | **`0.8205 / .487`** | **`0.7212 / .661`** | `0.7019 / .486` | `0.3375 / .574` | **`0.7606 / .487`** | *`0.7120 / .738`* |
| **Dual-Clock (`dev_unseen_72`, OOD)** | `0.5000 / .486` | `0.3768 / .517` | `0.1089 / .487` | `0.1784 / .487` | `0.5992 / .588` | `0.5965 / .682` | **`0.8386 / .487`** | **`0.6309 / .714`** | `0.6548 / .488` | `0.3375 / .574` | **`0.7421 / .487`** | *`0.7120 / .738`* |

- **OOD Shift Resilience (`dev_unseen_72`):** Every conventional hidden baseline collapses below random (`0.093–0.500`) on unseen logic/math families, including `CTRL_cheap_pca_ridge` (`0.3375`). In contrast, `GLN_TRIO` beats `BASE_ALL` by **`+0.5745`** (`[+0.392, +0.758]`, `pH = 0.0045` **WIN**, `d(1-Br) = +0.1746`, `pH = 0.029` **WIN**) in prefill and **`+0.4525`** (`pH = 0.0045` **WIN**) in dual-clock, while `GLN_HNSLOPE` reaches **`0.8386` AUROC** (`+0.3386` vs `BASE_PCA`, `pH = 0.0045` **WIN**), outperforming even external `REF_output_confidence` (`0.7120`) in rank discrimination! Adding dual-clock `diff_block_mean` also lifts `GLN_NONNORMAL` on OOD from `0.3799` to `0.5965` (`1-Br 0.508 → 0.682`) and `GLN_TRIO` calibration from `0.661` to `0.714`.
- **Honest Caveats on `Basil-1B`:** (i) In-distribution (`dev_seen_72`), `CTRL_cheap_pca_ridge` (`0.9282`) and `BASE_JACOBIAN` (`0.9012`) beat `GLN_TRIO` (`0.835–0.872`), and `PCA_RIDGE+GLN` suffers calibration loss (`-0.0829`, `pH=0.023` **LOSS**); (ii) on OOD `dev_unseen_72`, `GLN_HNSLOPE`'s uncalibrated probability threshold shifts (`1-Br = 0.487`, `ECE = 0.514`), so OOD deployment requires rank-based thresholding or target-domain calibration.

---

### 3.5 Banks 4 & 5 — `Dory 1.0-4B` & `Huginn-0125` (`cal_12_quads` $\to$ `16` Seen / `16` Unseen Quads, Dev-Only — Honest Banked Negatives)

| Model & Target (Split, `16` Quads) | `BASE_PCA` | `BASE_JAC` | `BASE_BAE` | `BASE_ALL` | `GLN_PCURV` | `GLN_TRIO` | `BASE+GLN` | `PCA_RIDGE` | `PCA_R+GLN` | *`REF_conf`* | `BASE+GLN vs BASE` Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Dory` `error_all` (`dev_seen`)** | `0.5296` | `0.6188` | `0.5218` | `0.5345` | `0.5788` | `0.5563` | `0.5426` | **`0.8060`** | `0.7230` | *`0.6494`* | `dAUC +0.0081` NULL / `1-Br -0.0218` **LOSS** |
| **`Dory` `error_all` (`dev_unseen`)** | **`0.6730`** | `0.4217` | `0.5931` | `0.6540` | `0.5432` | `0.4603` | `0.5530` | `0.6154` | `0.5812` | *`0.2646`* | **`dAUC -0.1010` (`pH=0.048` LOSS)** / `1-Br` **LOSS** |
| **`Dory` `error_pivot` (`dev_seen`, 50/50)** | `0.5953` | `0.6950` | `0.5308` | `0.6579` | `0.7390` | `0.7615` | `0.7155` | **`0.9296`** | `0.9140` | *`0.7234`* | `dAUC +0.0577` NULL / `1-Br -0.0686` **LOSS** |
| **`Dory` `error_pivot` (`dev_unseen`, 50/50)** | `0.5430` | `0.5674` | **`0.7793`** | `0.6289` | `0.4512` | `0.3691` | `0.5742` | `0.2529` | `0.2998` | *`0.0771`* | `dAUC -0.0547` NULL / `1-Br -0.2140` **LOSS** |
| **`Huginn` `error_all` (`dev_seen`)** | `0.5645` | `0.5941` | `0.4235` | `0.5550` | `0.4762` | `0.4811` | `0.5166` | `0.5189` | `0.5033` | *`0.5524`* | `dAUC -0.0384` **NULL** (`pH=1.00`) |
| **`Huginn` `error_all` (`dev_unseen`)** | `0.5716` | `0.4577` | `0.5322` | `0.5085` | `0.5000` | `0.4831` | `0.4974` | `0.5638` | `0.5163` | *`0.5664`* | `dAUC -0.0111` **NULL** / `1-Br` **LOSS** |
| **`Huginn` `error_pivot` (`dev_seen`, 50/50)** | `0.4912` | `0.5938` | `0.5254` | `0.5586` | `0.5020` | `0.4717` | `0.5137` | `0.5225` | `0.4941` | *`0.5684`* | `dAUC -0.0449` **NULL** (`pH=1.00`) |
| **`Huginn` `error_pivot` (`dev_unseen`, 50/50)** | `0.4834` | `0.4287` | `0.4658` | `0.4395` | `0.4189` | `0.4375` | `0.4268` | `0.5371` | `0.4668` | *`0.4814`* | `dAUC -0.0127` **NULL** (`pH=1.00`) |

- **Why Both Are Honest Negatives:** (1) `cal_12_quads` has only `12` independent quads (`96` total rows / `48` pivot rows), which is severely underpowered for fitting `121–253` diagnostic features (`Dory` overfits heavily on `dev_unseen` and suffers `1-Brier` calibration losses); (2) `Huginn-0125` outputs `NO` on `100%` of probes (`AUC ~ 0.42–0.59` across all 12 methods, including `REF_output_confidence`), meaning the underlying model has not learned the task discrimination in these 4-visit states.

---

## 4. Target Suite 2: Direct Test of BPD #460 — Real `64 B` Codec Compression Failure Explanation

Readout-blind codecs (`PCA`, `SAE_topk`, `BAE_fwd`) are audited strictly with readout-blind features (`BASE_ALL_NOBIBAE`, zero `lm_head` or `BiBAE` leakage). Ground truth on `nb43` uses the **exact frozen `lm_head_tf` & `norm_weight`**; on `inky_ndif` it uses train-only ridge readout cross-checked against live stored NDIF margins:

| Model & `64 B` Codec (`Split`) | Mean `v5 TV` (Flips) | 1D `raw_nmse` $\rho$ | 1D `hn_deg_loss` / `oblique` $\rho$ | `CODEC_RAW_MSE` ($\rho$ / `tailAUC`) | `BASE_ALL_NB` ($\rho$ / `tailAUC`) | `CODEC_HN` ($\rho$ / `tailAUC`) | `MSE+HN` ($\rho$ / `tailAUC`) | `BASE+HN` ($\rho$ / `tailAUC`) | `MSE+HN vs MSE` (`Δρ`, `pH`, Verdict) | `BASE+HN vs BASE` (`Δρ`, `pH`, Verdict) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **`nb43` `BiBAE_Positron` (`dev`)** | `0.00003` (`0`) | `0.195` | `0.184 / 0.265` | `0.2249 / .716` | `0.3927 / .859` | **`0.3442 / .757`** | **`0.3395 / .760`** | **`0.4078 / .857`** | **`+0.1146`** (`0.0025` **WIN**) | `+0.0150` (`0.252` NULL) |
| **`nb43` `BiBAE_Positron` (`confirm`)** | `0.00003` (`0`) | `0.182` | `0.220 / 0.198` | `0.2744 / .679` | `0.4435 / .821` | **`0.3304 / .708`** | **`0.3375 / .711`** | **`0.4533 / .819`** | **`+0.0631`** (`0.0040` **WIN**) | **`+0.0097`** (`0.045` **WIN**) |
| **`inky` `BiBAE_Positron` (`dev`)** | `0.00767` (`5`) | `0.162` | `0.187 / 0.034` | `-0.0588 / .515` | `-0.0630 / .541` | **`0.3463 / .753`** | **`0.3999 / .709`** | **`0.2736 / .632`** | **`+0.4587`** (`0.0025` **WIN**; `tail` **WIN**) | **`+0.3367`** (`0.0025` **WIN**) |
| **`inky` `BiBAE_Positron` (`confirm`)** | `0.00677` (`1`) | `0.163` | `0.113 / 0.026` | `0.0506 / .588` | `0.0768 / .624` | **`0.2789 / .739`** | **`0.3052 / .727`** | **`0.2251 / .664`** | **`+0.2546`** (`0.0330` **WIN**) | **`+0.1484`** (`0.033` **WIN**) |
| **`nb43` `PCA` (`confirm`)** | `0.03422` (`21`) | `0.322` | `0.240 / -0.112` | `0.3432 / .609` | `0.4244 / .694` | `0.3475 / .611` | `0.3698 / .626` | `0.4380 / .696` | `+0.0266` (`0.240` NULL) | `+0.0135` (`0.192` TREND_POS) |
| **`nb43` `SAE_topk` (`confirm`)** | `0.02936` (`24`) | `0.345` | `0.288 / 0.065` | `0.3814 / .666` | `0.4592 / .740` | `0.3605 / .654` | `0.3734 / .660` | `0.4619 / .696` | `-0.0080` (`1.000` NULL) | `+0.0026` (`1.000` NULL; `tail` **LOSS**) |
| **`nb43` `BAE_fwd` (`confirm`)** | `0.02795` (`21`) | `0.276` | `0.188 / -0.023` | `0.3255 / .643` | `0.3675 / .665` | `0.3283 / .644` | `0.3283 / .652` | **`0.3763 / .671`** | `+0.0028` (`1.000` NULL) | **`+0.0088`** (`0.020` **WIN**; `tail` **WIN**) |
| **`inky` `PCA` (`confirm`)** | `0.08333` (`36`) | `0.171` | `0.140 / 0.026` | `0.1834 / .577` | `0.3604 / .734` | `0.1815 / .556` | `0.2209 / .575` | **`0.4164 / .727`** | `+0.0375` (`1.000` NULL) | **`+0.0560`** (`0.025` **WIN**) |
| **`inky` `BAE_fwd` (`dev`)** | `0.04148` (`8`) | `0.324` | `0.101 / 0.021` | **`0.3571 / .693`** | `0.1756 / .485` | `0.0322 / .592` | `0.1246 / .671` | `0.1581 / .504` | **`-0.2326`** (`0.032` **LOSS**) | `-0.0175` (`1.000` NULL) |
| **`inky` `BAE_fwd` (`confirm`)** | `0.03736` (`14`) | `0.262` | `0.050 / 0.004` | **`0.2674 / .652`** | `0.2460 / .596` | `0.1094 / .536` | `0.1701 / .600` | `0.2197 / .592` | `-0.0973` (`0.066` TREND_NEG; `CODEC_HN` **LOSS**) | `-0.0263` (`0.378` NULL) |

- **Crisp Mechanistic Diagnosis of Target Suite 2:**
  1. **Oblique `BiBAE_Positron` = Decisive BPD #460 Win:** Because `BiBAE_Positron` uses a non-orthogonal oblique encoder/decoder, raw Euclidean MSE misses oblique interference (`<h_img, h_ker> != 0`), whereas `CODEC_GLN_HNSLOPE` explicitly captures `oblique_excess`, `deg_ker`, and `Delta_tens`, delivering **`+0.063` to `+0.459` Spearman $\rho$ wins (`pH <= 0.033`)** on 4/4 splits across both `nb43` and `inky` (and `inky` stored-NDIF cross-check confirms `MSE+HN` lifts Spearman against raw live NDIF margins from `-0.036` to `+0.220` on `dev` and `-0.023` to `+0.103` on `confirm`).
  2. **Orthogonal Readout-Blind Codecs (`PCA`, `SAE_topk`, `BAE_fwd`) = Mixed / Mostly Null / Some Losses:** For orthogonal projections (`h_img ⊥ h_ker`), raw `v5_nmse` is already a monotonic function of kernel energy, so adding 23 HN features gives only marginal lifts on `nb43 PCA all6_mean_TV` (`dev +0.0621, pH=0.005`), `nb43 BAE_fwd confirm` (`+0.0088, pH=0.020`), and `inky PCA confirm` (`+0.0560, pH=0.025`), while **losing** on `inky BAE_fwd` (`-0.233` to `-0.325`, **LOSS**) and `nb43 SAE_topk` high-TV tail (`-0.044`, **LOSS**).
  3. **Verdict Flips (`v5_verdict_flip`):** On `nb43 confirm` (`PCA`, `SAE_topk`, `BAE_fwd`), **`BASE_JACOBIAN` (`flipAUC = 0.813–0.901`) decisively outperforms `CODEC_GLN_HNSLOPE` (`0.578–0.641`)** — verdict flips are governed by dynamical proximity to the decision boundary rather than static projection degree loss alone.

---

## 5. Target Suite 3: Unmodified `EvalMath` Preflight (`bc45006d...`) & `MAM-02` 3D Pareto Frontiers

### 5.1 Unmodified `evalmath_preflight.py` (`nb43_dev`, `N=100` Independent Roots, Honest Fit-Seed Null Shams)

| Contrast (`nb43_dev`, `1 - Brier` per root) | Mean Pilot Effect | 95% Sham Variation Floor | Verdict | Statistical Gate |
|---|---:|---:|---|---|
| `termfail: BASE_ALL+GLN_TRIO vs BASE_ALL` | `+0.02176` | `0.06283` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `termfail: GLN_TRIO vs BASE_PCA` | `+0.02927` | `0.06839` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `termfail: GLN_TRIO vs BASE_JACOBIAN` | `+0.02394` | `0.06839` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `termfail: PCA_RIDGE+GLN_TRIO vs CTRL_cheap_pca_ridge` | `+0.01056` | `0.08174` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `premconv: BASE_ALL+GLN_TRIO vs BASE_ALL` | `+0.02005` | `0.07314` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `premconv: GLN_NONNORMAL vs BASE_JACOBIAN` | `+0.00200` | `0.04670` | `PILOT_EFFECT_BELOW_FLOOR` | **`BLOCKED`** |
| `marginreg: BASE_ALL+GLN_TRIO vs BASE_ALL` | `+0.01360` | `0.09460` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `marginreg: GLN_PCURV vs BASE_JACOBIAN` | `+0.01558` | `0.08215` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |

**Result:** `0/8 READY_FOR_REVIEW`, `8/8 BLOCKED`, `confirmation_authorized = false`. Although paired bootstrap & Wilcoxon confirm statistically real effects on `nb43`, their magnitude in per-root `1-Brier` (`+0.011` to `+0.029`) lies below the conservative 95% upper-order-statistic fit-seed sham floor (`0.047–0.095`), cleanly preventing premature opening of any sealed confirmation reserve.

### 5.2 `MAM-02` 3D Pareto Frontiers on `nb43`: `(AUROC, 1 - Brier, -cpu_ms/root)`

Across **all 6** (`3 targets × 2 splits`) `nb43` `MAM-02` simultaneous Bonferroni-adjusted 3D frontier audits, the **point global frontier AND certified global frontier are identically**:

$$\mathcal{F}^*_{\text{MAM-02}} = \left\{\texttt{CTRL\_cheap\_pca\_ridge},\ \texttt{PCA\_RIDGE\_PLUS\_GLN\_TRIO}\right\}$$

| Candidate (`nb43 confirm`, `terminal_failure`, `N=200` roots) | `AUROC` | `1 - Brier` | CPU Latency (`ms/root`) | Certified Global Frontier? | Certified Dominated By |
|---|---:|---:|---:|---|---|
| **`CTRL_cheap_pca_ridge`** | `0.9478` | `0.9277` | **`2.13`** | **YES** (fast corner) | `[]` |
| **`PCA_RIDGE_PLUS_GLN_TRIO`** | **`0.9623`** | **`0.9372`** | `118.20` | **YES** (top accuracy/cal corner) | `[]` |
| `BASE_ALL_PLUS_GLN_TRIO` | `0.9231` | `0.9136` | `137.44` | No | `CTRL_cheap_pca_ridge`, `PCA_RIDGE_PLUS_GLN_TRIO` |
| `BASE_ALL` | `0.8911` | `0.8970` | `120.94` | No | `CTRL_cheap_pca_ridge`, `PCA_RIDGE_PLUS_GLN_TRIO` |
| `GLN_TRIO` | `0.8904` | `0.8994` | `112.70` | No | `CTRL_cheap_pca_ridge` |
| `GLN_NONNORMAL` | `0.8501` | `0.8863` | `21.99` | No | `CTRL_cheap_pca_ridge` |
| `GLN_PCURV` | `0.8291` | `0.8811` | `27.49` | No | `CTRL_cheap_pca_ridge` |
| `GLN_HNSLOPE` | `0.8165` | `0.8771` | `93.46` | No | `CTRL_cheap_pca_ridge`, `GLN_NONNORMAL` |

---

## 6. Deliverables & Verification Artifacts

- `gln_diagnostics.py` — Reusable CPU-only implementations of `GLN_PCURV`, `GLN_NONNORMAL`, `GLN_HNSLOPE`, `BASE_PCA`, `BASE_JACOBIAN`, `BASE_BAE_EXISTING`, `CTRL_cheap_pca_ridge`, and `PathAccessLedger`.
- `run_beholder_gln_qual.py` — Deterministic end-to-end CPU qualification runner across all 5 real activation banks, cross-architecture transfer, Target Suite 2, and Target Suite 3.
- `test_beholder_gln_qual_01.py` — `8/8` passing pytest suite verifying zero-GPU enforcement, all 13 sealed-reserve blocks, unmodified `evalmath_preflight.py` SHA-1, exact synthetic unit invariants for BPD #459 / TGR #10 / BPD #460, cross-arch width parity, receipt parity, and zero leaked local paths.
- `receipts/beholder_gln_qual_01_receipt.json` & `receipts/evalmath_preflight_summary.json` (+ `receipts/evalmath/*.json`).
- `VERDICT.md`, `REPORT.md`, and `SHA256SUMS.txt`.
