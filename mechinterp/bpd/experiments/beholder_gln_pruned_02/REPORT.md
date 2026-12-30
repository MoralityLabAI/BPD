# BEHOLDER-GLN-PRUNED-02 Technical Report: Zero-Overhead `64 B` Wire-Patch `GLN_PRUNED_24`, Neural Beholder Fusion & Calibrated OOD Abstention

## 1. Scope, Governance & Reproducibility Contract

`BEHOLDER-GLN-PRUNED-02` executes the four engineering and scientific follow-ups recommended by `BEHOLDER-GLN-QUAL-01` (`BPD#461`) under the identical strictly CPU-only, zero-leakage, `$0`-compute governance envelope across all **five real archived looped-model activation banks** plus the actual `348K` neural `Beholder_P2R6x2C2_looped` observer.

| Governance Control | Verified Runtime Value | Enforcement Mechanism |
|---|---|---|
| Execution Device & GPU VRAM | `cpu`, `0.0 MiB` VRAM, `torch_cuda_initialized = false`, `torch 2.15.0+cpu` | `CUDA_VISIBLE_DEVICES=""` before imports + start/end runtime assertions |
| Paid Compute / New Extractions | `$0.0`, `0` new forward passes | Read-only archived `.npz` / `.jsonl` banks (`17` files SHA-256 audited) |
| Protected Sealed Reserves (`13`) | `0` reads (`protected_sealed_reserves_reads = 0`) | `PathAccessLedger` blocklist rejects all 13 reserve tokens + non-authorized `confirm_*` / `*_sealed*` |
| `CENTIPEDE` `confirm` Splits | `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`, `confirmation_authorized = false` | Strictly out-of-sample evaluation only; zero tuning/calibration leakage |
| Unmodified `evalmath_preflight.py` | Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` | Exact SHA-1 check at runtime & in pytest (`8/8` strict CLI subprocesses) |
| Train-Locked Feature Contract | `GLN_PRUNED_24` (`8 + 8 + 8 = 24` dimensionless scalars) locked from first principles | Zero feature selection on eval splits; all operators fitted strictly on `train_fit`/`cal` |
| Statistical Protocol | 4-fold root-grouped inner CV (`train_fit`), disjoint `train_cal`/OOF Platt, `2,000` cluster-valid root bootstraps (`seed=20261229`), Wilcoxon signed-rank, Holm–Bonferroni | Verdicts: `WIN` (`Δ>0, CI_lo>0, pH<0.05`), `TREND_POS` (`CI_lo>0, pH>=0.05`), `LOSS`, `TREND_NEG`, `NULL` |
| End-to-End Runtime & Verification | `1177.91 s` single-thread CPU; `receipts/beholder_gln_pruned_02_receipt.json` (`9/9` pytest PASS) | Automated path-scrub assertion rejects all local Windows or `/home/` paths |

---

## 2. Design of `GLN_PRUNED_24`: Strictly Dimensionless `64 B` Wire-Patch Channel

Instead of recomputing four ambient `3072d` codecs (`PCA`, `SAE_topk`, `BAE_fwd`, `BiBAE_Positron`) as in `#461`, `PrunedGLNWiredSuite` (`pruned_gln_channel.py`) consumes **exclusively the already-encoded `64 B` (`d_patch = 32` fp16) Beholder wire patches** $Z_{\text{wire}} \in \mathbb{R}^{N \times V \times 32}$. A single train-fitted canonical orthogonal basis $Q_{\text{full}} \in O(32)$ splits the standardized wire patch $W_{\text{rot}} = W_{\text{std}} Q_{\text{full}}$ into a principal chart $Z = W_{\text{rot}}[:, :, :16]$ and wire dark-fiber complement $W_{\text{ker}} = W_{\text{rot}}[:, :, 16:]$, yielding **exact fixed width `24` (`8 + 8 + 8`) across all `V >= 3`, hidden widths, and pass counts**:

| Bridge | Count | Dimensionless Wire-Patch Scalars (`GLN_PRUNED_24`) |
|---|---:|---|
| **BPD #459 (`p`-Curvature & Shear)** | `8` | `pcurv_sar_p2_mean`, `pcurv_sar_max_horizon`, `pcurv_sar_growth_logratio`, `pcurv_iter_defect_rel_mean`, `pcurv_op_defect_p2_mean`, `pcurv_rel_2step_vs_1step`, `pcurv_pass_reset_holonomy`, `pcurv_early_late_commutator` |
| **TGR #10 (Non-Normal Transients)** | `8` | `nonn_schur_shear_tied_mean`, `nonn_schur_shear_tied_delta`, `nonn_step_shear_max`, `nonn_jordan_tail_align_end`, `nonn_transient_disp_bulge`, `nonn_transient_vel_bulge`, `nonn_acti_apparent_conv`, `nonn_backtrack_cos` |
| **BPD #460 (HN Wire Slopes)** | `8` | `hn_mu_max_mean`, `hn_mu_max_delta`, `hn_slope_gap_mean`, `hn_concavity_excess_end`, `hn_distAt_early_late`, `hn_distAt_to_principal`, `hn_delta_tens_cross_pass`, `hn_wire_proj_deg_loss_ratio` |
| *Optional Dual-Clock (`Basil-1B`)* | *`+4` (`28`)* | `dc_wall_nonflatness_rel`, `dc_plaquette_closure_gap`, `dc_schur_shear_diff_mean`, `dc_distAt_early_late_diff` (on `64 B` wire patches of `diff_block_mean`) |

Vectorization key: all `1`-step, `2`-step, and Schur operators are stacked into 3D tensors (`Phi_steps_T`, `QN_steps_T`, `QD_steps_T`), HN polygon stats run in a single `(N*V, 32)` batch, and `distAt` uses exact tiny `(r × r)` Gram eigendecomposition (`atol < 1e-10` parity with `#461` SVD `distAt` verified in pytest).

---

## 3. Goal 1 — Direct Latency Speedup (`< 5 ms/root`) & `MAM-02` 3D Pareto Frontier (`nb43`)

Measured directly on single-thread CPU over 16 stratified single-root 4-play quads on `nb43_dev` (`N=100` roots) and `nb43_confirm` (`N=200` roots):

| Method (`nb43 confirm`, `N=200` roots) | Wire-Reuse Only (`ms/root`) | End-to-End from `3072d H_6` (`ms/root`) | Speedup vs `#461` `154d` (Same Host / `#461` Ref `118.2 ms`) | `premature_convergence` `AUC / 1-Br` | `terminal_failure` `AUC / 1-Br` |
|---|---:|---:|---:|---:|---:|
| `CTRL_cheap_pca_ridge` | **`0.142`** | `2.052` | — | `0.9468 / 0.9268` | `0.9478 / 0.9277` |
| `GLN_PRUNED_24` (wire-only) | **`3.477`** | `4.523` | `16.2× / 34.0×` | `0.7547 / 0.8696` | `0.7598 / 0.8640` |
| **`PCA_RIDGE_PLUS_GLN_PRUNED_24`** | **`3.945`** (`4.311` dev) | **`4.877`** (`6.265` dev) | **`14.24×` wire / `11.52×` e2e** (`30.0×` vs `118.2 ms`) | **`0.9683 / 0.9437`** | `0.9499 / 0.9286` |
| `PCA_RIDGE_PLUS_GLN_TRIO_154` (`#461`) | — | `56.195` (`65.594` dev) | `1.00×` | `0.9590 / 0.9356` | **`0.9623 / 0.9372`** |
| `BASE_ALL_PLUS_GLN_TRIO_154` (`#461`) | — | `65.343` (`76.272` dev) | `0.86×` | `0.9181 / 0.9137` | `0.9231 / 0.9136` |

### `MAM-02` Certified 3D Global Pareto Frontiers `(AUROC, 1 - Brier, -cpu_ms/root)`

| Target (`nb43`, Both Wire-Reuse & End-to-End Regimes) | Certified Global Pareto Frontier $\mathcal{F}^*_{\text{MAM-02}}$ | Notable Dominance Result |
|---|---|---|
| **`premature_convergence` (`dev` & `confirm`)** | **`['CTRL_cheap_pca_ridge', 'PCA_RIDGE_PLUS_GLN_PRUNED_24']`** | **`PCA_RIDGE_PLUS_GLN_PRUNED_24` CERTIFIED-DOMINATES `#461` `PCA_RIDGE_PLUS_GLN_TRIO_154` on ALL 3 axes simultaneously** (`+0.0212/+0.0094` AUC, `+0.0139/+0.0080` 1-Br, `14.2×–15.2×` faster)! |
| **`terminal_failure` (`dev` & `confirm`)** | **`['CTRL_cheap_pca_ridge', 'PCA_RIDGE_PLUS_GLN_PRUNED_24', 'PCA_RIDGE_PLUS_GLN_TRIO_154']`** | `PCA_RIDGE_PLUS_GLN_PRUNED_24` joins the certified global frontier at `< 5 ms/root` (certified-dominates `BASE_ALL`, `GLN_HNSLOPE_461`, `GLN_TRIO_154`, `BASE_ALL+GLN_154`). |
| **`margin_regression` (`dev` & `confirm`)** | **`['CTRL_cheap_pca_ridge', 'PCA_RIDGE_PLUS_GLN_PRUNED_24', 'PCA_RIDGE_PLUS_GLN_TRIO_154']`** | `PCA_RIDGE_PLUS_GLN_PRUNED_24` joins the certified global frontier at `< 5 ms/root` (`dev 1-Br +0.0028, pH=0.0105` **WIN** over `CTRL_cheap_pca_ridge`). |

---

## 4. Goal 2 — Head-to-Head Across All 5 Real Banks (`GLN_PRUNED_24` vs `154d` & Ceilings)

### 4.1 Bank 1 — `Nanbeige4.3-3B` (`dev N=100` / `confirm N=200` roots)

| Target (Split) | `BASE_ALL` | `BASE+24d` | `PCA_RIDGE` | `PCA_R+154d` | **`PCA_R+24d`** | `PCA_R+24d vs PCA_R` (`ΔAUC`, `95% CI`, `pH`, `1-Br`) | `PCA_R+24d vs PCA_R+154d` (`ΔAUC`, `pH`, `1-Br`) |
|---|---:|---:|---:|---:|---:|---|---|
| **`premature_convergence` (`dev`)** | `0.8506` | `0.8671` | `0.9370` | `0.9472` | **`0.9684`** | **`+0.0314` `[+.0206,+.0428]` `pH=.004` WIN** / `1-Br +.0241` **WIN** | **`+0.0212` `pH=.004` WIN** / `1-Br +.0139` **WIN** |
| **`premature_convergence` (`confirm`)** | `0.8887` | `0.8972` | `0.9468` | `0.9590` | **`0.9683`** | **`+0.0215` `[+.0142,+.0295]` `pH=.004` WIN** / `1-Br +.0169` **WIN** | **`+0.0094` `pH=.004` WIN** / `1-Br +.0080` **WIN** |
| **`terminal_failure` (`dev`)** | `0.8530` | `0.8692` | `0.9370` | `0.9517` | `0.9427` | **`+0.0058` `[+.0020,+.0099]` `pH=.004` WIN** / `1-Br +.0034` **WIN** | `-0.0090` `pH=.054` NULL / `1-Br -.0072` **LOSS** |
| **`terminal_failure` (`confirm`)** | `0.8911` | `0.9000` | `0.9478` | **`0.9623`** | `0.9499` | `+0.0021` `[-.0004,+.0048]` `pH=.111` NULL / `1-Br +.0009` NULL | `-0.0123` `pH=.004` **LOSS** / `1-Br -.0086` **LOSS** |
| **`prem_vs_resolve | p0<0` (`confirm`)** | `0.9751` | `0.9775` | `0.9928` | `0.9882` | **`0.9933`** | `+0.0005` `[-.0008,+.0019]` `pH=.463` NULL / `1-Br +.0002` NULL | **`+0.0051` `[+.0011,+.0099]` `pH=.050` TREND_POS** |
| **`margin_regression` (`confirm`)** | `0.9027` | `0.9129` | `0.9419` | `0.9484` | `0.9436` | `+0.0017` `[-.0014,+.0046]` `pH=.290` NULL / `1-Br +.0013` NULL | `-0.0047` `pH=.252` NULL / `1-Br -.0039` NULL |
| **`early_v0_to_v4` (`confirm`, no `v5`)** | `0.8871` | `0.8936` | `0.9447` | `0.9460` | **`0.9462`** | `+0.0015` `pH=.356` NULL / **`1-Br +.0018 pH<.0001` WIN** | `+0.0002` `pH=1.00` NULL |
| **`early_v0_to_v2` (`confirm`, pass-0)** | `0.8443` | `0.8646` | `0.8933` | **`0.9066`** | `0.8967` | `+0.0034` `pH=.438` NULL / **`1-Br +.0040 pH=.0006` WIN** | `-0.0099` `pH=.128` TREND_NEG |

- **`BASE_ALL_PLUS_GLN_PRUNED_24` vs `BASE_ALL`:** Wins (`pH <= 0.015` **WIN**) on **10/12** target×split pairs on `nb43` (`+0.0065` to `+0.0203` AUROC; `+0.0026` to `+0.0078` 1-Brier), and on pass-0 `early_v0_to_v2`, standalone `24d` `GLN_PRUNED_24` (`0.8164` dev / `0.8514` confirm, `ECE=0.0314`) **beats `BASE_ALL` on `1-Brier` (`+0.0073, pH=0.0261` WIN)** and matches `107d` `GLN_TRIO_154` (`NULL`)!
- **Honest trade-off:** On `nb43 terminal_failure confirm`, `154d` ambient `GLN_TRIO` still adds `+0.0123` AUROC over wire-only `GLN_PRUNED_24` because `154d` accesses the `3072d` ambient codec residual outside the `64 B` wire patch — whereas on `premature_convergence`, pruning removes noisy dimensions and pushes `PCA_RIDGE+24d` **`+0.0094–0.0212` ABOVE `154d`**!

### 4.2 Bank 2 — `Inkling-2-Mini` (`52` Train Roots — Tiny-N Overfit Fix!)

| Target (Split) | `BASE_ALL` | `BASE+154d` | `BASE+24d` | `PCA_RIDGE` | `PCA_R+154d` | **`PCA_R+24d`** | `PCA_R+24d vs PCA_R+154d` (`ΔAUC`, `pH`, `1-Br`) | `PCA_R+24d vs PCA_R` |
|---|---:|---:|---:|---:|---:|---:|---|---|
| **`prem_vs_resolve` (`confirm`, `N=96`)** | `0.8969` | `0.8410` | **`0.9038`** | `0.9574` | `0.8901` *(LOSS)* | **`0.9514`** | **`+0.0614 [+0.0192,+0.1040], pH=.007` WIN** / `1-Br +.0375` **WIN** | `-0.0060` **NULL** (`1-Br -.0009`) |
| **`prem_vs_resolve` (`dev`, `N=63`)** | `0.9634` | `0.8780` | **`0.9590`** | `0.9401` | `0.9213` | **`0.9424`** | `+0.0211` NULL (`BASE+24d vs +154d`: **`+.0809` TREND, `1-Br +.0280` WIN**) | `+0.0022` **NULL** |
| **`early_v0_to_v4` (`confirm`)** | `0.7911` | `0.7320` | **`0.8071`** | `0.8458` | `0.7811` | **`0.8399`** | **`+0.0588` TREND_POS** (`BASE+24d vs +154d`: `+0.0751` TREND_POS) | `-0.0059` **NULL** |
| `terminal_failure` (`confirm`) | `0.7217` | `0.7707` | `0.7220` | `0.8612` | **`0.8987`** | `0.8711` | `-0.0277` NULL (`1-Br -.0118` NULL) | `+0.0098` NULL |
| `premature_convergence` (`confirm`) | `0.8837` | `0.8739` | `0.8478` | **`0.8949`** | `0.8804` | `0.8790` | `-0.0014` NULL (`BASE+24d vs BASE`: `-0.0359` **LOSS**) | `-0.0159` TREND_NEG |
| `margin_regression` (`dev` / `confirm`) | `0.826 / .779` | `0.847 / .799` | `0.823 / .779` | `0.918 / .946` | **`0.933 / .941`** | `0.909 / .942` | `dev -0.0242` **LOSS** / `cf +0.0013` NULL | `dev -.0092` **LOSS** / `cf -.0040` NULL |

- **Takeaway on `Inkling`:** Pruning `154d -> 24d` **completely fixes `#461`'s flagship tiny-N overfit failures** (`prem_vs_resolve confirm`: `-0.0673 LOSS` -> `-0.0060 NULL`, recovering `+0.0614` AUROC & `+0.0375` 1-Brier, `pH <= 0.007` **WIN**; `early_v0_to_v4 confirm`: `-0.0647` -> `-0.0059 NULL`, recovering `+0.0588`!). Conversely, on full-sample `Inkling` `terminal_failure` and `margin_regression dev`, `#461`'s ambient `154d` features still hold a `+0.024–0.044` edge because of ambient dark-fiber signals.

### 4.3 Banks 4 & 5 — `Dory 1.0-4B` & `Huginn-0125` (`12` Train Quads, Strictly Dev-Only)

| Model & Target (Split) | `BASE_ALL` | `CTRL_PCA_R` | `GLN_154d` | **`GLN_24d`** | `PCA_R+154d` | **`PCA_R+24d`** | `24d vs 154d` Key Verified Outcome |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Dory` `all` (`dev_seen`)** | `0.5345 / .798` | `0.8060 / .842` | `0.5563 / .758` | **`0.6370 / .822`** | `0.7230 / .751` | **`0.8027 / .841`** | `PCA_R+24d vs +154d`: **`+0.0798` TREND, `1-Br +0.0905 pH=.0002` WIN**; eliminates `154d` `-0.0906` 1-Br LOSS! |
| **`Dory` `all` (`dev_unseen`)** | **`0.6540 / .743`** | `0.6154 / .748` | `0.4603 / .719` | `0.5266 / .775` | `0.5812 / .711` | **`0.6056 / .754`** | `PCA_R+24d vs +154d`: `1-Br +0.0430 pH=.0002` **WIN**; `BASE+24d` trims `#461`'s `-0.1010` loss to `-0.0757` (still **LOSS** vs `BASE_ALL`). |
| **`Dory` `pivot` (`dev_seen`)** | `0.6579 / .585` | `0.9296 / .886` | `0.7615 / .520` | `0.6217 / .758` | `0.9140 / .529` | **`0.9208 / .885`** | `PCA_R+24d vs +154d`: **`1-Br +0.3554 pH=.0004` WIN** (`ECE 0.4767 -> 0.0864`!). |
| **`Dory` `pivot` (`dev_unseen`, OOD)** | `0.6289 / .715` | `0.2529 / .505` | `0.3691 / .507` | **`0.7207 / .761`** | `0.2998 / .500` | `0.4131 / .516` | **`GLN_PRUNED_24` vs `GLN_TRIO_154`: `+0.3516 [+0.214,+0.507], pH=.004` WIN (`1-Br +.2542` WIN)**; `PCA_R+24d vs PCA_R` **`+0.1602, pH=.004` WIN**! |
| **`Huginn` `all` / `pivot` (`unseen`)** | `0.509 / .440` | `0.564 / .537` | `0.483 / .438` | `0.524 / .598` | `0.516 / .467` | `0.566 / .595` | Honest degenerate-model null (`100%` `NO` outputs): all AUROC contrasts **NULL**; `24d` eliminates `154d`'s two `1-Br` calibration LOSSes! |

### 4.4 Tabular Cross-Architecture Transfer (`NB43 3072d 2-pass` $\to$ `INKY 2304d 3-pass`) — Honest Mechanistic Negative

| Target & Regime (`confirm` holdout) | `BASE_ALL` | **`GLN_HNSLOPE_461`** | `GLN_TRIO_154` | **`GLN_PRUNED_24`** | `BASE+24d` | `GLN_PRUNED_24 vs GLN_HNSLOPE_461` |
|---|---:|---:|---:|---:|---:|---|
| `terminal_failure` (`zero_shot_raw`) | `0.5269 / .766` | **`0.6584 / .768`** | `0.6048 / .661` | `0.4754 / .777` | `0.5084 / .766` | `ΔAUC -0.1829, pH=.003` **LOSS** (`1-Br +0.0094` **WIN**; `+0.1163` vs `154d`!) |
| `terminal_failure` (`zero_shot_unsup_norm`) | `0.5979 / .800` | **`0.7054 / .820`** | `0.6680 / .821` | `0.4824 / .803` | `0.5710 / .794` | `ΔAUC -0.2230, pH=.003` **LOSS** (`dev`: `0.4709 vs 0.7447`, `-0.2738` **LOSS**) |
| `premature_convergence` (`zero_shot_unsup_norm`) | `0.6431 / .840` | **`0.7527 / .854`** | `0.7083 / .855` | `0.4889 / .838` | `0.6199 / .833` | `ΔAUC -0.2638, pH=.003` **LOSS** (`dev`: `0.4640 vs 0.7594`, `-0.2955` **LOSS**) |
| `margin_regression` (`zero_shot_unsup_norm`) | `0.2544 / .681` | `0.3755 / .716` | `0.3489 / .708` | `0.4179 / .746` | `0.2545 / .676` | *(All inverted `< 0.50`; `24d` least inverted & best `1-Br`: `+0.0306` **WIN**)* |

- **Exact Mechanistic Diagnosis:** Wire-only `GLN_PRUNED_24` cures `#461`'s raw-transfer logit blow-up (`zero_shot_raw` `1-Brier 0.7771 vs 0.6608`, `+0.1163` **WIN**), **but fails zero-label AUROC transfer (`~0.48` vs `0.71–0.75`)** because (i) `Z_wire` uses pass-specific SVD bases with incompatible boundary indices (`2-pass [0:3, 3:6]` on `NB43` vs `3-pass [0:2, 2:4, 4:6]` on `INKY`), and (ii) `Z_wire` discards the ambient dark-fiber residual `||H_std - H_recon||` that carried `#461` `GLN_HNSLOPE`'s transfer signal!

---

## 5. Goal 3 — Direct 3-Seed Neural `Beholder_P2R6x2C2_looped + GLN_PRUNED_24` Fusion & Transfer

Exact `BEHOLDER-HIVE-02` protocol (`SEEDS = [202601, 202602, 202603]`, `nb43_steps=48 bs=48`, `inky_steps=44 bs=32`, `lr=7e-3`, disjoint `train_cal` temperature scaling, zero masked-visit GLN leakage verified by bit-exact pytest assertion):

### 5.1 Single-Architecture Native Training (`nb43` & `inky_ndif`)

| Cohort (Split) | Method (Params) | `Acc` | `Macro-F1` | `RvW AUC` | `ok_AUC` | `1 - Brier` (`ECE`) | `IntFid` (`dmR2`) | **`M_SNR`** | `ms/root` | Key Paired Root Tests (`Fused vs Native`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `nb43` (`dev`) | `Beholder_P2R6x2C2_looped` (`348,114`) | `0.7508` | `0.5946` | `0.9951` | `0.9801` | `0.9495 (.037)` | `0.8888 (.934)` | `+0.6979` | `47.80` | — |
| `nb43` (`dev`) | **`+ GLN_PRUNED_24`** (`352,444`, `+1.24%`) | `0.7508` | `0.5988` | `0.9945` | `0.9717` | `0.9463 (.027)` | `0.8830 (.923)` | **`+0.7173`** | `31.00` | **`M_SNR +0.0193 [+.0063,+.0324], pH=.015` WIN**; `ECE -.0103`; others NULL |
| `nb43` (`holdout`) | `Beholder_P2R6x2C2_looped` | `0.7475` | `0.4702` | `0.9945` | `0.9779` | `0.9538 (.022)` | `0.8881 (.928)` | `+0.6970` | `38.71` | — |
| `nb43` (`holdout`) | **`+ GLN_PRUNED_24`** | **`0.7612`** | `0.4784` | `0.9938` | `0.9772` | `0.9529 (.023)` | `0.8808 (.923)` | `+0.7030` | `30.81` | `Acc +0.0138` (Wilc `p=.041`, `pH=.200` NULL); `IntFid -.0073` (`pH=.140` NULL) |
| `inky` (`dev`) | `Beholder_P2R6x2C2_looped` | `0.7188` | `0.3974` | `0.9154` | `0.8478` | `0.8861 (.071)` | `0.7721 (.715)` | `+0.2371` | `55.34` | — |
| `inky` (`dev`) | **`+ GLN_PRUNED_24`** | `0.7370` | **`0.4857`** | `0.8952` | `0.8171` | `0.8722 (.085)` | `0.7835 (.736)` | **`+0.2919`** | `62.95` | **`M_SNR +0.0548 [+.0145,+.0965], pH=.030` WIN**; `1-Br -.0139` (`pH=.120` NULL) |
| `inky` (`holdout`) | `Beholder_P2R6x2C2_looped` | `0.7257` | `0.4283` | `0.9423` | `0.8583` | `0.8772 (.088)` | `0.7586 (.672)` | `+0.2613` | `41.21` | — |
| `inky` (`holdout`) | **`+ GLN_PRUNED_24`** | `0.7361` | `0.4604` | **`0.9701`** | `0.8567` | `0.8752 (.099)` | `0.7596 (.674)` | `+0.2799` | `58.45` | `RvW +0.0277`, `Acc +0.0104`, `M_SNR +0.0186` (all root tests NULL at `N=48`) |

### 5.2 Cross-Architecture Neural Transfer (`NB43 2-pass` $\to$ `INKY 3-pass`, 3 Seeds)

| Transfer Arm (`holdout N=48` / `dev N=32`) | Adapted Params | `holdout Acc` | `ho RvW AUC` | `ho ok_AUC` | `ho 1-Brier` (`ECE`) | `ho IntFid` (`dmR2`) | `ho M_SNR` | Paired Contrast vs Native Baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Transfer_Beholder_zero_shot` (native) | `0.00%` | `0.4149` | `0.2509` | `0.4057` | `0.7463 (.244)` | `0.5339 (-.066)` | `-0.0753` | Baseline |
| `Transfer_Beholder_GLN24_zero_shot_raw` | `0.00%` | `0.4444` | `0.3369` | `0.4373` | **`0.7709 (.214)`** | `0.5243 (-.131)` | `-0.0945` | **`1-Br +.0246 (pH=.004)` WIN, `RvW score +.0464 (pH=.0025)` WIN** *(dev `1-Br +.0397` WIN)*; still `<0.50` AUC! |
| `Transfer_Beholder_GLN24_zero_shot_unsup_norm` | `0.00%` | `0.4427` | `0.4079` | `0.4723` | `0.7500 (.233)` | `0.5263 (-.108)` | `-0.0931` | `RvW AUC +0.1570`, `ok_AUC +0.0665`, `Acc +0.0278` (`pH=.080` NULL); still `<0.50`! |
| **`Transfer_Beholder_pass_calibrated` (native)** | `1.88%` | **`0.7934`** | **`0.9546`** | **`0.9013`** | **`0.8875 (.073)`** | `0.7976 (.725)` | **`+0.6037`** | Native `BEHOLDER-HIVE-02` winner! |
| `Transfer_Beholder_GLN24_pass_calibrated` | `1.85%` | `0.7240` | `0.8810` | `0.8328` | `0.8499 (.115)` | `0.8020 (.730)` | `+0.5415` | **`Acc -.0694, 1-Br -.0375, M_SNR -.0621 (all pH=.0025)` LOSS** (frozen 2-pass wire gate hurts 3-pass!) |
| `Transfer_Beholder_GLN24_pass_and_gate_cal` | `3.08%` | `0.7552` | `0.9116` | `0.8676` | `0.8628 (.100)` | **`0.8147 (.762)`** | `+0.5517` | `dev dmR2 +.0524 / ho +.0375`, `IntFid +.0220 / +.0170` (NULL); **`1-Br -.0247 (pH=.024)` & `M_SNR -.0520 (pH=.0025)` LOSS** |

---

## 6. Goal 4 — Calibrated OOD Abstention Fix (`Basil-1B` `ECE` & `G1/G5` Gate Audit)

All temperature scalers ($T_{\text{cal}} \ge 1.0$), shrinkage Mahalanobis covariances (`G1`), `64 B` wire-norm statistics (`G1`), `GLN_PRUNED_24` `pcurv`/`distAt` shift statistics (`G5`), and abstention thresholds (`tau_90`, `tau_95`, `tau_98`) were fitted **strictly on ID `cal_96` grouped OOF** with **zero access to `dev_seen_72` or `dev_unseen_72` labels**.

### 6.1 OOD Detection AUROC (`dev_seen_72` ID vs `dev_unseen_72` OOD) & `cal_96`-Locked `G1/G5` Fail-Closed Abstention

| Method (Mode) | OOD Det. AUROC (`G1` / `G5` / `G1+G5`) | `tau_95` ID Retention (`dev_seen`) | `tau_95` OOD Abstention (`dev_unseen`) | **`tau_95` Bal. Acc.** (`tau_98`) | Accepted `ECE` / `1-Brier` / `Err` (`tau_95`) | Combined `144`-Root `AURC` (`No Gate -> G1/G5`) |
|---|---|---:|---:|---:|---|---|
| `GLN_HNSLOPE_461` (`55d`, prefill) | `1.000 / 0.985 / 1.000` | `5.56%` *(over-abstains!)* | `100.0%` | `52.78%` (`57.64%`) | `0.464 / 0.536 / 50.0%` | `0.3228 -> 0.4343` *(55d Maha ill-conditioned on N=96)* |
| **`GLN_PRUNED_24`** (prefill) | **`1.000 / 0.985 / 1.000`** | **`97.22%`** (`70/72`) | **`100.0%`** (`72/72`) | **`98.61%`** (`99.31%`) | `0.1302 / 0.8690 / 15.71%` | **`0.3517 -> 0.1920`** (`1.83×` lower risk) |
| **`GLN_PRUNED_28_DC`** (dual-clock) | **`1.000 / 0.985 / 1.000`** | **`97.22%`** (`70/72`) | **`100.0%`** (`72/72`) | **`98.61%`** (`99.31%`) | `0.1102 / 0.8638 / 14.29%` | **`0.2729 -> 0.1764`** (`1.55×` lower risk) |
| **`PCA_RIDGE_PLUS_GLN_PRUNED_24`** | **`1.000 / 0.985 / 1.000`** | **`95.83%`** (`69/72`) | **`100.0%`** (`72/72`) | **`97.92%`** (`99.31%`) | **`0.0825 / 0.8977 / 11.59%`** | **`0.5294 -> 0.1528`** (**`3.46×` lower risk!**) |
| **`PCA_RIDGE_PLUS_GLN_PRUNED_28_DC`** | **`1.000 / 0.985 / 1.000`** | **`95.83%`** (`69/72`) | **`100.0%`** (`72/72`) | **`97.92%`** (`99.31%`) | **`0.0773 / 0.8978 / 11.59%`** (`0.0721 / 0.9003 / 11.27%` @ `tau_98`) | **`0.5058 -> 0.1520`** (**`3.33×` lower risk!**) |
| `CTRL_cheap_pca_ridge` (control) | `1.000 / 0.985 / 1.000` | `95.83%` (`69/72`) | `100.0%` (`72/72`) | `97.92%` (`99.31%`) | `0.0871 / 0.8976 / 13.04%` | `0.5030 -> 0.1516` |

### 6.2 Post-Calibration `ECE` & `1 - Brier` Recovery on `Basil-1B` (`dev_seen_72` ID & `dev_unseen_72` OOD)

| Method (Mode) | `dev_seen` ID (`#461` Platt $\to$ `stage2` Damped) `AUC / ECE / 1-Br` | `dev_unseen` OOD `#461` Platt `AUC / ECE / 1-Br` | **`dev_unseen` OOD `stage2` Single-Sample Damped** `AUC / ECE / 1-Br` | *Optional `stage4` Zero-Label Batch Norm (`dev_unseen`)* `AUC / ECE / 1-Br / AURC` |
|---|---|---|---|---|
| `GLN_HNSLOPE_461` (prefill) | `0.703 / .474 / .534 -> 0.794 / .255 / .730` | `0.863 / 0.5138 / .486` | **`0.9259 / 0.3105 / 0.7453`** (`+0.259` 1-Br!) | **`0.9212 / 0.1134 / 0.8493 / 0.0805`** (`acc 76.4%`) |
| `GLN_HNSLOPE_461` (dual-clock) | `0.726 / .468 / .541 -> 0.810 / .248 / .738` | `0.860 / 0.5137 / .486` | **`0.9174 / 0.2702 / 0.7455`** (`+0.259` 1-Br!) | **`0.8710 / 0.1108 / 0.8381 / 0.1005`** (`acc 76.4%`) |
| **`GLN_PRUNED_24`** (prefill) | `0.867 / .127 / .867 -> 0.867 / .125 / .868` | `0.532 / 0.4162 / .559` | **`0.3490 / 0.0441 / 0.7439`** (**`9.4×` ECE drop!**) | `0.6471 / 0.3217 / 0.7006 / 0.3104` |
| **`GLN_PRUNED_28_DC`** (dual-clock) | `0.872 / .115 / .864 -> 0.871 / .116 / .864` | `0.646 / 0.4166 / .558` | **`0.6517 / 0.0504 / 0.7506`** (**`8.3×` ECE drop**, AUC preserved!) | `0.7676 / 0.2081 / 0.7804 / 0.1814` (`acc 75.0%`) |
| **`PCA_RIDGE_PLUS_GLN_PRUNED_28_DC`** | `0.926 / .105 / .892 ->` **`0.926 / .063 / .897`** | `0.348 / 0.4141 / .576` | **`0.3568 / 0.0814 / 0.7447`** (`5.1×` ECE drop!) | **`0.8046 / 0.1627 / 0.8355 / 0.1169`** (`acc 70.8%`) |
| `CTRL_cheap_pca_ridge` | `0.928 / .078 / .892 -> 0.931 / .077 / .897` | `0.338 / 0.4207 / .574` | `0.3467 / 0.0836 / 0.7444` | `0.7398 / 0.2226 / 0.8134 / 0.1592` |

- **Two Complementary Cures Verified:** (1) Under strict single-sample fail-closed deployment (zero batch stats), `G1/G5` abstains on `100%` of `dev_unseen_72` OOD while retaining `95.8%–98.6%` of ID `dev_seen_72` (`ECE = 0.072–0.082`, `AURC` cut `3.46×`), and distance-aware temperature damping cuts un-abstained OOD `ECE` by `5.1×–9.4×` (`0.416 -> 0.044–0.081`) without touching ID sharpness! (2) Under optional zero-label batch standardization (`stage4`), `PCA_RIDGE_PLUS_GLN_PRUNED_28_DC` reaches `0.8046` AUROC (`+6.5 pp` over `PCA_RIDGE`), and `GLN_HNSLOPE_461` reaches `0.9212` AUROC / `0.1134` ECE!

---

## 7. Goal 5 — Unmodified `EvalMath` Preflight (`bc45006d...`, `nb43_dev`, `N=100` Roots)

| Contrast (`nb43_dev`, `N=100` Independent Roots, Honest Fit-Seed Shams) | Mean Pilot Effect | 95% Sham Floor | Verdict | Statistical Gate |
|---|---:|---:|---|---|
| `nb43_dev_premconv_pcaridge_plus_gln24_vs_pcaridge` (`1-Brier`) | **`+0.02407`** | `0.05299` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_termfail_base_plus_gln24_vs_base` (`1-Brier`) | `+0.00780` | `0.10018` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_termfail_pcaridge_plus_gln24_vs_pcaridge` (`1-Brier`) | `+0.00339` | `0.04689` | `PILOT_EFFECT_BELOW_FLOOR` | **`BLOCKED`** |
| `nb43_dev_marginreg_pcaridge_plus_gln24_vs_pcaridge` (`1-Brier`) | `+0.00283` | `0.04481` | `PILOT_EFFECT_BELOW_FLOOR` | **`BLOCKED`** |
| `nb43_dev_early_v0v2_pcaridge_plus_gln24_vs_pcaridge` (`1-Brier`) | `+0.00239` | `0.05046` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_termfail_pcaridge_gln24_vs_gln154` (`1-Brier`) | `-0.00717` | `0.04689` | `NO_POSITIVE_PILOT_SIGNAL` | **`BLOCKED`** |
| `nb43_dev_neural_beholder_gln24_vs_beholder_omb` (`1-Brier`, 3-seed) | `-0.00326` | `0.17855` | `NO_POSITIVE_PILOT_SIGNAL` | **`BLOCKED`** |
| `nb43_dev_neural_beholder_gln24_vs_beholder_intfid` (`IntFid`, 3-seed) | `-0.00579` | `0.45165` | `NO_POSITIVE_PILOT_SIGNAL` | **`BLOCKED`** |

**Result:** `0/8 READY_FOR_REVIEW`, `8/8 BLOCKED`, `confirmation_authorized = false`.

---

## 8. Deliverables & Verification Artifacts

- `pruned_gln_channel.py` — Zero-overhead `64 B` wire-patch `PrunedGLNWiredSuite` (`GLN_PRUNED_24` & `+4` dual-clock), `BeholderGLNPrunedFusedObserver` (`GLNFusionGate`), and `OODCalibratedAbstentionGate` (`G1/G5` + distance-aware temperature damping).
- `run_beholder_gln_pruned_02.py` — Deterministic CPU-only end-to-end runner covering all 5 banks, tabular & 3-seed neural Beholder fusion/transfer, Basil-1B OOD ECE/abstention audit, direct latency benchmarking, `MAM-02` 3D frontiers, and unmodified `evalmath_preflight.py`.
- `test_beholder_gln_pruned_02.py` — `9/9` passing pytest suite verifying zero-GPU enforcement, all 13 sealed-reserve blocks, unmodified `evalmath_preflight.py` SHA-1, exact `distAt` parity & `O(k)` gauge invariance, fixed-width `24` & `< 5 ms/root` speed, dimensionless scale invariance, neural zero-masked-visit leakage, OOD gate invariants, and receipt/path-scrub parity.
- `receipts/beholder_gln_pruned_02_receipt.json`, `receipts/evalmath_preflight_summary.json`, `receipts/evalmath/*.json`.
- `VERDICT.md`, `REPORT.md`, and `SHA256SUMS.txt`.
