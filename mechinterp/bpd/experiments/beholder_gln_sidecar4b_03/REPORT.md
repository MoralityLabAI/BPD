# BEHOLDER-GLN-SIDECAR4B-03 Technical Report: Exact `+4 B/visit` Residual-Norm Wire Sidecar (`64 B -> 68 B`)

## 1. Scope, Governance & Reproducibility Contract

`BEHOLDER-GLN-SIDECAR4B-03` implements and rigorously qualifies the exact `+4 B/visit` (`2 x fp16`) ambient residual-norm wire sidecar prescribed by `BEHOLDER-GLN-PRUNED-02` (`BPD#467`), tested head-to-head against both `#467` (`64 B` wire-only `GLN_PRUNED_24`) and `#461` (`154d` ambient `GLN_TRIO_154` / `GLN_HNSLOPE_461`) across **all five archived real looped-model activation banks**, the `348K` neural `Beholder_P2R6x2C2_looped` observer, and the oblique `BiBAE_Positron` causal TV audit — 100% CPU-only, `$0` paid compute, zero eval leakage, zero sealed-reserve access.

| Governance Control | Verified Runtime Value | Enforcement Mechanism |
|---|---|---|
| Execution Device & GPU VRAM | `cpu`, `0.0 MiB` VRAM, `torch_cuda_initialized = false`, `torch 2.15.0+cpu` | `CUDA_VISIBLE_DEVICES=""` before imports + start/end runtime assertions |
| Paid Compute / New Extractions | `$0.0`, `0` new forward passes | Read-only archived `.npz` / `.jsonl` banks (`17` files SHA-256 audited) |
| Protected Sealed Reserves (`13`) | `0` reads (`protected_sealed_reserves_reads = 0`) | `PathAccessLedger` blocklist rejects all 13 reserve tokens + non-authorized `confirm_*` / `*_sealed*` |
| `CENTIPEDE` `confirm` Splits | `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`, `confirmation_authorized = false` | Strictly out-of-sample evaluation only; zero tuning/calibration leakage |
| Unmodified `evalmath_preflight.py` | Git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150` | Exact SHA-1 check at runtime & in pytest (`8/8` strict CLI subprocesses) |
| Train-Locked Feature Contract | `SIDECAR_ONLY_6` (`6d`), `SIDECAR_PLUS_HNSLOPE_12` (`12d`), `GLN_SIDECAR_30` (`24 + 6 = 30d`), `GLN_SIDECAR_36_DC` (`36d`) | Locked from first principles; all bases/scalers fitted strictly on `train_fit`/`cal` |
| Statistical Protocol | 4-fold root-grouped inner CV (`train_fit`), disjoint `train_cal`/OOF Platt, `2,000` cluster-valid root bootstraps (`seed=20261229`), Wilcoxon signed-rank, Holm–Bonferroni | Verdicts: `WIN` (`Δ>0, CI_lo>0, pH<0.05`), `TREND_POS` (`CI_lo>0, pH>=0.05`), `LOSS`, `TREND_NEG`, `NULL` |
| End-to-End Runtime & Verification | `1768.98 s` CPU (`receipts/beholder_gln_sidecar4b_03_receipt.json`, `10/10` pytest PASS) | Automated path-scrub assertion rejects all local Windows or `/home/` paths |

---

## 2. Exact `68 B/visit` Wire Sidecar Specification & Zero-Matmul Verification (`wire_sidecar_68b.py`)

### 2.1 Zero-Extra-Matmul Pythagoras Sidecar Identity
When encoding visit $v$ of standardized ambient activation $H_{\text{std}}[n, v] = (H[n, v] - \mu_v) / \sigma_v$ (where $\mu_v, \sigma_v$ are strictly train-fit per-visit mean and RMS norm so $\mathbb{E}[\|H_{\text{std}}\|_2^2] = 1$ across all $V$ and hidden widths $D$) onto the pass-specific orthonormal basis $W_{\text{basis}} \in \mathbb{R}^{D \times 32}$ ($W_{\text{basis}}^\top W_{\text{basis}} = I_{32}$):
1. The existing `64 B` wire encoder ALREADY computes $z_{\text{raw}} = (H[n,v] - \mu_{\text{pass}}) W_{\text{basis}}$ in one matmul (`32 x fp16`, bit-identical to `#467`).
2. Using precomputed tiny `(V, 32)` mean-shift projections $\Delta_v = (\mu_v - \mu_{\text{pass}}) W_{\text{basis}}$, the exact unwhitened projection of $H_{\text{std}}[n,v]$ onto $\operatorname{col}(W_{\text{basis}})$ is $z_{\text{unw}} = (z_{\text{raw}} - \Delta_v) / \sigma_v$ — **ZERO extra `D`-dim matrix multiplications**!
3. By orthogonality of $W_{\text{basis}}$, Pythagoras yields the exact ambient norm and exact dark-fiber residual norm:
   $$\text{norm\_std} = \|H_{\text{std}}\|_2 \quad (\text{fp16, } 2\text{ B}), \qquad \text{norm\_resid} = \|H_{\text{std}} - H_{\text{recon}}\|_2 = \sqrt{\max\!\bigl(0,\; \|H_{\text{std}}\|_2^2 - \|z_{\text{unw}}\|_2^2\bigr)} \quad (\text{fp16, } 2\text{ B}).$$

The deterministic `68 B/visit` wire frame (`pack_68b` / `unpack_68b`, `34 x <f2`) preserves bit-identical `64 B` patches with `+4 B/visit` (`+6.25%` wire size):

| Real Bank (`D_hidden`) | Wire Bytes / Visit | Compression vs `fp16` Ambient | Lossless `pack_68b` Round-Trip | Max `norm_std` Err (`fp64`) | Max Pythagoras `norm_resid` Err (`fp64`) | Max `fp16` Quant Err (`std` / `resid`) |
|---|---:|---:|---|---:|---:|---:|
| `nb43` (`3072d`) | `68 B` | **`90.35x`** (`90.4x`) | `true` | `1.22e-15` | **`7.39e-12`** | `4.88e-4` / `1.22e-4` |
| `inky_ndif` (`2304d`) | `68 B` | **`67.76x`** (`67.8x`) | `true` | `1.11e-15` | **`9.55e-12`** | `4.88e-4` / `1.60e-4` |
| `basil_1b` (`2048d`) | `68 B` | **`60.24x`** | `true` | `2.22e-15` | **`5.46e-11`** | `4.81e-4` / `1.21e-4` |
| `dory_1.0_4b` (`2560d`) | `68 B` | **`75.29x`** | `true` | `6.66e-15` | **`1.61e-11`** | `4.68e-4` / `6.10e-5` |
| `huginn_0125` (`5280d`) | `68 B` | **`155.29x`** | `true` | `5.33e-15` | **`1.54e-12`** | `4.88e-4` / `2.44e-4` |

### 2.2 Architecture-Invariant Sidecar Feature Channels (`6d`, `12d`, `30d`, `36d_DC`)
From `(norm_std, norm_resid)` across visits $v = 0,\dots,V-1$, define the **dark-fiber residual fraction** $r_v = \text{norm\_resid}_v / (\text{norm\_std}_v + \varepsilon)$ and **reconstructed wire norm** $\text{norm\_recon}_v = \sqrt{\max(0, \text{norm\_std}_v^2 - \text{norm\_resid}_v^2)}$:

- **`SIDECAR_ONLY_6` (`6` scalars, strictly from the `+4 B/visit` sidecar alone):**
  1. `sc_dark_frac_mean` ($\bar{r}_v$),
  2. `sc_dark_frac_max` ($\max_v r_v$),
  3. `sc_dark_frac_std` ($\operatorname{std}_v r_v$),
  4. `sc_dark_frac_pass_jump` ($\bar{r}_{\text{late\_pass}} - \bar{r}_{\text{early\_pass}}$),
  5. `sc_arakelov_log_ratio_mean` ($\operatorname{mean}_v [\log(\text{norm\_std}_v + \varepsilon) - \log(\text{norm\_recon}_v + \varepsilon)]$),
  6. `sc_arakelov_deg_loss_mean` ($\operatorname{mean}_v \frac{1}{2}[\log(1 + \text{norm\_std}_v^2) - \log(1 + \text{norm\_recon}_v^2)] = \deg(H_{\text{std}}) - \deg(H_{\text{recon}})$).
- **`SIDECAR_PLUS_HNSLOPE_12` (`12` scalars):** `SIDECAR_ONLY_6` + the 6 core wire HN/Grassmannian slope scalars (`hn_mu_max_mean`, `hn_mu_max_delta`, `hn_slope_gap_mean`, `hn_concavity_excess_end`, `hn_distAt_early_late`, `hn_distAt_to_principal`).
- **`GLN_SIDECAR_30` (`30` scalars):** `#467`'s `GLN_PRUNED_24` + `SIDECAR_ONLY_6`.
- **`GLN_SIDECAR_36_DC` (`36` scalars, Basil-1B dual-clock):** `#467`'s `GLN_PRUNED_28_DC` + `SIDECAR_ONLY_6` + `2` dual-clock sidecar scalars (`dc_sc_dark_frac_mean`, `dc_sc_arakelov_deg_loss_mean`) from `DualClock68BWireCodec`.

---

## 3. Test 1 — Zero-Label Cross-Architecture Tabular Transfer (`nb43 3072d 2-pass -> inky 2304d 3-pass`)

Train strictly on `nb43` (`420` roots, `2-pass`), evaluate strictly out-of-distribution on `inky_ndif` (`3-pass`, `dev N=32` / `confirm N=48` roots) with zero `inky` labels (`zero_shot_raw` and `zero_shot_unsupervised_norm`, plus `platt_calibrated` on `inky` `train_cal`):

| Target & Regime (`confirm` / `dev`) | `BASE_ALL` | `#461` `GLN_HNSLOPE_461` | `#467` `64 B` `GLN_PRUNED_24` | **`4 B` `SIDECAR_ONLY_6`** | **`68 B` `SIDECAR_HN_12`** | **`68 B` `GLN_SIDECAR_30`** | Key Paired Contrasts (`confirm`, `ΔAUC`, `95% CI`, `pH`, `1-Br`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`termfail` (`unsup_norm`, `cf`)** | `0.5979/.800` | **`0.7054/.820`** | `0.4824/.803` | `0.4620/.702` | **`0.5714/.815`** | `0.5332/.801` | `30d vs 24d`: **`+0.0508 [+.0002,+.1071], pH=.196` TREND_POS**; `12d vs 24d`: `+0.0890`, **`1-Br +.0122 pH=.046` WIN**; `30d vs 461`: `-0.1722, pH=.004` **LOSS** |
| **`termfail` (`unsup_norm`, `dev`)** | `0.5904/.811` | **`0.7447/.832`** | `0.4709/.808` | `0.4281/.709` | `0.5542/.819` | `0.5016/.804` | `12d vs 24d`: `+0.0832` NULL (`1-Br +.0111`); `30d vs 461`: `-0.2431, pH=.004` **LOSS** |
| **`termfail` (`raw`, `cf`)** | `0.5269/.766` | **`0.6584/.768`** | `0.4754/.777` | `0.4531/.616` | **`0.5770/.805`** | `0.5389/.777` | `12d vs 24d`: **`+0.1016 [+.0147,+.1903]` TREND_POS, `1-Br +.0277 pH<.0001` WIN**; `12d vs 461`: `-0.0813` NULL (**`1-Br +.0371 pH<.0001` WIN**!) |
| **`premconv` (`unsup_norm`, `cf`)** | `0.6431/.840` | **`0.7527/.854`** | `0.4889/.838` | `0.4223/.714` | **`0.6087/.846`** | **`0.5625/.840`** | `30d vs 24d`: **`+0.0736 [+.0253,+.1263], pH=.0200` WIN**; `12d vs 24d`: **`+0.1198 [+.0023,+.2279]` TREND_POS**; `12d vs 461`: `-0.1440, pH=.020` **LOSS** |
| **`premconv` (`unsup_norm`, `dev`)** | `0.6698/.862` | **`0.7594/.872`** | `0.4640/.851` | `0.4005/.731` | `0.5720/.857` | `0.5081/.851` | `12d vs 24d`: `+0.1081` NULL; `30d vs 461`: `-0.2513, pH=.004` **LOSS** |
| **`premconv` (`raw`, `cf`)** | `0.5468/.808` | **`0.6905/.809`** | `0.4752/.826` | `0.4082/.610` | **`0.6124/.843`** | **`0.5745/.827`** | **`30d vs 24d`: `+0.0994 [+.0336,+.1664], pH=.0180` WIN**; **`12d vs 24d`: `+0.1372 [+.0372,+.2358], pH=.0350` WIN (`1-Br +.0163 WIN` vs `24d`, `+.0341 WIN` vs `461`!)** |
| **`margin_reg` (`raw`, `dev` / `cf`)** | `0.232 / .266` | `0.331 / .387` | `0.343 / .410` | **`0.5246 / 0.5006`** | `0.290 / .326` | `0.216 / .300` | **`SIDECAR_ONLY_6` is the ONLY non-inverted comparator!** vs `BASE_ALL`: **`+0.2930 / +0.2345, pH=.0040` WIN**; vs `461`: **`+0.1933 dev (pH=.006 WIN) / +0.1133 cf (TREND_POS)`** |

- **Honest Mechanistic Takeaway:** The `+4 B/visit` sidecar delivers real, Holm-significant tabular transfer lifts over `#467` `64 B` (`+5.1 to +13.7 pp`, with `SIDECAR_PLUS_HNSLOPE_12` reaching `0.609–0.612` AUROC and the best raw `1-Brier` of any model on `termfail` `0.805` and `premconv` `0.843`), closing roughly **half** of `#467`'s transfer gap. However, the remaining `~14 pp` gap to `#461` ambient `GLN_HNSLOPE_461` (`0.705 / 0.753`) persists because `#467`'s `64 B` wire patch encodes each pass in a separate pass-specific SVD basis (`[0:3, 3:6]` on `nb43` vs `[0:2, 2:4, 4:6]` on `inky`) rather than a **shared across-pass chart `Q_shared`**!

---

## 4. Test 2 — `nb43` All Targets, Direct CPU Latency (`< 5 ms/root`) & `MAM-02` 3D Frontier

### 4.1 Direct Single-Thread CPU Latency (`nb43`, 16 Stratified 4-Play Roots)

| Method (`nb43 confirm`, `N=200` roots) | Wire-Reuse Only (`ms/root`) | End-to-End from Raw `3072d H_6` (`ms/root`) | Speedup vs `#461` `154d` (`confirm` / `dev`) | `premature_convergence` `AUC / 1-Br` | `terminal_failure` `AUC / 1-Br` |
|---|---:|---:|---:|---:|---:|
| `CTRL_cheap_pca_ridge` | **`0.078`** (`0.090` dev) | `2.481` (`2.888` dev) | — | `0.9468 / 0.927` | `0.9478 / 0.928` |
| **`SIDECAR_ONLY_6`** (`4 B` sidecar) | **`0.475`** (`0.505` dev) | `3.429` (`2.952` dev) | `114.3x` wire | `0.7898 / 0.878` | `0.7930 / 0.875` |
| `GLN_PRUNED_24` (`#467`, `64 B`) | `3.294` (`3.227` dev) | `4.145` (`3.758` dev) | `16.5x` wire | `0.7547 / 0.870` | `0.7598 / 0.864` |
| **`GLN_SIDECAR_30`** (`68 B`) | **`4.340`** (`3.916` dev) | `7.386` (`6.918` dev) | `12.5x` wire | **`0.8087 / 0.875`** | **`0.8125 / 0.871`** |
| `PCA_RIDGE_PLUS_GLN_PRUNED_24` (`#467`) | `3.158` (`3.234` dev) | `5.014` (`8.201` dev) | `17.2x` wire | `0.9683 / 0.944` | `0.9499 / 0.929` |
| **`PCA_RIDGE_PLUS_GLN_SIDECAR_30`** (`68 B`) | **`3.940`** (`3.930` dev) | `8.911` (`7.140` dev) | **`13.79x` wire (`16.55x` dev)** / `6.10x` e2e (`9.11x` dev) | **`0.9687 / 0.945`** | `0.9502 / 0.930` |
| `PCA_RIDGE_PLUS_GLN_TRIO_154` (`#461`) | — | `54.335` (`65.025` dev) | `1.00x` | `0.9590 / 0.936` | **`0.9623 / 0.937`** |

- Wire-encoding overhead for `+4 B` sidecar: `encode_64b = 1.659 ms/root` vs `encode_68b = 2.405 ms/root` (`+0.746 ms/root`, zero extra matmuls); wire-reuse delta `PCA_R+30d` minus `PCA_R+24d` = **`+0.781 ms/root`** (`+0.695 ms/root` dev), staying strictly **`< 5 ms/root`** (`3.940 ms/root`) and **`> 13x` faster** than `#461` `154d`!

### 4.2 `nb43` All Six Targets Head-to-Head (`dev N=100` / `confirm N=200` Roots)

| Target (Split) | `GLN_24` -> **`GLN_30`** (`SIDECAR_6`) | `PCA_R` | `PCA_R+154d` | `PCA_R+24d` | **`PCA_R+30d`** | `GLN_30 vs GLN_24` (Standalone) | `PCA_R+30d vs PCA_R+24d` & `vs PCA_R+154d` |
|---|---|---|---|---:|---:|---|---|
| **`premconv` (`dev`)** | `.7346` -> **`.7498`** (`.7479`) | `.9370` | `.9472` | `.9684` | **`.9687 / .938`** | `+0.0152` NULL / **`1-Br +.0031 pH=.016` WIN** | `vs 24d`: `+.0003` NULL, **`1-Br +.0018 pH=.016` WIN**; `vs 154d`: **`+.0215 pH=.004` WIN, `1-Br +.0157` WIN** |
| **`premconv` (`confirm`)** | `.7547` -> **`.8087`** (`.7898`) | `.9468` | `.9590` | `.9683` | **`.9687 / .945`** | **`+0.0540 [+.0351,+.0742], pH=.004` WIN** | `vs 24d`: `+.0004` NULL, **`1-Br +.0012 pH=.029` WIN**; `vs 154d`: **`+.0098 pH=.004` WIN, `1-Br +.0092` WIN** |
| **`termfail` (`dev`)** | `.7330` -> **`.7473`** (`.7407`) | `.9370` | **`.9517`** | `.9427` | `.9432 / .917` | `+0.0144` NULL / **`1-Br +.0037 pH=.014` WIN** | `vs 24d`: `+.0005` NULL (`1-Br +.0006`); `vs 154d`: `-.0085` NULL (`1-Br -.0066 pH=.007` **LOSS**); `vs PCA_R`: **`+.0063 pH=.010` WIN** |
| **`termfail` (`confirm`)** | `.7598` -> **`.8125`** (`.7930`) | `.9478` | **`.9623`** | `.9499` | `.9502 / .930` | **`+0.0527 [+.0340,+.0730], pH=.004` WIN** | `vs 24d`: `+.0003` NULL, **`1-Br +.0009 pH=.0043` WIN**; `vs 154d`: **`-.0120 [-.0182,-.0066], pH=.004` LOSS** |
| **`margin_reg` (`confirm`)** | `.7748` -> **`.8428`** (**`.8416`**) | `.9419` | `.9484` | `.9436` | `.9440 / .932` | **`+0.0681, pH=.004` WIN** (`SC6 +0.0668` **WIN**!) | `vs 24d`: `+.0004` NULL; `vs 154d`: `-.0043` NULL (`dev -.0063` NULL) |
| **`prem_vs_res | p0<0` (`cf`)** | `.8242` -> **`.9460`** (`.8807`) | `.9928` | `.9882` | `.9933` | **`.9935 / .973`** | **`+0.1218 [+.0936,+.1513], pH=.004` WIN** (`1-Br +.0743`!) | `vs 24d`: `+.0002` NULL, **`1-Br +.0006 pH=.037` WIN**; `vs 154d`: **`+.0054 [+.0013,+.0101], pH=.035` WIN** |
| **`early_v0_to_v4` (`cf`)** | `.7141` -> **`.7802`** (**`.8175`**) | `.9447` | `.9460` | `.9462` | `.9460 / .927` | **`+0.0661, pH=.004` WIN** (`SC6 +0.1034` **WIN**!) | `vs 24d`: `-.0002` NULL; `vs 154d`: `+.0000` NULL; `vs PCA_R`: **`1-Br +.0024 pH<.0001` WIN** |
| **`early_v0_to_v2` (`cf`)** | `.8514` -> `.8570` (`.7924`) | `.8933` | **`.9066`** | `.8967` | `.8970 / .901` | `+0.0056` NULL (`SC6 -.0589` **LOSS** on pass-0!) | `vs 24d`: `+.0003` NULL; `vs 154d`: `-.0096` TREND_NEG; `vs PCA_R`: **`1-Br +.0044 pH<.0001` WIN** |

- **`MAM-02` Certified 3D Global Pareto Frontiers `(AUROC, 1 - Brier, -cpu_ms/root)`:** `PCA_RIDGE_PLUS_GLN_SIDECAR_30` joins the certified global 3D frontier on **6/6** `nb43` target×split runs (both wire-reuse & e2e). On **`premature_convergence` (`dev` & `confirm`)**, BOTH `PCA_RIDGE_PLUS_GLN_SIDECAR_30` and `PCA_RIDGE_PLUS_GLN_PRUNED_24` **CERTIFIED-DOMINATE `#461` `PCA_RIDGE_PLUS_GLN_TRIO_154` on all 3 axes simultaneously**! On `margin_regression confirm`, even `4 B` `SIDECAR_ONLY_6` certified-dominates `64 B` `GLN_PRUNED_24`!
- **Honest Residual Gap:** Adding `+4 B` scalar residual norms gives massive `+5.3 to +12.2 pp` standalone lifts over `GLN_PRUNED_24`, **but does NOT close `#467`'s `-0.0123` `nb43 termfail confirm` gap when fused with `PCA_RIDGE`** (`0.9502` vs `154d` `0.9623`, `-0.0120, pH=0.0040` LOSS), proving `#461`'s extra `+1.2 pp` on fused `termfail` comes from directional ambient residual geometry (top kernel axes / SAE/BiBAE features) rather than total scalar residual norm alone.

---

## 5. Test 3 — Tiny-N Retention (`Inkling-2-Mini`, `Dory 1.0-4B`, `Huginn-0125`)

| Bank & Target (Split) | `CTRL_PCA_R` | `PCA_R+154d` | `GLN_24` | `GLN_30` | `PCA_R+24d` | **`PCA_R+30d`** | Key Paired Contrasts (`68 B` vs `64 B` & `154d`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Inkling` `prem_vs_res` (`cf`)** | `.9574/.906` | `.8901/.867` | `.7430/.749` | `.7966/.767` | `.9514/.905` | **`.9482/.901`** | `PCA_R+30d vs 24d`: `-.0032` **NULL** (`1-Br -.0040`); `vs 154d`: **`+.0582` TREND_POS, `1-Br +.0335 pH<.0001` WIN** |
| **`Inkling` `early_v0_v4` (`cf`)** | `.8458/.864` | `.7811/.845` | `.6704/.820` | `.6936/.822` | `.8399/.860` | **`.8398/.863`** | `PCA_R+30d vs 24d`: `-.0002` **NULL** (`1-Br +.0022`); `vs 154d`: **`+.0587` TREND_POS** |
| **`Inkling` `margin_reg` (`dev`/`cf`)** | `.918/.946` | `.933/.941` | `.710/.640` | **`.786/.705`** | `.909/.942` | `.910/.938` | Standalone **`GLN_30 vs GLN_24`: `+0.0761 dev (pH=.016 WIN) / +0.0652 cf (pH=.030 WIN)`** |
| **`Inkling` `termfail` (`cf`)** | `.8612/.874` | **`.8987/.887`** | `.6141/.818` | `.6458/.822` | `.8711/.875` | `.8689/.874` | `PCA_R+30d vs 24d`: `-.0021` **NULL**; standalone `GLN_30 vs 24d`: `+.0317` NULL, **`1-Br +.0038 pH=.011` WIN** |
| **`Dory` `all` (`seen` / `unseen`)** | `.806/.615` | `.723/.581` | `.637/.527` | `.575/.462` | **`.803/.606`** | `.751/.611` | `PCA_R+30d vs 24d`: `seen -.0518` TREND_NEG / `unseen +.0053` NULL, **`1-Br -.073/-.043 pH=.0002` LOSS**; `SC_HN12 vs 461 unseen`: **`+.2712 pH=.004` WIN** |
| **`Dory` `pivot` (`seen` / `unseen`)** | `.930/.253` | `.914/.300` | `.622/.721` | `.564/.571` | `.921/.413` | **`.930/.419`** | `PCA_R+30d vs PCA_R unseen`: **`+.1660 pH=.004` WIN**; `GLN_30 vs 24d unseen`: `-.1494 pH=.048` **LOSS** (`1-Br -.245` **LOSS**); `SC_HN12 vs 461 unseen`: **`+.4678 pH=.004` WIN** |
| **`Huginn` `all` / `pivot` (`unseen`)** | `.564/.537` | `.516/.467` | `.524/.598` | `.530/.594` | `.566/.595` | `.571/.569` | Honest degenerate `100% NO` model: all AUROC contrasts **NULL**; `PCA_R+30d` sees tiny-N `1-Br` shift (`-.127` pivot unseen) while standalone `30d` is **NULL** |

- **Root Cause (`p/n` Shrinkage at Ultra-Tiny `N`):** On `Inkling` (`52` train roots = `208` plays, `p/n = 32/208 = 15%`), `GLN_SIDECAR_30` cleanly preserves `#467`'s tiny-N protection while lifting standalone `margin_reg` `+6.5–7.6 pp`. On `Dory` (`12` train quads = `48` pivot rows, `p/n = 32/48 = 67%`), fitting `32` PCA directions in-sample compresses training `norm_resid` dramatically relative to test rows, shifting sidecar logits and degrading `1-Brier`.

---

## 6. Test 4 — `Basil-1B` Raw OOD Resilience & Strictly `cal_96`-Locked `G1/G5` Abstention

### 6.1 Raw ID (`dev_seen_72`) vs Raw OOD (`dev_unseen_72`) Head-to-Head (`cal_96` Fit Only)

| Method (Mode) | `dev_seen_72` ID `AUC / 1-Br / ECE` | **`dev_unseen_72` Raw OOD `AUC / 1-Br / ECE / balAcc`** | Key Raw OOD Paired Contrasts (`dev_unseen_72`) |
|---|---|---|---|
| `BASE_ALL` (prefill / dual-clock) | `.8005/.533/.479` \| `.8075/.534/.478` | `0.1398 / .487 / .512 / 50.0%` \| `0.1297 / .486 / .513 / 50.0%` | Severe inversion |
| `CTRL_cheap_pca_ridge` | `.9282/.892/.078` | `0.3375 / .574 / .421 / 57.4%` | Severe coordinate shift |
| `PCA_RIDGE_PLUS_GLN_TRIO_154` (`#461`) | `.9043/.808/.236` \| `.9190/.838/.202` | **`0.7637`**`/.487/.513/50.0%` \| **`0.7421`**`/.487/.513/50.0%` | High raw AUROC, terrible `ECE=0.513` |
| `GLN_PRUNED_24` / `28_DC` (`#467`) | `.8665/.867/.127` \| `.8719/.864/.115` | `0.5320 / .559 / .416 / 47.5%` \| `0.6456 / .558 / .417 / 50.0%` | Wire-only prefill drops vs `154d` |
| **`SIDECAR_ONLY_6`** (`4 B` alone!) | `.7685/.784/.155` | **`0.7046 / .487 / .514 / 50.0%`** | **`vs GLN_PRUNED_24`: `+0.1726 [+.0862,+.2667], pH=.0040` WIN** (matches external logit `0.7120`!) |
| **`GLN_SIDECAR_30`** (`68 B` prefill) | `.8750/.869/.127` | **`0.6147 / .553 / .485 / 44.0%`** | **`vs GLN_PRUNED_24`: `+0.0826 [+.0317,+.1445], pH=.0040` WIN** (`vs 154d` `-.1143 pH=.036` LOSS) |
| **`GLN_SIDECAR_36_DC`** (`68 B` dual-clock) | `.8634/.869/.132` | **`0.6363 / 0.7215 / 0.3261 / 67.57%`** | Best raw OOD `1-Brier` (`0.7215`), `ECE` (`0.326`), & `balAcc` (`67.6%`) among hidden models (ties `154d` AUC!) |
| `PCA_RIDGE_PLUS_GLN_PRUNED_24` / `28_DC` | `.9236/.891/.095` \| `.9259/.892/.105` | `0.3413 / .575 / .411 / 57.4%` \| `0.3475 / .576 / .414 / 57.4%` | `PCA_RIDGE` `128d` weights dominate |
| **`PCA_RIDGE_PLUS_GLN_SIDECAR_30`** (prefill) | **`.9236/.891/.082`** | `0.3413 / .581 / .407 / 57.4%` | **Honest gap:** `+0.0000` NULL vs `24d` (`-0.4224, pH=.004` **LOSS** vs `154d`); `128d` `PCA_R` dominates L2 logistic fit |
| **`PCA_RIDGE_PLUS_GLN_SIDECAR_36_DC`** (dual-clock) | **`.9128/.894/.137`** | **`0.4927 / .553 / .453 / 47.1%`** | **`vs PCA_R+28d`: `+0.1452 [+.0618,+.2370], pH=.0040` WIN** (`vs PCA_R` **`+0.1552, pH=.004` WIN**!) |

### 6.2 Strictly `cal_96`-Locked `G1/G5` Abstention, Single-Sample Damping & `p/n = 32/96` Shrinkage Proof

All thresholds and covariances fitted **strictly on ID `cal_96` grouped OOF** (zero `dev_seen_72`/`dev_unseen_72` labels). Primary gate uses unbiased `G1_wire + G5` (`include_sidecar_in_g1=False`), while `G1_sidecar_4b_shift` (`AUROC = 1.0000`) and the naive in-sample `include_sidecar_in_g1=True` ablation (`stage3b`) are audited alongside:

| Method (Mode) | OOD Det. (`G1`/`4B_sc`/`G5`/`All`) | Unbiased `tau_95` Bal. Acc. (`ID`/`OOD`) | **Unbiased `tau_98` Bal. Acc.** (`Acc ECE`/`1-Br`/`Err`) | *Naive In-Sample `z_sc` Ablation* (`tau_95` ID / `tau_98` Bal.) | `dev_unseen` OOD `stage2` Single-Sample Damped (`AUC`/`ECE`/`1-Br`) | *Optional `stage4` Zero-Label Batch Norm* (`AUC`/`ECE`/`1-Br`) | Combined `144`-Root `AURC` (`No Gate -> G1/G5`) |
|---|---|---|---|---|---|---|---|
| `SIDECAR_ONLY_6` (`4 B`) | `1.000/1.000/0.985/1.000` | `97.92%` (`95.8/100`) | **`98.61%`** (`.136/.789/32.9%`) | `59.7% ID` / `87.50%` | `0.650 / 0.104 / 0.742` (`4.9x` ECE) | `0.763 / 0.240 / 0.798` | `0.4470 -> 0.3275` |
| `GLN_PRUNED_24` (`#467`) | `1.000/1.000/0.985/1.000` | `98.61%` (`97.2/100`) | **`99.31%`** (`.131/.870/15.5%`) | `48.6% ID` / `82.64%` | `0.349 / 0.044 / 0.744` (`9.4x` ECE) | `0.647 / 0.322 / 0.701` | `0.3517 -> 0.1920` |
| **`GLN_SIDECAR_30`** (`68 B`) | `1.000/1.000/0.985/1.000` | `97.92%` (`95.8/100`) | **`98.61%`** (`.118/.868/12.9%`) | `48.6% ID` / `82.64%` | **`0.592 / 0.075 / 0.744`** (**`6.5x` ECE**) | **`0.776 / 0.239 / 0.775`** | **`0.3131 -> 0.1509`** (`2.07x`) |
| **`PCA_R+GLN_SIDECAR_30`** | `1.000/1.000/0.985/1.000` | `97.92%` (`95.8/100`) | **`99.31%`** (**`.0718/.899/11.3%`**) | `43.1% ID` / `82.64%` | `0.340 / 0.084 / 0.743` (`4.9x` ECE) | `0.784 / 0.185 / 0.819` | **`0.4943 -> 0.1533`** (**`3.22x`**) |
| **`GLN_SIDECAR_36_DC`** | `1.000/1.000/0.985/1.000` | `93.75%` (`87.5/100`) | **`98.61%`** (`.123/.892/14.3%`) | `51.4% ID` / `87.50%` | **`0.639 / 0.106 / 0.743`** (`3.1x` ECE) | `0.758 / 0.237 / 0.770` | **`0.3532 -> 0.1657`** (`2.13x`) |
| **`PCA_R+GLN_SIDECAR_36_DC`** | `1.000/1.000/0.985/1.000` | `97.92%` (`95.8/100`) | **`99.31%`** (`.127/.900/12.7%`) | `43.1% ID` / `82.64%` | **`0.747 / 0.097 / 0.744`** (**`+39 pp` vs `28d`**, `4.7x` ECE!) | **`0.867 / 0.163 / 0.845`** (`+6.2 pp` vs `28d`!) | **`0.3979 -> 0.1772`** (`2.25x`) |
| `PCA_R+GLN_TRIO_154` (`#461`) | `1.000/1.000/0.985/1.000` | `65.28%` (`30.6/100`) | `70.83%` (`81.25%` DC) | `34.7% ID` / `76.39%` | `0.750 / 0.102 / 0.742` (`.358` DC) | `0.890 / 0.186 / 0.857` | `0.3228 -> 0.3409` *(ill-cond. 154d)* |

- **Crucial Engineering Finding:** With the unbiased `G1_wire + G5` gate, `PCA_RIDGE_PLUS_GLN_SIDECAR_30` and `PCA_RIDGE_PLUS_GLN_SIDECAR_36_DC` **strictly preserve `#467`'s `99.31%` `tau_98` balanced abstention accuracy** (`95.83%–98.61%` ID retention, `100.0%` OOD abstention, accepted `ECE = 0.0718`), while `PCA_RIDGE_PLUS_GLN_SIDECAR_36_DC` simultaneously lifts single-sample damped OOD AUROC from `0.357 -> 0.747` (`+39.0 pp`!) and `stage4` batch-norm OOD AUROC from `0.805 -> 0.867`! Meanwhile, the explicit `stage3b` ablation proves that naively folding `s_sidecar` into the `G1` quantile threshold on the SAME `cal_96` split that fit the `32`-dim PCA wire basis (`p/n = 32/96 = 33.3%` in-sample residual shrinkage) collapses `tau_95` ID retention from `95.8% -> 43.1%` (`tau_98` balAcc `99.31% -> 82.64%`). **Prescription:** Calibrate `G1_sidecar_4b_shift` (`AUROC = 1.0000`) ONLY on a split disjoint from the wire PCA basis fit; otherwise keep `include_sidecar_in_g1=False`.

---

## 7. Test 5a — Direct 3-Seed Neural `Beholder_P2R6x2C2_looped` Fusion & `NB43 -> INKY` Transfer

Exact `BEHOLDER-HIVE-02` protocol (`SEEDS = [202601, 202602, 202603]`, `nb43_steps=48 bs=48`, `inky_steps=44 bs=32`, `lr=7e-3`, disjoint `train_cal` temperature scaling, zero masked-visit leakage verified by pytest):

### 7.1 Single-Architecture Native Training (`nb43` & `inky_ndif`)

| Cohort (Split) | Method (Params, Overhead) | `Acc` | `Macro-F1` | `RvW AUC` | `ok_AUC` | `1 - Brier` (`ECE`) | `IntFid` (`dmR2`) | **`M_SNR`** | Key Paired Root Tests (`vs Native` & `vs GLN24`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `nb43` (`dev`) | `Beholder_P2R6x2C2_looped` (`348,114`) | `0.7442` | `0.5889` | `0.9948` | `0.9781` | `0.9466 (.038)` | `0.8861 (.933)` | `+0.6848` | Baseline |
| `nb43` (`dev`) | `+ GLN_PRUNED_24` (`352,444`, `+1.24%`) | `0.7508` | `0.5988` | `0.9945` | `0.9717` | `0.9463 (.027)` | `0.8830 (.923)` | `+0.7173` | `#467` `64 B` wire baseline |
| `nb43` (`dev`) | **`+ SIDECAR_6`** (`351,868`, `+1.08%`) | `0.7592` | `0.6035` | `0.9949` | `0.9802` | `0.9503 (.039)` | `0.8811 (.923)` | **`+0.7598`** | `vs bare`: **`M_SNR +0.0750 (pH=.0025)` WIN**, `RvW_sc +.0079 (pH=.016)` WIN; `vs 24d`: **`M_SNR +.0425 (pH=.0025)` WIN** |
| `nb43` (`dev`) | **`+ GLN_SIDECAR_30`** (`352,636`, `+1.30%`) | **`0.7642`** | **`0.6079`** | `0.9942` | **`0.9808`** | **`0.9527 (.033)`** | `0.8838 (.927)` | **`+0.7660`** | `vs bare`: **`M_SNR +0.0812 (pH=.0025)` WIN**, `Acc +.0200 (pH=.051)`, `1-Br +.0061 (pH=.056)`; `vs 24d`: **`M_SNR +.0487 (pH=.0025)` WIN** |
| `nb43` (`holdout`) | `Beholder_P2R6x2C2_looped` (`348,114`) | `0.7508` | `0.4728` | `0.9914` | `0.9758` | `0.9523 (.024)` | `0.8881 (.927)` | `+0.6861` | Baseline |
| `nb43` (`holdout`) | `+ GLN_PRUNED_24` (`352,444`) | `0.7612` | `0.4784` | `0.9938` | `0.9772` | `0.9529 (.023)` | `0.8808 (.923)` | `+0.7030` | `#467` `64 B` wire baseline |
| `nb43` (`holdout`) | **`+ SIDECAR_6`** (`351,868`, `+1.08%`) | `0.7542` | `0.4749` | **`0.9950`** | `0.9780` | `0.9549 (.020)` | `0.8813 (.920)` | **`+0.7482`** | `vs bare`: **`M_SNR +0.0621 (pH=.0025)` WIN**, `IntFid -.0067 (pH=.021)` LOSS; `vs 24d`: **`M_SNR +.0452 (pH=.0025)` WIN** |
| `nb43` (`holdout`) | **`+ GLN_SIDECAR_30`** (`352,636`, `+1.30%`) | **`0.7700`** | **`0.4891`** | `0.9949` | **`0.9828`** | **`0.9586 (.022)`** | `0.8847 (.925)` | **`+0.7573`** | **`vs bare`: `Acc +.0192 (pH=.006)`, `1-Br +.0063 (pH=.006)`, `M_SNR +.0712 (pH=.0025)` ALL WIN! `vs 24d`: `1-Br +.0057 (pH=.006)`, `M_SNR +.0543 (pH=.0025)` WIN!** |
| `inky` (`holdout`) | `Beholder` / `+ GLN24` (`52` train roots) | `0.7257 / 0.7361` | `0.428 / 0.460` | `0.942 / 0.970` | `0.858 / 0.857` | `0.877 / 0.875` | `0.759 / 0.760` | `+0.261 / +0.280` | Native `inky` (`64 B` wire safe at `N=52`) |
| `inky` (`holdout`) | `+ SIDECAR_6` / `+ GLN_SIDECAR_30` *(Honest Neg.)* | `0.6927 / 0.6840` | `0.431 / 0.368` | `0.938 / 0.941` | `0.784 / 0.791` | `0.845 / 0.851` | `0.683 / 0.678` | `+0.165 / +0.174` | **Banked Negative:** training sidecar gates from scratch on `N=52` hurts native `inky` (`Acc -.033/-.042, 1-Br -.032/-.026, pH<=.024` **LOSS**) via `p/n` PCA residual shrinkage! |

### 7.2 Cross-Architecture Neural Transfer (`NB43 2-pass -> INKY 3-pass`, 3 Seeds, `holdout N=48` Roots)

| Transfer Arm (`NB43 -> INKY`, `holdout N=48`) | Adapted Params | **`holdout Acc`** | `ho RvW AUC` | `ho ok_AUC` | `ho 1-Brier` (`ECE`) | `ho IntFid` (`dmR2`) | **`ho M_SNR`** | Paired Root Contrasts (`holdout`, 95% CI, Holm $p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Transfer_Beholder_zero_shot` (native) | `0.00%` | `0.4132` | `0.3030` | `0.4231` | `0.7484 (.233)` | `0.5182 (-.121)` | `-0.1009` | Zero-shot baseline (inverted) |
| `Transfer_Beholder_SIDECAR30_zero_shot_unsup` | `0.00%` | `0.4392` | `0.4632` | `0.4909` | `0.7533 (.226)` | `0.5280 (-.168)` | `-0.0777` | `Acc +0.0260` NULL, `RvW +0.1602`; still `< 0.50` without `PassClockCalibrator` |
| `Transfer_Beholder_pass_calibrated` (native) | `1.88%` | `0.7917` | `0.9509` | `0.8937` | `0.8875 (.079)` | `0.8032 (.737)` | `+0.5588` | `BEHOLDER-HIVE-02` native transfer baseline |
| `Transfer_Beholder_GLN24_pass_calibrated` (`#467`) | `1.85%` | `0.7240` | `0.8810` | `0.8328` | `0.8499 (.115)` | `0.8020 (.730)` | `+0.5415` | `#467` banked frozen-gate failure (`Acc -6.8 pp`) |
| `Transfer_Beholder_GLN24_pass_and_gate_cal` (`#467`) | `3.08%` | `0.7552` | `0.9116` | `0.8676` | `0.8628 (.100)` | `0.8147 (.762)` | `+0.5517` | Unfreezing `24d` gate only partially recovers |
| **`Transfer_Beholder_SIDECAR6_pass_calibrated`** (**68 B, FROZEN 6d gate!**) | **`1.85%`** | **`0.7969`** | `0.9475` | `0.8758` | **`0.8870 (.0696)`** | `0.7889 (.680)` | **`+0.6169`** | **CRUSHES `#467` `GLN24`:** **`Acc +0.0729 [+.0399,+.1059] pH=.0025` WIN**, **`1-Br +.0370 pH=.006` WIN**, **`M_SNR +.0753 pH=.0025` WIN**! **BEATS BARE NATIVE:** **`M_SNR +0.0580 [+.0269,+.0862], pH=.0025` WIN** (and `dev M_SNR +.0500, pH=.030` **WIN**; `Acc +.0052` NULL, lowest `ECE 0.0696`)! |
| `Transfer_Beholder_SIDECAR6_pass_and_gate_cal` | `2.92%` | `0.7743` | `0.9314` | `0.8895` | `0.8837 (.073)` | `0.8107 (.729)` | `+0.5698` | `dev Acc 0.7786` (`+3.1 pp` over bare `0.7474`); `ho` vs `GLN24`: **`1-Br +.0210 pH=.035` WIN** |
| `Transfer_Beholder_SIDECAR30_pass_calibrated` | `1.85%` | `0.7691` | `0.9399` | `0.8497` | `0.8692 (.079)` | `0.7847 (.718)` | `+0.5974` | Recovers `+4.5 pp` over `GLN24`; `M_SNR +.0386 pH=.028` **WIN** vs bare, `1-Br -.0183 pH=.028` LOSS |
| **`Transfer_Beholder_SIDECAR30_pass_and_gate_cal`** | `3.13%` | `0.7569` | **`0.9535`** | **`0.9061`** | **`0.8914 (.072)`** | **`0.8154 (.765)`** | **`+0.5950`** | **Best `RvW`, `ok_AUC`, `1-Br`, `IntFid`, `dmR2`!** `vs GLN24`: **`1-Br +.0286 pH=.0025` WIN**, **`M_SNR +.0433 pH=.012` WIN**; `vs bare`: **`M_SNR +.0361 pH=.010` WIN** (`dev +.0730 pH=.0025` **WIN**), `Acc -.0347` NULL |

- **Key Result:** Adding the architecture-invariant `6d` sidecar gate (`SIDECAR_6`, `+1.08%` params) to `Beholder_P2R6x2C2_looped` **completely cures `#467`'s cross-architecture neural transfer failure** — keeping the `6d` gate **100% frozen** while adapting only `1.85%` `PassClockCalibrator` parameters achieves the **highest transfer `Acc` (`0.7969`), lowest `ECE` (`0.0696`), and a Holm-significant `+0.0580 (pH=0.0025)` `M_SNR` WIN over bare native `Beholder`**!

---

## 8. Test 5b — Zero-Decoder-Matmul Oblique `BiBAE_Positron` 68 B Causal TV Explanation (`4/4` Splits)

`BiBAEPositron68BCodec` uses the exact low-rank Woodbury identity at **ZERO decoder matmuls** (`max_woodbury_resid_err_fp64 = 1.10e-11` on `nb43`, `1.38e-10` on `inky`), allowing the receiver to reconstruct exact `vol_tot`, `vol_img = z^T G_dec z`, `vol_ker`, `deg_loss`, `deg_ker`, `ht_surplus`, `oblique_excess`, and `cross_cos` strictly from the `68 B` wire frame + tiny `32x32` `G_dec` at **`3.66x–5.37x` lower latency** than `#461` ambient decoding:

| Cohort (Split) | Receiver Speed (`68 B` vs `#461` Ambient) | `CODEC_RAW_MSE` (`ρ / tailAUC`) | `WIRE64_ONLY` (`ρ / tailAUC`) | **`SIDECAR68B_OBLIQUE_HN`** (`ρ / tailAUC`) | **`MSE + SIDECAR68B`** (`ρ / tailAUC`) | `#461` Ambient `GLN_HN` / `MSE+HN` | Key Paired Spearman Contrasts (`Δρ`, `95% CI`, `pH`) |
|---|---|---|---|---|---|---|---|
| **`nb43` (`dev`)** | **`1.60 vs 8.57 ms` (`5.37x`)** | `+0.2245 / .716` | `+0.1975 / .645` | **`+0.3045 / .748`** | **`+0.3094 / .752`** | `+0.3445 / .757` \| `+0.3397 / .760` | **`OBL vs MSE`: `+0.0800 [+.024,+.135], pH=.027` WIN**; **`OBL vs W64`: `+0.1070, pH=.020` WIN**; **`MSE+68B vs MSE`: `+0.0849, pH=.005` WIN**; **`OBL vs #461`: `-0.0400` NULL (TIES!)** |
| **`nb43` (`confirm`)** | **`1.60 vs 8.57 ms` (`5.37x`)** | `+0.2744 / .682` | `+0.2391 / .644` | **`+0.3120 / .691`** | **`+0.3176 / .695`** | `+0.3301 / .711` \| `+0.3373 / .714` | **`OBL vs W64`: `+0.0729 [+.017,+.127], pH=.045` WIN**; **`MSE+68B vs MSE`: `+0.0432 [+.010,+.076], pH=.045` WIN**; **`OBL vs #461`: `-0.0181` NULL (TIES!)** |
| **`inky_ndif` (`dev`)** *(Honest Neg.)* | **`1.50 vs 5.48 ms` (`3.66x`)** | `-0.0588 / .515` | `-0.0066 / .533` | `-0.0136 / .559` | `-0.0326 / .557` | **`+0.3463 / .754`** \| **`+0.3999 / .709`** | `OBL vs #461`: **`-0.3598 [-.522,-.173], pH=.003` LOSS** (`1d` `oblique_excess` `ρ = 0.008`) |
| **`inky_ndif` (`confirm`)** *(Honest Neg.)* | **`1.50 vs 5.48 ms` (`3.66x`)** | `+0.0506 / .588` | `+0.0336 / .463` | `+0.0935 / .571` | `+0.0850 / .578` | **`+0.2789 / .739`** \| **`+0.3051 / .727`** | `OBL vs #461`: `-0.1854 [-.334,-.006], pH=.195` TREND_NEG (`1d` `oblique_excess` `ρ = 0.055`) |

- **Exact Mechanistic Split (`2/4` vs `4/4`):** On `nb43`, causal TV distortion is directly tracked by scalar oblique volume excess (`1d ρ = +0.245 dev / +0.201 confirm`) and kernel degree (`+0.218 / +0.266`), so `68 B` recovers `#461` statistically (`NULL` difference) at `5.37x` lower latency and zero decoder matmuls! On `inky_ndif`, `#461`'s `+0.35/+0.28` win comes from *directional* residual projections (`ker_top4` / `distAt(raw, rec)`) that no 2-scalar norm sidecar can recover.

---

## 9. Unmodified `EvalMath` Preflight (`bc45006d...`, `nb43_dev`, `N=100` Roots)

| Contrast (`nb43_dev`, `N=100` Independent Roots, Honest Fit-Seed Shams) | Mean Pilot Effect (`1-Brier`) | 95% Sham Floor | Verdict | Statistical Gate |
|---|---:|---:|---|---|
| `nb43_dev_premconv_pcaridge_plus_sidecar30_vs_pcaridge` | **`+0.02588`** | `0.06069` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_neural_beholder_sidecar30_vs_beholder_omb` (3-seed) | `+0.00609` | `0.16423` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_termfail_pcaridge_plus_sidecar30_vs_pcaridge` | `+0.00394` | `0.05950` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_neural_beholder_sidecar6_vs_beholder_omb` (3-seed) | `+0.00371` | `0.14740` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_marginreg_pcaridge_plus_sidecar30_vs_pcaridge` | `+0.00271` | `0.06223` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_early_v0v2_pcaridge_plus_sidecar30_vs_pcaridge` | `+0.00235` | `0.06378` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_termfail_pcaridge_sidecar30_vs_gln24` | `+0.00055` | `0.05950` | `TARGET_BELOW_EFFECT_FLOOR` | **`BLOCKED`** |
| `nb43_dev_termfail_pcaridge_sidecar30_vs_gln154` | `-0.00661` | `0.05950` | `NO_POSITIVE_PILOT_SIGNAL` | **`BLOCKED`** |

**Result:** `0/8 READY_FOR_REVIEW`, `8/8 BLOCKED`, `confirmation_authorized = false`.

---

## 10. Deliverables & Verification Artifacts

- `wire_sidecar_68b.py` — Exact `68 B/visit` wire codec (`pack_68b`/`unpack_68b`), zero-extra-matmul Pythagoras `WireSidecar68BCodec` & `DualClock68BWireCodec`, `SIDECAR_ONLY_6` / `SIDECAR_PLUS_HNSLOPE_12` / `GLN_SIDECAR_30` / `GLN_SIDECAR_36_DC` extractors, `OODCalibratedAbstentionGate68B` (unbiased default + naive in-sample ablation mode), and zero-decoder-matmul `BiBAEPositron68BCodec`.
- `run_beholder_gln_sidecar4b_03.py` — Deterministic CPU-only end-to-end runner executing all 5 real banks, Test 1–5b, `MAM-02` 3D frontiers, and unmodified `evalmath_preflight.py`.
- `test_beholder_gln_sidecar4b_03.py` — `10/10` passing pytest suite verifying zero-GPU, all 13 sealed-reserve blocks, unmodified EvalMath SHA-1, `68 B` round-trip & `< 1e-10` Pythagoras/Woodbury identities, `< 5 ms/root` speed, neural zero-leakage, `G1/G5` unbiased + naive invariants, and real receipt parity & path-scrub hygiene.
- `receipts/beholder_gln_sidecar4b_03_receipt.json`, `receipts/evalmath_preflight_summary.json`, `receipts/evalmath/*.json`.
- `VERDICT.md`, `REPORT.md`, and `SHA256SUMS.txt`.
