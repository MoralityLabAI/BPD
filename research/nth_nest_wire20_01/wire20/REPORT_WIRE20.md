# NTH-NEST-WIRE20-01: `Wire-20` (`20 B/visit`) & `Wire-2.0` (`72 B/visit`) Real-Bank Evaluation Report

## 1. Governance, Execution Envelope & Protocol Specification

All experiments executed strictly on single-thread CPU (`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`, `0.0 MiB` GPU VRAM, `$0.00` paid compute, `0` sealed-reserve reads) across all **five archived real looped-model activation banks** (`16` read-only input files SHA-256 audited via `PathAccessLedger`).

| Governance Control | Verified Runtime Value |
|---|---|
| Execution Device & GPU VRAM | `cpu`, `0.0 MiB` VRAM, `torch_cuda_initialized = false`, `torch 2.11.0+cu128` |
| Paid Compute / Forward Passes | `\$0.00`, `0` new forward passes (`16` archived `.npz`/`.jsonl` files hashed) |
| Protected Sealed Reserves (`13`) | `0` reads (`protected_sealed_reserves_reads = 0`, all 13 tokens + unauthorized `confirm_*`/`*_sealed*` blocked) |
| `CENTIPEDE` `confirm` Splits | Explicitly labeled `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT`, `confirmation_authorized = false` |
| Unmodified `EvalMath preflight.py` | Git blob SHA-1 `9c9b8bf2cd042c86cde34dfa2032adbeecbcd33d` (`7/7` strict `--report --strict` subprocesses) |
| Statistical Protocol | 4-fold root-grouped L2 LogReg CV on `train_fit` only, disjoint `train_cal`/OOF Platt, `2,000` cluster-valid root bootstraps (`seed=20261230`), Wilcoxon signed-rank, Holm–Bonferroni, `20,000`-resample `MAM-02` simultaneous 3D frontiers |
| End-to-End Runtime & Verification | `376.45 s` CPU (`receipts/wire20_real_banks_receipt.json`, `11/11` pytest PASS, zero local path leaks) |

### 1.1 Exact Binary Wire Frame Layouts & Mathematical Invariants (`wire20_codec.py`)

- **`WIRE-20` (`20 B/visit` = `10 × <f2`, `307.2×` on `nb43 3072d`, `230.4×` on `inky 2304d`, `3.4×` smaller than `68 B` `Wire-1.1`):**
  1–2 (`4 B`): Pythagoras dark-fiber sidecar `[norm_std, norm_resid]` on shared orthonormal chart `Q_shared` (**0 extra matmuls**, fp64 Pythagoras residual error `9.33e-15`).
  3 (`2 B`): Signed contragredient affine semantic witness `W_aff` (`NK-SPIRAL-02`, QR triangular solves, strictly train-fitted; exact `GL(r) ⋉ R^r` invariance verified across 50 random `cond=10` non-orthogonal transforms: **`max_abs_diff = 6.34e-13 <= 1e-11`** on `nb43`, `4.89e-15` synthetic).
  4–5 (`4 B`): Schur–Kreiss local step dynamics `[rho_step, eta_shear_angle]` (causal norm contraction ratio & normal-Schur shear/rotation deflection angle in `[0, pi]`).
  6–7 (`4 B`): Discrete $p$-curvature / holonomy drift proxy `psi_step` (`Gate G5`) & Arakelov HN instability slope defect $\mu_{\max} - \bar{\mu}$.
  8–9 (`4 B`): Rank-2 sign-canonicalized pass-aligned shared-chart `Q_shared` coordinates `[q_shared_0, q_shared_1]`.
  10 (`2 B`): Hierarchical $N$-th degree nesting / pass clock coordinate `nest_phase` $\in (0, 1)$ (exact fp16 round-trip verified through 4 nesting levels).
- **`WIRE-2.0` (`72 B/visit` = `36 × <f2`, `85.33×` on `nb43`, `64.0×` on `inky`):**
  `32 B` (`16 × fp16`) shared-chart `Q_shared` + `32 B` (`16 × fp16`) strictly orthogonal pass complement `Q_res_p` (`max_orthonorm_err = 9.99e-16`, `max_pythagoras_resid_err = 1.45e-14`) + `4 B` Pythagoras `[norm_std, norm_resid]` + `2 B` `W_aff` + `2 B` Schur/G5 header `psi_schur_g5`, paired with **root-grouped disjoint K-fold OOF codec-vs-calibrator fitting** to eliminate `p/n` PCA residual shrinkage.

---

## 2. Test 1 — `nb43` Full Target Suite, CPU Latency & Dual `MAM-02` 3D Frontiers

### 2.1 `nb43` Head-to-Head (`dev N=100` / `confirm N=200` Roots; `AUROC / 1-Brier / ECE`)

| Target (Split) | `WIRE-20 (20 B)` | `W20_NO_WAFF (18 B)` | `WIRE-2.0 (72 B)` | `W2.0_INV (72 B)` | `WIRE-1.1 (68 B)` | `WIRE-1.0 (64 B)` | `W_AFF (2 B)` | `SIDECAR (4 B)` | `CTRL_clock_conf` | Key Paired Contrasts (`ΔAUC`, 95% CI, Holm $p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`termfail` (`dev`)** | **`0.9502/.924/.039`** | `0.8329/.872` | **`0.9721/.942/.041`** | `0.9648/.936/.030` | `0.9210/.907/.036` | `0.9189/.905` | `0.9377/.913` | `0.6041/.831` | `0.9563/.934` | `W20 vs W1.1`: **`+0.0292 [+.014,+.044] pH=.005` WIN** (`1-Br +.0169 WIN`); `W2.0 vs W1.1`: **`+0.0511 pH=.005` WIN** |
| **`termfail` (`cf`)** | **`0.9580/.936/.025`** | `0.8639/.893` | **`0.9736/.949/.030`** | `0.9670/.945/.012` | `0.9432/.925/.057` | `0.9432/.924` | `0.9516/.932` | `0.6958/.860` | `0.9447/.925` | `W20 vs W1.1`: **`+0.0148 [+.006,+.024] pH=.005` WIN** (`1-Br +.0111 WIN`); `W20 vs W_AFF`: **`+.0064 pH=.010` WIN** |
| **`premconv` (`dev`)** | **`0.9504/.925/.031`** | `0.8350/.877` | **`0.9717/.942/.032`** | `0.9642/.937/.028` | `0.9178/.905/.057` | `0.9165/.904` | `0.9350/.912` | `0.6069/.835` | `0.9591/.938` | `W20 vs W1.1`: **`+0.0325 [+.016,+.049] pH=.005` WIN**; `W2.0 vs W1.1`: **`+0.0539 pH=.005` WIN** |
| **`premconv` (`cf`)** | **`0.9574/.937/.022`** | `0.8603/.895` | **`0.9713/.949/.029`** | `0.9660/.945/.021` | `0.9414/.923/.061` | `0.9414/.922` | `0.9521/.933` | `0.6966/.864` | `0.9494/.931` | `W20 vs W1.1`: **`+0.0160 [+.008,+.025] pH=.005` WIN** (`1-Br +.0132 WIN`); `W20 vs W_AFF`: **`+.0053 pH=.031` WIN** |
| **`margin_reg` (`dev`)** | **`0.9653/.944/.029`** | `0.8924/.907` | **`0.9765/.954/.026`** | **`0.9806/.958/.029`** | `0.9356/.925/.046` | `0.9352/.924` | `0.9542/.936` | `0.6476/.873` | `0.8761/.890` | `W20 vs W1.1`: **`+0.0297 pH=.005` WIN**; `W2.0 vs W1.1`: **`+0.0408 pH=.005` WIN** (beats logit `CTRL` by `+8.9/+10.5 pp`!) |
| **`margin_reg` (`cf`)** | **`0.9626/.944/.027`** | `0.8845/.909` | **`0.9683/.949/.028`** | **`0.9686/.948/.032`** | `0.9369/.929/.059` | `0.9367/.928` | `0.9499/.934` | `0.7177/.885` | `0.8948/.904` | `W20 vs W1.1`: **`+0.0256 [+.014,+.037] pH=.005` WIN**; `W2.0 vs W20`: `+0.0058` NULL (`1-Br +.0054 WIN`) |
| **`prem_vs_res` (`cf`)** | **`0.9869/.967/.032`** | `0.9547/.923` | **`0.9935/.971/.019`** | `0.9890/.961/.032` | `0.9906/.970/.027` | `0.9902/.969` | `0.9853/.962` | `0.7204/.809` | `0.9813/.955` | `W20 vs W1.1`: `-0.0037` **NULL** (ties at `3.4×` smaller wire!); `W2.0 vs W1.1`: `+0.0028` TREND_POS |
| **`early_v0_v2` (`dev`)** | `0.8801/.884/.044` | `0.7568/.854` | `0.8849/.886/.038` | `0.8881/.886/.048` | **`0.9117/.899/.044`** | `0.8737/.875` | `0.8672/.873` | `0.7410/.851` | `0.6993/.839` | **Banked Neg. (dev):** `W20/W2.0 vs W1.1`: `-0.0315/-0.0267 pH=.006` **LOSS** on pass-0-only prefix (`32d` pass-0 SVD) |
| **`early_v0_v2` (`cf`)** | **`0.9238/.914/.033`** | `0.8446/.885` | **`0.9245/.914/.043`** | `0.9299/.917/.031` | `0.9326/.919/.033` | `0.9038/.900` | `0.9092/.903` | `0.7989/.879` | `0.6924/.859` | `W20 vs W1.1`: `-0.0089` **NULL**; `W20 vs W1.0`: **`+0.0199 pH=.005` WIN**; beats `CTRL_clock_conf` by `+23.1 pp`! |

### 2.2 Single-Thread CPU Latency (`ms/root`, 4-Play Quads) & Dual `MAM-02` Certified 3D Frontiers

| Protocol | Wire Bytes / Visit | Wire-Reuse `ms/root` (`dev` / `confirm`) | End-to-End `ms/root` (`dev` / `confirm`) | Latency 3D Frontier `(AUC, 1-Br, -ms)` | Byte 3D Frontier `(AUC, 1-Br, -bytes)` |
|---|---:|---:|---:|---|---|
| **`W_AFF_ONLY`** | **`2 B`** | **`0.256 / 0.478`** | `3.362 / 5.087` | **Certified Frontier (`6/6`)** | **Certified Frontier (`6/6`)** |
| **`WIRE-20`** | **`20 B`** | **`1.096 / 1.943`** (`< 2 ms`!) | `4.203 / 6.553` | **Certified Frontier (`6/6`)** — **CERTIFIED-DOMINATES `W1.0` & `W1.1` on `6/6`!** | **Certified Frontier (`6/6`)** — **CERTIFIED-DOMINATES `W1.0` & `W1.1` on `6/6`!** |
| **`WIRE-2.0`** | **`72 B`** | `4.358 / 7.169` | `7.318 / 11.484` | **Certified Frontier (`6/6`)** (highest AUROC & 1-Brier) | **Certified Frontier (`6/6`)** (highest AUROC & 1-Brier) |
| `WIRE-1.0` (`PRUNED-02`) | `64 B` | `3.648 / 5.979` | `5.417 / 8.994` | **Certified Dominated by `WIRE-20` (`6/6`)** | **Certified Dominated by `WIRE-20` (`6/6`)** |
| `WIRE-1.1` (`SIDECAR4B-03`) | `68 B` | `3.848 / 6.235` | `5.617 / 9.250` | **Certified Dominated by `WIRE-20` (`6/6`)** | **Certified Dominated by `WIRE-20` (`6/6`)** |
| `WIRE-20_NO_WAFF` / `SIDECAR` | `18 B` / `4 B` | `0.984` / `0.462` (`dev`) | `4.090` / `3.569` | Certified Dominated by `W_AFF_ONLY` (`6/6`) | Certified Dominated by `W_AFF_ONLY` (`6/6`) |

---

## 3. Test 2 — Cross-Architecture Transfer (`nb43 2-pass 3072d -> inky 3-pass 2304d`)

Separating **strictly zero-label unsupervised transfer (`0` `inky` labels)** from **1D-witness calibrated transfer** (`target W_aff` + frozen `nb43` classifier weights, zero classifier re-fit):

| Target & Regime (`dev` / `confirm` AUROC) | `W20_NO_WAFF (18 B)` | `W2.0_ZERO_LBL (70 B)` | `WIRE-20 (20 B)` | `W2.0_INV (72 B)` | `W_AFF (2 B)` | `W1.1_INV (68 B)` | `W1.0_INV (64 B)` | Key Paired Contrasts (`confirm` / `dev`, `ΔAUC`, Holm $p$) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`termfail` zero-label raw** | `0.509 / 0.525` | **`0.685 / 0.584`** | — | — | — | `0.475 / 0.540` | `0.435 / 0.463` | `W2.0_ZL vs W1.1` (`dev`): **`+0.2104 pH=.006` WIN**; `cf`: `+.0447` NULL (`1-Br +.0079 pH=.020 WIN`) |
| **`termfail` zero-label unsup_norm** | **`0.600 / 0.644`** | `0.665 / 0.575` | — | — | — | `0.465 / 0.492` | `0.428 / 0.437` | `W20_NW vs W1.1` (`cf`): **`+0.1512 [+.037,+.267] pH=.040` WIN**; `vs W1.0`: **`+0.2070 pH=.005` WIN**! |
| **`termfail` 1D-witness unsup_norm** | `0.600 / 0.644` | `0.665 / 0.575` | **`0.877 / 0.826`** | **`0.873 / 0.840`** | `0.845 / 0.815` | `0.465 / 0.492` | `0.428 / 0.437` | `W20 vs W1.1`: **`+0.412 dev / +0.334 cf pH=.0035` WIN** (`1-Br +.041 WIN`); `W2.0 vs W1.1`: **`+0.348 cf WIN`**! |
| **`premconv` zero-label unsup_norm** | **`0.549 / 0.659`** | `0.567 / 0.533` | — | — | — | `0.528 / 0.556` | `0.473 / 0.485` | `W20_NW vs W1.0` (`cf`): **`+0.1740 pH=.015` WIN**; `vs W1.1`: `+0.1031` NULL |
| **`premconv` 1D-witness unsup_norm** | `0.549 / 0.659` | `0.567 / 0.533` | **`0.842 / 0.843`** | `0.823 / 0.830` | `0.812 / 0.834` | `0.528 / 0.556` | `0.473 / 0.485` | `W20 vs W1.1`: **`+0.314 dev / +0.287 cf pH=.0035` WIN** (Platt `1-Br +.0339 pH=.0056 WIN`)! |
| **`margin_reg` zero-label raw/unsup** | **`0.603 / 0.579`** *(raw)* | **`0.527 / 0.588`** *(unsup)* | — | — | — | `0.285–0.373` | `0.481–0.515` | `W20_NW` (`raw`): **`+0.318 dev / +0.227 cf pH=.0025` WIN**; `W2.0_ZL` (`unsup cf`): **`+0.215 pH=.0025` WIN**! |
| **`margin_reg` 1D-witness** *(Banked Neg.)* | `0.479 / 0.486` | **`0.527 / 0.588`** | `0.418 / 0.422` | `0.468 / 0.487` | `0.377 / 0.384` | `0.341 / 0.373` | `0.488 / 0.481` | **Banked Negative:** `termfail`-fitted `W_aff` reverses cross-pass sign on `3-pass` `margin_reg` (`1-Br -0.06..-0.14 LOSS`); keep zero-label `Q_shared` for `margin_reg` transfer! |

- **Mechanistic Verdict:** Shared-chart `Q_shared` closes **most** of `SIDECAR4B-03`'s pass-basis transfer deficit (`+15.1 to +22.7 pp` strictly zero-label wins over `Wire-1.1`), leaving a modest `~6–10 pp` honest zero-label gap to `#461` ambient (`0.705 / 0.753`). Adding the single `+2 B/visit` `W_aff` witness **completely surpasses ambient `#461` by `+12 to +14 pp` (`0.826–0.877` AUROC)** on `termfail`/`premconv` with ZERO target classifier re-training!

---

## 4. Test 3 — Tiny-N Retention (`inky`, `dory_1.0_4b`, `huginn_0125`) & `p/n` Shrinkage Cure

### 4.1 Direct `p/n` Residual Shrinkage Elimination Proof (`seen_ID / cal_fit` Dark-Fiber Ratio; Ideal = `1.00`)

| Tiny-N Bank (`N` Train) | Naive In-Sample `WIRE-1.1 (32d)` (`p/n` \| `ID/cal` Ratio) | Disjoint-OOF `WIRE-20` (`k_s`, `p/n` \| `ID/cal_oof` Ratio) | Disjoint-OOF `WIRE-2.0` (`32d` \| `ID/cal_oof` Ratio) |
|---|---|---|---|
| **`Dory 1.0-4B`** (`12` quads / `96` rows) | `p/n = 0.333` \| **`1.686×`** (`0.215 -> 0.363`, severe shrinkage!) | `k_s=8`, `p/n = 0.083` \| **`1.107×`** (`0.438 -> 0.484`) | `1.422×` OOF corr \| **`1.115×`** (`0.330 -> 0.368`) |
| **`Huginn-0125`** (`12` quads / `96` rows) | `p/n = 0.333` \| **`1.203×`** (`0.749 -> 0.901`) | `k_s=8`, `p/n = 0.083` \| **`1.003×`** (`0.939 -> 0.942`) | `1.163×` OOF corr \| **`0.998×`** (`0.903 -> 0.901`) |
| **`Basil-1B`** (`cal_96`, `96` roots) | `p/n = 0.333` \| **`1.085×`** (`tau_95` ID ret. collapses to `38.9%`!) | `k_s=10`, `p/n = 0.104` \| **`0.984×`** (`tau_95` ID ret. **`98.6%`**!) | `1.150×` OOF corr \| **`0.950×`** (`tau_95` ID ret. **`100.0%`**!) |

### 4.2 Tiny-N Downstream Accuracy (`AUROC / 1-Brier`)

| Bank & Target (Split) | `WIRE-20 (20 B)` | `WIRE-2.0 (72 B)` | `WIRE-1.1 (68 B)` | `WIRE-1.0 (64 B)` | Key Paired Contrasts (`ΔAUC`, `Δ1-Br`, Holm $p$) |
|---|---:|---:|---:|---:|---|
| **`Dory` `all` (`dev_unseen` OOD)** | **`0.7250 / 0.774`** | `0.5765 / 0.714` | `0.6017 / 0.711` | `0.5952 / 0.714` | **`W20 vs W1.1`: `+0.1233 pH=.005` WIN, `1-Br +.0634 pH=.0003` WIN!** |
| **`Dory` `pivot` (`dev_unseen` OOD)** | **`0.6982 / 0.724`** | `0.2246 / 0.506` | `0.5312 / 0.500` | `0.6113 / 0.500` | **`W20 vs W1.1`: `+0.1670 pH=.005` WIN, `1-Br +.2238 pH=.0003` WIN!** |
| **`Dory` `all` / `pivot` (`dev_seen` ID)** | `0.551/.802` \| `0.598/.699` | **`0.729/.827` \| `0.888/.848`** | `0.633/.778` \| `0.841/.771` | `0.662/.813` \| `0.816/.807` | `W2.0 vs W1.1` (`all`): **`+.0964 pH=.024` WIN, `1-Br +.0491 pH=.017` WIN**; `W20` (`all`) `1-Br +.0238 WIN` (honest ID pivot trade-off: `-24.2 pp` vs `32d` memorization) |
| **`Inkling` `premconv` (`confirm`)** | `0.8255 / 0.883` | **`0.9029 / 0.912`** | `0.8746 / 0.897` | `0.8802 / 0.903` | **`W2.0 vs W1.1`: `+0.0282 pH=.005` WIN, `1-Br +.0148 pH=.014` WIN!** (`W20` `-4.9 pp` honest compression floor) |
| **`Inkling` `termfail` / `prem_vs_res` (`cf`)** | `0.764/.849` \| `0.860/.835` | **`0.841/.864` \| `0.935/.907`** | `0.847/.867` \| `0.948/.915` | `0.848/.867` \| `0.952/.916` | `W2.0 vs W1.1`: **NULL** (ties); `W20` `-8.3 / -8.8 pp` honest `10d vs 32d` native `N=52` gap |
| **`Inkling` `margin_reg` (`cf`)** *(Banked Neg.)* | `0.7393 / 0.805` | `0.8677 / 0.855` | **`0.9399 / 0.905`** | **`0.9449 / 0.908`** | **Banked Negative:** `Inkling` 3-pass `margin_reg` relies on pass-specific residual axes (`W1.1` beats `W2.0` by `+7.2 pp` & `W20` by `+20.1 pp`) |
| **`Huginn` `pivot` (`unseen`)** | `0.4414 / 0.750` | `0.5273 / 0.747` (`INV .642`) | `0.3818 / 0.724` | `0.3730 / 0.733` | Degenerate `100% NO` model: all AUROC contrasts **NULL**; `W20 vs W1.1` **`1-Br +.0262 pH=.0031` WIN** |

---

## 5. Test 4 — `Basil-1B` Raw OOD Resilience & Disjoint-Calibrated Fail-Closed `G1/G5` Abstention

| Method & Gate Regime (`prefill` \| `dual_clock`) | Raw ID `dev_seen_72` `AUC / 1-Br` | Raw OOD `dev_unseen_72` `AUC / 1-Br / ECE` | OOD Det. `G1+G5` (`G1_sc` / `G5`) | **`tau_95` Bal. Acc.** (`ID` / `OOD`) | **`tau_98` Bal. Acc.** (`Acc ECE` / `1-Br`) | Damped OOD `AUC / ECE` | Combined `144`-Root `AURC` (`No Gate -> Gate`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`WIRE_1_1_NAIVE_INSAMPLE_SC`** *(Reproduces `#467/SIDECAR4B` shrinkage!)* | `.914/.879` \| `.914/.883` | `.585/.700/.280` \| `.594/.659/.360` | `1.000` (`1.00/.966`) | **`69.4%` (`38.9%` ID!)** \| **`72.9%` (`45.8%` ID!)** | `79.2%` (`58.3%` ID) \| `79.2%` | `.576/.078` \| `.597/.080` | `.352->.189` \| `.369->.180` |
| `WIRE_1_1_UNBIASED` (`sc` excluded) | `.914/.879` \| `.914/.883` | `.585/.700/.280` \| `.594/.659/.360` | `1.000` (`1.00/.966`) | `98.6%` (`97.2/100`) \| `100.0%` | `100.0%` (`.076/.880`) \| `100.0%` | `.578/.091` \| `.592/.105` | `.352->.164` \| `.369->.180` |
| **`WIRE-20 (20 B)`** (**disjoint OOF, `sc` IN `G1`!**) | `.897/.850` \| `.870/.864` | `.100/.236/.764` \| `.104/.236/.764` *(raw neg.)* | **`1.000` (`1.00/1.00`)** | **`99.31%` (`98.6/100`)** \| **`98.61%` (`97.2/100`)** | **`99.31%` (`.098/.856`)** \| **`99.31%`** | `.104/.395` \| `.093/.435` | `.702->.247` \| `.725->.287` |
| **`WIRE-20_NO_WAFF (18 B)`** (**disjoint OOF, `sc` IN `G1`!**) | `.866/.847` \| `.828/.842` | `.115/.410/.641` \| `.153/.278/.782` | **`1.000` (`1.00/1.00`)** | **`99.31%` (`98.6/100`)** \| **`98.61%`** | **`99.31%` (`.082/.847`)** \| **`99.31%`** | `.114/.062` \| `.150/.073` | `.611->.189` \| `.608->.235` |
| **`WIRE-2.0 (72 B)`** (**disjoint OOF, `sc` IN `G1`!**) | **`.909/.878` \| `.914/.877`** | `.372/.611/.362` \| `.483/.673/.306` | **`1.000` (`1.00/1.00`)** | **`100.00%` (`100/100`!)** \| **`100.00%` (`100/100`!)** | **`100.00%` (`.0718/.879`!)** \| **`100.00%` (`.099/.881`)** | `.287/.073` \| `.488/.077` | **`.245->.1521`** \| **`.215->.1642`** |
| **`WIRE-2.0_INV (72 B)`** (**disjoint OOF, `sc` IN `G1`!**) | `.881/.841` \| `.868/.856` | **`.663/.519/.483` \| `0.8394/.828/.173`!** | **`1.000` (`1.00/1.00`)** | **`100.00%` (`100/100`!)** \| **`100.00%` (`100/100`!)** | **`100.00%`** \| **`100.00%`** | `.563/.065` \| **`0.8378/.0744`** | `.330->.166` \| `.189->.205` |
| `WIRE-1.0 (64 B)` | `.912/.879` \| `.917/.881` | `.600/.706/.297` \| `.605/.700/.323` | `1.000` (`1.00/.966`) | `99.31%` \| `100.0%` | `100.0%` (`.081/.880`) \| `100.0%` | `.580/.100` \| `.599/.121` | `.353->.168` \| `.358->.187` |

- **Two Headline Findings on `Basil-1B`:**
  1. **Disjoint-OOF COMPLETELY CURES `SIDECAR4B-03`'s `p/n` Gate Shrinkage:** Enabling `G1_sidecar` directly inside `G1` collapses naive in-sample `WIRE-1.1` to `69.4%–72.9%` (`38.9%–45.8%` ID retention), whereas disjoint-OOF **`WIRE-20` achieves `99.31%`** and **`WIRE-2.0` achieves `100.00%` PERFECT `tau_95`/`tau_98` balanced abstention** (`accepted ECE = 0.0718`, lowest combined `AURC = 0.1521`)!
  2. **`WIRE-2.0_INV` Dual-Clock Sets Best Raw OOD Resilience (`0.8394` AUROC / `0.173` ECE, beating `CTRL_clock_conf` `0.7120` by `+12.7 pp`!)**, while **un-gated `WIRE-20` raw OOD (`0.100`) is an honest banked negative** proving `W_aff` MUST be deployed strictly behind its built-in fail-closed `G1/G5` gate (`100.0%` OOD abstention!).

---

## 6. Test 5 — `TGR-OMEGA-20` Minimax Allocator & Beholder-Hive `100M -> 50B` Economics

### 6.1 `TGR-OMEGA-20` Wall-Weighted Allocation & Empirical `120 B` A/B on `nb43`
Train-fit `nb43` wall weights `[0.932, 0.528, 1.258, 1.347, 0.563, 1.371]` peak exactly at the `v2 -> v3` `InterLoopRMSNorm` boundary and terminal exit `v5`:
- `120 B` (`avg 20 B`): **`[18, 18, 22, 22, 18, 22]`** (`-20.49%` minimax distortion vs uniform `[20]×6`)
- `240 B` (`avg 40 B`): **`[38, 26, 48, 50, 26, 52]`** (`-24.42%` minimax distortion vs uniform `[40]×6`)
- `408 B` (`avg 68 B`): **`[64, 44, 82, 86, 44, 88]`** (`-25.17%` minimax distortion vs uniform `[68]×6`)

**Honest Empirical `120 B` A/B on `nb43` (`OMEGA_20_VAR_120B` vs `UNIFORM_WIRE_20_120B`):**
- `terminal_failure`: `dev` `0.9493` vs `0.9502` (`-0.0009` NULL); `confirm` `0.9566` vs `0.9580` (`-0.0014` NULL, `1-Brier -0.0016 pH<0.0001` LOSS).
- `premature_convergence`: `dev` `0.9508` vs `0.9504` (`+0.0004` NULL); `confirm` `0.9549` vs `0.9574` (`-0.0025 pH=0.006` LOSS).
- `margin_regression`: `dev` `0.9647` vs `0.9653` (`-0.0006` NULL); `confirm` `0.9595` vs `0.9626` (`-0.0031` NULL).
- **Banked Engineering Conclusion:** At the ultra-tight `120 B` (`20 B/visit`) floor, Uniform `WIRE-20` (`[20]×6`) is strictly preferable to variable allocation — trimming interior visits `v0, v1, v4` below `20 B` sacrifices cross-visit kinematic continuity (`q_shared` / `eta_shear`), outweighing extra PCs at the wall. Reserve `TGR-OMEGA-20` variable allocation for mid/high budgets (`>= 240 B`).

### 6.2 Exact Beholder-Hive Storage & Cost Economics (`100M -> 1B -> 20B -> 50B` Patches)

| Wire Protocol | Bytes / Visit | Compression (`nb43` / `inky`) | Savings vs `68 B` | `100M` Patches | `1B` Patches | `20B` Patches | **`50B` Patches (TB / TiB)** | Illustrative S3/yr (`50B`) | Fits `1 × 2 TB` NVMe (`50B`)? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`WIRE-20`** | **`20 B`** | **`307.20×` / `230.40×`** | **`+70.59%` (`3.4×` smaller)** | `2.00 GB` | `0.020 TB` | `0.400 TB` | **`1.0000 TB` (`0.9095 TiB`)** | **`\$276/yr`** | **YES** |
| `WIRE-1.0` | `64 B` | `96.00×` / `72.00×` | `+5.88%` | `6.40 GB` | `0.064 TB` | `1.280 TB` | `3.2000 TB` (`2.9104 TiB`) | `\$883/yr` | No |
| `WIRE-1.1` | `68 B` | `90.35×` / `67.76×` | `0.00%` | `6.80 GB` | `0.068 TB` | `1.360 TB` | `3.4000 TB` (`3.0923 TiB`) | `\$938/yr` | No |
| **`WIRE-2.0`** | **`72 B`** | **`85.33×` / `64.00×`** | `-5.88%` | `7.20 GB` | `0.072 TB` | `1.440 TB` | `3.6000 TB` (`3.2742 TiB`) | `\$994/yr` | No |
| Legacy `256d` fp16 | `512 B` | `12.00×` / `9.00×` | `-652.94%` | `51.20 GB` | `0.512 TB` | `10.240 TB` | `25.6000 TB` (`23.2831 TiB`) | `\$7,066/yr` | No |
| Raw `inky` (`2304d`) | `4,608 B` | `1.33×` / `1.00×` | `-6,676.47%` | `460.80 GB` | `4.608 TB` | `92.160 TB` | `230.4000 TB` (`209.5476 TiB`) | `\$63,590/yr` | No |
| Raw `nb43` (`3072d`) | `6,144 B` | `1.00×` / — | `-8,935.29%` | `614.40 GB` | `6.144 TB` | `122.880 TB` | `307.2000 TB` (`279.3968 TiB`) | `\$84,787/yr` | No |

---

## 7. Test 6 — Unmodified `EvalMath preflight.py --report --strict` (`nb43_dev`, `N=100` Roots)

Executed strictly via read-only subprocess against unmodified `preflight.py` (git blob SHA-1 `9c9b8bf2cd042c86cde34dfa2032adbeecbcd33d`):

| Planned Contrast (`nb43_dev`, `N=100` Independent Roots, Honest Fit-Seed Shams) | Exit | Mean Pilot Effect (`1-Brier`) | Variation Floor | Verdict | Statistical Gate | `confirmation_authorized` |
|---|---:|---:|---:|---|---|---|
| `nb43_dev_termfail_wire20_vs_wire20_nowaff` | `2` | **`+0.05138`** | `0.03860` | **`ADD_FRESH_ROOTS`** *(clears floor!)* | `BLOCKED` | `false` |
| `nb43_dev_premconv_wire20v2_vs_wire11` | `2` | `+0.03715` | `0.09919` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `false` |
| `nb43_dev_termfail_wire20v2_vs_wire11` | `2` | `+0.03515` | `0.12528` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `false` |
| `nb43_dev_premconv_wire20_vs_wire11` | `2` | `+0.01961` | `0.03945` | `PILOT_EFFECT_BELOW_FLOOR` | `BLOCKED` | `false` |
| `nb43_dev_marginreg_wire20_vs_wire11` | `2` | `+0.01880` | `0.05529` | `TARGET_BELOW_EFFECT_FLOOR` | `BLOCKED` | `false` |
| `nb43_dev_termfail_wire20_vs_wire11` | `2` | `+0.01690` | `0.03860` | `PILOT_EFFECT_BELOW_FLOOR` | `BLOCKED` | `false` |
| `nb43_dev_early_v0v2_wire20_vs_wire11` | `2` | `-0.01476` | `0.02223` | `NO_POSITIVE_PILOT_SIGNAL` | `BLOCKED` | `false` |

**Summary:** `0/7 READY_FOR_REVIEW`, `7/7 BLOCKED` (raw exit code `2`), `all_confirmation_authorized_false = true`.

---

## 8. Deliverables

- `wire20_codec.py` — Exact `WIRE-20 (20 B)` & `WIRE-2.0 (72 B)` protocols, `Q_shared` + pass-orthogonal complement, `SignedContragredientWitness` (`W_aff`), $N$-th degree `nest_phase` clock, disjoint K-fold OOF `p/n` shrinkage cure, `OODAbstentionGateWire`, `TGR-OMEGA-20` allocator, and Hive economics.
- `wire20_eval.py` — Strictly CPU-only 5-bank qualification runner implementing Tests 1–6, dual `MAM-02` frontiers, and unmodified `EvalMath preflight.py`.
- `test_wire20.py` — `11/11` passing pytest verification suite.
- `receipts/wire20_real_banks_receipt.json`, `receipts/evalmath_preflight_summary.json`, `receipts/evalmath/*.json`.
- `REPORT_WIRE20.md` — This technical report.
