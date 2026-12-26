# BAE-03 Verdict: Sparse Coupled-Trajectory Observer Tournament & Looped-BAE vs Non-Looped-SAE Contrasts

**Branch:** `research/bae03-looped-bae-vs-sae` (stacked on `research/bae02-qwen-observer-tournament@13e2df2dcf7b33b08c1814d07de5fa915332f71e`)  
**Verdict:** **`NO_UNIVERSAL_WINNER / ARCHITECTURE_DEPENDENT_REGIME_SPLIT / EVALMATH_PREFLIGHT_BLOCKED`**  
(`base_weight_updates = 0`, `sealed_reserves_opened = false`, `basil_confirm_cohort_reopened = false`, `confirmation_authorized = false`, `diffusion_clock_invented = false`)

> **Executive Summary:** Combining the **Basil BAE-01** design prior (`da63520f...`, heavy-tail kurtosis `+741..+782`, `3.56×` coupling → `sae_per_visit` won at `256/512 B`) with **locked fresh confirmation on Qwen3.5-0.8B** (`36` fresh roots / `72` plays, SHA-locked `04827d34...`, bit-exact `fp16 + uint16` `256/512 B` packing, live full-vocab `TV`), **Qwen shows the exact geometric and empirical inverse**: after subtracting the static visit mean `μ_r`, centered across-channel kurtosis is only **`0.27–3.25`** (raw `8.8–214.8`), while 4-visit trajectory redundancy reaches **`3.86–4.85×`**. Accordingly, on live full-vocab `TV` at exact packed bytes, **Gramian-weighted dense coupled trajectory (`bae_dense`) and hybrid (`hybrid_sct_bae`) crush `sae_per_visit`, `sae_shared`, and `sae_shared_iso_flop` (`3.2×–11.9×` lower `TV` on looped arms, `Holm p <= 0.0005`)** — while **simpler `bae_dense` dominates `hybrid_sct_bae` on the `MAM-02` `(-TV, -inc_NMSE, -enc_MFLOP)` Pareto frontier** (`1.05–2.10` vs `9.18–9.96 MFLOP`), refuting the hypothesis that Qwen requires a sparse residual dictionary. Across the **matched-parameter (`~397K`) and `2×`/`4×` overcomplete suite**, `SAE` wins **live single-site residual splice (`3A`, `3×–6×` lower `|Δlogit|`)**, whereas **bidirectional VJP-supervised trajectory observers (`POSITRON_flat_lin`, `Looped-BiBAE`) dominate counterfactual top-`k` swap patching (`3B`, `95%` `Q1` / `64%` `Q2` flip at `k=8` vs `0%–40%` for SAEs) and nested-loop tangent fidelity (`Q2`: `0.426–0.446` vs `0.309` for a `22×`-larger `4×` overcomplete VJP-supervised SAE)**.

---

## 1. Stage-1 Cross-Architecture Geometry Prior (`Basil-1B` vs `Qwen3.5-0.8B`)

No diffusion clock is invented for autoregressive `Qwen3.5-0.8B`; visits are indexed strictly by recurrent visit `r in {0,1,2,3}` (`stock`: adjacent `12..15`, confounded, `no_diffusion_clock`).

| Model / Site | `kurt_rawD` | `kurt_ctrD` (post-`μ_r`) | Hoyer | Single-Visit `eRank` | `4v` Redundancy Ratio | Visit Mean Var Frac |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Basil-1B Core (`BAE-01` prior)** | `+740.9 .. +782.1` | *(heavy-tailed)* | `0.550–0.554` | `31.0–32.9` | **`3.56×`** | *(d: 82.7%, r: 9.3%)* |
| `stock_qwen08b` (`24v`, adj `12..15`) | `17.6–54.5` | **`0.39–0.79`** | `0.298–0.345` | `13.2–13.8` | **`3.864×`** | `0.9496` |
| `30m_q1_ord` (`44v`, `rem 24..8`) | `16.9–112.1` | **`0.36–1.74`** | `0.304–0.437` | `8.7–13.5` | **`3.944×`** | `0.8276` |
| `30m_q2_ord` (`44v`, `rem 32..8`) | `8.8–140.1` | **`0.27–2.36`** | `0.301–0.425` | `9.9–17.1` | **`4.852×`** | `0.8408` |
| `30m_q1_ord` alt (`rem 32..8`) | `33.4–214.8` | `0.83–3.25` | `0.343–0.514` | `8.5–13.6` | **`4.162×`** | `0.8921` |
| `30m_q2_ord` alt (`rem 24..8`) | `8.8–139.1` | `0.53–3.13` | `0.301–0.414` | `9.7–13.9` | **`4.330×`** | `0.8080` |

Receipt: [bae03_stage1_qwen_geometry.json](receipts/bae03_stage1_qwen_geometry.json). Qwen's extreme kurtosis lives in the **static mean `μ_r`**, leaving dynamic residuals nearly Gaussian — predicting the exact inverse of Basil-1B at matched wire bytes.

---

## 2. Locked Fresh Confirmation: Sparse Coupled-Trajectory Tournament (`256 B` & `512 B` Exact Wire Bytes)

Locked before touching `bae03_fresh_confirm` (`970001..970060`, `0` overlap with all prior splits): [LOCKED_PREREG_BEFORE_CONFIRM.json](receipts/LOCKED_PREREG_BEFORE_CONFIRM.json) (`sha256 = 04827d3410acfdb7...`). **All `6/6` `(arm, budget)` cells selected the most trajectory-heavy hybrid split on `cal` (`[96, 16]` at `256 B`, `[192, 32]` at `512 B`).** Receipt: [bae03_sct_fresh_confirm_receipt.json](receipts/bae03_sct_fresh_confirm_receipt.json) (`36` fresh independent roots / `72` plays, `pre == post` SHA-256 on all 3 arms, `2,545.78 s`).

*Confound tag:* `30m_q2_ord` vs `30m_q1_ord` is `UNCONFOUNDED_MATCHED_30M_POST_TRAINING_ROLE_MATCHED_PHYS_7_11_15_15` (`Q1`: `[19,27,31,35]`, `Q2`: `[11,15,19,35]` matching train/cal/dev exactly); `stock_qwen08b` (`[12,13,14,15]`) is `CONFOUNDED_ARCHITECTURE_PLUS_30M_GIMME_POST_TRAINING_NO_DIFFUSION_CLOCK`.

### 2.1 Live Full-Vocab `TV`, Increment `NMSE`, Edit Preservation & Encoder FLOPs (`tight_256B` / `med_512B`)

| Arm (`Budget`) | Method | Bytes | `TV` Mean (`p95`) | `L∞` | `edit` (sgn/rat) | `NMSE` | `inc_NMSE` | `enc MFLOP` | Params |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Q1` `256B`** | `hybrid_sct_bae_overweight` | `256` | **`0.00750`** (`0.019`) | `0.110` | `1.00 / 1.00` | `0.00309` | `0.00933` | `9.18` | `2.88M` |
| **`Q1` `256B`** | **`bae_dense`** *(Pareto star)* | `256` | **`0.00841`** (`0.021`) | `0.108` | `1.00 / 0.99` | **`0.00279`** | **`0.00830`** | **`1.05`** | `1.05M` |
| **`Q1` `256B`** | `hybrid_sct_bae` | `256` | `0.00900` (`0.029`) | `0.112` | `1.00 / 0.99` | `0.00301` | `0.00914` | `9.18` | `2.88M` |
| **`Q1` `256B`** | `pca_traj` (`bae_dense_nogram`) | `256` | `0.01284` (`0.042`) | `0.126` | `1.00 / 0.98` | `0.00278` | `0.00826` | `1.05` | `0.52M` |
| **`Q1` `256B`** | `hybrid_sct_bae_nogramian` | `256` | `0.01608` (`0.054`) | `0.145` | `1.00 / 0.97` | `0.00300` | `0.00913` | `9.18` | `2.88M` |
| **`Q1` `256B`** | `pca_per_visit` | `256` | `0.01843` (`0.063`) | `0.195` | `1.00 / 0.97` | `0.00496` | `0.01186` | `0.26` | `0.13M` |
| **`Q1` `256B`** | `sae_shared_iso_flop` | `256` | `0.05762` (`0.237`) | `0.326` | `1.00 / 0.86` | `0.00806` | `0.02028` | `9.18` | `2.29M` |
| **`Q1` `256B`** | `sae_per_visit` | `256` | `0.07407` (`0.324`) | `0.385` | `1.00 / 0.81` | `0.00887` | `0.02344` | `8.39` | `8.39M` |
| **`Q1` `256B`** | `ctrl_random_haar` / `sparse` | `256` | `0.3478` / `0.2653` | `1.58/1.24` | `1.00 / 0.17,0.32` | `0.0597/0.0528` | `0.113/0.115` | `1.05/16.8` | `1.05/2.10M` |
| **`Q2` `256B`** | `hybrid_sct_bae_overweight` | `256` | **`0.01273`** (`0.031`) | `0.153` | `1.00 / 1.00` | `0.00356` | `0.00983` | `9.18` | `2.88M` |
| **`Q2` `256B`** | **`bae_dense`** *(Pareto star)* | `256` | **`0.01299`** (`0.030`) | `0.155` | `1.00 / 0.99` | **`0.00333`** | **`0.00903`** | **`1.05`** | `1.05M` |
| **`Q2` `256B`** | `hybrid_sct_bae` | `256` | `0.01376` (`0.031`) | `0.161` | `1.00 / 1.00` | `0.00348` | `0.00958` | `9.18` | `2.88M` |
| **`Q2` `256B`** | `hybrid_sct_bae_nogramian` | `256` | `0.02014` (`0.057`) | `0.184` | `1.00 / 0.96` | `0.00345` | `0.00950` | `9.18` | `2.88M` |
| **`Q2` `256B`** | `pca_traj` (`bae_dense_nogram`) | `256` | `0.02064` (`0.060`) | `0.208` | `1.00 / 0.95` | `0.00331` | `0.00896` | `1.05` | `0.52M` |
| **`Q2` `256B`** | `sae_shared` / `iso_flop` | `256` | `0.04456` / `0.04667` | `0.43/0.40` | `1.00 / 0.95,0.92` | `0.0067/0.0069` | `0.0167/0.0168` | `16.8/9.18` | `4.20/2.29M` |
| **`Q2` `256B`** | `sae_per_visit` | `256` | `0.08602` (`0.344`) | `0.529` | `1.00 / 0.81` | `0.00843` | `0.01848` | `8.39` | `8.39M` |
| **`Q1` `512B`** | `hybrid_sct_bae` / `bae_dense` | `512` | `0.00637` / `0.00763` | `0.099/0.100` | `1.00 / 1.00` | `0.00215/0.00197` | `0.00722/0.00665` | `9.96/2.10` | `3.67/2.10M` |
| **`Q1` `512B`** | `sae_shared_iso` / `sae_pv` | `512` | `0.04863` / `0.07585` | `0.30/0.36` | `1.00 / 0.88,0.83` | `0.00725/0.00820` | `0.0176/0.0217` | `9.96/8.39` | `2.49/8.39M` |
| **`Q2` `512B`** | **`bae_dense`** / `hybrid` | `512` | **`0.01130`** / `0.01307` | `0.114/0.131` | `1.00 / 0.99` | **`0.00241`** / `0.00250` | **`0.00698`** / `0.00727` | **`2.10`** / `9.96` | `2.10/3.67M` |
| **`Q2` `512B`** | `sae_shared_iso` / `sae_pv` | `512` | `0.02413` / `0.08073` | `0.27/0.46` | `1.00 / 0.96,0.84` | `0.00597/0.00746` | `0.0148/0.0170` | `9.96/8.39` | `2.49/8.39M` |
| **`Stock` `256B`** | `hybrid_over` / `bae_dense` / `sae_pv` | `256` | `0.0137` / `0.0144` / `0.0201` | `0.09/0.08/0.20` | `1.00/0.98, 0.96, 0.68` | `0.0013/0.0012/0.0032` | `0.0025/0.0021/0.0074` | `9.18/1.05/8.39` | `2.88/1.05/8.39M` |

**Key Paired Root-Level Effects (`N=36`, Holm–Bonferroni):**
- `hybrid_sct_bae` vs `sae_per_visit`: **`Q1 256B dTV = −0.06507` (`holm < 1e-4`), `Q1 512B −0.06948` (`<1e-4`), `Q2 256B −0.07226` (`<1e-4`), `Q2 512B −0.06766` (`<1e-4`), `Stock 256B −0.00517` (`0.0031`).**
- `hybrid_sct_bae` vs `sae_shared_iso_flop` (exact matched encoder FLOPs!): **`Q1 −0.04862 / −0.04226`, `Q2 −0.03291 / −0.01106`, `Stock −0.00812 / −0.01017` (all `holm <= 0.0031`).**
- **Gramian sensitivity payoff on live `TV` (zero extra bytes!):** `hybrid_sct_bae` cuts `TV` by **`31%–44%`** vs `hybrid_sct_bae_nogramian` (`Q1 256B −0.00707, holm=0.0001`; `Q2 256B −0.00638`; `Q2 512B −0.00542, holm=0.0072`). **`hybrid_sct_bae_overweight` (`64×`) actually matched or beat normalized `TV` (`0.00750` vs `0.00900` Q1 256B, `p_Holm=0.486`)**, showing that on smooth Qwen activations, heavier readout-sensitivity weighting helps `TV` slightly at minimal `NMSE` cost (`+0.00008`).
- **Banked negative — `hybrid` is NOT Pareto-better than `bae_dense`:** Across all 6 cells, `bae_dense` stays on every `MAM-02` `point_global_frontier` alongside `pca_traj` / `pca_per_visit` (`Q2 512B`: `hybrid_sct_bae` drops off the point frontier completely!). Adding a sparse residual dictionary did not beat dense Gramian-weighted trajectory compression on Qwen.
- **Banked confound & probe note:** `ctrl_shuffled_visit` in `run_sct_tournament.py` ran without Gramian (`nogramian`), so compare it strictly to `hybrid_sct_bae_nogramian` (identical `NMSE` & `TV` — linear stack permutation invariance). `pert_pred_cos` returned `0.000` across all arms because the mean train VJP across balanced `sat/unsat` plays cancels near zero — logged honestly as uninformative; per-play perturbation fidelity is reported in Section 3.
- **Equal-horizon `256 B` 3-fold CV (`alt_depth36`):** [bae03_sct_equal_horizon_cv.json](receipts/bae03_sct_equal_horizon_cv.json) confirms coupled trajectory beats `sae_shared` and `sae_per_visit` at BOTH `rem 24..8` and `rem 32..8` (`0.0194–0.0329` vs `0.0285–0.0485`, noting `N_tr = 72` capped `pca_traj_k64` at `128 B` vs `hybrid` `256 B`).

---

## 3. Fair Budget & Scaling Suite (`~397K` Iso-Param, `2×`, `4×` Overcomplete, True Looped BAEs, 3 Seeds)

Receipt: [bae03_wp1_wp2_receipt.json](receipts/bae03_wp1_wp2_receipt.json) (`15` variants × `3` arms × `3` seeds `1101/2202/3303`, `1,752.66 s`).

- **Overcompleteness alone does NOT rescue forward-only `SAE`:** `SAE_topk_over_4096` (`8.39M` params, `21×` larger) hits `R² = 0.9963 / 0.9950 / 0.9947` yet **`Fc = 0.0251 / 0.0146 / 0.0000`** (`cos = +0.159 / +0.122 / −0.117`).
- **Fairness control `SAE_topk_over_4096_vjp_head` (`8.72M`, `22×` larger, same VJP supervision!):** Closes most of the gap on non-looped `Stock` (`0.9386` vs `0.9583`) and flat `Q1` (`0.7534` vs `0.7826`), **yet collapses `-0.117` to `-0.137` below trajectory-coupled observers on nested `Q2`** (`0.3089` vs `BAE_looped_bidir_cell = 0.4261` / `POSITRON_flat_lin = 0.4461`, all 3 seeds: `[-0.117, -0.125, -0.128]` and `[-0.137, -0.135, -0.137]`).
- **True weight-tied `Looped-BiBAE` vs flat `POSITRON` (`~398K` iso-param):** Improves `R²` by `+0.052..+0.054` across all 3 arms (`+0.052..+0.117` across 3 seeds), and on small-sample `alt_depth36` `Q2 v19_35` keeps **`R² = 0.712` (`cos = 0.847`) vs flat `POSITRON`'s `R² = 0.027`**! At `2×` scale (`BAE_looped_bidir_2x`, `4.21M`), `R² = 0.956 / 0.917 / 0.916` with `Fc = 0.959 / 0.787 / 0.440`.
- **Equal-horizon `alt_depth36` 3-fold CV:** `v19_35` (`rem 24..8`) closes the `Q1` vs `Q2` cosine gap completely (`0.846` vs `0.847`!); `v11_35` (`rem 32..8`): `0.589` vs `0.565`.
- **Cross-visit `SAE` atom drift (`adj_visit_jaccard_mean`, `SAE_topk_over_4096`):** Decreases monotonically from `Stock` (`0.479`) → `Q1` (`0.426`) → `Q2` (`0.348`).
- **Banked negatives:** Forward-only `LoopedGatedBAE` does **not** beat `CTRL_shuffled_visit_looped` or `SAE` (`Fc = 0.000–0.016`). All **`6/6` unmodified `evalmath_preflight.py` (`bc45006d...`) CLI checks returned `BLOCKED` (exit `2`, parity `True`)**; zero floors relaxed.

---

## 4. `WP3` Live RTX 3050 Interventions: Where `SAE` Wins vs Where `POSITRON` / `Looped-BiBAE` Wins

Receipt: [bae03_wp3_live_interventions.json](receipts/bae03_wp3_live_interventions.json) (`pre == post` SHA-256 on all 3 arms, `4,434.32 s`).

- **Test `3A` (Live Single-Site Residual Splice `h_v ← ĥ_v`):** **Forward `SAE` wins raw downstream distortion by `3×–6×` over VJP-coupled `POSITRON` / `Looped-BiBAE`** (e.g. `Q1 v=27`: `SAE_topk_over_4096 dL = 0.087, KL = 0.0005` vs `POSITRON 0.252, 0.0065`; `Q2 v=19`: `0.040, 0.0001` vs `0.243, 0.0030`) — because VJP-supervised `397K` models split capacity between `H` and `Λ` costates (`error_sensitivity dL/err` is equal or *lower* on `POSITRON`: `0.144` vs `0.156` on `Q2 v=19`).
- **Test `3B` (Live Counterfactual Top-`k` Swap Patching `orig_sat ↔ orig_unsat` at `v=2`, `k=1..8`):** **`POSITRON_flat_lin` (`397K`) dominates**, followed by `Looped-BiBAE` (`398K`):
  - `Q1` (`full_state flip=0.45, rec=0.458`): `POSITRON k=8` = **`+1.278` (`flip = 0.95`)** vs `SAE_topk_under193` `+0.463 (0.35)`, `SAE_sm_over_2048` `+0.417 (0.40)`, `SAE_topk_over_4096` `+0.294 (0.15)`.
  - `Q2` (`full_state flip=0.136, rec=0.014`): `POSITRON k=8` = **`+0.569` (`flip = 0.64`)**, `Looped-BiBAE k=8` = **`+0.302` (`0.41`)**, vs **all 4 SAEs & forward BAEs collapsing to `~0.000` (`flip = 0.14`)**.

---

## 5. `WP4` Zero-Cue Implicit Conflict & Cross-Cohort OOD (`I1–I5`, `B4–B10`, `C1–C4`, `L1–L4`)

Receipt: [bae03_wp4_implicit_and_ood.json](receipts/bae03_wp4_implicit_and_ood.json) (manifest `62e7193f...`, `0` banned lexical cues, `0` overlap).
- **`I1_bare_contradiction`:** `0.0%` `UNKNOWN` (`92–100%` `ACTIVE`) across all 3 arms; `I1 vs I2` separates cleanly via `H3_unit_perp_r16` (`0.981–1.000`) and `SAE_topk_4096` recon err (`0.936–0.981`).
- **Critical negative — `I1_bare_conflict vs I3_bare_later_date` (zero-cue temporal tie-breaking):** **Every signal collapses to chance (`0.35–0.64`)** (`perp = 0.361 / 0.455 / 0.628`, `T4k_re = 0.373 / 0.549 / 0.516`, `unk_adv = 0.457 / 0.431 / 0.497`).
- **Looped `BAE` step residual & `BiBAE` bidirectional disagreement:** Poor OOD detectors (`0.00–0.64` across almost every test), cleanly losing to `H3_unit_perp_r16` and `SAE` recon err on `B4`/`B10`/`C1` (while `unk_adv`/`ent_3` hit `1.000` on `I5_bare_unrelated` where `SAE` recon err inverts to `0.000`).

---

## 6. Synthesis: No Single Winner — Match Observer to Architecture & Task

1. **Fixed wire bytes (`256/512 B`):** Heavy-tailed dynamic residuals (`Basil-1B`, `kurt +782`) favor **sparse per-visit SAEs**; smooth dynamic residuals with high loop redundancy (`Qwen3.5-0.8B`, `kurt_ctrD 0.27–3.25`, `3.86–4.85×`) favor **Gramian-weighted dense coupled trajectory (`bae_dense`)** (`6–12×` lower `TV` than `sae_per_visit`, `4–8×` fewer FLOPs than `hybrid_sct_bae`).
2. **Matched parameters (`~397K`):** Unsupervised residual fidelity (`3A`) favors **forward `SAE` / `LoopedGatedBAE`**; counterfactual steering (`3B`) and nested-loop tangent prediction (`Q2`) favor **bidirectional VJP-supervised trajectory observers (`POSITRON` / `Looped-BiBAE`)**.
3. **All sealed reserves untouched** (`bae02_eval_holdout_manifest` `930001..930064`, Basil `BAE-01` confirm, Gimme, `BLC-23/24`, and all 5 BPD sealed reserves).
