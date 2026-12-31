# BPD-BLUEDOT-REPLICATION-01: Independent Audit of the 64-Byte Causal-Fidelity Dissociation

**Overall Verdict: `FAIL` (for external citation as unsupervised or live-model causal codec dissociation) / `CONDITIONAL` (replay-only supervised subspace preservation on cached `Inkling-2-Mini` margins)**

- **Do NOT cite** `0.9997` vs `0.0189` (`PR #456`) as a real-model finding: it is **100% synthetic** (`CalibratedTrajectoryWorld`), and the gap vanishes under readout-information parity, matched per-visit normalization, or equal active rank (`k=16` vs `k=32`).
- **Do NOT cite** `0.999993` vs `0.6996` (`PR #457`, `Nanbeige4.3-3B`) as unsupervised or live multi-layer interventional causal fidelity: `BiBAE_Positron` is handed the **exact evaluation `lm_head` readout vector** (`lam_tr`, `99.992%–100.000%` rank 1 across all 6 visits, `gram_weight=250.0`) while `PCA`/`SAE_topk`/`BAE_fwd` are readout-blind, and all 6 visits are evaluated by **offline vector-addition logit-lens replay**, not spliced transformer forward passes. A **2-byte** oracle scalar (`m_v` fp16) matches `0.999992`, `v5 TV = 0.000028`, `0/800` flips.
- **Surviving narrow positive (replay-only, `CONDITIONAL`):** On `Inkling-2-Mini` (`NDIF`, `48` confirm roots, disjoint train-half `w_A` vs `w_B`, evaluated offline against stored live NDIF deltas `dm_live`), `64 B` `BiBAE_Positron` achieves **`0.7820 [0.7430, 0.8071]`** vs `BAE_fwd` `0.6184` (`+0.1636 [+0.1347, +0.2005]`), `PCA_pv_std` `0.6837` (`+0.0983 [+0.0797, +0.1206]`), `SAE_topk @ 64B (k=16)` `0.4691` (`+0.3128 [+0.2659, +0.3718]`), and `Hybrid_wA1_PCA31 @ w_B` `0.7345` (`+0.0475 [+0.0353, +0.0613]`). However, an uncompressed **2-byte** direct `w_A` linear readout (`w_A^T h_v`) predicts `dm_live` at **`0.7928`** (without `w_B` attenuation), and `Hybrid_wA1_PCA31 -> Ridge_B(z)` reaches **`0.7672`**.
- **Envelope:** Strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `0 MiB` GPU VRAM), `$0.00` paid compute, `0/13` `PROTECTED_SEALED_RESERVES_13` reads, zero new model/observer training. (Pinned NumPy `SAE_topk` dictionary routines in `#456`/`#457` were replayed verbatim solely to verify published numbers; all new controls are closed-form SVD/Ridge/Gramian.) None of PRs `#456`, `#457`, `#462`, `#464`, `#474`, `#480` are merged into `origin/main` (`d48c5360d06aa4918cc0512cb1929973fbf70de4`).

---

## 1. Pinned Provenance & Exact Verification Status

| PR | Commit | Audited Path (Blob SHA-1) | Input / Cohort & Exact Denominators | Status |
|---|---|---|---|---|
| **#456** | `4da8067dc8d968f9e0e4c0557ce6dbc5981d282c` | `mechinterp/bpd/experiments/beholder01/data_economics_and_codec_audit.py` (`a7dd15f9e70fa115d7a63a2c39928db0370d661d`); `receipts/data_economics_and_codec_audit.json` (`0105c4e9dce8fe6320bfeffd3606623e2e0ebd85`) | Synthetic `CalibratedTrajectoryWorld(seed=20261228)`: `256d`, `4` visits, `384` train / `192` disjoint eval roots (`r_nuis=24`, `r_caus=16`, `27.2x` RMS span, `25.6:1` nuisance/causal var). | Exact repro (`diff = 0.000000` on all 4 codecs). **Synthetic only — FAIL for external real-model citation.** |
| **#457** | `1df4595bc3c46671ec05e2db5316c45136761ab5` | `mechinterp/bpd/experiments/beholder_hive_02/audit_real_codec_causal_fidelity.py` (`b973e6774ebcabca51bcdaed1f6b3fe476b4f0f5`); `receipts/real_codec_causal_fidelity.json` (`ac24f0c273ae5ad68e70f995a31fe1ff0e2f77a6`); `export_real_activations_to_hive.py` (`71feee4ab5276b6eca2cdabd2aa200d78b2baab4`); `receipts/real_observer_head_to_head.json` (`0873676548b459e0d53defde74a651ead0080b02`) | Cached `.npz` SHA-256 verified bit-for-bit vs receipt (`nb43`: `500/100/200` roots, `2000/400/800` plays, `400` confirm CF pairs `(0,1),(2,3)` x `6` visits x `3072d`; `inky_ndif`: `64/32/48` roots, `256/128/192` plays, `96` confirm CF pairs x `6` visits x `2304d`). | Exact repro (`diff = 0.000000` on all 4 `nb43` codecs & `inky` xfit). **`nb43` `0.999993` is circular/readout-injected offline replay (`FAIL`). `inky` xfit is `CONDITIONAL` replay-only.** |
| **#462** | `bf93bf39ab5ca2f20a873626cd0f2b4c3340fa44` | `mechinterp/bpd/experiments/beholder_river_01/REPORT.md` (`49c61872e7e9997a8473700b26b85370f7daa48e`); `THEORY.md` (`867a121d46e76a83a7eaaf13bf26df647a490518`); `SCALING.md` (`091d2b1b6628b191d6881fadfd979895017450ae`) | `680` hive records = `672` `CAUSAL_MEASURED_TRAJECTORY` (`48` synthetic `beholder01` demo fixtures + `336` `nb43_dev` + `288` `inky_dev` offline replays) + `8` prose + `0` coda. | Still cites `#456` synthetic anchors as roadmap codec facts without flagging synthetic origin. |
| **#464** | `d7ea23266fa1ae91ec178b5867f57d33161a8174` | `mechinterp/bpd/experiments/beholder_river_01/strandB3/run_strandB_embed.py` (`2d2656af2b9b63084959e971c2c20b27dd3b64b8`); `receipts/strandB_embed_receipt.json` | `nb43_dev_sample_shard` (`336` recs, `56` plays, **`14` unique roots/units**); `inky_dev_sample_shard` (`288` recs, `48` plays, **`12` unique roots/units**). | Label prediction (`UNKNOWN` mapped to negative), NOT causal codec fidelity. Clean 4-play root grouping (`independent_unit`). |
| **#474** | `f199d47a17990c8e45ac8db93bc05c344b0e7657` | `mechinterp/bpd/experiments/beholder_gln_sidecar4b_03/REPORT.md` (`113cdd04f7944989ebc16dcc7a8095b85d79dbb3`) | `68 B` wire sidecar across `nb43`, `inky_ndif`, `basil_1b`, `dory_1.0_4b`, `huginn_0125`. | Contradicts strong `64 B` wire-only & scalar-sidecar claims (see Sec. 5). |
| **#480** | `024613e37214d545fec556aa512e4931dad4f56f` | `research/nanbeholder_qual_01/REPORT.md` (`78583f69b5b3c0376bdcb86eeaa18406e03d9cd4`); `receipts/qual_01_results.json` (`a3dc69155dfa492a1b0609af67bf52b86c64ef62`) | `10.5M` CentiBeige visits, causal pairs `train=2137 / val=270 / test=244`. | Contradicts scaling assumption; does not test codec dissociation (see Sec. 5). |

**Seal note:** `nb43_full_confirm_confirm.npz` (seeds `1201601..1201800`, `200` roots) carries `"sealed": true` inside the upstream `CENTIPEDE` extraction receipt, but is **not** in `PROTECTED_SEALED_RESERVES_13` and was already published in `AlephFunk/centipede-blc-bae-01-nanbeige43-inky` and consumed by `#457`/`#461`/`#467`/`#474` as `EXISTING_PUBLISHED_CENTIPEDE_HOLDOUT` (`confirmation_authorized = false`).

---

## 2. Reconciling `#456` (`0.9997` vs `0.0189`) and `#457` (`0.999993` vs `0.6996`)

| Dimension | BPD `#456` (`0.9997` vs `0.0189`) | BPD `#457` `nb43` (`0.999993` vs `0.6996`) | BPD `#457` `inky_ndif` xfit (`0.7820` vs `0.6184`) |
|---|---|---|---|
| **Data** | Synthetic `CalibratedTrajectoryWorld` (`256d`, `4` visits, Student-t nuisance) | Cached real `Nanbeige4.3-3B` (`3072d`, `6` visits, `800` plays / `400` CF pairs / `200` roots) | Cached real `Inkling-2-Mini` (`2304d`, `6` visits, `192` plays / `96` CF pairs / `48` roots) |
| **Wire ratio** | `64 B / 512 B` BF16 = `8x` | `64 B / 6144 B` fp16 = `96x` | `64 B / 4608 B` fp16 = `72x` |
| **Perturbation** | Synthetic `0.08 * ||H_v||` (50% causal + 50% iso) | Offline `orig<->flip` delta `hhat_f - hhat_o` added to clean `h_o` | Same offline `hhat_f - hhat_o` added to clean `h_o` |
| **Readout** | Synthetic nonlinear `y(h)` (99.8% rank-1 linear!) | Exact frozen `lm_head` logit-lens (`v0,v1,v3,v4` RMSNorm; `v2,v5` direct) | Disjoint half-B ridge `w_B` evaluated vs stored live NDIF `dm_live` |
| **Aggregation** | Pooled global `1 - sum(err^2)/sum(dy^2)` (`v3` holds `51.1%` of `dy^2`, `87.7%` of `H^2`!) | Unweighted mean of 6 per-visit `F_causal` (`v5` alone: `SAE 0.9857`, `PCA 0.9872`, `BiBAE 1.0000`) | Unweighted mean of 6 per-visit `F_causal` vs `dm_live` (`v5` alone: `BAE 0.9399`, `BiBAE 0.9757`) |
| **VJP / Readout Given to `BiBAE`?** | **YES** — exact analytic `dy/dh_v` (`gram_weight=250.0`), effective rank `1.016–1.022` | **YES** — exact evaluation `w_diff` / `norm_w*w_diff`, effective rank **`1.0000–1.0009`** | **YES (partial)** — train-half-A ridge `w_A` (`cos(w_A,w_B)=0.414–0.598`) |
| **VJP / Readout Given to `PCA`/`SAE`/`BAE`?** | **NO** (100% blind) | **NO** (100% blind) | **NO** (100% blind) |
| **Active latent dims at `64 B`** | `PCA/BAE/BiBAE`: `32` fp16; `SAE_topk`: **`16`** (`uint16+fp16` = 4 B/atom) | Same (`32` vs **`16`**) | Same (`32` vs **`16`**) |
| **Normalization** | `PCA`: **global unstandardized**; others: per-visit `(mu_v, rms_v)` free | `PCA`: **global unstandardized**; others: per-visit `(mu_v, rms_v)` free | `PCA`: **global unstandardized**; others: per-visit `(mu_v, rms_v)` free |

Why `#456` `SAE_topk` is `0.0189` while `#457` `nb43` `SAE_topk` is `0.6996`: different dataset (synthetic `r_nuis=24 > k_active=16` Student-t bursts vs real `nb43`), different perturbation (`0.08*||H||` isotropic+causal vs full `orig<->flip` delta), and different aggregation (pooled global `v3`-dominated vs unweighted 6-visit mean where `v5 = 0.9857`). On `#457` `nb43`, `v5` verdict flips vs `m_orig` are `BiBAE 0/800`, `SAE 15/800`, `BAE 20/800`, `PCA 21/800` — **but** against stored BF16 `margins[:,5]`, even uncompressed raw `H_6` has **`5/800`** flips (`v3`: `5/800`, `v2`: `1/800`; `BiBAE = 5/800`, `SAE = 16/800`, `PCA = 24/800`).

---

## 3. Independent Recomputation & Confound Tests (2,000 Root-Cluster Bootstrap 95% CIs)

### 3.1 BPD `#456` Synthetic Cohort (`N_train=384`, `N_eval=192` roots, `vjp_fd_err=5.64e-8`)

| Method | Wire | `1-NMSE` (raw / std) | `F_causal` global `[95% CI]` | `F_causal` (`h_hat` base) | What It Proves |
|---|---:|---:|---:|---:|---|
| `PCA_global_64B_orig` | `64 B` | `0.9643 / 0.9609` | `0.2983 [0.2470, 0.3456]` | `0.2983` | Exact `#456` repro (`diff=0.0`) |
| `SAE_topk_64B_orig_k16` | `64 B` | `0.9304 / 0.9317` | `0.0189 [-0.1007, 0.1251]` | `0.0213` | Exact `#456` repro (`diff=0.0`); `k=16 < r_nuis=24` |
| `SAE_topk_64B_k16_0epoch_svdinit` | `64 B` | `0.9315 / 0.9333` | `-0.0428 [-0.1773, 0.0764]` | `-0.0416` | 0-Adam-step SVD init behaves similarly |
| `BAE_fwd_64B_orig` | `64 B` | `0.9675 / 0.9694` | `0.5070 [0.4475, 0.5560]` | `0.5083` | Exact `#456` repro (`diff=0.0`) |
| `BiBAE_Positron_64B_orig_g250` | `64 B` | `0.9662 / 0.9636` | `0.9997 [0.9997, 0.9998]` | `0.9997` | Exact `#456` repro (`diff=0.0`); oracle VJP `g=250` |
| **`PCA_pv_std_64B_k32`** | `64 B` | `0.9702 / 0.9718` | **`0.5802 [0.5270, 0.6255]`** | `0.5814` | Matching normalization doubles PCA (`+0.282`), beats `BAE_fwd` |
| **`PCA_pv_std_32B_k16_eqrank`** | `32 B` | `0.7432 / 0.7855` | **`0.0038 [0.0020, 0.0057]`** | `0.0038` | Equal rank `k=16`: PCA is **worse** than `SAE_topk` (`0.0189`) |
| **`SAE_topk_128B_k32_eqrank`** | `128 B` | `0.9812 / 0.9833` | **`0.8150 [0.7813, 0.8427]`** | `0.8155` | Equal rank `k=32`: unsupervised `SAE` **beats** `PCA_pv_std` (`+0.235`) |
| **`BiBAE_Positron_64B_gram0_noVJP`** | `64 B` | `0.9702 / 0.9718` | **`0.5802 [0.5271, 0.6256]`** | `0.5814` | Ablating VJP collapses `BiBAE` to plain `PCA_pv_std` |
| **`SAE_gramian_64B_k16_0epoch`** | `64 B` | `0.8899 / 0.8938` | **`0.9993 [0.9991, 0.9994]`** | `0.9994` | Equal VJP info, still `k=16`, 0 epochs -> `0.9993` |
| **`VJP_only_2B_k1_rank1`** | **`2 B`** | `-0.0039 / -0.0032` | **`0.9977 [0.9972, 0.9982]`** | `0.9976` | **1 fp16 scalar** captures 99.8% of `F_causal` |
| **`Hybrid_VJP1_PCA31_64B`** | `64 B` | `0.9700 / 0.9713` | **`0.9988 [0.9985, 0.9990]`** | `0.9984` | 1 VJP dir + 31 plain PCA beats `BiBAE` `R^2`, no Gramian |

Uncounted decoder/codec parameter bytes (fp32, fixed per model): `GlobalPCA = 33,792 B`, `BAE_fwd = 135,184 B`, `BiBAE = 266,256 B`, `SAE = 1,052,688 B`.

### 3.2 BPD `#457` `Nanbeige4.3-3B` Confirm (`N=200` roots, `800` plays, `400` CF pairs, `3072d`)

| Method | Wire | `R^2_std` | `all6 F_causal` `[95% CI]` | `v5 F_causal` | `v5 TV` | `v5` flips (vs `m_orig` / `m_st`) | `alt_Fc` (orth rewrite PC) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PCA_global_64B_orig` | `64 B` | `0.8875` | `0.4141 [0.3802, 0.4452]` | `0.9872` | `0.035667` | `21/800` / `24/800` | `0.9998` |
| `SAE_topk_64B_orig_k16` | `64 B` | `0.9650` | `0.6996 [0.6697, 0.7243]` | `0.9857` | `0.029868` | `15/800` / `16/800` | `0.9955` |
| `BAE_fwd_64B_orig` | `64 B` | `0.9543` | `0.6306 [0.6071, 0.6501]` | `0.9903` | `0.028857` | `20/800` / `23/800` | `0.9999` |
| `BiBAE_Positron_64B_orig_g250` | `64 B` | `0.9724` | `0.999993 [1.0000, 1.0000]` | `1.0000` | `0.000029` | `0/800` / `5/800` | **`0.9887`** |
| **`PCA_pv_std_64B_k32`** | `64 B` | `0.9729` | **`0.8080 [0.7887, 0.8235]`** | `0.9935` | `0.021916` | `11/800` / `14/800` | `0.9999` |
| **`PCA_pv_std_32B_k16_eqrank`** | `32 B` | `0.9491` | `0.5517 [0.5178, 0.5813]` | `0.9911` | `0.027778` | `25/800` / — | `0.9999` |
| **`SAE_topk_128B_k32_eqrank`** | `128 B` | `0.9731` | `0.7652 [0.7401, 0.7864]` | `0.9937` | `0.020692` | `11/800` / — | `0.9984` |
| **`BiBAE_Positron_64B_gram0_noVJP`** | `64 B` | `0.9729` | **`0.8082 [0.7888, 0.8237]`** | `0.9935` | `0.021937` | `11/800` / `14/800` | `0.9999` |
| **`Oracle_2B_scalar_margin`** | **`2 B`** | — | **`0.999992`** | `1.0000` | **`0.000028`** | **`0/800`** / — | — |
| **`Hybrid_VJP1_PCA31_64B`** | `64 B` | `0.9720` | **`0.999919 [0.9999, 0.9999]`** | `1.0000` | `0.000032` | `0/800` / `5/800` | **`0.9999`** |
| `BiBAE_Positron_64B_ridgeA_g250` | `64 B` | `0.9725` | `0.9786 [0.9759, 0.9808]` | `0.9987` | `0.009606` | `7/800` / `12/800` | `0.9910` |
| `Hybrid_wA1_PCA31_64B` | `64 B` | `0.9720` | `0.9601 [0.9547, 0.9644]` | `0.9976` | `0.013121` | `7/800` / `10/800` | `0.9999` |
| `Ridge_1D_2B_wA` (reprojected on `w_diff`) | `2 B` | `0.0042` | `0.8893 [0.8836, 0.8945]` | `0.7830` | `0.102602` | `120/800` / — | `-0.0006` |

Key paired `nb43` bootstrap diffs: `BiBAE - SAE_k16 = +0.3004 [+0.2757, +0.3303]`; `BiBAE - PCA_pv_std = +0.1920 [+0.1765, +0.2113]`; `BiBAE - Hybrid_VJP1_PCA31 = +0.000075 [+0.000065, +0.000086]`; `BiBAE_gram0 - BAE_fwd = +0.1776 [+0.1637, +0.1919]`; `SAE_k32_128B - PCA_pv_std_64B = -0.0428 [-0.0585, -0.0288]`; `BiBAE_ridgeA - Hybrid_wA1` (vs stored `dm`) = `+0.0183 [+0.0153, +0.0216]`. Note: `true_swaps` on `nb43 confirm` are `[0, 0, 49, 51, 0, 261]`; visits `v0, v1, v4` have zero true flips, so `audit_real_codec_causal_fidelity.py:724` silently returns `1.0`. On `v5`, `PCA_global/PCA_pv_std/SAE/BAE` recover `255–257/261` (`97.7%–98.5%`) vs `261/261`.

### 3.3 BPD `#457` `Inkling-2-Mini` Confirm (`N=48` roots, `192` plays, `96` CF pairs, `2304d`)

| Method (train-half-A `w_A` where noted; eval readout `w_B` unless noted) | Wire | `R^2_std` | `all6 F_causal` vs `w_B` `[95% CI]` | `all6 F_causal` vs `dm_live` `[95% CI]` | `v5` flips (`w_B` / `stored`) |
|---|---:|---:|---:|---:|---:|
| `PCA_global_64B_orig` | `64 B` | `0.8170` | `0.4950 [0.4161, 0.5545]` | `0.3991 [0.3091, 0.4622]` | `35/192` / `37/192` |
| `SAE_topk_64B_orig_k16` | `64 B` | `0.8493` | `0.5955 [0.5247, 0.6443]` | `0.4691 [0.3885, 0.5210]` | `29/192` / `31/192` |
| `SAE_topk_128B_k32_eqrank` | `128 B` | `0.8881` | `0.7639 [0.7147, 0.7996]` | `0.6052 [0.5364, 0.6510]` | `17/192` / `21/192` |
| `BAE_fwd_64B_orig` | `64 B` | `0.8947` | `0.7572 [0.7063, 0.7964]` | `0.6184 [0.5586, 0.6565]` | `14/192` / `18/192` |
| `PCA_pv_std_64B_k32` | `64 B` | `0.9234` | `0.8520 [0.8128, 0.8803]` | `0.6837 [0.6308, 0.7212]` | `6/192` / `10/192` |
| `BiBAE_Positron_64B_gram0_noVJP` | `64 B` | `0.9234` | `0.8520 [0.8128, 0.8803]` | `0.6837 [0.6308, 0.7211]` | — |
| `BiBAE_Positron_64B_halfA_g250` | `64 B` | `0.9230` | `0.8903 [0.8606, 0.9103]` | **`0.7820 [0.7430, 0.8071]`** | `5/192` / `9/192` |
| `BiBAE_Positron_64B_full_g250` *(64 train roots)* | `64 B` | `0.9229` | `0.9434 [0.9298, 0.9528]` | `0.8331 [0.8003, 0.8545]` | `3/192` / `7/192` |
| `Hybrid_wA1_PCA31_64B` | `64 B` | `0.9225` | `0.8831 [0.8530, 0.9043]` | `0.7345 [0.6892, 0.7650]` | `3/192` / `9/192` |
| `Ridge_1D_2B_halfA` *(reprojected via `w_B`)* | `2 B` | `0.0092` | `0.6349 [0.6043, 0.6605]` | `0.5849 [0.5595, 0.6059]` | `14/192` / `16/192` |
| **`raw_wA_direct` (`2 B` uncompressed `w_A^T h_v`)** | `2 B` | — | — | **`0.7928`** *(pv: `.703,.794,.683,.756,.837,.983`)* | — |
| **`raw_wB_direct` (ceiling floor)** | `2 B` | — | — | **`0.8125`** | `—` / **`6/192`** |
| `PCA_pv_std_64B -> Ridge_A(z)` / `Ridge_B(z)` | `64 B` | `0.9234` | — | `0.6185` / `0.6513` | — |
| `Hybrid_wA1_PCA31_64B -> Ridge_B(z)` | `64 B` | `0.9225` | — | **`0.7672`** | — |

Paired `inky` vs `dm_live` bootstrap diffs: `BiBAE_halfA - BAE_fwd = +0.1636 [+0.1347, +0.2005]`; `BiBAE_halfA - PCA_pv_std = +0.0983 [+0.0797, +0.1206]`; `BiBAE_halfA - SAE_k16 = +0.3128 [+0.2659, +0.3718]`; `BiBAE_halfA - Hybrid_wA1_PCA31 = +0.0475 [+0.0353, +0.0613]`; `SAE_k32_128B - PCA_pv_std_64B = -0.0785 [-0.1195, -0.0376]`. `true_swaps_stored` on `inky` are `[0, 0, 1, 1, 3, 53]` out of `96`. `cos(w_A, w_B) = [0.4962, 0.4729, 0.4144, 0.4394, 0.5112, 0.5981]`.

---

## 4. Circularity, Leakage, Root Overlap, Replay vs Native-Model Replication & Observer H2H

- **Root overlap & label leakage:**
  - `nb43` `.npz` files use 0-based `root_idx` per split (`train 0..499`, `dev 0..99`, `confirm 0..199`); extraction receipts confirm pairwise-disjoint seed bands (`1201001..1201500`, `1201501..1201600`, `1201601..1201800`) and exact `v5` hidden-state overlaps are `0/0/0`.
  - `inky_ndif` `.npz` files use 0-based `root_idx` (`0..63`, `0..31`, `0..47`); exact `v5` hidden-state overlaps are `0/0/0`, **but** seed ranges are absent from `inky_ndif_extraction_receipt_full.json` and the `.npz` arrays (cannot verify seed-level disjointness from local inputs).
  - `PR #464` (`strandB3`): `nb43_dev_sample_shard` has `14` unique `independent_unit`s (4 plays each = `56` trajectories, `336` records); `inky_dev_sample_shard` has `12` unique `independent_unit`s (`48` trajectories, `288` records). K-fold splits group by `independent_unit` (no root leak across folds), but `COMPARE.md` labels denominators as `56`/`48` trajectories without highlighting `N=14`/`N=12` independent roots.
- **Replay vs independently held-out native-model replication:**
  - `export_real_activations_to_hive.py:780` runs strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`) and computes offline `h_self + dh_hat` readout replay (`lm_head` logit-lens for `nb43`, ridge `w_r` for `inky`) while **hardcoding `"measured_live": True`** on all `22,656` exported records.
  - `PR #462`'s `672` `CAUSAL_MEASURED_TRAJECTORY` records comprise `48` synthetic `beholder01` demo fixtures (seeds `2100001..2130999`) + `336` `nb43_dev` + `288` `inky_dev` offline replays — **`0/672` are live in-model transformer layer-splice interventions**.
- **Observer H2H (`PR #457` `real_observer_head_to_head.json`):**
  - On `nb43 holdout` (`N=200` roots), `CTRL_cheap_pca_ridge` (`0.11 ms/root`, `8,584` params) beats `Beholder_P2R6x2C2_looped` (`25.75 ms`, `348,114` params) on `Acc` (`0.7600 vs 0.7500`), `IntFid` (`0.9225 vs 0.8806`), `dmR2` (`0.9679 vs 0.9134`), `M_SNR` (`+0.8263 vs +0.6925`). `CTRL_sae_static` (`0.74 ms`) hits `Acc 0.7871`, `IntFid 0.9035`, `M_SNR +0.7498`.
  - On `inky` native `holdout` (`N=48` roots), `PR #457` `VERDICT.md` Table 4.2 omits `CTRL_cheap_pca_ridge` (`Acc 0.7812`, `IntFid 0.8663`, `dmR2 0.8565`, `M_SNR +0.6292`), `CTRL_sae_static` (`Acc 0.7847`, `IntFid 0.8281`, `M_SNR +0.4898`), and `CTRL_cheap_spectral_with_margins` (`Acc 0.8542`, `IntFid 0.8849`) — all beating native `Beholder` (`Acc 0.7569`, `IntFid 0.7585`, `M_SNR +0.3343`).
  - On `NB43 -> INKY` transfer (`holdout N=48`), `VERDICT.md` Table 4.2 omits `Transfer_NonLoopedParam_pass_calibrated`, which beats looped `Transfer_Beholder_pass_calibrated` on `Acc` (`0.7951 vs 0.7882`), `RvW` (`0.9702 vs 0.9671`), `IntFid` (`0.8194 vs 0.8032`), and `dmR2` (`0.7716 vs 0.7583`).

---

## 5. Contradictory Evidence in `#474` and `#480` (Plus `#461`/`#467`)

- **BPD `#474` (`beholder_gln_sidecar4b_03`, `68 B`, `ab7bfead`/`49b6bfd1` lineage):**
  1. Test 5b (zero-decoder-matmul oblique `BiBAE_Positron` `68 B` causal TV distortion): **fails on `2/4` splits** (`inky_ndif` `dev rho = -0.0136`, `-0.3598 pH=0.003 LOSS` vs `#461` ambient; `confirm rho = +0.0935`, `TREND_NEG`), showing scalar oblique norms do not generalize across architectures.
  2. Test 1 (zero-label `nb43 -> inky` tabular transfer): `#467` `64 B` wire-only `GLN_PRUNED_24` collapses (`0.4824/0.4889` vs `#461` ambient `0.7054/0.7527`); `68 B` `GLN_SIDECAR_30` only recovers half (`0.5332/0.5625`, `-0.1722/-0.1440 pH<=0.020 LOSS` vs `#461`).
  3. Test 5a (neural `Beholder` fusion): `#467` frozen `GLN24` gate drops `NB43->INKY` transfer `Acc` by `-6.8 pp` (`0.7240 vs 0.7917`); fitting `SIDECAR_6`/`GLN_SIDECAR_30` from scratch on `inky` (`N=52`) **hurts** `Acc` by `-3.3 to -4.2 pp` (`pH<=0.024 LOSS`).
  4. Test 2 & 3: Fused `nb43 termfail` loses to `#461` `154d` (`0.9502 vs 0.9623`, `-0.0120 pH=0.004 LOSS`). In-sample `p/n` PCA residual shrinkage hurts `Dory` (`N=12`, `pivot unseen -0.1494 pH=0.048 LOSS`, `1-Brier -0.245`) and collapses naive `G1` `tau_95` ID retention (`95.8% -> 43.1%`).
  5. `EvalMath` preflight (`bc45006d...`): `8/8 BLOCKED`, `0/8 READY_FOR_REVIEW`.
- **BPD `#480` (`nanbeholder_qual_01`, `10.5M` CentiBeige visits, `test N=244` causal pairs):**
  1. Does **not** test or replicate the `64 B` `BiBAE` vs `SAE` causal-fidelity dissociation (runs `68 B` wire directly for SSL + contraction gating).
  2. **`Beholder-50M` loses to `Small-3M`** (both SSL-pretrained on `10.5M` visits): within-env `r(Δmargin) +0.298 vs +0.324` (`50M > Small: False`), `r(ΔH) +0.447 vs +0.558`.
  3. Selective gating barely clears 6-param `FLOOR_EnvID_6bit` (`39.34%`): `Small-3M` `39.62%` (`+0.67` examples on `N=244`), `Beholder-50M` `39.55%` (`+0.50` examples); on **5/6** environments `50M_sel_dm == Ridge_Pass0 == FLOOR_EnvID_6bit` (only `annotation` shifts: `0.5513 vs 0.5385` on `n=39`).

---

## 6. Additional Negative Findings & Claims Unverifiable from Available Inputs

- **Stale prose vs committed JSON (`#456` / `#462`):** `#456` `data_economics_and_codec_audit.json` records `BiBAE_Positron@64B` `encode_patches_per_sec = 603,177.9` (`0.0461` CPU core-h / 100M), whereas `#456` `ROADMAP.md`/`VERDICT.md`/`MILESTONE1_GRANT_BRIEF.md` and `#462` `REPORT.md`/`SCALING.md` cite `137,880 patches/s` (`0.05` CPU core-h — arithmetic mismatch: `100e6/137880/3600 = 0.2015 h`). `#462` `SCALING.md` line 25 also misstates raw 256-dim BF16 patches as `256 B` (actual: `512 B`).
- **Orthogonal rewrite penalty:** On `nb43`, `BiBAE_Positron` (`g=250`) scores `alt_Fc = 0.9887` on the rewrite PC orthogonal to `w_diff`, slightly below `PCA_pv_std` / `BAE_fwd` / `Hybrid_VJP1_PCA31` (`0.9999`).
- **Cannot be verified from available inputs:**
  1. True **live multi-layer causal fidelity** (splicing `64 B` decoded states back into `Nanbeige4.3-3B` or `Inkling-2-Mini` and running downstream transformer layers) — no live-splice receipts exist in `#456`, `#457`, `#462`, `#464`, `#474`, or `#480`.
  2. Seed-level disjointness of `inky_ndif` `train`/`dev`/`confirm` (seed arrays absent from `.npz` and receipt; only exact `v5` hidden-state uniqueness `0/0/0` is verified).
  3. `BAE-CORPUS-01` `E:`-drive arms (`stock_qwen08b`, `30m_q1_ord`, `30m_q2_ord`, `basil_1b` `3.76M` patches) — not present locally in this audit environment.
  4. Any claim on `PROTECTED_SEALED_RESERVES_13` (`0` reads performed; strictly untouched).

---

## 7. Reproducibility Commands

```bash
# 1. Verify pinned commits and blob SHA-1s in MoralityLabAI/BPD
git fetch origin +refs/pull/456/head:refs/audit/pr456 +refs/pull/457/head:refs/audit/pr457 \
  +refs/pull/462/head:refs/audit/pr462 +refs/pull/464/head:refs/audit/pr464 \
  +refs/pull/474/head:refs/audit/pr474 +refs/pull/480/head:refs/audit/pr480
git rev-parse 4da8067dc8d968f9e0e4c0557ce6dbc5981d282c:mechinterp/bpd/experiments/beholder01/data_economics_and_codec_audit.py
git rev-parse 1df4595bc3c46671ec05e2db5316c45136761ab5:mechinterp/bpd/experiments/beholder_hive_02/audit_real_codec_causal_fidelity.py

# 2. Download published CENTIPEDE caches from HF AlephFunk/centipede-blc-bae-01-nanbeige43-inky
#    and verify the 7 SHA-256 hashes listed in PR #457 real_codec_causal_fidelity.json

# 3. Run CPU-only independent audit & recomputation (writes audit_results.json)
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -u research/bpd_bluedot_replication_01/reproduce_audit.py \
  --bpd-repo <BPD_CHECKOUT> --centipede-dir <CENTIPEDE_CACHE_DIR> \
  --out research/bpd_bluedot_replication_01/audit_results.json
```
