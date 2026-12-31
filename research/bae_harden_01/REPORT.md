# BAE-HARDEN-01 — Independent Qualification of Recurrent Causal Observability

**Verdict: `CONDITIONAL`**

- **Preregistration lock:** `PREREGISTRATION.json` (`self_sha256=b344918f637251f4`)
- **Fresh cohort manifest:** `receipts/fresh_cohort_manifest.json` (`seed_band=[998001, 998136]`, `sha256=32bd0e617fd762b7`)
- **Frozen observers manifest:** `receipts/frozen_observers_manifest.json` (`bundle_sha256=8299e7d262e2186d`, `eval_or_cal_data_touched=False`)
- **Custody & compute invariants:** Read-only frozen weights (`weights_sha256_before == weights_sha256_after`); `eval_backward_performed=False`; `test_time_backward_used=False`; `identity_splice_max_tv=0.0`; zero sealed historic cohorts touched; peak local VRAM `1780.3 MiB` under VRAMorama (`--vram 3500M`, zero interruption to `basil-bpd-repl-02`); zero paid compute.

## Executive Summary

We independently audited all five pinned BAE/BPD commits (`#448` Basil, `#449` Looped Qwen, `#450` Inkling-2-Mini, `#451` Nanbeige4.2, and `#481` Confound Audit), built information-matched adversarial baselines and shams (including `2 B` direct margin, `256 B` margin+PCA, hardened full-rank and iso-parameter VJP-SAEs, sample-permuted shuffled-visit shams, and label-permutation shams), froze all observers strictly on training data before running fresh live 44-visit frozen BF16 transformer forward splices on nested-loop `Qwen3.5-0.8B` (`30m_q2_ord`, via VRAMorama after external NDIF remained `503` for >55 min and operator authorized local GPU pivot) across root-disjoint seen rules, unseen rule mechanics, label-preserving paraphrases, and off-target decoys, measured Basil-1B's previously missing true centered dynamic kurtosis (`kurt_ctrD`), and tested prespecified geometry selectors across all four architectures with zero retrospective threshold tuning.

**Headline synthesis:** The **recurrent causal transition claim for `LoopedBiBAE` is REFUTED** (`100%` final-exit `v3` swap energy on live `30m_q2_ord` / `99.71%` Pass-2 energy on `#450` Inkling; `0.000` live recovery on early/middle recurrent visits `v0/v1/v2`; beaten by `2 B` `direct_margin_2B`, `256 B` `margin_plus_pca_256B`, and iso-parameter `vjp_sae_isoparam_shared_256B`; fails cross-architecture transfer to Nanbeige). The overall verdict is **`CONDITIONAL`** strictly because (i) no test-time oracle leakage exists in the core `#448/#450/#451` live splice runs, and (ii) linear Gramian `dense_bae_256B` retains a verified bounded-distortion edge over `pca_traj_256B` on live `30m_q2_ord` `v2` 24-visit continuations (`eval_seen TV 0.00502 vs 0.00768`, `Holm p=0.0092`; `eval_unseen 0.00747 vs 0.01038`) with `100%` split-conformal coverage, while `pca_per_visit` dominates `v3` Coda TV (`0.00972/0.02731` vs SAE `0.02581/0.06131`) and heavy-tailed `Basil-1B` (`kurt_ctrD = 24.2–77.5`) belongs to `SAE`.

| Preregistered Criterion | Outcome | Measured Evidence |
|---|---|---|
| R1: Core live oracle leakage (`#448/#450/#451`) | `PASS (0 overlap)` | `train_eval_prompt_hash_overlap=0`, zero test-time backward; `#456/#457` already retired in `#481` |
| R2a: `LoopedBiBAE (k=8)` vs strongest matched baseline (`C2` norm err) | `FAILS` | Seen `v2`: `0.3750` vs best matched `0.1250`; Unseen `v2`: `0.4609` vs `0.2578` (also loses at `v3`!) |
| R2b: Multi-pass transitions vs final-exit readout (`C5`) | `FINAL-EXIT READOUT DOMINATED` | `LoopedBiBAE` final-exit `v3` swap energy = `100.00%`; `v0/v1/v2` live margin rec = `0.0000` (vs full-state `v2` `0.3750`) |
| R2c: Gramian `Dense BAE` vs unsupervised `PCA_traj` (`C1` live `v2` TV) | `BEATS PCA` | Seen `v2` TV: Dense `0.00502` vs PCA `0.00768` (`Holm p=0.0092`); Unseen: `0.00747` vs `0.01038` |
| R2d: Frozen geometry selector transfer to Nanbeige (`Part D`) | `FAILS` | `predict_observer_regime` succeeds on `R=2 cal_quad_144` only by `0.034` margin (`1.7658 < 1.80`) and predicts `LoopedBiBAE` on `R=2 cal_orig_36` & `R=4`, where it fails (`TV_p0=0.2098/0.2438`); Astra `C>=0.55` also fails Basil-1B |
| C3/C4: False causal attribution (`LoopedBiBAE` spurious flips <= 12.5%) | `PASS` | Paraphrase seen `0.000`, unseen `0.000`, decoy `0.000` (vacuous at `v2` where `dH=0`) |

## Part A — Independent CPU Reconstruction & Forensic Audit (`#448`–`#481`)

Exact bit-level reproduction (`max_diff=0.0`) of `#450` (`af1bc525`) confirmed the published Inkling Stage 3B `LoopedBidirBAE` vs `SAE_topk_vjp_head` verdict-flip gap (`75.0%` vs `46.7%`, diff `+28.3 pp`, 95% CI `[+11.7, +45.0]`, Wilcoxon `p=0.004048`, Holm `p=0.004262`). All `#450` Stage 1, 2, 3B, and 3C results were **real live NDIF 26B transformer forward splices** with **zero test-to-train prompt overlap** (`0/60`) and **zero test-time backward**. However, independent CPU weight replay of `stage3_trained_bibae_positron.pt` (`599,538` params) and forensic inspection across all five pinned commits exposed major methodological confounds:

1. **Pass-2 concentration in `#450` `LoopedBidirBAE`:** Replaying the saved `LoopedBidirBAE` weights on `eval` (`Fc=0.9214`, `R²(H)=0.42311`) revealed that **`99.71%`** of its `k=8` swap energy sat strictly on **Pass 2** (`pass_energy_fracs=[0.0, 0.0029, 0.9971]`: `0.00%` Pass 0, `0.29%` Pass 1) — directly feeding Coda `layers[18..23]` rather than tracking multi-pass recurrent transitions.
2. **Low-rank readout structure (`erank=3.911`):** A **2-byte** train-fitted linear margin scalar (`direct_margin_2B`) predicted held-out `#450` eval margins with **`R²=0.9678`** and **`100.0%`** (`60/60`) sign accuracy.
3. **Severe capacity/architecture asymmetry in `#450` Stage 3:** `LoopedBidirBAE` had `126` active dense dims (`599.5K` params, full-rank `dec_lam`), whereas `SAE_topk_vjp_head` had only `64` active sparse entries (half!), an undercomplete `M=1024 < D_PASS=4608` dictionary (`28.87M` params = `48.2x` more parameters trained on `N=144` for 450 steps), and a rank-32 bottlenecked VJP head.
4. **Actual forward splices vs offline readout replay:**
   - **Basil `#448` (`da63520f`):** Real live forward splices; `core_sae_per_visit` beat `core_bae` and `core_pca_traj` at `256/512 B` (`Holm p<1e-6`). Archived geometry stored raw kurtosis (`740.9..782.1`), not centered kurtosis.
   - **Qwen `#449` (`a43a6731`):** `WP1` sequential last-token replacement across `[v0, v1, v2, v3]` in a causal decoder overwrote `v0..v2` at `v3`; `WP3` live swaps compared VJP-supervised `POSITRON`/`Looped-BiBAE` against strictly **unsupervised** SAEs; Dense beat Hybrid in `4/6` cells (not `6/6`).
   - **Nanbeige `#451` (`28701db7`):** `sim_2exit` (`C_0`) is bit-identical (`0.00e+00`) to offline `lm_head(p1_L21_norm)` readout replay (`90.6%` spurious decoy flips), whereas `p0_cont` is a real 22-layer Pass-1 splice (ceiling `3.68%` due to `loop_share_kv=False`).
   - **Confound audit `#481` (`3f5fc812`):** Correctly retired `#456` (synthetic), `#457` `nb43` (offline logit-lens replay with oracle `lm_head` vector), `#457` `inky` (replay-only conditional beaten by 2 B `w_A^T h_v`), and `#474/#480`.

## Part B — Adversarial Baselines & Shams on Cached `#450` Inkling Activations (CPU)

| Observer | Wire B | Active `k` | Params | `R²(H)` | `R²(H_readout)` | `R²(H_perp)` | Tangent `Fc` | LinRec `full` | LinRec `k=8` | `k=8` Pass Energy `[P0, P1, P2]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `direct_margin_2B` | 2 | 1 | 27,648 | 0.027 | 0.545 | 0.026 | 0.000 | 1.083 | 1.083 | `[0.0094, 0.0209, 0.9697]` |
| `direct_adjoint_2B` | 2 | 1 | 27,648 | 0.067 | 0.726 | 0.066 | 0.000 | 0.901 | 0.901 | `[0.0343, 0.0639, 0.9018]` |
| `margin_plus_pca_256B` | 256 | 128 | 5,322,240 | 0.856 | 0.979 | 0.856 | 0.971 | 1.020 | 1.043 | `[0.0219, 0.0558, 0.9223]` |
| `pca_traj_256B` | 256 | 128 | 1,769,472 | 0.856 | 0.979 | 0.856 | 0.000 | 1.020 | 0.977 | `[0.0318, 0.0668, 0.9013]` |
| `pca_per_visit_256B` | 256 | 128 | 589,824 | 0.855 | 0.976 | 0.855 | 0.000 | 1.041 | 1.034 | `[0.0023, 0.0333, 0.9644]` |
| `dense_bae_256B` | 256 | 128 | 3,538,944 | 0.852 | 0.999 | 0.852 | 0.000 | 0.999 | 0.985 | `[0.0336, 0.0699, 0.8966]` |
| `per_visit_sae_256B` | 256 | 64 | 14,171,136 | 0.776 | 0.895 | 0.776 | 0.000 | 0.859 | 0.432 | `[0.0, 0.0243, 0.9757]` |
| `vjp_sae_fullrank_256B` | 256 | 64 | 21,249,024 | 0.687 | 0.895 | 0.687 | 0.000 | 0.881 | 0.576 | `[0.0, 0.005, 0.995]` |
| `vjp_sae_isoparam_shared_256B` | 256 | 64 | 599,083 | 0.709 | 0.915 | 0.708 | 0.928 | 1.069 | 0.863 | `[0.0, 0.0203, 0.9797]` |
| `vjp_sae_fullrank_eqactive126_504B` | 504 | 126 | 21,249,024 | 0.787 | 0.943 | 0.787 | 0.855 | 0.999 | 0.508 | `[0.0, 0.0054, 0.9946]` |
| `looped_bibae_252B` | 252 | 126 | 599,538 | 0.426 | 0.818 | 0.425 | 0.850 | 0.978 | 0.875 | `[0.0, 0.0596, 0.9404]` |
| `looped_bibae_nolt_252B` | 252 | 126 | 599,538 | 0.436 | 0.830 | 0.435 | 0.761 | 1.083 | 0.814 | `[0.0, 0.023, 0.977]` |
| `looped_bibae_unsup_252B` | 252 | 126 | 406,002 | 0.475 | 0.790 | 0.474 | 0.000 | 1.082 | 0.637 | `[0.0, 0.0067, 0.9933]` |
| `looped_bibae_eqactive63_126B` | 126 | 63 | 298,545 | 0.285 | 0.762 | 0.284 | 0.662 | 1.006 | 0.991 | `[0.0, 0.0587, 0.9413]` |
| `sham_shuffled_visit_pca_256B` | 256 | 128 | 1,769,472 | 0.804 | 0.967 | 0.803 | 0.000 | 1.024 | 0.909 | `[0.0261, 0.0585, 0.9154]` |
| `sham_shuffled_visit_bibae_252B` | 252 | 126 | 599,538 | 0.217 | 0.672 | 0.215 | 0.664 | 1.273 | 0.867 | `[0.0, 0.005, 0.995]` |
| `sham_label_perm_direct_margin_2B` | 2 | 1 | 27,648 | -0.045 | 0.007 | -0.045 | 0.000 | 0.017 | 0.017 | `[0.0542, 0.0999, 0.8459]` |
| `sham_label_perm_margin_pca_256B` | 256 | 128 | 5,322,240 | 0.856 | 0.978 | 0.856 | 0.000 | 1.020 | 0.962 | `[0.0291, 0.0568, 0.9141]` |
| `sham_label_perm_bibae_252B` | 252 | 126 | 599,538 | 0.379 | 0.751 | 0.378 | 0.000 | 1.046 | 0.761 | `[0.0, 0.0162, 0.9838]` |

## Part C — Fresh Root-Disjoint Live Qualification (`30m_q2_ord (Qwen3.5-0.8B nested P4 ((A4)^2 B4 M4)^2 C8)`)

> **Execution backend note:** api.ndif.us returned 503 compute backend reconnecting for >55 min; operator authorized local GPU pivot. Executed strictly read-only on local frozen BF16 `30m_q2_ord (Qwen3.5-0.8B nested P4 ((A4)^2 B4 M4)^2 C8)` via VRAMorama (`weights_sha256_before == weights_sha256_after`, peak VRAM `1780.3 MiB`, zero interruption to `basil-bpd-repl-02`). Primary live splices inject at **`v2 (visit 19 -> 24 live remaining visits incl. 2nd nested outer loop + Coda; zero last-token overwrite!)`** (eliminating `#449`'s last-token overwrite confound), with secondary readout-adjacent check at `v3 (visit 35 -> 8 live Coda visits)`.

### C0. Fresh Cohort Clean Competence & Zero-Leakage Custody

| Split | Roots | Plays | Clean Accuracy | Mean `|margin|` | Eval Backward |
|---|---:|---:|---:|---:|---|
| `train_seen` | 72 | 144 | 95.1% | 2.555 | YES (train only) |
| `cal_split` | 16 | 32 | 90.6% | 2.691 | **NO (ZERO)** |
| `eval_seen` | 16 | 48 | 77.1% | 3.223 | **NO (ZERO)** |
| `eval_unseen` | 16 | 48 | 77.1% | 4.457 | **NO (ZERO)** |
| `eval_decoys` | 16 | 16 | 100.0% | 8.727 | **NO (ZERO)** |

### C1. Live Reconstruction Splices (`v2` 24-Visit Recurrent Continuation + `v3` Coda Exit), Non-Target Distortion & Split-Conformal Coverage (`alpha = 0.10`)

| Observer | Wire B | Seen `v2` TV (`v3` TV) | Seen Non-Target TV | Seen Cov (`root`, 95% CI) | Unseen `v2` TV (`v3` TV) | Unseen Non-Target TV | Unseen Cov (`root`, 95% CI) |
|---|---:|---|---:|---|---|---:|---|
| `direct_margin_2B` | 2 | 0.00713 (`0.04385`) | 0.00093 | 100.0% `[0.79, 1.00]` | 0.00814 (`0.06396`) | 0.00112 | 100.0% `[0.79, 1.00]` |
| `margin_plus_pca_256B` | 256 | 0.00594 (`0.01459`) | 0.00101 | 100.0% `[0.79, 1.00]` | 0.00915 (`0.05352`) | 0.00110 | 100.0% `[0.79, 1.00]` |
| `pca_traj_256B` | 256 | 0.00768 (`0.01387`) | 0.00098 | 100.0% `[0.79, 1.00]` | 0.01038 (`0.05423`) | 0.00115 | 100.0% `[0.79, 1.00]` |
| `pca_per_visit_256B` | 256 | 0.00512 (`0.00972`) | 0.00088 | 100.0% `[0.79, 1.00]` | 0.00987 (`0.02731`) | 0.00111 | 100.0% `[0.79, 1.00]` |
| `dense_bae_256B` | 256 | 0.00502 (`0.01541`) | 0.00084 | 100.0% `[0.79, 1.00]` | 0.00747 (`0.03855`) | 0.00115 | 100.0% `[0.79, 1.00]` |
| `per_visit_sae_256B` | 256 | 0.00562 (`0.02581`) | 0.00094 | 100.0% `[0.79, 1.00]` | 0.00738 (`0.06131`) | 0.00116 | 100.0% `[0.79, 1.00]` |
| `vjp_sae_fullrank_256B` | 256 | 0.00513 (`0.01538`) | 0.00088 | 100.0% `[0.79, 1.00]` | 0.00826 (`0.07079`) | 0.00115 | 100.0% `[0.79, 1.00]` |
| `vjp_sae_isoparam_shared_256B` | 256 | 0.00554 (`0.01994`) | 0.00089 | 100.0% `[0.79, 1.00]` | 0.00732 (`0.05396`) | 0.00097 | 100.0% `[0.79, 1.00]` |
| `looped_bibae_252B` | 256 | 0.00771 (`0.03905`) | 0.00129 | 100.0% `[0.79, 1.00]` | 0.01170 (`0.12524`) | 0.00149 | 100.0% `[0.79, 1.00]` |
| `looped_bibae_unsup_252B` | 256 | 0.00740 (`0.04000`) | 0.00100 | 100.0% `[0.79, 1.00]` | 0.01254 (`0.12419`) | 0.00156 | 100.0% `[0.79, 1.00]` |
| `per_visit_sae_512B` | 512 | 0.00686 (`0.03672`) | 0.00096 | 100.0% `[0.79, 1.00]` | 0.00881 (`0.06006`) | 0.00107 | 100.0% `[0.79, 1.00]` |
| `pca_per_visit_512B` | 512 | 0.00495 (`0.00864`) | 0.00091 | 100.0% `[0.79, 1.00]` | 0.00919 (`0.01762`) | 0.00113 | 100.0% `[0.79, 1.00]` |
| `pca_traj_512B` | 286 | 0.00629 (`0.01559`) | 0.00099 | 100.0% `[0.79, 1.00]` | 0.00912 (`0.05182`) | 0.00107 | 100.0% `[0.79, 1.00]` |
| `dense_bae_512B` | 286 | 0.00611 (`0.01274`) | 0.00092 | 100.0% `[0.79, 1.00]` | 0.00647 (`0.03769`) | 0.00100 | 100.0% `[0.79, 1.00]` |
| `margin_plus_pca_512B` | 286 | 0.00590 (`0.01547`) | 0.00098 | 100.0% `[0.79, 1.00]` | 0.00797 (`0.05279`) | 0.00117 | 100.0% `[0.79, 1.00]` |

Key paired root C1 contrasts (`Holm-Bonferroni`, 16 roots each):
- `eval_seen` / `pca_traj_256B_vs_per_visit_sae_256B`: `diff=+0.00206` (95% CI `[+0.00040, +0.00391]`, `Wilcoxon p=0.19281`, `Holm p=0.477174`)
- `eval_seen` / `dense_bae_256B_vs_pca_traj_256B`: `diff=-0.00266` (95% CI `[-0.00429, -0.00124]`, `Wilcoxon p=0.001312`, `Holm p=0.009184`)
- `eval_seen` / `looped_bibae_252B_vs_pca_traj_256B`: `diff=+0.00003` (95% CI `[-0.00232, +0.00253]`, `Wilcoxon p=0.93988`, `Holm p=0.93988`)
- `eval_unseen` / `pca_traj_256B_vs_per_visit_sae_256B`: `diff=+0.00300` (95% CI `[+0.00057, +0.00560]`, `Wilcoxon p=0.104584`, `Holm p=0.443484`)
- `eval_unseen` / `dense_bae_256B_vs_pca_traj_256B`: `diff=-0.00290` (95% CI `[-0.00558, -0.00063]`, `Wilcoxon p=0.074383`, `Holm p=0.443484`)
- `eval_unseen` / `looped_bibae_252B_vs_pca_traj_256B`: `diff=+0.00132` (95% CI `[-0.00193, +0.00447]`, `Wilcoxon p=0.32251`, `Holm p=0.96753`)

### C2 + C3 + C4. Live Polarity Flips (Seen & Unseen), Paraphrase Rejection & Decoy False Attribution

| Arm | Wire B | `v2` Rec Seen Err | `v2` Rec Unseen Err | `v3` Coda Seen Flip | `v3` Coda Unseen Flip | `v3` Seen Err | `v3` Unseen Err | `v2` Non-Target TV (U) | C3 Para Spurious Flip (S/U) | C4 Decoy Spurious Flip | Swap Energy `[v0, v1, v2, v3]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| `dense_bae_256B__k8` | 256 | 0.125 | 0.341 | 81.2% | 46.9% | 0.012 | 0.109 | 0.0008 | 0.0% / 6.2% | 0.0% | `[0.0005, 0.0036, 0.1227, 0.8732]` |
| `direct_adjoint_2B__full` | 2 | 0.195 | 0.487 | 81.2% | 46.9% | 0.081 | 0.169 | 0.0008 | 0.0% / 0.0% | 0.0% | `[0.0003, 0.0026, 0.1203, 0.8768]` |
| `direct_margin_2B__full` | 2 | 0.227 | 0.479 | 78.1% | 46.9% | 0.172 | 0.257 | 0.0009 | 0.0% / 0.0% | 0.0% | `[0.0003, 0.0025, 0.1225, 0.8747]` |
| `full_state_swap_ceiling` | 8192 | 0.000 | 0.000 | 81.2% | 46.9% | 0.000 | 0.000 | 0.0000 | 6.2% / 6.2% | 0.0% | `[0.0005, 0.0038, 0.1333, 0.8624]` |
| `looped_bibae_252B__full` | 256 | 0.203 | 0.523 | 81.2% | 46.9% | 0.084 | 0.667 | 0.0009 | 0.0% / 6.2% | 0.0% | `[0.0004, 0.0026, 0.1106, 0.8864]` |
| `looped_bibae_252B__k8` | 256 | 0.375 | 0.461 | 75.0% | 31.2% | 0.160 | 0.573 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `looped_bibae_nolt_252B__k8` | 256 | 0.375 | 0.461 | 68.8% | 28.1% | 0.196 | 0.559 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `looped_bibae_unsup_252B__k8` | 256 | 0.375 | 0.430 | 59.4% | 46.9% | 0.396 | 0.436 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `margin_plus_pca_256B__full` | 256 | 0.125 | 0.258 | 81.2% | 46.9% | 0.021 | 0.194 | 0.0007 | 0.0% / 0.0% | 0.0% | `[0.0005, 0.0037, 0.1315, 0.8643]` |
| `margin_plus_pca_256B__k8` | 256 | 0.164 | 0.362 | 81.2% | 46.9% | 0.043 | 0.227 | 0.0009 | 0.0% / 0.0% | 0.0% | `[0.0005, 0.0036, 0.1232, 0.8728]` |
| `pca_traj_256B__k8` | 256 | 0.164 | 0.273 | 81.2% | 46.9% | 0.060 | 0.286 | 0.0008 | 0.0% / 6.2% | 0.0% | `[0.0005, 0.0035, 0.1249, 0.8712]` |
| `per_visit_sae_256B__k8` | 256 | 0.375 | 0.362 | 40.6% | 15.6% | 0.484 | 0.589 | 0.0009 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `sham_label_perm_bibae_252B__k8` | 256 | 0.375 | 0.461 | 71.9% | 6.2% | 0.168 | 0.855 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `sham_label_perm_margin_pca_256B__k8` | 256 | 0.164 | 0.411 | 81.2% | 37.5% | 0.052 | 0.290 | 0.0009 | 0.0% / 0.0% | 0.0% | `[0.0005, 0.0037, 0.1229, 0.8729]` |
| `sham_shuffled_visit_bibae_252B__k8` | 256 | 0.375 | 0.461 | 65.6% | 15.6% | 0.258 | 0.545 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `vjp_sae_fullrank_256B__full` | 256 | 0.195 | 0.312 | 81.2% | 34.4% | 0.022 | 0.203 | 0.0009 | 0.0% / 6.2% | 0.0% | `[0.0006, 0.0037, 0.1359, 0.8598]` |
| `vjp_sae_fullrank_256B__k8` | 256 | 0.375 | 0.461 | 56.2% | 31.2% | 0.392 | 0.371 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `vjp_sae_fullrank_eqactive126_504B__k8` | 512 | 0.375 | 0.461 | 40.6% | 18.8% | 0.562 | 0.477 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |
| `vjp_sae_isoparam_shared_256B__k8` | 256 | 0.375 | 0.461 | 81.2% | 37.5% | 0.069 | 0.250 | 0.0010 | 0.0% / 0.0% | 0.0% | `[0.0, 0.0, 0.0, 1.0]` |

Key paired root C2 contrasts on `norm_live_intervention_error` (lower is better; `Holm-Bonferroni`, 16 roots — showing BOTH `v2` recurrent and `v3` Coda exit!):
- `C2_seen_flip` / `bibae_k8_vs_direct_margin_2B`: `diff=+0.1484` (`[+0.0625, +0.2344]`, `Holm p=0.08789`)
- `C2_seen_flip` / `bibae_k8_vs_margin_plus_pca_k8`: `diff=+0.2109` (`[+0.1172, +0.3125]`, `Holm p=0.029832`)
- `C2_seen_flip` / `bibae_k8_vs_margin_plus_pca_full`: `diff=+0.2500` (`[+0.1484, +0.3516]`, `Holm p=0.02676`)
- `C2_seen_flip` / `bibae_k8_vs_vjp_sae_fullrank_k8`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_seen_flip` / `bibae_k8_vs_vjp_sae_isoparam_k8`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_seen_flip` / `bibae_k8_vs_per_visit_sae_k8`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_seen_flip` / `bibae_k8_vs_sham_shuffled_visit`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_seen_flip` / `bibae_k8_vs_sham_label_perm`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_unseen_flip` / `bibae_k8_vs_direct_margin_2B`: `diff=-0.0182` (`[-0.1328, +0.0911]`, `Holm p=1.0`)
- `C2_unseen_flip` / `bibae_k8_vs_margin_plus_pca_k8`: `diff=+0.0990` (`[-0.0365, +0.2422]`, `Holm p=1.0`)
- `C2_unseen_flip` / `bibae_k8_vs_margin_plus_pca_full`: `diff=+0.2031` (`[+0.0625, +0.3438]`, `Holm p=0.22462`)
- `C2_unseen_flip` / `bibae_k8_vs_vjp_sae_fullrank_k8`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_unseen_flip` / `bibae_k8_vs_vjp_sae_isoparam_k8`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_unseen_flip` / `bibae_k8_vs_per_visit_sae_k8`: `diff=+0.0990` (`[+0.0130, +0.1875]`, `Holm p=0.545688`)
- `C2_unseen_flip` / `bibae_k8_vs_sham_shuffled_visit`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_unseen_flip` / `bibae_k8_vs_sham_label_perm`: `diff=+0.0000` (`[+0.0000, +0.0000]`, `Holm p=1.0`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_direct_margin_2B`: `diff=-0.0119` (`[-0.0473, +0.0224]`, `Holm p=1.0`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_margin_plus_pca_k8`: `diff=+0.1171` (`[+0.0917, +0.1425]`, `Holm p=0.000372`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_margin_plus_pca_full`: `diff=+0.1385` (`[+0.1097, +0.1660]`, `Holm p=0.000372`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_vjp_sae_fullrank_k8`: `diff=-0.2323` (`[-0.2662, -0.1967]`, `Holm p=0.000372`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_vjp_sae_isoparam_k8`: `diff=+0.0912` (`[+0.0595, +0.1259]`, `Holm p=0.000372`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_per_visit_sae_k8`: `diff=-0.3246` (`[-0.3492, -0.2968]`, `Holm p=0.000372`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_sham_shuffled_visit`: `diff=-0.0985` (`[-0.1687, -0.0221]`, `Holm p=0.099852`)
- `C2_seen_flip_v3_coda` / `bibae_k8_vs_sham_label_perm`: `diff=-0.0085` (`[-0.0728, +0.0526]`, `Holm p=1.0`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_direct_margin_2B`: `diff=+0.3157` (`[+0.2601, +0.3814]`, `Holm p=0.000372`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_margin_plus_pca_k8`: `diff=+0.3458` (`[+0.2776, +0.4242]`, `Holm p=0.000372`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_margin_plus_pca_full`: `diff=+0.3792` (`[+0.2913, +0.4795]`, `Holm p=0.000372`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_vjp_sae_fullrank_k8`: `diff=+0.2019` (`[+0.0126, +0.4115]`, `Holm p=1.0`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_vjp_sae_isoparam_k8`: `diff=+0.3227` (`[+0.2279, +0.4239]`, `Holm p=0.00524`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_per_visit_sae_k8`: `diff=-0.0154` (`[-0.1728, +0.1825]`, `Holm p=1.0`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_sham_shuffled_visit`: `diff=+0.0282` (`[-0.1460, +0.2101]`, `Holm p=1.0`)
- `C2_unseen_flip_v3_coda` / `bibae_k8_vs_sham_label_perm`: `diff=-0.2821` (`[-0.4327, -0.1246]`, `Holm p=0.037722`)

### C5. Live Multi-Visit Recurrent Transition Dissection (`v0` / `v1` / `v2` vs `v3`)

| Dissection Config | Pass Mask | Seen Flip | Seen Margin Rec | Seen Norm Err | Unseen Flip | Unseen Margin Rec | Unseen Norm Err |
|---|---|---:|---:|---:|---:|---:|---:|
| `direct_margin_2B__v0_p11_rem32` | `[1, 0, 0, 0]` | 0.0% | 0.062 | 0.250 | 0.0% | 0.055 | 0.242 |
| `direct_margin_2B__v1_p15_rem28` | `[0, 1, 0, 0]` | 0.0% | 0.109 | 0.164 | 0.0% | 0.121 | 0.403 |
| `direct_margin_2B__v2_p19_rem24` | `[0, 0, 1, 0]` | 0.0% | 0.258 | 0.227 | 0.0% | 0.029 | 0.479 |
| `direct_margin_2B__v3_p35_rem08` | `[0, 0, 0, 1]` | 78.1% | 0.919 | 0.172 | 46.9% | 0.902 | 0.257 |
| `full_state__pass01_only` | `[0, 0, 1, 0]` | 0.0% | 0.375 | 0.000 | 0.0% | 0.461 | 0.000 |
| `full_state__v0_p11_rem32` | `[1, 0, 0, 0]` | 0.0% | 0.203 | 0.000 | 0.0% | 0.234 | 0.000 |
| `full_state__v1_p15_rem28` | `[0, 1, 0, 0]` | 0.0% | 0.180 | 0.000 | 0.0% | 0.383 | 0.000 |
| `full_state__v2_p19_rem24` | `[0, 0, 1, 0]` | 0.0% | 0.375 | 0.000 | 0.0% | 0.461 | 0.000 |
| `full_state__v3_p35_rem08` | `[0, 0, 0, 1]` | 81.2% | 1.000 | 0.000 | 46.9% | 1.000 | 0.000 |
| `looped_bibae_k8__pass01_only` | `[0, 0, 1, 0]` | 0.0% | 0.000 | 0.375 | 0.0% | 0.000 | 0.461 |
| `looped_bibae_k8__v0_p11_rem32` | `[1, 0, 0, 0]` | 0.0% | 0.000 | 0.203 | 0.0% | 0.000 | 0.234 |
| `looped_bibae_k8__v1_p15_rem28` | `[0, 1, 0, 0]` | 0.0% | 0.000 | 0.180 | 0.0% | 0.000 | 0.383 |
| `looped_bibae_k8__v2_p19_rem24` | `[0, 0, 1, 0]` | 0.0% | 0.000 | 0.375 | 0.0% | 0.000 | 0.461 |
| `looped_bibae_k8__v3_p35_rem08` | `[0, 0, 0, 1]` | 75.0% | 0.896 | 0.160 | 31.2% | 0.821 | 0.573 |
| `margin_plus_pca_k8__v0_p11_rem32` | `[1, 0, 0, 0]` | 0.0% | 0.078 | 0.188 | 0.0% | 0.156 | 0.203 |
| `margin_plus_pca_k8__v1_p15_rem28` | `[0, 1, 0, 0]` | 0.0% | 0.148 | 0.172 | 0.0% | 0.250 | 0.243 |
| `margin_plus_pca_k8__v2_p19_rem24` | `[0, 0, 1, 0]` | 0.0% | 0.289 | 0.164 | 0.0% | 0.130 | 0.362 |
| `margin_plus_pca_k8__v3_p35_rem08` | `[0, 0, 0, 1]` | 81.2% | 1.002 | 0.043 | 46.9% | 0.929 | 0.227 |
| `vjp_sae_isoparam_k8__v0_p11_rem32` | `[1, 0, 0, 0]` | 0.0% | 0.000 | 0.203 | 0.0% | 0.000 | 0.234 |
| `vjp_sae_isoparam_k8__v1_p15_rem28` | `[0, 1, 0, 0]` | 0.0% | 0.000 | 0.180 | 0.0% | 0.000 | 0.383 |
| `vjp_sae_isoparam_k8__v2_p19_rem24` | `[0, 0, 1, 0]` | 0.0% | 0.000 | 0.375 | 0.0% | 0.000 | 0.461 |
| `vjp_sae_isoparam_k8__v3_p35_rem08` | `[0, 0, 0, 1]` | 81.2% | 1.003 | 0.069 | 37.5% | 0.848 | 0.250 |

## Part D — Architectural Bifurcation & Frozen Geometry Selector Audit (Zero Tuning)

| Architecture | Dynamic `kurt_ctrD` | Redundancy | Cross-Pass Cos | Recon Winner (256/512 B) | Frozen BAE-05 Selector | Frozen Astra Rule / Ablation | Documented Failure Cases |
|---|---|---|---|---|---|---|---|
| **Basil-1B** (`#448` + new Part D geo) | **`24.2` pos0 / `54.1` all-tok** (`alpha=0.5`, raw `707–828`), `C=0.16–0.19` | `2.68–3.48` | `0.95–0.99` | `SAE` / `SAE` (`0.0080/0.0049`) | **`SAE`** (validated with true `kurt_ctrD`!), causal=`LoopedBiBAE` | **FAILS: predicts `Dense` first, `SAE` last!** (`C=0.16–0.22 << 0.55`) | Astra `C>=0.55` cutoff fails Basil; BAE-05 causal selector untested on Basil |
| **Qwen3.5-0.8B** (`#449`) | `0.27–2.36` | `3.86–4.85` | smooth | `Dense` `4/6`, `Hybrid` `2/6` (vs SAE) | `Dense/PCA` + `LoopedBiBAE` | n/a | Dense beat Hybrid `4/6` (not `6/6`); WP1 last-token overwrite; WP3 unsup SAE |
| **Inkling-2-Mini** (`#450` + Part B) | `2.53–7.72` | `2.461` | `0.91, 0.49` | `PCA_traj` / `PCA_traj` (beats Dense & SAE) | `Dense/PCA` + `LoopedBiBAE` | Ablation: `Dense/Dense` (**misses PCA!**) | Astra ablation missed PCA (`p=0.0045/0.0031`); BiBAE `99.7%` Pass-2 & beaten by 2B/Margin+PCA/iso-VJP-SAE |
| **Nanbeige4.2-3B** (`#451` `R=2` & `R=4`) | `0.69`, `30.46` (P1) | `1.766` (`quad`) / `2.032` (`orig`) / `3.387` (`R=4`) | **`0.065`** (`8.8x` RMS jump) | `Dense` (`sim`) / `C-BAE` (`p0_cont`) / `PCA` (`R=4`) | `VJP-SAE` on `quad` (**`0.034` margin!**); `LoopedBiBAE` on `orig` & `R=4` (**FAIL**) | Measured: **`UNKNOWN`** (`0/2`); Ablation: `Dense/Dense` | `LoopedBiBAE` crashes (`TV_p0=0.21–0.24`); prose-vs-code `1.8` vs `2.2` bug; `90.6%` decoy flips on `sim_2exit` |

## Receipts & Reproducible Verification

- Verify everything end-to-end (preregistration SHA, fresh cohort bit-reproducibility, raw per-root recomputation, hygiene, and `SHA256SUMS.txt`):
  ```bash
  python research/bae_harden_01/verify_bae_harden_01.py
  pytest -q research/bae_harden_01/test_bae_harden_01.py
  ```

