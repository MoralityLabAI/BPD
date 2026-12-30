# BEHOLDER-RIVER-01 strandB3 — BASELINES (CPU baselines for the strandB embed readout)

Baseline policy: **CPU results remain the baseline wherever available.** All numbers in this file come from the
existing CPU embed receipt `receipts/strandB_embed_receipt.json` (device `cpu`, `gpu_vram_mib 0.0`,
`torch_cuda_initialized false`). GPU RTX 5080 is allowed for some experiments per user, but no GPU run exists
for this strandB embed experiment and no GPU number is cited; CPU baselines below are the reference for every
comparison in `COMPARE.md`.

Four baselines are reported (readout fixed: `[Z, visit onehot, visit delta code] -> per-visit binary
P(y* in {RESOLVE, PRESERVE_VALID})`; ridge readout `LogisticRegression(C=1.0, max_iter=500)`; 4-fold
unit-grouped KFold seed 20261230; metrics pooled out-of-fold over 4 folds x 6 visits).

## B1. VC_PCA_RIDGE — visit-calibrated PCA/ridge baseline (primary baseline)

Per-visit standardization (train-unit mean/std of state codes and delta codes) + per-visit PCA rank 8 of the
standardized state codes; Z = concatenated per-visit scores (6x8 = 48 floats); readout ridge on
`[Z, onehot(visit), visit delta code]`. Protocol `k_pca_visit = 8`, seed 20261230.

nb43: AUROC 0.6719171278558251, acc05 0.6309523809523809, Brier 0.2522685802804463.
inky: AUROC 0.6272960695239976, acc05 0.6006944444444444, Brier 0.27805276651079264.

Per-visit AUROC:

nb43_dev_sample_shard

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| VC_PCA_RIDGE | 0.6107 | 0.6710 | 0.5823 | 0.6581 | 0.5722 | 0.7719 |

inky_dev_sample_shard

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| VC_PCA_RIDGE | 0.5222 | 0.6444 | 0.6732 | 0.6334 | 0.4297 | 0.6148 |

(n per visit: 56 nb43, 48 inky.)

## B2. BIBAE_BANK — frozen BiBAE_Positron 64B codec bank baseline

Existing codec latents straight from the bank, frozen codec: Z = raw state-code trajectory flattened (6x32 =
192 floats), no fitting. nb43 AUROC 0.6818149567191714, acc05 0.6071428571428571, Brier 0.25725336563459095;
inky AUROC 0.7418032786885246, acc05 0.6701388888888888, Brier 0.22366534164377017.

Per-visit AUROC:

nb43

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| BIBAE_BANK | 0.6693 | 0.6852 | 0.6585 | 0.7639 | 0.4713 | 0.6984 |

inky

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| BIBAE_BANK | 0.7630 | 0.7574 | 0.8018 | 0.7695 | 0.5879 | 0.6243 |

## B3. CHEAP_SPECTRAL — anti-Theta control (15 permutation-invariant stats, no test-time logits)

15 permutation-invariant stats per trajectory from visit state codes (spectral entropy, participation ratio,
top-2 spectral shares, kurtosis, skew, cos/step/curvature summaries, norm ratio, log norm span); stat 16
(`term_conf` test-time logits) excluded per the hidden-only input contract. nb43 AUROC 0.6284943947779196, acc05
0.6220238095238095, Brier 0.24399105295487206; inky AUROC 0.4892850088880111, acc05 0.5381944444444444,
Brier 0.2700790819852197.

Per-visit AUROC:

nb43

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| CHEAP_SPECTRAL | 0.5456 | 0.5123 | 0.4517 | 0.6245 | 0.7599 | 0.5703 |

inky

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| CHEAP_SPECTRAL | 0.4000 | 0.3593 | 0.4875 | 0.3702 | 0.4277 | 0.4118 |

## B4. CHEAP_PCA_RIDGE_POOLED — anti-Theta control (pooled uncalibrated PCA/ridge)

Pooled PCA rank 16 over all train-unit visit state codes (uncalibrated, no per-visit standardization), features
`[mean scores, last-visit scores, last-minus-first scores]`; ridge readout. nb43 AUROC 0.6808571023130411,
acc05 0.6071428571428571, Brier 0.23977804649342394; inky AUROC 0.7443709263282638, acc05 0.6909722222222222,
Brier 0.22693676034428656.

Per-visit AUROC:

nb43

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| CHEAP_PCA_RIDGE_POOLED | 0.6771 | 0.6465 | 0.5646 | 0.7768 | 0.5096 | 0.7063 |

inky

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| CHEAP_PCA_RIDGE_POOLED | 0.6926 | 0.8741 | 0.9036 | 0.7623 | 0.5137 | 0.5465 |

## Baseline summary (CPU, out-of-fold AUROC)

| baseline | nb43 AUROC | inky AUROC | nb43 acc05 | inky acc05 |
|---|---|---|---|---|
| VC_PCA_RIDGE (primary) | 0.6719 | 0.6273 | 0.6310 | 0.6007 |
| BIBAE_BANK (frozen codec) | 0.6818 | 0.7418 | 0.6071 | 0.6701 |
| CHEAP_SPECTRAL (control) | 0.6285 | 0.4893 | 0.6220 | 0.5382 |
| CHEAP_PCA_RIDGE_POOLED (control) | 0.6809 | 0.7444 | 0.6071 | 0.6910 |

CPU baseline verdicts: on nb43 the frozen-codec bank baseline (0.6818) and the pooled control (0.6809) both
edge the visit-calibrated primary baseline (0.6719) by ~0.010 AUROC; on inky the pooled control (0.7444) and
frozen codec (0.7418) clearly beat VC_PCA_RIDGE (0.6273) by ~0.11-0.12 AUROC. CHEAP_SPECTRAL is the weakest
CPU baseline on both banks and falls below chance on inky (see `NEGATIVES.md`). Inference cost per trajectory
(CPU, receipt `cost_audit`): cheap_spectral 0.0186 ms, VC_PCA 0.0166 ms (ratio vs cheap spectral
0.8934995241119096), SSE 0.0215 ms (ratio 1.1545158192712952).
