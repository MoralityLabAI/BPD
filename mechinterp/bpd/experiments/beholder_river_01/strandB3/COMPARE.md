# BEHOLDER-RIVER-01 strandB3 — COMPARE: trajectory-embedding methods head to head (CPU)

All numbers CPU from `receipts/strandB_embed_receipt.json` (out-of-fold, 4 unit-grouped folds, seed 20261230,
pooled over 6 visits; AUROC/acc05/Brier rounded to 4 dp). CPU is the baseline; no GPU numbers used.

## C1. Overall ranking per bank

nb43_dev_sample_shard (336 records / 56 trajectories)

| rank | method | AUROC | acc05 | Brier | AUROC margin vs VC_PCA_RIDGE |
|---|---|---|---|---|---|
| 1 | SSE_E2E | 0.7263 | 0.6518 | 0.2340 | +0.0544 |
| 2 | BIBAE_BANK | 0.6818 | 0.6071 | 0.2573 | +0.0099 |
| 3 | CHEAP_PCA_RIDGE_POOLED | 0.6809 | 0.6071 | 0.2398 | +0.0089 |
| 4 | VC_PCA_RIDGE | 0.6719 | 0.6310 | 0.2523 | 0 (baseline) |
| 5 | SSE_Z_RIDGE | 0.6643 | 0.6190 | 0.2532 | -0.0076 |
| 6 | CHEAP_SPECTRAL | 0.6285 | 0.6220 | 0.2440 | -0.0434 |

inky_dev_sample_shard (288 records / 48 trajectories)

| rank | method | AUROC | acc05 | Brier | AUROC margin vs VC_PCA_RIDGE |
|---|---|---|---|---|---|
| 1 | CHEAP_PCA_RIDGE_POOLED | 0.7444 | 0.6910 | 0.2269 | +0.1171 |
| 2 | BIBAE_BANK | 0.7418 | 0.6701 | 0.2237 | +0.1145 |
| 3 | SSE_E2E | 0.6561 | 0.6215 | 0.2891 | +0.0288 |
| 4 | SSE_Z_RIDGE | 0.6544 | 0.6111 | 0.2797 | +0.0271 |
| 5 | VC_PCA_RIDGE | 0.6273 | 0.6007 | 0.2781 | 0 (baseline) |
| 6 | CHEAP_SPECTRAL | 0.4893 | 0.5382 | 0.2701 | -0.1380 |

## C2. Per-visit AUROC, all methods

nb43

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| VC_PCA_RIDGE | 0.6107 | 0.6710 | 0.5823 | 0.6581 | 0.5722 | 0.7719 |
| BIBAE_BANK | 0.6693 | 0.6852 | 0.6585 | 0.7639 | 0.4713 | 0.6984 |
| CHEAP_SPECTRAL | 0.5456 | 0.5123 | 0.4517 | 0.6245 | 0.7599 | 0.5703 |
| CHEAP_PCA_RIDGE_POOLED | 0.6771 | 0.6465 | 0.5646 | 0.7768 | 0.5096 | 0.7063 |
| SSE_E2E | 0.7526 | 0.6465 | 0.6531 | 0.7755 | 0.6130 | 0.8203 |
| SSE_Z_RIDGE | 0.7122 | 0.5755 | 0.6041 | 0.7394 | 0.4534 | 0.7047 |

inky

| method | v0 | v1 | v2 | v3 | v4 | v5 |
|---|---|---|---|---|---|---|
| VC_PCA_RIDGE | 0.5222 | 0.6444 | 0.6732 | 0.6334 | 0.4297 | 0.6148 |
| BIBAE_BANK | 0.7630 | 0.7574 | 0.8018 | 0.7695 | 0.5879 | 0.6243 |
| CHEAP_SPECTRAL | 0.4000 | 0.3593 | 0.4875 | 0.3702 | 0.4277 | 0.4118 |
| CHEAP_PCA_RIDGE_POOLED | 0.6926 | 0.8741 | 0.9036 | 0.7623 | 0.5137 | 0.5465 |
| SSE_E2E | 0.6056 | 0.6611 | 0.6518 | 0.6951 | 0.5605 | 0.6167 |
| SSE_Z_RIDGE | 0.6259 | 0.6370 | 0.6661 | 0.7205 | 0.5605 | 0.6015 |

n per visit 56 (nb43) / 48 (inky).

## C3. Cross-bank stability of the ranking

The bank winner is not stable: nb43 best is the learned SSE_E2E (+0.0544 over baseline) while inky best is the
pooled uncalibrated control CHEAP_PCA_RIDGE_POOLED (+0.1171) with the frozen codec BIBAE_BANK second
(+0.1145). SSE_E2E, best on nb43, drops to third on inky (+0.0288) and carries the worst Brier there
(0.2891); its AUROC lead on nb43 (+0.0544) does not transfer. VC_PCA_RIDGE, the visit-calibrated baseline,
is mid-pack on nb43 (4th, -0.010 from the frozen codec) and second-to-last on inky. CHEAP_SPECTRAL is last on
both banks and below chance on inky (see `NEGATIVES.md`). Readout variant matters: replacing the SSE
end-to-end head with the fixed ridge readout (SSE_Z_RIDGE) costs -0.0620 AUROC on nb43 (0.7263 -> 0.6643,
below the baseline) and -0.0017 on inky (0.6561 -> 0.6544); the shared SSE encoder Z alone is not
sufficient — the joint encoder+head fit is what wins on nb43.

## C4. Cross-family transfer (fit nb43 all units, evaluate on inky records, verbatim `transfer_nb43_to_inky`)

| method | AUROC on inky records | n_records |
|---|---|---|
| CHEAP_PCA_RIDGE_POOLED | 0.5312067943906774 | 288 |
| CHEAP_SPECTRAL | 0.5286885245901639 | 288 |
| VC_PCA_RIDGE | 0.5266640331819079 | 288 |
| BIBAE_BANK | 0.4633616432944894 | 288 |
| SSE | 0.430920402923168 | 288 |

Every method collapses to near chance (<= 0.5312); the learned SSE transfers worst (0.4309, below chance).
Within-bank rankings do not survive the cross-family move (see `NEGATIVES.md` NF-transfer).

## C5. Channel-permutation canonicalization (verbatim `perm_audit`)

| method | perm_cosine_mean | perm_rel_l2_mean | canonicalized |
|---|---|---|---|
| CHEAP_SPECTRAL | 0.9999999999999718 | 2.0708221588559714e-16 | true |
| CHEAP_FINGERPRINT_SPECTRAL_GRAM | 0.9999999999995001 | 1.673404817231649e-16 | true |
| SSE | 0.9239602897848401 | 0.39109174720942974 | false |
| VC_PCA_RIDGE | 0.0682744535899558 | 1.2212652483951156 | false |
| CHEAP_PCA_RIDGE_POOLED | 0.04957168397062789 | 1.3212464375722421 | false |
| BIBAE_BANK | 0.03020526272081033 | 1.3916697479820332 | false |

Only the permutation-invariant controls canonicalize; every fitted or bank-frozen embedding is channel-order
dependent (cosine <= 0.924), so channel permutation is a live failure mode for all non-control methods.

## C6. Midpoint-interpolation readout barriers (nb43, fit first 10 units, audit held-out `orig` units; n_pairs 3 per cell)

same_class

| method | latent entropy barrier | state entropy barrier | latent confidence drop | latent vs state prob L2 | same-class CE barrier |
|---|---|---|---|---|---|
| VC_PCA_RIDGE | 0.1529 | 0.1529 | 0.0969 | 0.0000 | -0.1259 |
| BIBAE_BANK | 0.0105 | 0.0105 | 0.0510 | 0.0000 | 0.0242 |
| CHEAP_SPECTRAL | 0.0116 | 0.0021 | 0.0089 | 0.0313 | 0.2221 |
| CHEAP_PCA_RIDGE_POOLED | 0.0573 | 0.0573 | -0.0019 | 0.0000 | -0.0536 |
| SSE | 0.0227 | -0.0993 | 0.0301 | 0.1678 | 0.1364 |

cross_class

| method | latent entropy barrier | state entropy barrier | latent confidence drop | latent vs state prob L2 |
|---|---|---|---|---|
| VC_PCA_RIDGE | 0.1935 | 0.1935 | 0.1341 | 0.0000 |
| BIBAE_BANK | 0.0150 | 0.0150 | -0.0758 | 0.0000 |
| CHEAP_SPECTRAL | 0.0058 | 0.0015 | 0.0045 | 0.0274 |
| CHEAP_PCA_RIDGE_POOLED | 0.0324 | 0.0324 | -0.0159 | 0.0000 |
| SSE | 0.0599 | -0.0183 | 0.0910 | 0.2606 |

Linear methods (VC_PCA_RIDGE, BIBAE_BANK, CHEAP_PCA_RIDGE_POOLED) have latent-vs-state divergence ~0 (their
midpoint readouts coincide by construction); the nonlinear CHEAP_SPECTRAL diverges 0.027-0.031 and the learned
SSE diverges most (0.1678 same / 0.2606 cross), i.e. latent-space interpolation and state-space interpolation
disagree most for the learned encoder. SSE same-class state entropy barrier is negative (-0.0993): state-midpoint
readouts are sharper than endpoint readouts for same-class pairs. Full precision in `NEGATIVES.md`.

## C7. Cost and size (CPU, verbatim `cost_audit`, `sse_params`)

| quantity | value |
|---|---|
| cheap_spectral_ms_per_traj | 0.01862499993876554 |
| vc_pca_ms_per_traj | 0.016641428581871356 |
| sse_ms_per_traj | 0.021502857063231722 |
| sse_over_cheap_spectral_ratio | 1.1545158192712952 |
| vc_pca_over_cheap_spectral_ratio | 0.8934995241119096 |
| sse_params | 2545 |

The learned SSE is ~1.15x the cheap-spectral control per trajectory on CPU (0.0215 ms vs 0.0186 ms); VC_PCA
is ~0.89x cheap spectral (0.0166 ms). Frozen-codec bank readout path cost is not separately timed in the receipt.

## C8. Verdict

On nb43 the learned compact encoder SSE_E2E leads every baseline and control (+0.0544 AUROC over the
visit-calibrated baseline) with the best Brier (0.2340); on inky the uncalibrated pooled control and the frozen
codec lead (+0.1171 / +0.1145) and the learned encoder is mid-pack with the worst Brier. No method dominates
both banks; cross-family transfer fails for all methods (<= 0.5312 AUROC, SSE 0.4309 below chance); only
permutation-invariant controls canonicalize; the SSE latent space is the least interpolation-consistent
(latent vs state prob L2 0.1678 same / 0.2606 cross). Negative findings preserved in `NEGATIVES.md`.
