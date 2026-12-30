# BEHOLDER-RIVER-01 strandB3 — NEGATIVES: negative findings preserved verbatim

All findings come from the existing CPU embed receipt `receipts/strandB_embed_receipt.json`; values are quoted
verbatim (full precision) or rounded to 4 dp where marked. Nothing here is dropped or softened; below-chance,
collapsed-transfer, non-canonical, and barrier-negative cells are preserved as measured.

## NF1. Anti-Theta control CHEAP_SPECTRAL falls below chance on the inky bank (bank-level)

inky CHEAP_SPECTRAL AUROC `0.4892850088880111` (< 0.5), acc05 `0.5381944444444444`, Brier `0.2700790819852197`.
All six per-visit AUROCs are below chance, verbatim: v0 `0.4`, v1 `0.3592592592592593`, v2 `0.48750000000000004`,
v3 `0.37023593466424687`, v4 `0.427734375`, v5 `0.4117647058823529` (n=48 each). On nb43 the same control is the
weakest method (AUROC `0.6284943947779196`, margin -0.0434 vs baseline) with below-chance v2
`0.4517006802721088`. Permutation-invariant stats alone do not carry the inky transition signal.

## NF2. Cross-family transfer collapses for every method (fit nb43 -> evaluate inky records)

Verbatim `transfer_nb43_to_inky` AUROCs: CHEAP_PCA_RIDGE_POOLED `0.5312067943906774`,
CHEAP_SPECTRAL `0.5286885245901639`, VC_PCA_RIDGE `0.5266640331819079`, BIBAE_BANK `0.4633616432944894`,
SSE `0.430920402923168` (n_records 288 each). Every method is at or below ~0.53; BIBAE_BANK and SSE fall below
chance (0.4634 / 0.4309). The learned SSE transfers worst despite winning nb43 within-bank
(0.7263019724705548). Within-bank rankings do not survive the cross-family move; this negative finding is
preserved against using strandB3 numbers as cross-family evidence.

## NF3. Discarding the SSE end-to-end head hurts (SSE_Z_RIDGE negative)

nb43 SSE_Z_RIDGE AUROC `0.664289768695899` vs SSE_E2E `0.7263019724705548` (-0.0620) and below the
VC_PCA_RIDGE baseline `0.6719171278558251`; per-visit nb43 v4 `0.4533844189016603` below chance. inky
SSE_Z_RIDGE `0.6543551254197116` vs SSE_E2E `0.6560833497926131` (-0.0017 AUROC); there SSE_Z_RIDGE Brier
`0.27968516276441846` is better than SSE_E2E `0.28914832507830757`, the one inky metric where the ridge
readout wins. The shared SSE encoder Z alone is not sufficient on nb43; the joint encoder+head fit is what
wins there.

## NF4. Channel-permutation non-canonicalization of every fitted or frozen embedding

Verbatim `perm_audit`: BIBAE_BANK perm_cosine_mean `0.03020526272081033`, perm_rel_l2_mean
`1.3916697479820332`, canonicalized false; VC_PCA_RIDGE `0.0682744535899558` / `1.2212652483951156` false;
CHEAP_PCA_RIDGE_POOLED `0.04957168397062789` / `1.3212464375722421` false; SSE `0.9239602897848401` /
`0.39109174720942974` false (high cosine but not canonicalized, rel_l2 0.39). Only CHEAP_SPECTRAL
(`0.9999999999999718` / `2.0708221588559714e-16`) and CHEAP_FINGERPRINT_SPECTRAL_GRAM
(`0.9999999999995001` / `1.673404817231649e-16`) canonicalize true. Channel order is a live failure mode for
all non-control methods; bank-frozen BIBAE_BANK latents are the most perm-sensitive (lowest cosine).

## NF5. Below-chance per-visit cells preserved verbatim (AUROC < 0.5)

nb43 BIBAE_BANK v4 `0.47126436781609193`; nb43 CHEAP_SPECTRAL v2 `0.4517006802721088`; nb43 SSE_Z_RIDGE v4
`0.4533844189016603`; inky VC_PCA_RIDGE v4 `0.4296875`; inky CHEAP_SPECTRAL v0..v5 all below chance (NF1 list).
Every fitted or frozen method has at least one below-chance visit cell on at least one bank except
CHEAP_PCA_RIDGE_POOLED and SSE_E2E (pooled minima nb43 v4 `0.5095785440613028`, inky v4 `0.513671875`;
SSE_E2E minima nb43 v4 `0.6130268199233716`, inky v4 `0.560546875`, both above chance). Visit 4 is the weak
visit for most methods on both banks.

## NF6. Midpoint-interpolation audit negatives (nb43, n_pairs 3 per cell — small-sample caveat preserved)

* SSE same_class state_interp_entropy_barrier_mean `-0.09932326697641401` (negative: state-midpoint readouts
  sharper than endpoints); cross_class `-0.018303385723667447` also negative.
* SSE latent_vs_state_prob_l2_divergence largest of all methods: same `0.16775752634275745`, cross
  `0.2605567701937191` — latent-space and state-space interpolation disagree most for the learned encoder.
* BIBAE_BANK cross_class latent_interp_confidence_drop_mean `-0.07584254170571485` (negative: cross-class
  midpoint readouts more confident than endpoints).
* CHEAP_PCA_RIDGE_POOLED latent_interp_confidence_drop_mean negative same `-0.0018803006501394808`, cross
  `-0.015937715103197452`.
* VC_PCA_RIDGE same_class latent_interp_same_class_ce_barrier_mean `-0.12591296025196375` (negative: midpoint
  cross-entropy below endpoint mean for same-class pairs).
* CHEAP_SPECTRAL same_class latent_interp_same_class_ce_barrier_mean `0.22209579314014252` (largest positive
  barrier: midpoint readouts degrade most).
* n_pairs is 3 per cell in every interp_audit block (cap 24 same / 24 cross not reached on the held-out
  `orig`-stratum units); treat all barrier means as 3-pair samples.

## NF7. Cost and size negatives

sse_over_cheap_spectral_ratio `1.1545158192712952` (>1: the learned encoder is ~1.15x the cheap-spectral control
per trajectory on CPU, not cheaper); sse_params `2545` trained parameters vs zero-parameter controls;
vc_pca_over_cheap_spectral_ratio `0.8934995241119096` (<1 only for the calibrated baseline).

## NF8. No method approaches ceiling

Best bank AUROC `0.7443709263282638` (inky CHEAP_PCA_RIDGE_POOLED); best acc05 `0.6909722222222222` (same);
best Brier `0.22366534164377017` (inky BIBAE_BANK). Worst bank AUROC `0.4892850088880111` (inky CHEAP_SPECTRAL).
All readouts stay far from ceiling on both banks; visit-5 carries the highest positive rate (nb43 0.7143,
inky 0.6458) yet per-visit AUROC there is mid-pack for most methods.

## NF9. Label caveat preserved (protocol, not method failure)

Verifier labels outside POS_CLASSES map to negative. nb43 records: RESOLVE 80 / PRESERVE_VALID 82 /
REINFORCE_WRONG 72 / REGRESS 43 / UNKNOWN 59 of 336. inky records: RESOLVE 46 / PRESERVE_VALID 76 /
REINFORCE_WRONG 92 / REGRESS 17 / UNKNOWN 57 of 288. UNKNOWN-as-negative is a protocol choice of the embed
run, preserved here without reweighting; REINFORCE_WRONG dominates inky negatives.
