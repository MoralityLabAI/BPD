# BEHOLDER-RIVER-01: verified causal-transition corpus and observer specification

Task: turn the existing Beholder hive into a corpus of verified causal transitions, not merely
reconstructed activations; design an observer predicting which local trajectory changes
contribute to correct semantic outcomes. Strands executed by subagents under one context on
independent clean branches (SHAs below); this report synthesizes them with the observer theory
(THEORY.md), scaling model (SCALING.md) and manifest schema (MANIFEST_SCHEMA.md) on branch
research/beholder-river-01 (worktree beholder-river-01-wt).

## 1. Corpus: verified causal transitions (strandA, commit cc1900e2ac7c864da69bb7b14115c0077c08a5c9)

45 receipt files audited; 680 hive records across tier partition CAUSAL_MEASURED_TRAJECTORY
672 / PROSE_ANNOTATION_UNMEASURED 8 / CODA_EVIDENCE_BOUND_REPORT 0 (zero real coda records
exist anywhere in the existing hive - negative finding NF7). All 680 records carry all 10
contract fields as keys; hard invariant "never mix unmeasured prose with causal labels": 0
violations re-checked independently; sealed-reserve/seed-band collisions 0. Validator rerun:
hive_schema.unpack_and_verify_shard PASS 6/6; adversarial audit reproduces committed receipt
field-for-field (300 cases, precision/recall/F1 1.0); pytest CPU-only 7+7+8 passed.

Examples bound (sample): prime_env record bh01_pe_dev_2110001_t020_v2 CAUSAL ->
hf:Rhine-AI/basil-1b@4a6f256d sha256 6de4d8a5...31f0b92, token 0-16/byte 0-54 W=16, visit
pass0 v2 L6 core_v0 diff_step_t 0.20, intervention core_v0@t=0.20 cf_root margin 0.41,
verifier prime_env_symbolic_state_verifier.v1 VERIFIED_PASS RESOLVE externally_checked=true,
budget centipede_coda_ctx_w16_int8_32b_v1 32B wire nmse 0.3016 calibrated_prob 0.76.
Centipede banks: inky 144 roots/576 plays/31104 patches/3456 visit records (transitions
PRESERVE_VALID 992 REGRESS 197 REINFORCE_WRONG 1027 RESOLVE 546 UNKNOWN 694); nb43 800
roots/3200 plays/230400 patches/19200 records (4516/2265/4192/4372/3855); pooled 944 roots/
3776 plays/261504 patches/22656 records = 4.02% of the M1 100M-patch target. BAE corpus arms:
pooled 828928 contextual visit vectors, 512 unique non-sealed roots, 6240 plays, 3758080
patches. Raw tokens vs independent causal examples kept distinct per unit_separation_contract;
GLN pilot 100-per-root rows are bootstrap contrasts, not causal records (NF9 conflation
warning preserved).

FAIL-binding list preserved verbatim in strandA NEGATIVE_FINDINGS.md NF1-NF9 (headline: GLN
SHA256SUMS.txt eol mismatch 15/23 LF-blob vs 8 CRLF-working-tree; embedded coda samples missing
CODA binding fields; registry anchor path resolution; GLN banks bound by name+input-file hash
only with inputs absent; hive_02 external bank inputs unmounted e_drive note; frozen observers
Windows staging paths absent; CODA tier empty; blocked gates; pilot conflation).

## 2. Baseline embeddings head-to-head (strandB3, commit d7ea23266fa1ae91ec178b5867f57d33161a8174)

nb43 out-of-fold AUROC causal-label prediction: SSE_E2E 0.7263 best (+0.0544 vs VC_PCA_RIDGE
0.6719); BIBAE_BANK 0.6818; CHEAP_PCA_RIDGE_POOLED 0.6809; SSE_Z_RIDGE 0.6643 below baseline;
CHEAP_SPECTRAL 0.6285 weakest. inky: CHEAP_PCA_RIDGE_POOLED 0.7444 best; BIBAE_BANK 0.7418;
SSE_E2E 0.6561; CHEAP_SPECTRAL 0.4893 below chance all visits. Cross-family transfer
nb43->inky collapses (max 0.5312 pooled; SSE 0.4309; BIBAE_BANK 0.4634 below chance).
Canonicalization true only for CHEAP_SPECTRAL and CHEAP_FINGERPRINT_SPECTRAL_GRAM; SSE cosine
0.9240 false; VC_PCA_RIDGE 0.0683; BIBAE_BANK 0.0302 false. Cost sse_over_cheap_spectral
1.1545x; sse_params 2545. Negative findings NF1-NF9 preserved verbatim (below-chance cells,
transfer collapse, SSE_Z_RIDGE readout loss, non-canonicalization, interpolation barriers
SSE same-class state barrier -0.0993, latent-vs-state L2 0.1678/0.2606, UNKNOWN-label caveat).
Roadmap codec anchors preserved: SAE_topk 0.9304 1-NMSE destroys 98.1% causal signal at 64B;
BiBAE_Positron F_causal 0.9997; PCA 0.2983 F_causal dissociation +0.6660.

## 3. Observer specification (this branch)

THEORY.md: contribution head c in [0,1] with calibrated uncertainty; P2(R6)^2 C2 four-head
architecture preserved; causal contribution gated on F_causal never Euclidean NMSE alone.
Matched-information I(z;y) matched across families at fixed budget B bits; matched-compute
param-matched P2 U6 C2 and FLOP-matched P2 U12 C2 controls (roadmap sizing, ~36% unique-param
savings). Rewrite consistency: coda rewrites preserving bound refs must not change head
measurements (coda_cannot_mutate_heads SHA-256 identity). Cross-model transfer with unseen
model/family holdouts (A3_nanbeige_heldout_arch style). Abstention calibrated_prob < tau ->
UNKNOWN with selective-risk curves, OOD UNKNOWN F1 without calibration-attenuation shams;
calibration_split_id disjoint. Anti-Theta gate mandatory at every scale (350K toy CPU
qualification FAIL_ANTI_THETA_GATE preserved as sharp-gate evidence).

## 4. Scaling model (SCALING.md)

20-50B serialized observation tokens vs independent causal examples: raw tokens counted
separately; independence divisor d measured per bank from root/transition binding fields;
rho tokens-per-causal-example placeholder until full-bank measurement; ladder M1 100M patches
first ($400-$1200 grant envelope, 28.07 H100-h core), M3 5B mandatory H2H before M4 20B
(2.272 TB all-in at 113.6 B/patch density), 50B extrapolation range [1.75e9, 3.125e9]
patches codec-only view; CPU codec rates measured (BiBAE 137880 patches/s encode). StrandA
pooled centipede 261504 patches = 4.02% M1 target anchors per-bank rho measurement plan.

## 5. Receipts and handoff

receipts/beholder_river_01_receipt.json (this branch) records strand commits cc1900e2 (strandA),
d7ea2326 (strandB3), 01866ef3 (nk-river-01) as inputs; negative findings preserved; GPU note:
RTX 5080 allowed for some experiments per user; CPU baselines retained as primary (strandB3
CPU-only numbers; strandA CPU-only). Disclosures: strandB3 and nk-river branches were pushed to
origin by subagents contrary to default no-upstream-push policy; noted here rather than
silently reverted. Zero cryptanalytic content throughout; no external contributor tags;
sealed reserves untouched (0 reads everywhere reported).
