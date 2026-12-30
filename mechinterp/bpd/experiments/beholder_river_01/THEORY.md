# BEHOLDER-RIVER-01 THEORY: causal transitions, trajectory observer, matched objectives

Scope: turn the existing Beholder hive into a corpus of verified causal transitions and specify
an observer that predicts which local trajectory changes contribute to correct semantic
outcomes. CPU-only, existing data, no paid compute, no GPU leases, no sealed roots; negative
findings preserved. Zero cryptanalytic content.

## 1. Corpus model: verified causal transitions

A transition is a quadruple
  T = (root r, visit v -> v', local change delta, outcome y)
where delta is a measured intervention receipt (patch_site, counterfactual_root_id,
margin_recovery, verdict_flip, tv_shift) on visit v, and y in {RESOLVE, PRESERVE_VALID,
REINFORCE_WRONG, REGRESS, UNKNOWN} is the externally verified transition class from the
10-field contract (external_verifier_result.transition_class, externally_checked = true,
inferred_from_terminal_prose = false). CAUSAL_MEASURED_TRAJECTORY tier only. Raw serialized
observation tokens are NOT causal examples: independence is rooted in independent_unit
(root_id, seed, task_family, split) per the hive contract; effective_n_rule =
independent_roots_only. Never mix unmeasured prose with causal labels (hard invariant).

## 2. Observer: which local changes contribute to correct outcomes

Observer O(τ, delta) -> contribution score c in [0,1] plus calibrated uncertainty. Trajectory
τ = (s_v, visit meta, site) visits v_1..v_T. Local change delta at visit v. Contribution to
correct semantic outcome y* = RESOLVE/PRESERVE_VALID measured by counterfactual margin
recovery. Formal target: predict P(y = y* | z(τ, delta)) where z is the trajectory embedding;
the observer must beat the positional/loop-visit clock (NK-RIVER style calibration: same
positions/visits different outcomes must be separable; equivalent outcomes different
positions/visits must not be separated by position alone).

Architecture per roadmap P2(R6)^2 C2 with four separated heads; this task adds the causal
contribution head: head_contrib predicts c and flags which visit-local changes are causal
contributors vs clock-correlated noise, gated on causal perturbation fidelity F_causal, never
Euclidean NMSE alone (roadmap codec table: SAE_topk 0.9304 1-NMSE destroys 98.1% causal signal
at 64B; BiBAE_Positron F_causal 0.9997).

## 3. Trajectory embedding (Theta-representation-layer analog)

Compact embedding z(τ) analogous to Theta's representation layer but trainable small and
canonicalization-checked: visit-calibrated PCA/ridge baseline, BiBAE-style bidirectional
autoencoder, small shared sequence encoder over (visit, state code, delta code) triples.
Anti-Theta gate (arXiv 2612.32780 cautionary, bibliographic): permutation canonicalization,
interpolation decoder barriers, must beat CTRL_cheap_pca_ridge AND CTRL_cheap_spectral_stats
on the non-compensatory 3D MAM-02 frontier; in the 350K toy CPU qualification the gate fired
FAIL_ANTI_THETA_GATE (roadmap VERDICT) - preserved as negative finding.

## 4. Matched-information and matched-compute objectives

Matched-information: I(z; y) (causal-label prediction) matched across model families at fixed
information budget B bits per trajectory; report conditional entropy H(y|z) deltas.
Matched-compute: param-matched non-looped P2 U6 C2 and FLOP-matched untied P2 U12 C2 controls
(roadmap sizing table, param diff <= 0.07%, FLOP-matched savings ~36% unique params).
Rewrite consistency: evidence-bound coda rewrites (paraphrase preserving bound refs) must not
change head measurements (coda_cannot_mutate_heads, pre/post SHA-256 identity); label
predictions invariant under rewrite.
Cross-model transfer: train on seen families, test on unseen backbones with unseen
scale/rotation jumps (A3_nanbeige_heldout_arch style); unseen model/family tests hold out
whole families.
Abstention: calibrated_prob < tau_abstain or support_score below threshold -> UNKNOWN
abstain; selective-risk curves, OOD UNKNOWN F1 without calibration-attenuation shams;
calibration_split_id disjoint.

## 5. Independence and budgets

Bind every example to model/checkpoint, token position, loop visit, intervention, verifier
root, information budget (10-field contract). Raw tokens counted separately from independent
causal examples; information budget = compressed wire bytes per example incl codec id.
