#!/usr/bin/env python3
"""Generate and lock PREREGISTRATION.json BEFORE opening fresh NDIF Part C evaluation."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"


def build_preregistration() -> dict:
    cohort_p = RECEIPTS_DIR / "fresh_cohort_manifest.json"
    assert cohort_p.exists(), "Run fresh_stagecraft_primeenv.py before locking preregistration!"
    cohort_raw = cohort_p.read_bytes()
    cohort_manifest = json.loads(cohort_raw.decode("utf-8"))
    cohort_sha = hashlib.sha256(cohort_raw).hexdigest()

    spec = {
        "schema": "bae-harden-01-preregistration-v1",
        "locked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "locked_before_fresh_ndif_harvest": True,
        "mission": (
            "Determine whether bounded trajectory autoencoders preserve meaningful internal reasoning "
            "transitions better than sparse autoencoders and stronger information-matched baselines, "
            "not merely the supervised answer readout."
        ),
        "safety_and_custody_invariants": {
            "read_only_frozen_weights": True,
            "no_capability_or_steering_optimization": True,
            "no_test_time_backward_pass": True,
            "no_privileged_eval_directions_for_bae": True,
            "no_retrospective_geometry_threshold_tuning": True,
            "no_sealed_historic_cohort_access": True,
            "no_paid_compute": True,
            "basil_gpu_lease_untouched": True,
        },
        "pinned_evidence_commits": {
            "basil_448": "da63520fbf4af789da38ca18f725269663fd3712",
            "qwen_449": "a43a67314de04ad2c67d409cde6724f998d4907e",
            "inkling_450": "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede",
            "nanbeige_451": "28701db7c2bce37c0327fed25c236ce22366d0be",
            "confound_audit_481": "3f5fc8121777d226f3256b74a35e6be97bbcc1c4",
            "astra_predictions": "3036475f6bac6dfc85dc12ad0111d4031d8899f1",
        },
        "fresh_cohort_lock": {
            "manifest_file": "receipts/fresh_cohort_manifest.json",
            "manifest_sha256": cohort_sha,
            "seed_band": cohort_manifest["seed_band"],
            "splits": {k: {"n_roots": v["n_roots"], "n_plays": v["n_plays"]} for k, v in cohort_manifest["splits"].items()},
        },
        "target_model": {
            "model_id": "thinkingmachines/inkling-2-mini",
            "execution": "NDIF remote model.session(remote=True), frozen BF16",
            "intervention_sites": "3-pass attention-residual blocks [B1=layers[11].output, B2=layers[17].output] at last token",
            "token_ids": {"ACTIVE": 199285, "VOID": 199310},
        },
        "adversarial_observer_suite": {
            "wire_budgets_bytes": [2, 252, 256, 504, 512],
            "information_matched_arms": [
                "direct_margin_2B",
                "direct_adjoint_2B",
                "margin_plus_pca_256B",
                "pca_traj_256B",
                "pca_per_visit_256B",
                "dense_bae_256B",
                "per_visit_sae_256B",
                "vjp_sae_fullrank_256B",
                "vjp_sae_isoparam_shared_256B",
                "vjp_sae_fullrank_eqactive126_504B",
                "looped_bibae_252B",
                "looped_bibae_nolt_252B",
                "looped_bibae_unsup_252B",
            ],
            "shams": [
                "sham_shuffled_visit_bibae_252B",
                "sham_label_perm_bibae_252B",
                "sham_label_perm_margin_pca_256B",
            ],
            "tier_512B_recon": [
                "per_visit_sae_512B",
                "pca_per_visit_512B",
                "pca_traj_512B",
                "dense_bae_512B",
                "margin_plus_pca_512B",
            ],
        },
        "metrics_reported_separately": [
            "full_vocab_tv (201,024 tokens)",
            "normalized_live_intervention_error (vs live full_state_swap_ceiling)",
            "non_target_distortion (nontarget_vocab_tv, nontarget_cond_tv, nontarget_logit_rms excluding ACTIVE/VOID)",
            "false_causal_attribution (C3 label-preserving paraphrase flips/margin-ratio & C4 off-target decoy flips/margin-ratio)",
            "uncertainty_coverage (split-conformal alpha=0.10 calibrated strictly on cal_split, Clopper-Pearson 95% CI on eval_seen & eval_unseen)",
            "multi_pass_transition_dissection (C5 Pass-0, Pass-1, Pass-0+1 vs Pass-2 vs All-3 live splices)",
        ],
        "statistical_inference": {
            "primary_unit": "root (paired across arms on identical fresh roots)",
            "confidence_intervals": "paired root bootstrap (5,000 draws, 95% percentile CI)",
            "hypothesis_tests": "two-sided Wilcoxon signed-rank with Holm-Bonferroni family-wise correction (alpha=0.05)",
            "uncertainty_coverage_ci": "exact Clopper-Pearson 95% binomial CI",
        },
        "decision_rules": {
            "CONFIRMED": (
                "ALL of: (1) zero test-time oracle leakage across audited live runs; "
                "(2) on BOTH C2_seen_flip AND C2_unseen_flip, LoopedBiBAE or Dense BAE beats EVERY information-matched "
                "baseline (direct_margin_2B, margin_plus_pca_256B, vjp_sae_fullrank_256B, vjp_sae_isoparam_shared_256B, "
                "per_visit_sae_256B, pca_traj_256B) on normalized live intervention error AND full-vocab TV vs full_state_swap_ceiling "
                "(Holm p < 0.05) with C3 paraphrase & C4 decoy spurious flip rates <= 0.125; "
                "(3) C5 Pass-0+1 dissection shows LoopedBiBAE captures >= 20% of full-state Pass-0+1 causal transition "
                "(not merely Pass-2 readout); "
                "(4) prespecified geometry selectors generalize across architectures including Nanbeige without failure."
            ),
            "REFUTED": (
                "ANY of: (R1) oracle leakage explains the core live headline claims; OR "
                "(R2) ALL FOUR hold: "
                "(a) LoopedBiBAE fails to beat the strongest information-matched baseline (min over direct_margin_2B, "
                "margin_plus_pca_256B, vjp_sae_fullrank_256B, vjp_sae_isoparam_shared_256B) on C2_seen_flip AND C2_unseen_flip "
                "normalized live intervention error (Holm p >= 0.05 or worse point estimate); "
                "(b) LoopedBiBAE's causal intervention is readout-dominated (>= 90% Pass-2 swap energy OR C5 Pass-0+1 "
                "verdict flip rate <= 0.05 and margin recovery < 10% of full_state_swap_ceiling); "
                "(c) Gramian Dense BAE fails to beat plain unsupervised PCA_traj on fresh C1 live full-vocab TV (seen & unseen); "
                "(d) prespecified geometry selectors fail Nanbeige cross-architecture transfer / knife-edge audit."
            ),
            "CONDITIONAL": (
                "Neither CONFIRMED nor REFUTED: zero oracle leakage in core live runs, AND either (i) bounded dense "
                "trajectory compression (PCA/Dense BAE/Margin+PCA) retains a verified live C1 full-vocab TV / coverage "
                "advantage over per-visit SAE on smooth-residual architectures (with explicit Basil & Nanbeige boundaries), "
                "OR (ii) BiBAE retains a verified partial advantage over matched-supervision VJP-SAE / 2B margin in a "
                "restricted sub-regime, while failing the universal recurrent-transition or cross-architecture confirmation criteria."
            ),
        },
    }
    raw_without_hash = json.dumps(spec, indent=2, sort_keys=True) + "\n"
    spec["self_sha256_excluding_this_field"] = hashlib.sha256(raw_without_hash.encode("utf-8")).hexdigest()
    out_p = HERE / "PREREGISTRATION.json"
    out_p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"[PREREG] Locked {out_p.name} self_sha256={spec['self_sha256_excluding_this_field'][:16]}")
    return spec


if __name__ == "__main__":
    build_preregistration()
