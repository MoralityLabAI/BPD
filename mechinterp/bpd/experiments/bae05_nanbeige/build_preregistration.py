#!/usr/bin/env python3
"""BAE-05-NANBEIGE WP1 Builder: Emit All Locked Receipts, PREREGISTRATION.json & WP1 Report."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from checkpoint_and_lsa_lock import (
    ASTRA_FREEZE_COMMIT_SHA,
    ASTRA_REPORT_COMMIT_SHA,
    CANONICAL_HF_REPO,
    CANONICAL_HF_REVISION,
    RECEIPTS_DIR,
    validate_astra_prediction_gate,
    write_wp1_lock_receipts,
)
from codecs_and_observers import build_wp1_cost_and_codec_table
from geometry_and_conformal import build_wp2_cross_arch_calibration_receipt
from nanbeige_bf16_harness import check_vramorama_and_resource_gate, run_cpu_dry_run_harness
from stagecraft_roots import PROTECTED_SEALED_RESERVES, export_wp1_splits


def _file_sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build_all_wp1_artifacts() -> dict[str, Any]:
    """Run all deterministic CPU WP1 producers and emit locked PREREGISTRATION.json."""
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    lock_doc = write_wp1_lock_receipts(RECEIPTS_DIR)
    split_manifest = export_wp1_splits(RECEIPTS_DIR / "splits")
    cost_doc = build_wp1_cost_and_codec_table(RECEIPTS_DIR / "wp1_codecs_and_flops.json")

    default_inky = (
        HERE.parents[4]
        / "BPD-bae04-inky"
        / "mechinterp"
        / "bpd"
        / "experiments"
        / "bae04_inky"
        / "local_artifacts"
        / "inky_3pass_attres_adjoints.pt"
    )
    wp2_cal = build_wp2_cross_arch_calibration_receipt(
        inky_pt_path=default_inky if default_inky.is_file() else None,
        out_path=RECEIPTS_DIR / "wp2_cross_arch_calibration_baseline.json",
    )
    dry_run = run_cpu_dry_run_harness(RECEIPTS_DIR / "wp1_cpu_dry_run_qualification.json")
    _, gate_rec = check_vramorama_and_resource_gate(
        requested_lease_id=None,
        out_path=RECEIPTS_DIR / "wp1_resource_and_gate_status.json",
    )
    astra_ok, astra_info = validate_astra_prediction_gate(RECEIPTS_DIR / "ASTRA_CONFORMAL_PREDICTION_SLOT.json")

    receipt_hashes = {
        "wp1_checkpoint_lsa_lock.json": _file_sha256(RECEIPTS_DIR / "wp1_checkpoint_lsa_lock.json"),
        "ASTRA_CONFORMAL_PREDICTION_SLOT.json": _file_sha256(RECEIPTS_DIR / "ASTRA_CONFORMAL_PREDICTION_SLOT.json"),
        "splits/stagecraft_4way_manifest.json": _file_sha256(RECEIPTS_DIR / "splits" / "stagecraft_4way_manifest.json"),
        "splits/calibration_readout_blind.json": _file_sha256(RECEIPTS_DIR / "splits" / "calibration_readout_blind.json"),
        "splits/confirmation_sealed_manifest.json": _file_sha256(RECEIPTS_DIR / "splits" / "confirmation_sealed_manifest.json"),
        "wp1_codecs_and_flops.json": _file_sha256(RECEIPTS_DIR / "wp1_codecs_and_flops.json"),
        "wp2_cross_arch_calibration_baseline.json": _file_sha256(RECEIPTS_DIR / "wp2_cross_arch_calibration_baseline.json"),
        "wp1_cpu_dry_run_qualification.json": _file_sha256(RECEIPTS_DIR / "wp1_cpu_dry_run_qualification.json"),
        "wp1_resource_and_gate_status.json": _file_sha256(RECEIPTS_DIR / "wp1_resource_and_gate_status.json"),
    }

    prereg: dict[str, Any] = {
        "schema": "bae05-nanbeige-preregistration-v2-nanbeige42-astra-locked",
        "experiment_id": "BAE-05-NANBEIGE",
        "amendment_note": (
            "Amended from Nanbeige4.3-3B to Nanbeige4.2-3B @ b82e54bd so this experiment is the exact "
            "prospective test of Astra BAE-CONFORMAL-01 frozen predictions (3036475f / e6d14ff7): "
            "Dense wins at 256 B, PCA at 512 B, with weak coupled advantage over SAE. Nanbeige4.3-3B "
            "is reserved as a separate replication."
        ),
        "phase_status": (
            "WP1_HARNESS_LOCKED_AWAITING_ASTRA_CONFORMAL_PREDICTION_FREEZE"
            if not astra_ok
            else "WP1_LOCKED_AND_ASTRA_INTEGRATED_READY_FOR_EXCLUSIVE_GPU"
        ),
        "prospective_nanbeige_opened": False,
        "confirmation_cohort_opened": False,
        "base_weight_updates": 0,
        "canonical_checkpoint": {
            "repo": CANONICAL_HF_REPO,
            "revision": CANONICAL_HF_REVISION,
            "lock_sha256": lock_doc["lock_sha256"],
        },
        "pins": {
            "astra_conformal_01_freeze_commit": ASTRA_FREEZE_COMMIT_SHA,
            "astra_conformal_01_report_commit": ASTRA_REPORT_COMMIT_SHA,
            "bae04_inky_commit": "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede",
            "basil_bae01_commit": "da63520fbf4af789da38ca18f725269663fd3712",
            "qwen_bae03_commit": "a43a67314de04ad2c67d409cde6724f998d4907e",
            "gauge05_commit": "6352667aa22181283794f6631d0a584fad0ed58f",
            "lsa_calculus_commit": "MoralityLabAI/LoopedTransformers@47c7b70d253388e5331cae42bef77bf92ffc7e34",
        },
        "stagecraft_4way_seed_band": split_manifest["seed_band"],
        "stagecraft_split_counts": {k: v["n_roots"] for k, v in split_manifest["splits"].items()},
        "protected_sealed_reserves_untouched": list(PROTECTED_SEALED_RESERVES),
        "astra_conformal_prediction_gate": astra_info,
        "observer_tournament_arms": {
            "primary_target": "R=2 native full stack exits [p0_L21_norm, p1_L21_norm] (simultaneous + Pass-0 continuation)",
            "secondary_target": "R=4 half-stack aligned trajectory [p0_L10, p0_L21_norm, p1_L10, p1_L21_norm] (Inkling transfer check)",
            "equal_wire_byte_budgets_B": [256, 512],
            "matched_param_flop_tier_included": True,
            "core_arms": [
                "sae_per_visit",
                "pca_traj",
                "pca_per_visit",
                "bae_dense",
                "bae_dense_nogramian",
                "sct_bae",
                "bae_looped_fwd_only",
                "looped_bibae",
                "positron_flat_lin",
                "sae_topk_vjp_head",
                "ctrl_shuffled_visit",
                "ctrl_random_haar",
                "ctrl_random_k_sham",
            ],
            "separately_preregistered_experimental_arm": {
                "name": "c_bae_experimental",
                "enabled": bool(astra_info["c_bae_enabled"]),
                "activation_rule": "Enabled ONLY if Astra's conformal-distortion derivation is frozen and passes qualification.",
            },
        },
        "wp4_live_verification_rules": {
            "metrics": [
                "full_vocab_tv",
                "tangent_fidelity_Fc_and_cos",
                "counterfactual_margin_recovery_vs_full_state_ceiling",
                "specificity_off_target_decoy_and_rewrite_invariance",
                "true_semantic_flips_on_verified_answers_and_rewrites",
            ],
            "zero_test_time_backward": True,
            "separate_classification_competence_and_output_confidence_controls": [
                "classification_competence_accuracy",
                "conf_margin_top12",
                "conf_p_top1",
                "conf_neg_entropy",
            ],
            "no_general_reliability_or_safety_extrapolation_from_intervention_fidelity": True,
        },
        "resource_and_feasibility_policy": {
            "scheduler": "vramorama (one exclusive measured holding lease)",
            "max_commit_pct": 92,
            "zero_vram_spill_required": True,
            "no_silent_quantized_gradient_fallback": True,
            "if_bf16_backward_exceeds_16gib": "Return measured receipts/bf16_feasibility_blocker.json and halt.",
            "current_gate_decision": gate_rec["gate_decision"],
        },
        "locked_receipt_sha256s": receipt_hashes,
        "cpu_dry_run_passed": bool(
            dry_run["vjp_fd_parity_passed"]
            and dry_run["identity_splice_max_logit_diff"] == 0.0
            and dry_run["weights_bit_identical"]
            and (not dry_run["torch_cuda_initialized"])
        ),
        "wp2_cross_arch_backtest": wp2_cal["backtest_summary"],
    }
    canon = json.dumps(prereg, indent=2, sort_keys=True).encode("utf-8")
    prereg["preregistration_sha256"] = hashlib.sha256(canon).hexdigest()
    (HERE / "PREREGISTRATION.json").write_text(
        json.dumps(prereg, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    _ = cost_doc
    return prereg


if __name__ == "__main__":
    p = build_all_wp1_artifacts()
    print(f"PREREGISTRATION.json locked sha256={p['preregistration_sha256']}")
    print(f"phase_status={p['phase_status']}")
    print(f"cpu_dry_run_passed={p['cpu_dry_run_passed']} wp2_backtest={p['wp2_cross_arch_backtest']}")
