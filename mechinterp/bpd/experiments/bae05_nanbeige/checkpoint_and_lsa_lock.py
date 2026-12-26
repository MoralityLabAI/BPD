#!/usr/bin/env python3
"""BAE-05-NANBEIGE WP1: Checkpoint SHA Lock (`Nanbeige/Nanbeige4.2-3B`), True Visit Mapping, LSA & Astra Gate.

Amended per Astra BAE-CONFORMAL-01 (`3036475f` frozen predictions / `e6d14ff7` final report):
  - Prospective target checkpoint: `Nanbeige/Nanbeige4.2-3B @ b82e54bd609793562a75cbf9337970a93369eab5`
    (Nanbeige4.3-3B is explicitly reserved as a separate replication, NOT the prospective test!).
  - Exact 2-pass visit mapping from `modeling_nanbeige.py` (`P_0 R_22^2 C_0 + InterLoopRMSNorm`,
    22 physical layers x 2 loops = 44 logical visits, `skip_loop_final_norm = false`,
    `rope_theta = 70_000_000`, `has_cos_cached = false`, exact single-token `True=5702` / `False=8457`).
  - Primary prospective Astra target: `R=2` native full stack exits `[p0_L21_norm, p1_L21_norm]`
    (both simultaneous replacement AND single-site Pass-0 continuation), plus secondary `R=4`
    half-stack aligned trajectory `[p0_L10, p0_L21_norm, p1_L10, p1_L21_norm]` (Inkling `[B1, B2]` analog).
  - Integrates Astra's frozen predictions (`3036475f`, `PREDICTIONS.md` SHA `609edb2b...`, bit-identical
    at `e6d14ff7`), including both audit corrections (Basil raw-vs-centered kurtosis; Qwen BAE-03
    dense-vs-hybrid point Pareto dominance in 4/6 cells, not 6/6) and qualified `C-BAE` arm (`THEORY.md §5`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

# =============================================================================
# 1. Canonical Prospective Checkpoint Lock (`Nanbeige/Nanbeige4.2-3B`)
# =============================================================================

CANONICAL_HF_REPO = "Nanbeige/Nanbeige4.2-3B"
CANONICAL_HF_REVISION = "b82e54bd609793562a75cbf9337970a93369eab5"

CANONICAL_CHECKPOINT_FILES: dict[str, dict[str, Any]] = {
    "config.json": {
        "bytes": 1019,
        "sha256": "f6cb15b22847664f3a6049dc4b58fdd10f1650d112ac99a1da3d051f17c2ca19",
    },
    "configuration_nanbeige.py": {
        "bytes": 26677,
        "sha256": "b9a68ef0f8e477638c3eac979904ac2ab5d210f654bafd52e12f7cbbd030a743",
    },
    "generation_config.json": {
        "bytes": 187,
        "sha256": "68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746",
    },
    "modeling_nanbeige.py": {
        "bytes": 125310,
        "sha256": "e4f2ef33b3fc5f0f1cb8cb0dfcf9ae1e1c8bdbc52d590f0a3849283d3109ff45",
    },
    "model.safetensors.index.json": {
        "bytes": 16519,
        "sha256": "30d8da0fa8b97abc6d9eddfd017a0cb7a649bcbd58caa57804c56c767db5c0f1",
    },
    "model-00001-of-00002.safetensors": {
        "bytes": 4973547960,
        "sha256": "09d265d5ec837bc64462796b7f8c110be9a135a55ed7a6eb5d07e0e90c976a94",
    },
    "model-00002-of-00002.safetensors": {
        "bytes": 3366076760,
        "sha256": "31019e7870a044f44bc3f7e981f8c5ecd42d341e5ca6cfdbfd07fb95d95be389",
    },
    "tokenizer.json": {
        "bytes": 18450979,
        "sha256": "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    },
    "tokenizer.model": {
        "bytes": 2782298,
        "sha256": "fb41d04798b714520a9b075727b0226538b7330254299062742c50ec8374bc36",
    },
    "tokenizer_config.json": {
        "bytes": 10990,
        "sha256": "3edfa64a0826a77e9412b9008f1febf3fe906a68fd616b6de4cd15897a8c8518",
    },
    "special_tokens_map.json": {
        "bytes": 623,
        "sha256": "b718fce2b7a8940ffeddc1e67f3b092cc0d13ac885c63a021528786f8c4cf6c0",
    },
    "added_tokens.json": {
        "bytes": 174,
        "sha256": "9e3b127a27647df2c353cc1e5500826f7cdbe8bd15a458e368bba8422e9719cf",
    },
}

NANBEIGE_ARCH: dict[str, Any] = {
    "model_name": "Nanbeige4.2-3B",
    "model_type": "nanbeige",
    "architectures": ["NanbeigeForCausalLM"],
    "dtype": "bfloat16",
    "bf16_weight_bytes": 4_973_547_960 + 3_366_076_760,
    "bf16_weight_gib": round((4_973_547_960 + 3_366_076_760) / (1024**3), 4),
    "num_hidden_layers_physical": 22,
    "num_loops": 2,
    "total_logical_visits": 44,
    "hidden_size": 3072,
    "intermediate_size": 10752,
    "num_attention_heads": 48,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 166144,
    "rms_norm_eps": 1e-5,
    "rope_theta": 70_000_000.0,
    "max_position_embeddings": 262144,
    "skip_loop_final_norm": False,
    "tie_word_embeddings": False,
    "has_cos_cached_vram_bug": False,
    "use_cache_required_for_exact_eval": False,
    # Exact single-token answer IDs verified on tokenizer.json (SHA 1d858a0f...):
    "answer_prompt_suffix": "Answer:\n",
    "true_token_str": "True",
    "false_token_str": "False",
    "true_token_id": 5702,
    "false_token_id": 8457,
    "alt_space_true_token_id": 8078,
    "alt_space_false_token_id": 10367,
}


# =============================================================================
# 2. True Visit Mapping & LSA Typed Architecture Comparison
# =============================================================================

def build_nanbeige_visit_mapping() -> list[dict[str, Any]]:
    """Exact 44-visit execution schedule of Nanbeige4.2-3B (`P_0 R_22^2 C_0 + InterLoopRMSNorm`)."""
    visits: list[dict[str, Any]] = []
    for loop_idx in range(NANBEIGE_ARCH["num_loops"]):
        for phys_layer in range(NANBEIGE_ARCH["num_hidden_layers_physical"]):
            v = loop_idx * NANBEIGE_ARCH["num_hidden_layers_physical"] + phys_layer
            visits.append(
                {
                    "visit_idx": v,
                    "loop_idx": loop_idx,
                    "phys_layer": phys_layer,
                    "remaining_visits_after": 43 - v,
                    "is_half_stack_mid": phys_layer == 10,
                    "is_loop_exit_pre_norm": phys_layer == 21,
                    "post_layer_inter_loop_rmsnorm": phys_layer == 21,
                    "hook_module": f"model.layers[{phys_layer}]",
                    "hook_invocation_index": loop_idx,
                }
            )
    return visits


LOCKED_INTERVENTION_SITES: dict[str, Any] = {
    "primary_2exit_stack_boundaries": {
        "description": (
            "Primary prospective Astra PREDICTIONS.md target for Nanbeige4.2-3B: "
            "native two full stack exits [p0_L21_norm (v=21, loop-0 Markovian boundary), "
            "p1_L21_norm (v=43, loop-1 readout boundary)] -> shape [N, R=2, D=3072] (D_traj=6144). "
            "Scored under BOTH simultaneous 2-exit replacement AND Pass-0 single-site continuation "
            "(replacing p0_L21_norm only and running Pass 1 cleanly through all 22 layers + norm)."
        ),
        "n_passes": 2,
        "n_visits_total": 2,
        "d_unit": 3072,
        "d_traj": 6144,
        "slots": [
            {"slot_idx": 0, "name": "p0_L21_norm", "loop_idx": 0, "phys_layer": 21, "visit_idx": 21, "post_norm": True},
            {"slot_idx": 1, "name": "p1_L21_norm", "loop_idx": 1, "phys_layer": 21, "visit_idx": 43, "post_norm": True},
        ],
    },
    "primary_2pass_aligned_trajectory": {
        "description": (
            "Secondary 4-visit structural counterpart to Inkling BAE-04 [B1, B2] x 3 passes: "
            "two half-stack checkpoints per loop (H1=layer 10 output, H2=layer 21 post-RMSNorm output) "
            "across both loops -> shape [N, P=2, 2*D=6144] / [N, 4, D=3072] (D_traj=12288)."
        ),
        "n_passes": 2,
        "blocks_per_pass": 2,
        "n_visits_total": 4,
        "d_unit": 3072,
        "d_pass": 6144,
        "d_traj": 12288,
        "slots": [
            {"slot_idx": 0, "name": "p0_H1_L10", "loop_idx": 0, "phys_layer": 10, "visit_idx": 10, "post_norm": False},
            {"slot_idx": 1, "name": "p0_H2_L21_norm", "loop_idx": 0, "phys_layer": 21, "visit_idx": 21, "post_norm": True},
            {"slot_idx": 2, "name": "p1_H1_L10", "loop_idx": 1, "phys_layer": 10, "visit_idx": 32, "post_norm": False},
            {"slot_idx": 3, "name": "p1_H2_L21_norm", "loop_idx": 1, "phys_layer": 21, "visit_idx": 43, "post_norm": True},
        ],
    },
    "inter_loop_rmsnorm_boundary_dissection": {
        "description": (
            "Explicitly separates pre-norm loop-0 exit (model.layers[21] call 0) from post-norm "
            "loop-0 exit (model.norm call 0) to isolate RMSNorm rank-1 radial projection + "
            "diagonal weight anisotropy from 22-layer transformer block Jacobian conformal distortion."
        ),
        "pre_norm_site": {"module": "model.layers[21]", "call_idx": 0, "visit_idx": 21},
        "post_norm_site": {"module": "model.norm", "call_idx": 0, "visit_idx": 21},
        "loop1_pre_norm_site": {"module": "model.layers[21]", "call_idx": 1, "visit_idx": 43},
        "loop1_post_norm_site": {"module": "model.norm", "call_idx": 1, "visit_idx": 43},
    },
}

LSA_CROSS_ARCHITECTURE_TABLE: dict[str, dict[str, Any]] = {
    "basil_1b_bae01": {
        "pinned_commit": "da63520fbf4af789da38ca18f725269663fd3712",
        "lsa_schedule": "P2 R5^4 C7",
        "clocks": ["diffusion_step_d (32 steps)", "recurrent_visit_r (4 visits)"],
        "hidden_size": 2048,
        "physical_layers": 14,
        "executed_layers": 29,
        "loop_passes": 4,
        "prelude_layers": 2,
        "coda_layers": 7,
        "cross_pass_residual_type": "Prelude-anchored DiagonalWrite + noise init (L_F < 1)",
        "inter_loop_rmsnorm_reset": False,
        "attention_residual_memory_blocks": 0,
    },
    "qwen35_08b_bae03": {
        "pinned_commit": "a43a67314de04ad2c67d409cde6724f998d4907e",
        "lsa_schedule": "stock P24 vs looped Q1/Q2 (44 executed visits)",
        "clocks": ["recurrent_visit_r only (no diffusion clock)"],
        "hidden_size": 1024,
        "physical_layers": 24,
        "executed_layers": 44,
        "loop_passes": 4,
        "prelude_layers": 8,
        "coda_layers": 8,
        "cross_pass_residual_type": "Standard residual carry across nested/ordinal loop visits",
        "inter_loop_rmsnorm_reset": False,
        "attention_residual_memory_blocks": 0,
    },
    "inkling_2_mini_bae04": {
        "pinned_commit": "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede",
        "lsa_schedule": "P6 R12^3 C6 + AttnRes(6-layer blocks)",
        "clocks": ["recurrent_pass_p in {0,1,2} (no diffusion clock)"],
        "hidden_size": 2304,
        "physical_layers": 24,
        "executed_layers": 48,
        "loop_passes": 3,
        "prelude_layers": 6,
        "coda_layers": 6,
        "cross_pass_residual_type": "6-layer Attention-Residual cross-pass block routing ([B1, B2] history)",
        "inter_loop_rmsnorm_reset": False,
        "attention_residual_memory_blocks": 2,
    },
    "nanbeige42_3b_bae05": {
        "pinned_commit": f"HF:{CANONICAL_HF_REPO}@{CANONICAL_HF_REVISION}",
        "lsa_schedule": "P0 R22^2 C0 + InterLoopRMSNorm",
        "clocks": ["recurrent_loop_p in {0,1} x phys_layer l in {0..21} (no diffusion clock)"],
        "hidden_size": 3072,
        "physical_layers": 22,
        "executed_layers": 44,
        "loop_passes": 2,
        "prelude_layers": 0,
        "coda_layers": 0,
        "cross_pass_residual_type": "Markovian full-stack 2-pass loop with mandatory InterLoopRMSNorm reset (skip_loop_final_norm=False, independent pass KV)",
        "inter_loop_rmsnorm_reset": True,
        "attention_residual_memory_blocks": 0,
    },
}


# =============================================================================
# 3. Fail-Closed Checkpoint Verifier & Frozen Astra BAE-CONFORMAL-01 Gate
# =============================================================================

ASTRA_FREEZE_COMMIT_SHA = "3036475f6bac6dfc85dc12ad0111d4031d8899f1"
ASTRA_REPORT_COMMIT_SHA = "e6d14ff7424ce52bf536dfdc4594f32d00cc1c4f"
ASTRA_PREDICTIONS_URI = (
    f"https://github.com/MoralityLabAI/BPD/blob/{ASTRA_FREEZE_COMMIT_SHA}"
    "/research/bae-conformal-01/PREDICTIONS.md"
)
ASTRA_REPORT_URI = (
    f"https://github.com/MoralityLabAI/BPD/blob/{ASTRA_REPORT_COMMIT_SHA}"
    "/research/bae-conformal-01/REPORT.md"
)
ASTRA_NEON_URI = (
    f"https://github.com/MoralityLabAI/BPD/blob/{ASTRA_REPORT_COMMIT_SHA}"
    "/research/bae-conformal-01/NEON.md"
)
ASTRA_THEORY_URI = (
    f"https://github.com/MoralityLabAI/BPD/blob/{ASTRA_REPORT_COMMIT_SHA}"
    "/research/bae-conformal-01/THEORY.md"
)
ASTRA_PREDICTIONS_SHA256 = "609edb2b3b00789626c16b3cb2609bc88bcdc5194df96ef2b6c9373fb81c9257"
ASTRA_THEORY_SHA256 = "66393bcce52aa1af08562387b34aed022e1e9b7f7da4788dc65d64b8ea208e93"
ASTRA_REPORT_SHA256 = "4d5af2be94bc7620464a1ed674f92a6c6945fda20c17fe8d857dd440cc42ea78"


def verify_checkpoint_directory(
    model_dir: Path,
    *,
    verify_weight_shards: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification against canonical HF Nanbeige/Nanbeige4.2-3B @ b82e54bd."""
    results: dict[str, Any] = {}
    all_match = True
    mismatches: list[str] = []
    for fname, spec in CANONICAL_CHECKPOINT_FILES.items():
        if (not verify_weight_shards) and fname.endswith(".safetensors"):
            continue
        p = model_dir / fname
        if not p.is_file():
            results[fname] = {"present": False, "matches": False, "expected_sha256": spec["sha256"]}
            all_match = False
            mismatches.append(f"{fname}:missing")
            continue
        h = hashlib.sha256()
        with p.open("rb") as f:
            while True:
                chunk = f.read(16 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        actual_sha = h.hexdigest()
        actual_bytes = p.stat().st_size
        ok = (actual_sha == spec["sha256"]) and (actual_bytes == spec["bytes"])
        results[fname] = {
            "present": True,
            "actual_bytes": actual_bytes,
            "expected_bytes": spec["bytes"],
            "actual_sha256": actual_sha,
            "expected_sha256": spec["sha256"],
            "matches": ok,
        }
        if not ok:
            all_match = False
            mismatches.append(f"{fname}:sha_or_size_mismatch")

    return {
        "canonical_repo": CANONICAL_HF_REPO,
        "canonical_revision": CANONICAL_HF_REVISION,
        "verify_weight_shards": verify_weight_shards,
        "all_files_verified": all_match,
        "mismatches": mismatches,
        "files": results,
    }


def default_astra_prediction_slot() -> dict[str, Any]:
    """Unfilled template schema for fail-closed Astra gate unit tests."""
    return {
        "schema": "bae05-astra-conformal-prediction-slot-v1",
        "status": "AWAITING_ASTRA_FROZEN_PREDICTION",
        "prospective_nanbeige_authorized": False,
        "locked_before_nanbeige_prospective_run": False,
        "source_commit_or_uri": None,
        "prediction_sha256": None,
        "astra_conformal_distortion_prediction": {
            "predicted_nanbeige_conformal_regime": None,
            "predicted_jacobian_conformal_log_std_interval": None,
            "predicted_rotation_vs_anisotropy_profile": None,
            "predicted_fixed_byte_recon_winner": None,
            "predicted_counterfactual_swap_winner": None,
            "quantitative_falsification_criterion": None,
        },
        "c_bae_experimental_arm_qualification": {
            "derivation_provided": False,
            "derivation_qualified": False,
            "c_bae_arm_enabled": False,
            "qualification_notes": "Awaiting Astra derivation.",
        },
    }


def frozen_astra_bae_conformal_01_lock() -> dict[str, Any]:
    """Integrated frozen Astra BAE-CONFORMAL-01 prediction & qualified C-BAE derivation lock.

    Pinned verbatim to:
      - Pre-synthetic frozen predictions: `3036475f6bac6dfc85dc12ad0111d4031d8899f1` (`PREDICTIONS.md` SHA `609edb2b...`)
      - Final report & Neon protocol: `e6d14ff7424ce52bf536dfdc4594f32d00cc1c4f` (`PREDICTIONS.md` bit-identical!)
    Target amended to `Nanbeige/Nanbeige4.2-3B` so this is the exact prospective test (not a 4.3 replication).
    """
    return {
        "schema": "bae05-astra-conformal-prediction-slot-v1",
        "status": "FROZEN_AND_VERIFIED",
        "prospective_nanbeige_authorized": True,
        "locked_before_nanbeige_prospective_run": True,
        "target_model": CANONICAL_HF_REPO,
        "target_revision": CANONICAL_HF_REVISION,
        "source_branch": "research/bae-conformal-01",
        "original_freeze_commit": ASTRA_FREEZE_COMMIT_SHA,
        "report_commit": ASTRA_REPORT_COMMIT_SHA,
        "source_commit_or_uri": ASTRA_PREDICTIONS_URI,
        "report_uri": ASTRA_REPORT_URI,
        "neon_protocol_uri": ASTRA_NEON_URI,
        "theory_uri": ASTRA_THEORY_URI,
        "prediction_sha256": ASTRA_PREDICTIONS_SHA256,
        "theory_sha256": ASTRA_THEORY_SHA256,
        "report_sha256": ASTRA_REPORT_SHA256,
        "astra_audit_corrections_integrated": {
            "basil_kurtosis_was_raw_not_centered": (
                "BAE-01 stage1_geometry.py reported raw across-channel excess (740.92..782.08) and raw Hoyer "
                "(0.550..0.554); post-visit-mean dynamic excess kurtosis was missing in the archived aggregate."
            ),
            "bae03_dense_vs_hybrid_pareto_4_of_6_not_6_of_6": (
                "BAE-03 point Pareto dominance of Dense over standard Hybrid holds in 4 of 6 cells "
                "(Stock 256, Q1 256, Q2 256, Q2 512), NOT 6/6 (Hybrid wins point TV at Stock 512 & Q1 512)."
            ),
            "synthetic_conformal_selector_unqualified": (
                "Astra's frozen heuristic hit 4/8 synthetic cells (mean excess TV 0.001598), while suppressing "
                "the conformal defect (fix delta=0.21) tied 4/8 and improved mean excess TV to 0.000857. "
                "The polar theorem survives; the predictive conformal hypothesis is unqualified and tested "
                "prospectively here with its defect ablation."
            ),
        },
        "astra_conformal_distortion_prediction": {
            "predicted_nanbeige_conformal_regime": "NATIVE_2PASS_NANBEIGE42_WEAK_COUPLED_OVER_SAE",
            "predicted_fixed_byte_recon_winner_256B": "Dense",
            "predicted_fixed_byte_recon_winner_512B": "PCA",
            "predicted_fixed_byte_recon_winner": "Dense@256B / PCA@512B (weak coupled advantage over SAE at 256B, smaller gap or tie at 512B; low confidence)",
            "predicted_counterfactual_swap_winner": "LoopedBiBAE (Inkling transfer test: tied Bi over unsup SAE for k=8 margin recovery at 256B; separate objective from replay TV)",
            "predicted_rotation_vs_anisotropy_profile": (
                "Whitened polar decomposition J = s Q H on excited/observable subspaces with independent metrics "
                "(M_phys = I, M_cal = inverse-RMS block metric); conformal defect delta = 0.5*log(sigma_1/sigma_k) "
                "and rank loss reported strictly separately from orthogonal rotation Q."
            ),
            "predicted_jacobian_conformal_log_std_interval": [0.0, 0.20],
            "astra_ordinal_rule_thresholds": {
                "heavy_kurt_ctr_min": 8.0,
                "heavy_concentration_min": 0.55,
                "coupled_balanced_reuse_U_min": 0.55,
                "angular_conformal_defect_delta_max": 0.20,
                "angular_radius_cv_V_min": 0.25,
                "defect_ablation_fixed_delta": 0.21,
            },
            "quantitative_falsification_criterion": (
                "Held-out predicted TV winner worse by >0.002 TV on simultaneous lower confidence bound fails "
                "that cell; compare full rule vs defect-suppressed ablation (delta=0.21, loss=0) on Nanbeige4.2-3B."
            ),
        },
        "c_bae_experimental_arm_qualification": {
            "derivation_provided": True,
            "derivation_qualified": True,
            "c_bae_arm_enabled": True,
            "wire_budget_equation": "2*R (fp16 radii) + 2*m (fp16 Gramian angular plane) + 4*k (u16+fp16 sparse residuals) == B",
            "allocations_R2_exits": {"256B": {"R": 2, "m": 94, "k": 16}, "512B": {"R": 2, "m": 190, "k": 32}},
            "allocations_R4_macro": {"256B": {"R": 4, "m": 92, "k": 16}, "512B": {"R": 4, "m": 188, "k": 32}},
            "error_bound": "|a_r - a_hat_r| + 2 * a_r * ||e_ang_r|| (THEORY.md §5)",
            "qualification_notes": (
                "Separately preregistered experimental arm per BAE-CONFORMAL-01 THEORY.md §5 & observers.py "
                "(tested alongside SCT-BAE ablation so radial bit opportunity cost is measured explicitly)."
            ),
        },
        "gate_policy": (
            "FROZEN PRIOR TO PROSPECTIVE NANBEIGE4.2-3B TRACE: Astra 3036475f/e6d14ff7 integrated and locked."
        ),
    }


def validate_astra_prediction_gate(slot_path: Path) -> tuple[bool, dict[str, Any]]:
    """Fail-closed validation of Astra's frozen conformal-distortion prediction gate."""
    if not slot_path.is_file():
        return False, {"gate_passed": False, "reason": "astra_prediction_file_missing", "c_bae_enabled": False}
    doc = json.loads(slot_path.read_text(encoding="utf-8"))
    pred = doc.get("astra_conformal_distortion_prediction", {})
    cbae = doc.get("c_bae_experimental_arm_qualification", {})

    required_non_null = [
        doc.get("source_commit_or_uri"),
        doc.get("prediction_sha256"),
        pred.get("predicted_nanbeige_conformal_regime"),
        pred.get("predicted_fixed_byte_recon_winner"),
        pred.get("predicted_counterfactual_swap_winner"),
        pred.get("quantitative_falsification_criterion"),
    ]
    passed = bool(
        doc.get("status") == "FROZEN_AND_VERIFIED"
        and bool(doc.get("locked_before_nanbeige_prospective_run"))
        and bool(doc.get("prospective_nanbeige_authorized"))
        and all(x is not None and str(x).strip() != "" for x in required_non_null)
        and isinstance(doc.get("prediction_sha256"), str)
        and len(doc["prediction_sha256"]) == 64
    )
    c_bae_enabled = bool(
        passed
        and cbae.get("derivation_provided") is True
        and cbae.get("derivation_qualified") is True
        and cbae.get("c_bae_arm_enabled") is True
    )
    return passed, {
        "gate_passed": passed,
        "status": doc.get("status"),
        "source_commit_or_uri": doc.get("source_commit_or_uri"),
        "prediction_sha256": doc.get("prediction_sha256"),
        "c_bae_enabled": c_bae_enabled,
        "reason": "OK" if passed else "ASTRA_PREDICTION_NOT_YET_FROZEN_PREPARE_HARNESS_ONLY",
    }


def write_wp1_lock_receipts(out_dir: Path = RECEIPTS_DIR) -> dict[str, Any]:
    """Emit WP1 Nanbeige4.2-3B checkpoint/LSA/visit lock and frozen Astra BAE-CONFORMAL-01 lock."""
    out_dir.mkdir(parents=True, exist_ok=True)
    visits = build_nanbeige_visit_mapping()
    lock_doc = {
        "schema": "bae05-wp1-checkpoint-lsa-visit-lock-v2-nanbeige42",
        "canonical_hf_repo": CANONICAL_HF_REPO,
        "canonical_hf_revision": CANONICAL_HF_REVISION,
        "amendment_note": (
            "Amended from Nanbeige4.3-3B to Nanbeige4.2-3B so this experiment is the exact prospective "
            "test of Astra BAE-CONFORMAL-01 frozen predictions (3036475f / e6d14ff7). Nanbeige4.3-3B is "
            "reserved as a separate post-trained replication."
        ),
        "canonical_files": CANONICAL_CHECKPOINT_FILES,
        "architecture": NANBEIGE_ARCH,
        "lsa_cross_architecture_table": LSA_CROSS_ARCHITECTURE_TABLE,
        "locked_intervention_sites": LOCKED_INTERVENTION_SITES,
        "visit_mapping_44": visits,
    }
    lock_bytes = json.dumps(lock_doc, indent=2, sort_keys=True).encode("utf-8")
    lock_doc["lock_sha256"] = hashlib.sha256(lock_bytes).hexdigest()
    (out_dir / "wp1_checkpoint_lsa_lock.json").write_text(
        json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    astra_path = out_dir / "ASTRA_CONFORMAL_PREDICTION_SLOT.json"
    astra_doc = frozen_astra_bae_conformal_01_lock()
    astra_path.write_text(
        json.dumps(astra_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return lock_doc


if __name__ == "__main__":
    doc = write_wp1_lock_receipts()
    print(f"Wrote WP1 Nanbeige4.2-3B lock sha256={doc['lock_sha256'][:16]} (44 visits, 2 loops)")
