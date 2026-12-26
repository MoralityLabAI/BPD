#!/usr/bin/env python3
"""BAE-05-NANBEIGE WP1: Checkpoint SHA Lock, True Visit Mapping, LSA & Astra Gate.

Freezes:
  1. Canonical Hugging Face revision `Nanbeige/Nanbeige4.3-3B @ 1839e48bbb22c1991b1b7ff53122a26d981fc82d`
     with exact file sizes and SHA-256 digests for all model/tokenizer/code files.
  2. Exact 2-pass visit mapping derived from `modeling_nanbeige.py` (`P_0 R_22^2 C_0 + InterLoopRMSNorm`,
     22 physical layers x 2 loops = 44 logical visits, `skip_loop_final_norm = false`,
     Markovian inter-loop boundary `h^(1) = RMSNorm(F_22(h^(0)))`, zero cross-pass skip states).
  3. Exact LSA typed architecture comparison across Basil-1B (BAE-01), Qwen3.5-0.8B (BAE-03),
     Inkling-2-Mini (BAE-04-INKY), and Nanbeige4.3-3B (BAE-05).
  4. Locked observation/intervention sites and fail-closed Astra conformal-distortion gate
     (`ASTRA_CONFORMAL_PREDICTION_SLOT.json`) blocking prospective Nanbeige runs until Astra's
     conformal-distortion prediction is formally frozen and integrated.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

# =============================================================================
# 1. Canonical Checkpoint Lock (`Nanbeige/Nanbeige4.3-3B`)
# =============================================================================

CANONICAL_HF_REPO = "Nanbeige/Nanbeige4.3-3B"
CANONICAL_HF_REVISION = "1839e48bbb22c1991b1b7ff53122a26d981fc82d"

# Exact canonical SHA-256 digests verified against HF commit 1839e48bbb22c1991b1b7ff53122a26d981fc82d
# Note: commit df3a5efdaaf6 (#7) removed unused _cos_cached/_sin_cached buffers saving 5.50 GiB BF16 VRAM,
# and commit 2840e39d4ab7 (#11) fixed transformers 5.x compatibility, RoPE meta-init NaN, and multi-loop KV cache.
CANONICAL_CHECKPOINT_FILES: dict[str, dict[str, Any]] = {
    "config.json": {
        "bytes": 1063,
        "sha256": "350d5eb349adc6b8c55d9cea729680357742bca0f272436e69d13fa6d7c5393d",
    },
    "configuration_nanbeige.py": {
        "bytes": 10326,
        "sha256": "525b87d8d24b971915c0e13d626178a719759b85c2919d3f30ec3f85273d5adb",
    },
    "generation_config.json": {
        "bytes": 187,
        "sha256": "68c690ce23efb6caae30c006ff3c1efd826297ff1df4338c04f7ac6f685d8746",
    },
    "modeling_nanbeige.py": {
        "bytes": 90129,
        "sha256": "81fb8a49e9ba1f3d4f667b064338b819c20dba62cde80852be892ee938d455bd",
    },
    "model.safetensors.index.json": {
        "bytes": 16519,
        "sha256": "736e328f9f487891967582308f0f3fa79e9115447dbead79e0d9342ee630486c",
    },
    "model-00001-of-00002.safetensors": {
        "bytes": 4998795368,
        "sha256": "77c7bb12fccd97c6a8df862029a2433519b4d183222450f8f0627dcd7420fe5f",
    },
    "model-00002-of-00002.safetensors": {
        "bytes": 3340829360,
        "sha256": "eb7d0fdba95d4491c6da9473099b5143964d398a0c68510def3ac0c3027b2405",
    },
    "tokenizer.json": {
        "bytes": 18450979,
        "sha256": "1d858a0fc007f22af6ae18bfa1ae52d30e398aa9cd1ea06e7777176869346a3f",
    },
    "tokenizer.model": {
        "bytes": 2782298,
        "sha256": "fb41d04798b714520a9b075727b226538b7330254299062742c50ec8374bc36",
    },
    "tokenizer_config.json": {
        "bytes": 11088,
        "sha256": "e4aeed7be22ab77857e9ceb8e99b3ac5c5156660622269dd44363f8932eaa69d",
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
    "model_type": "nanbeige",
    "architectures": ["NanbeigeForCausalLM"],
    "dtype": "bfloat16",
    "bf16_weight_bytes": 8_339_601_408,
    "bf16_weight_gib": round(8_339_601_408 / (1024**3), 4),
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
    "rope_theta": 120_000_000.0,
    "skip_loop_final_norm": False,
    "tie_word_embeddings": False,
    "use_cache_required_for_exact_eval": False,
    # Verified exact single-token answer IDs after prompt suffix "Answer:\n":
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
    """Exact 44-visit execution schedule of Nanbeige4.3-3B (`P_0 R_22^2 C_0 + InterLoopRMSNorm`)."""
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


# Locked observation & intervention sites for BAE-05-NANBEIGE
LOCKED_INTERVENTION_SITES: dict[str, Any] = {
    "primary_2pass_aligned_trajectory": {
        "description": (
            "Direct 2-pass structural counterpart to Inkling BAE-04 [B1, B2] x 3 passes: "
            "two half-stack checkpoints per loop (H1=layer 10 output, H2=layer 21 post-RMSNorm output) "
            "across both loops (loop 0 & loop 1) -> shape [N, P=2, 2*D=6144], or 4-visit view [N, 4, D=3072]."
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
            "loop-0 exit (model.norm call 0) to isolate RMSNorm projective radial contraction + "
            "diagonal weight anisotropy from transformer-block Jacobian conformal distortion."
        ),
        "pre_norm_site": {"module": "model.layers[21]", "call_idx": 0, "visit_idx": 21},
        "post_norm_site": {"module": "model.norm", "call_idx": 0, "visit_idx": 21},
        "loop1_pre_norm_site": {"module": "model.layers[21]", "call_idx": 1, "visit_idx": 43},
        "loop1_post_norm_site": {"module": "model.norm", "call_idx": 1, "visit_idx": 43},
    },
    "functional_early_vs_late_single_sites": {
        "description": (
            "Because Nanbeige4.3 is P_0 R_22^2 C_0 (no dedicated prelude/coda weights), "
            "early Pass-0 (v=5) vs loop-0 exit (v=21_norm) vs late Pass-1 readout (v=43_norm) "
            "tests functional prelude/coda differentiation under shared weights."
        ),
        "early_pass0": {"module": "model.layers[5]", "call_idx": 0, "visit_idx": 5},
        "mid_loop0_boundary": {"module": "model.norm", "call_idx": 0, "visit_idx": 21},
        "late_pass1_readout": {"module": "model.norm", "call_idx": 1, "visit_idx": 43},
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
    "nanbeige43_3b_bae05": {
        "pinned_commit": "HF:Nanbeige/Nanbeige4.3-3B@1839e48bbb22c1991b1b7ff53122a26d981fc82d",
        "lsa_schedule": "P0 R22^2 C0 + InterLoopRMSNorm",
        "clocks": ["recurrent_loop_p in {0,1} x phys_layer l in {0..21} (no diffusion clock)"],
        "hidden_size": 3072,
        "physical_layers": 22,
        "executed_layers": 44,
        "loop_passes": 2,
        "prelude_layers": 0,
        "coda_layers": 0,
        "cross_pass_residual_type": "Markovian full-stack loop with mandatory InterLoopRMSNorm reset (skip_loop_final_norm=False)",
        "inter_loop_rmsnorm_reset": True,
        "attention_residual_memory_blocks": 0,
    },
}


# =============================================================================
# 3. Fail-Closed Checkpoint Verifier & Astra Conformal-Distortion Gate
# =============================================================================

def verify_checkpoint_directory(
    model_dir: Path,
    *,
    verify_weight_shards: bool = True,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification against canonical HF revision 1839e48bbb22."""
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
    """Canonical schema for Astra's conformal-distortion prediction & C-BAE qualification lock."""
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
            "qualification_notes": (
                "C-BAE is held as a separately preregistered experimental arm slot and will ONLY "
                "be enabled once Astra's conformal-distortion derivation is frozen, hashed, and passes "
                "mathematical + unit-test qualification."
            ),
        },
        "gate_policy": (
            "HARD WP1 GATE: Prospective Nanbeige4.3-3B GPU evaluation (WP2 Nanbeige geometry, "
            "WP3 tournament, WP4 live verification) MUST remain strictly locked (`exit 2`) until "
            "Astra's conformal-distortion prediction is integrated and frozen here."
        ),
    }


def validate_astra_prediction_gate(slot_path: Path) -> tuple[bool, dict[str, Any]]:
    """Fail-closed validation of Astra's frozen conformal-distortion prediction gate."""
    if not slot_path.is_file():
        return False, {
            "gate_passed": False,
            "reason": "astra_prediction_file_missing",
            "c_bae_enabled": False,
        }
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
    status_ok = doc.get("status") == "FROZEN_AND_VERIFIED"
    locked_ok = bool(doc.get("locked_before_nanbeige_prospective_run"))
    auth_ok = bool(doc.get("prospective_nanbeige_authorized"))
    fields_ok = all(x is not None and str(x).strip() != "" for x in required_non_null)
    sha_ok = isinstance(doc.get("prediction_sha256"), str) and len(doc["prediction_sha256"]) == 64

    passed = bool(status_ok and locked_ok and auth_ok and fields_ok and sha_ok)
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
    """Emit WP1 checkpoint/LSA/visit lock and Astra gate slot receipts (CPU-only, zero GPU)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    visits = build_nanbeige_visit_mapping()
    lock_doc = {
        "schema": "bae05-wp1-checkpoint-lsa-visit-lock-v1",
        "canonical_hf_repo": CANONICAL_HF_REPO,
        "canonical_hf_revision": CANONICAL_HF_REVISION,
        "canonical_files": CANONICAL_CHECKPOINT_FILES,
        "architecture": NANBEIGE_ARCH,
        "lsa_cross_architecture_table": LSA_CROSS_ARCHITECTURE_TABLE,
        "locked_intervention_sites": LOCKED_INTERVENTION_SITES,
        "visit_mapping_44": visits,
        "local_checkpoint_preflight_audit_note": {
            "pre_existing_local_copy_revision": "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de",
            "finding_1_shard1_sha_mismatch": (
                "Pre-existing local shard-1 SHA 5c247415... != canonical HF LFS SHA 77c7bb12... "
                "(shard-2 eb7d0fdb... and tokenizer.json 1d858a0f... matched)."
            ),
            "finding_2_modeling_py_vram_savings": (
                "Pre-existing local modeling_nanbeige.py (b680e549...) still registers unused "
                "_cos_cached/_sin_cached buffers (~5.50 GiB BF16 VRAM). Canonical HF 1839e48bbb22 "
                "modeling_nanbeige.py (81fb8a49...) removes those buffers (#7) and fixes transformers 5.x "
                "RoPE meta-init (#11)."
            ),
            "remediation_policy": (
                "Fail-closed SHA-256 verification refuses any unverified/corrupted shard or pre-#7 "
                "modeling_nanbeige.py; clean snapshot of 1839e48bbb22 is required before live GPU execution."
            ),
        },
    }
    lock_bytes = json.dumps(lock_doc, indent=2, sort_keys=True).encode("utf-8")
    lock_doc["lock_sha256"] = hashlib.sha256(lock_bytes).hexdigest()
    (out_dir / "wp1_checkpoint_lsa_lock.json").write_text(
        json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    astra_path = out_dir / "ASTRA_CONFORMAL_PREDICTION_SLOT.json"
    if not astra_path.exists():
        astra_doc = default_astra_prediction_slot()
        astra_path.write_text(
            json.dumps(astra_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    return lock_doc


if __name__ == "__main__":
    doc = write_wp1_lock_receipts()
    print(f"Wrote WP1 checkpoint/LSA lock sha256={doc['lock_sha256'][:16]} (44 visits, 2 loops)")
