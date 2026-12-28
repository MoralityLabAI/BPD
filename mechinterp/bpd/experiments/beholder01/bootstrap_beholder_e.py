#!/usr/bin/env python3
"""BEHOLDER-E Bootstrap Registry & BEHOLDER-HIVE-01 Adversarial Schema Audit.

Strictly CPU-only (0 MiB GPU VRAM).
Reads ONLY the 5 non-sealed sibling ../bae_corpus_01/ receipts:
  1. ASTRA_MANIFEST.json
  2. data_farm_manifest.json
  3. frozen_observers_manifest.json
  4. scores/basil_observer_results.json
  5. math_corpus/geometry_and_spectra.json
ZERO reads (0 reads, 0 touches) on all 13 protected sealed reserves.

Pins all real committed BPD / LoopedTransformers / arXiv lineage anchors, executes
all 4 contributor farming adapters under receipts/sample_hive_shards/, runs a
300-case (60 valid + 240 adversarial across 10 failure/contamination modes)
fail-closed schema audit asserting 100% precision and 100% recall, and emits:
  - receipts/beholder_e_bootstrap_registry.json
  - receipts/hive_schema_adversarial_audit.json
"""
from __future__ import annotations

import copy
import json
import re
import tempfile
from pathlib import Path
from typing import Any

from contributor_adapters import (
    DEFAULT_SAMPLE_SHARDS_DIR,
    PIN_NANBEIGE_42_3B,
    build_coda_evidence_bound_report_record,
    run_all_contributor_adapters,
)
from hive_schema import (
    EXCLUDED_AND_SEALED_SEED_BANDS,
    HARD_INVARIANT_TEXT,
    PROTECTED_SEALED_RESERVES,
    REQUIRED_TEN_FIELDS,
    SCHEMA_VERSION,
    HiveSchemaError,
    canonical_json_bytes,
    pack_content_addressed_shard,
    parse_lsa_word,
    sha256_bytes,
    unpack_and_verify_shard,
    validate_hive_record,
)

THIS_DIR = Path(__file__).resolve().parent
RECEIPTS_DIR = THIS_DIR / "receipts"
SIBLING_BAE_CORPUS_DIR = THIS_DIR.parent / "bae_corpus_01"

ALLOWED_SIBLING_FILES: tuple[str, ...] = (
    "ASTRA_MANIFEST.json",
    "data_farm_manifest.json",
    "frozen_observers_manifest.json",
    "scores/basil_observer_results.json",
    "math_corpus/geometry_and_spectra.json",
)

_LOCAL_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]")


def _read_verified_sibling_json(rel_path: str) -> tuple[dict[str, Any], str, int]:
    """Read ONLY allowlisted non-sealed sibling receipts and return (data, sha256, n_bytes)."""
    if rel_path not in ALLOWED_SIBLING_FILES:
        raise ValueError(f"Refused read of non-allowlisted sibling path: {rel_path}")
    target = SIBLING_BAE_CORPUS_DIR / rel_path
    if not target.is_file():
        raise FileNotFoundError(f"Required sibling receipt missing: ../bae_corpus_01/{rel_path}")
    raw = target.read_bytes()
    return json.loads(raw.decode("utf-8")), sha256_bytes(raw), len(raw)


def _assert_hygiene_text(text: str, label: str) -> None:
    """Fail closed if any Windows drive path appears in emitted JSON text."""
    m = _LOCAL_ABS_PATH_RE.search(text)
    if m is not None:
        raise RuntimeError(f"Path hygiene violation in {label} near offset {m.start()}.")


def _write_json_lf(path: Path, payload: dict[str, Any]) -> tuple[str, int]:
    """Serialize JSON with LF line endings, verify path hygiene, write, and return (sha256, n_bytes)."""
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    _assert_hygiene_text(text, path.name)
    raw = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha256_bytes(raw), len(raw)


def _pinned_lineage_anchors() -> list[dict[str, Any]]:
    """Return all 11 real committed BPD / LoopedTransformers / arXiv lineage anchors."""
    return [
        {
            "anchor_id": "BAE-CORPUS-01",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "2fec7ecc",
            "commit_full": "2fec7ecc9a2131854a8409062e15a5d9c45b1536",
            "role": "4-arm overnight recurrent interpretability data refinery (contextual W=16, Basil dual-clock, 34 frozen observers, Astra manifest)",
            "key_measurements": {
                "local_arms_extracted": ["stock_qwen08b", "30m_q1_ord", "30m_q2_ord", "basil_1b"],
                "active_independent_roots": 512,
                "active_plays": 1952,
                "unopened_sealed_roots": 256,
                "frozen_observers_total": 34,
                "weights_unchanged_all_arms": True,
            },
        },
        {
            "anchor_id": "BAE-01",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "da63520f",
            "commit_full": "da63520fbf4af789da38ca18f725269663fd3712",
            "role": "Basil-1B (P2 R5^4 C7) dual-clock diffusion-time vs recurrent-visit readings, heavy-tail Core kurtosis jump, Tier-I readout bounds",
            "key_measurements": {
                "lsa_word": "P2 R5^4 C7",
                "d_vs_r_variance_decomp_bae01": {"d_frac": 0.8273, "r_frac": 0.0931, "dr_frac": 0.0796},
                "tier1_readout_bound_violations": 0.0,
                "conformal_accept_violate_rate": 0.0,
                "verdict": "SPARSITY_SAE_CONFIRMED_OVER_CORE_BAE_AND_LOW_NMSE_INSUFFICIENCY",
            },
        },
        {
            "anchor_id": "BAE-04-INKY",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "af1bc525",
            "commit_full": "af1bc52525befd5f9c1ffbb593944d2d3b7f1ede",
            "source_pr": "https://github.com/MoralityLabAI/BPD/pull/450",
            "role": "Frozen Inkling-2-Mini (26B/3.4B active MoE) remote NDIF 3-pass Attention-Residual visits, Stage 1-3 SAE/PCA/DenseBAE/BiBAE campaign",
            "key_measurements": {
                "lsa_word": "P6 R12^3 C6 (MoE 26B/3.4B active)",
                "b2_pass1_to_pass2_cos": 0.107,
                "stage1_coda_256b_tv_pca_vs_sae": {"pca": 0.0171, "sae": 0.0377},
                "stage3_looped_bibae_swap": {
                    "params": 599000,
                    "wire_bytes": 252,
                    "causal_fc": 0.926,
                    "margin_recovery": 0.621,
                    "full_state_ceiling": 0.700,
                    "verdict_flip_rate": 0.750,
                    "sae_unsup_verdict_flip_rate": 0.150,
                },
                "verdict": "NO_UNIVERSAL_WINNER_REGIME_AND_OBJECTIVE_SPLIT_CONFIRMED",
            },
        },
        {
            "anchor_id": "BAE-05-NANBEIGE",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "28701db7",
            "commit_full": "28701db7c2bce37c0327fed25c236ce22366d0be",
            "source_pr": "https://github.com/MoralityLabAI/BPD/pull/451",
            "role": "Frozen Nanbeige4.2-3B pass-specific calibration across 9.0x cross-loop scale jump & 83.8 deg rotation; C0 continuation requirement & non-transfer",
            "key_measurements": {
                "lsa_word": "P0 R22^2 C0 + InterLoopRMSNorm",
                "cross_loop_scale_jump_rms": {"p0_L21_norm": 0.419, "p1_L21_norm": 3.759, "ratio": 9.0},
                "cross_loop_rotation_deg": 83.8,
                "sim_2exit_ceiling_frac": {
                    "looped_bibae": 0.172,
                    "sae_per_visit": 1.010,
                    "sae_topk_vjp_head": 0.812,
                },
                "verdict": "ARCHITECTURAL_NON_TRANSFER_PREDICTED_PREFIT_BY_WP2_GEOMETRY_SELECTOR",
            },
        },
        {
            "anchor_id": "CENTIPEDE-BLC-BAE-01",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "222f55b7",
            "commit_full": "222f55b72261d89ce5fb8f55a0dedee702a22c67",
            "role": "Frozen Nanbeige4.3-3B 6-coda trajectory-space interpretability & inter-loop NanbeigeRMSNorm Jacobian dissection",
            "key_measurements": {
                "lsa_word": "P0 R22^2 C0 + InterLoopRMSNorm",
                "interloop_rmsnorm_compression_ratio": 116.54,
                "cross_loop_scale_jump_ratio": 7.74,
                "polar_transport_deg": 66.07,
                "trajectory_redundancy_ratio_6visit": 5.740,
            },
        },
        {
            "anchor_id": "POSITRON-01",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "889e4cb6",
            "commit_full": "889e4cb63f0bf2c4e7b4dcf7e986e7730e6a453b",
            "role": "Learned bidirectional interpretability: 12/12 kernel-checked Lean 4 dark-fiber theorems (K_s = ker Dq(s)), single-pass forward causal observer, 3D MAM-02 frontier",
            "key_measurements": {"lean4_theorems_verified": 12, "base_weight_updates": 0},
        },
        {
            "anchor_id": "POSITRON-02",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "be90b2fb",
            "commit_full": "be90b2fb10050a9a1693ae4078c79274c176976d",
            "role": "Grounded recurrent observability on fresh Stagecraft 3-way split, BLAKE3 disjointness witness, OOD missing-support UNKNOWN abstention & Brier calibration",
            "key_measurements": {
                "audit_checks_passed": 21,
                "in_support_brier": 0.0869,
                "selective_risk_50cov_reduction_pp": 41.7,
                "ood_missing_support_abstention": True,
            },
        },
        {
            "anchor_id": "BLC-23",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "3fea310d",
            "commit_full": "3fea310d01490f039dc803e709331f0e533ef703",
            "role": "Grounded extraction before recurrence: author-held-out cohort, 4-stage failure decomposition proving 100% Stage A/B extraction bottleneck",
            "key_measurements": {
                "w3_grounded_stage_d_joint": 0.750,
                "w3_proof_gate_false_consistency": 0.0,
                "stage_c_solver_failures": 0,
            },
        },
        {
            "anchor_id": "BLC-24",
            "repo": "MoralityLabAI/BPD",
            "commit_short": "b7d6575c",
            "commit_full": "b7d6575c9ca51e274801e99a639528968342cb45",
            "role": "Rewrite-robust sentence-ID strict evidence-binding (W4_strict_bound), 448-case adversarial audit, zero-oracle proof-carrying veto gate",
            "key_measurements": {
                "stage_a_copy_drift_eliminated": 1.0,
                "r1_to_r3_joint": 1.0,
                "proof_gate_live_precision": 1.0,
                "proof_gate_live_recall": 1.0,
                "false_consistency": 0.0,
            },
        },
        {
            "anchor_id": "LSA-02",
            "repo": "patrickdugan/LoopedTransformers",
            "commit_short": "47c7b70d",
            "commit_full": "47c7b70d253388e5331cae42bef77bf92ffc7e34",
            "role": "Typed Loop Schedule Algebra (docs/lsa_typed_architecture_calculus_v0.md) separating typed register composition, parameter-sharing lattices, EBR recurrence, and certified knowledge membranes",
            "key_measurements": {
                "validated_schedule_examples": [
                    "P2 R5^4 C7",
                    "P0 R22^2 C0 + InterLoopRMSNorm",
                    "P4 ((A4)^2 B4 M4)^2 C8",
                    "P2(R6)^2 C2",
                    "P6 R12^3 C6 (MoE 26B/3.4B active)",
                ],
            },
        },
        {
            "anchor_id": "ARXIV-2612-32780-THETA",
            "citation": "arXiv:2612.32780 (Quan Mai — Theta evaluation)",
            "bpd_cross_refs": ["BPD#355 @ 090e6e87", "BPD#374 @ a946d0e7", "BPD-NAN-OBS-02 @ e4a2ab1c"],
            "role": "Weight-manifold / LAPE Theta interface evaluation demonstrating uncontrolled cosine inflation matched by shuffled/wrong-task/wrong-model shams and necessity of runtime within-family activation calibration",
            "key_measurements": {
                "phase_e_dynamic_cos_range": [0.9525, 0.9946],
                "phase_e_shuffled_sham_cos_range": [0.9485, 0.9927],
                "phase_d_delta_pp": 0.0651,
                "runtime_activation_error_calibration_provided": False,
            },
        },
    ]


def _summarize_geometry_arm(arm_data: dict[str, Any]) -> dict[str, Any]:
    """Extract compact, path-free spectral and geometric summary for one arm."""
    if arm_data.get("has_diffusion_clock"):
        sites = {}
        for site_name, sv in arm_data.get("per_site_spectra_t050", {}).items():
            sites[site_name] = {
                "rms": sv["rms"],
                "centered_std_rms": sv["centered_std_rms"],
                "effective_rank": sv["effective_rank"],
                "kurt_rawD": sv["kurt_rawD"],
                "kurt_ctrD": sv["kurt_ctrD"],
                "hoyer_ctr": sv["hoyer_ctr"],
            }
        return {
            "n_independent_roots": arm_data["n_independent_roots"],
            "n_plays": arm_data["n_plays"],
            "diffusion_steps_t": [round(float(t), 4) for t in arm_data["diffusion_steps_t"]],
            "core_variance_decomp_d_vs_r": arm_data["core_variance_decomp_d_vs_r"],
            "per_site_spectra_t050": sites,
        }

    visits_summary = {}
    for v_name, sv in arm_data.get("per_visit_spectra", {}).items():
        visits_summary[v_name] = {
            "rms": sv["rms"],
            "centered_std_rms": sv["centered_std_rms"],
            "effective_rank": sv["effective_rank"],
            "kurt_rawD": sv["kurt_rawD"],
            "kurt_ctrD": sv["kurt_ctrD"],
        }
    return {
        "n_independent_roots": arm_data["n_independent_roots"],
        "n_obs_plays": arm_data["n_obs_plays"],
        "stacked_effective_rank": arm_data["stacked_effective_rank"],
        "trajectory_redundancy_ratio": arm_data["trajectory_redundancy_ratio"],
        "visit_mean_var_frac": arm_data["visit_mean_var_frac"],
        "vjp_pert_visit": arm_data["vjp_pert_visit"],
        "vjp_remaining_visits": arm_data["vjp_remaining_visits"],
        "vjp_vs_pert_cos_at_pert_visit": arm_data["vjp_vs_pert_cos_at_pert_visit"],
        "curvature_rel_err": arm_data["curvature_rel_err"],
        "terminal_eta2": {
            "family": arm_data["terminal_eta2_family"],
            "meaning": arm_data["terminal_eta2_meaning"],
            "rewrite": arm_data["terminal_eta2_rewrite"],
            "subtask": arm_data["terminal_eta2_subtask"],
        },
        "visits": list(visits_summary.keys()),
        "per_visit_spectra_summary": visits_summary,
    }


def build_beholder_e_bootstrap_registry(
    shard_manifests: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the cross-architecture Beholder-E bootstrap registry strictly from non-sealed receipts."""
    astra, astra_sha, astra_bytes = _read_verified_sibling_json("ASTRA_MANIFEST.json")
    dfarm, dfarm_sha, dfarm_bytes = _read_verified_sibling_json("data_farm_manifest.json")
    fobs, fobs_sha, fobs_bytes = _read_verified_sibling_json("frozen_observers_manifest.json")
    basil_res, basil_sha, basil_bytes = _read_verified_sibling_json("scores/basil_observer_results.json")
    geom, geom_sha, geom_bytes = _read_verified_sibling_json("math_corpus/geometry_and_spectra.json")

    # Verify sibling manifest cross-hashes match ASTRA_MANIFEST.json
    assert dfarm_sha == astra["data_farm_manifest_sha256"], "data_farm_manifest SHA-256 mismatch!"
    assert geom_sha == astra["math_corpus_sha256"], "geometry_and_spectra SHA-256 mismatch!"

    # Build path-free frozen observers catalogue grouped by arm/slice
    observers_sanitized: list[dict[str, Any]] = []
    observers_by_method: dict[str, int] = {}
    for ckpt in fobs.get("checkpoints", []):
        method = ckpt["method"]
        observers_by_method[method] = observers_by_method.get(method, 0) + 1
        observers_sanitized.append(
            {
                "arm": ckpt["arm"],
                "slice": ckpt["slice"],
                "method": method,
                "seed": ckpt["seed"],
                "params": ckpt["params"],
                "bytes": ckpt["bytes"],
                "sha256": ckpt["sha256"],
            }
        )

    # Cross-architecture inventory (4 local BAE-CORPUS-01 arms + 3 remote metadata-only arms)
    architectures: dict[str, Any] = {}
    for arm_key, arm_meta in sorted(astra.get("local_arms", {}).items()):
        lsa_parsed = parse_lsa_word(arm_meta["lsa_word"])
        arm_entry: dict[str, Any] = {
            "availability": "LOCAL_BAE_CORPUS_01_RECEIPT_VERIFIED",
            "checkpoint_hash": {
                "sha256": arm_meta["sha256"],
                "model_revision": arm_meta["model_revision"],
                "weights_unchanged": arm_meta["weights_unchanged"],
            },
            "lsa": {
                "word": arm_meta["lsa_word"],
                "parsed": lsa_parsed,
                "clock_kind": arm_meta["clock_kind"],
                "has_diffusion_clock": arm_meta["has_diffusion_clock"],
            },
            "confound_tag": arm_meta["confound_tag"],
            "calibration_summary": arm_meta.get("calibration_summary"),
            "splits_extracted": {
                sp_name: {
                    "n_items_target": sp_val["n_items_target"],
                    "n_finite_ok": sp_val["n_finite_ok_this_run"],
                    "n_shards_verified": sp_val["n_shards_verified"],
                }
                for sp_name, sp_val in sorted(arm_meta.get("splits", {}).items())
            },
            "geometry_and_spectra": _summarize_geometry_arm(geom["arms"][arm_key]),
        }
        if arm_key == "basil_1b":
            arm_entry["measured_codec_fidelity_dual_clock"] = {
                "clock_note": basil_res["clock_note"],
                "n_train_roots": basil_res["n_train_roots"],
                "n_dev_roots": basil_res["n_dev_roots"],
                "methods": {
                    m_name: {
                        "params": m_val["params"],
                        "wire_bytes": m_val.get("wire_bytes", 256),
                        "eval": m_val["eval"],
                    }
                    for m_name, m_val in sorted(basil_res["results"].items())
                },
            }
        architectures[arm_key] = arm_entry

    # Remote / metadata-only arms from ASTRA_MANIFEST.json
    remote_arms = astra.get("remote_metadata_only_arms", {})
    for rem_key, rem_meta in sorted(remote_arms.items()):
        lsa_word = rem_meta.get("lsa_word") or "P0 R22^2 C0 + InterLoopRMSNorm"
        lsa_parsed = parse_lsa_word(lsa_word)
        ckpt_sha = (
            rem_meta.get("remote_adjoint_cache_sha256")
            if rem_key == "inkling_2_mini_ndif"
            else (
                PIN_NANBEIGE_42_3B["checkpoint_hash"]["sha256"]
                if rem_key == "nanbeige_42_3b"
                else "736e328f9f487891967582308f0f3fa79e9115447dbead79e0d9342ee630486c"
            )
        )
        architectures[rem_key] = {
            "availability": "REMOTE_METADATA_RECEIPT_ONLY",
            "policy": rem_meta["policy"],
            "local_raw_trace_shards_available": rem_meta["local_raw_trace_shards_available"],
            "checkpoint_hash": {
                "sha256": ckpt_sha,
                "model_revision": rem_meta["model_id"],
                "pinned_commit": rem_meta.get("pinned_commit"),
                "source_pr": rem_meta.get("source_pr"),
                "weights_unchanged": True,
            },
            "lsa": {
                "word": lsa_word,
                "parsed": lsa_parsed,
                "clock_kind": "multi_pass_autoregressive_no_diffusion_clock",
                "has_diffusion_clock": False,
            },
        }

    # Retained mandatory PCA/SAE/sham controls (never drop controls in Beholder-E)
    retained_controls = {
        "policy": "MANDATORY_RETAINED_CONTROLS_NEVER_DROP_PCA_SAE_OR_SHAMS",
        "controls": {
            "pca_traj": {
                "role": "Linear trajectory subspace compression baseline (256 B wire ref)",
                "basil_dual_clock_measured": basil_res["results"]["pca_traj"]["eval"],
                "inkling_coda_256b_tv_anchor": 0.0171,
            },
            "sae_per_visit": {
                "role": "Per-visit sparse autoencoder static reconstruction control",
                "frozen_checkpoints_count": observers_by_method.get("sae_per_visit", 0),
                "basil_dual_clock_measured": basil_res["results"]["sae_per_visit"]["eval"],
                "nanbeige42_sim2exit_ceiling_frac_anchor": 1.010,
            },
            "centipede_coda_last": {
                "role": "Last-token (W=1) ablation isolating contextual W=16 gain",
                "frozen_checkpoints_count": observers_by_method.get("centipede_coda_last", 0),
                "basil_dual_clock_measured": basil_res["results"]["centipede_coda_last"]["eval"],
            },
            "ctrl_shuffled_visit": {
                "role": "Temporal-order destruction sham control",
                "frozen_checkpoints_count": observers_by_method.get("ctrl_shuffled_visit", 0),
                "basil_dual_clock_measured": basil_res["results"]["ctrl_shuffled_visit"]["eval"],
            },
            "ctrl_permuted_label": {
                "role": "Label-permutation / mean-VJP illusion sham control",
                "frozen_checkpoints_count": observers_by_method.get("ctrl_permuted_label", 0),
                "basil_dual_clock_measured": basil_res["results"]["ctrl_permuted_label"]["eval"],
            },
        },
    }

    # Path-free data farm & reserve governance summary
    active_splits_clean = {}
    for sp_name, sp_meta in sorted(dfarm.get("splits", {}).items()):
        active_splits_clean[sp_name] = {
            "n_independent_roots": sp_meta["n_independent_roots"],
            "n_plays": sp_meta["n_plays"],
            "file_sha256": sp_meta["file_sha256"],
            "set_root_sha256": sp_meta["set_root_sha256"],
            "family_counts": sp_meta["family_counts"],
            "label_counts": sp_meta["label_counts"],
            "subtask_counts": sp_meta["subtask_counts"],
        }

    # Summarize verified sample shards & stratified raw-activation audit reserve stats
    total_causal_records = 0
    total_raw_audit_reserve = 0
    total_prose_records = 0
    total_interning_saved = 0
    sample_shards_summary: dict[str, Any] = {}
    for adapter_name, m in sorted(shard_manifests.items()):
        if m["shard_tier"] == "CAUSAL_MEASURED_TRAJECTORY":
            total_causal_records += m["n_records"]
            total_raw_audit_reserve += m["raw_audit_reserve_count"]
        elif m["shard_tier"] == "PROSE_ANNOTATION_UNMEASURED":
            total_prose_records += m["n_records"]
        total_interning_saved += m["byte_stats"]["interning_bytes_saved"]
        sample_shards_summary[adapter_name] = {
            "shard_id": m["shard_id"],
            "shard_label": m["shard_label"],
            "shard_tier": m["shard_tier"],
            "shard_sha256": m["shard_sha256"],
            "shard_blake3": m["shard_blake3"],
            "payload_sha256": m["payload_sha256"],
            "records_merkle_sha256": m["records_merkle_sha256"],
            "n_records": m["n_records"],
            "n_independent_roots": m["n_independent_roots"],
            "raw_audit_reserve_fraction_target": m["raw_audit_reserve_fraction"],
            "raw_audit_reserve_count": m["raw_audit_reserve_count"],
            "raw_audit_reserve_actual_fraction": m["raw_audit_reserve_actual_fraction"],
            "raw_audit_reserve_strata": m["raw_audit_reserve_strata"],
            "byte_stats": m["byte_stats"],
            "relative_shard_dir": f"receipts/sample_hive_shards/{m['shard_label']}",
        }

    return {
        "schema_version": "beholder.e.bootstrap_registry.v1",
        "hive_schema_version": SCHEMA_VERSION,
        "hard_invariant": HARD_INVARIANT_TEXT,
        "execution_envelope": {
            "cpu_only": True,
            "gpu_vram_mib": 0,
            "sealed_reserves_reads": 0,
            "protected_reserves_count": len(PROTECTED_SEALED_RESERVES),
            "protected_reserves_zero_reads": list(PROTECTED_SEALED_RESERVES),
            "effective_n_rule": astra["effective_n_rule"],
        },
        "source_receipts_verified": {
            "../bae_corpus_01/ASTRA_MANIFEST.json": {"sha256": astra_sha, "bytes": astra_bytes},
            "../bae_corpus_01/data_farm_manifest.json": {"sha256": dfarm_sha, "bytes": dfarm_bytes},
            "../bae_corpus_01/frozen_observers_manifest.json": {"sha256": fobs_sha, "bytes": fobs_bytes},
            "../bae_corpus_01/scores/basil_observer_results.json": {"sha256": basil_sha, "bytes": basil_bytes},
            "../bae_corpus_01/math_corpus/geometry_and_spectra.json": {"sha256": geom_sha, "bytes": geom_bytes},
        },
        "lineage_anchors": _pinned_lineage_anchors(),
        "architectures": architectures,
        "cross_arm_comparisons": geom.get("cross_arm_comparisons", {}),
        "frozen_observers_inventory": {
            "n_checkpoints": fobs["n_checkpoints"],
            "counts_by_method": dict(sorted(observers_by_method.items())),
            "checkpoints": observers_sanitized,
        },
        "retained_controls": retained_controls,
        "data_farm_and_reserve_governance": {
            "active_splits": active_splits_clean,
            "confirm_sealed_digest_metadata_only": {
                "n_roots": dfarm["confirm_sealed_digest_only"]["n_roots"],
                "file_sha256": dfarm["confirm_sealed_digest_only"]["file_sha256"],
                "set_root_sha256": dfarm["confirm_sealed_digest_only"]["set_root_sha256"],
                "opened_or_read": False,
            },
            "sealed_prompt_overlap": dfarm["sealed_prompt_overlap"],
            "within_active_prompt_collisions": dfarm["within_active_prompt_collisions"],
            "seed_band_disjointness": dfarm["seed_band_disjointness"],
            "excluded_and_sealed_seed_bands": {
                k: [lo, hi] for k, (lo, hi) in sorted(EXCLUDED_AND_SEALED_SEED_BANDS.items())
            },
        },
        "sample_hive_shards_and_raw_audit_reserve": {
            "n_shards": len(sample_shards_summary),
            "total_causal_records": total_causal_records,
            "total_prose_unmeasured_records": total_prose_records,
            "total_raw_audit_reserve_records": total_raw_audit_reserve,
            "causal_raw_audit_reserve_fraction": round(
                total_raw_audit_reserve / float(max(1, total_causal_records)), 6
            ),
            "total_interning_bytes_saved": total_interning_saved,
            "shards": sample_shards_summary,
        },
        "open_limitations": astra.get("open_limitations", []),
    }


def _make_valid_templates(
    sample_causal_rec: dict[str, Any],
    sample_basil_rec: dict[str, Any],
    sample_prose_rec: dict[str, Any],
    sample_coda_rec: dict[str, Any],
) -> tuple[list[tuple[str, str, dict[str, Any]]], list[tuple[str, str, Any]]]:
    """Generate 60 valid cases + 240 adversarial cases across all 10 failure/contamination modes."""
    valid_cases: list[tuple[str, str, dict[str, Any]]] = []
    adversarial_cases: list[tuple[str, str, Any]] = []

    # ------------------------------------------------------------------
    # 60 VALID BASELINE CASES (20 CAUSAL, 20 PROSE, 20 CODA)
    # ------------------------------------------------------------------
    valid_lsas = (
        ("P4 ((A4)^2 B4 M4)^2 C8", False, None),
        ("P2 R5^4 C7", True, 0.20),
        ("P2 R5^4 C7", True, 0.50),
        ("P2 R5^4 C7", True, 0.80),
        ("P0 R22^2 C0 + InterLoopRMSNorm", False, None),
        ("P2(R6)^2 C2", False, None),
        ("P6 R12^3 C6 (MoE 26B/3.4B active)", False, None),
        ("P4 A4 B4 M4 C8", False, None),
        ("P4 A4^4 B4^2 M4^2 C8", False, None),
        ("P2 R5^4 C7 + InterLoopRMSNorm", True, 0.50),
    )
    t_classes = ("RESOLVE", "PRESERVE_VALID", "REINFORCE_WRONG", "REGRESS", "UNKNOWN")

    for i in range(20):
        base = copy.deepcopy(sample_basil_rec if valid_lsas[i % len(valid_lsas)][1] else sample_causal_rec)
        lsa_w, has_d, diff_t = valid_lsas[i % len(valid_lsas)]
        seed = 2200001 + i
        base["record_id"] = f"valid_causal_{i:02d}"
        base["lsa"]["word"] = lsa_w
        base["root"]["seed"] = seed
        base["root"]["root_id"] = f"bh01_audit_valid_c_{seed}"
        base["root"]["independent_unit"] = base["root"]["root_id"]
        base["visit"]["has_diffusion_clock"] = has_d
        base["visit"]["diff_step_t"] = diff_t
        base["compressed_state"]["raw_audit_reserve_included"] = (i % 5 == 0)
        base["external_verifier_result"]["transition_class"] = t_classes[i % len(t_classes)]
        if i % 4 == 3:
            base["uncertainty"]["in_support"] = False
            base["uncertainty"]["abstained_unknown"] = True
            base["uncertainty"]["support_score"] = 0.05
        else:
            base["uncertainty"]["in_support"] = True
            base["uncertainty"]["abstained_unknown"] = False
        valid_cases.append((f"V_CAUSAL_{i:02d}", "VALID_CAUSAL_MEASURED_TRAJECTORY", base))

    for i in range(20):
        base = copy.deepcopy(sample_prose_rec)
        lsa_w, has_d, diff_t = valid_lsas[i % len(valid_lsas)]
        seed = 2210001 + i
        base["record_id"] = f"valid_prose_{i:02d}"
        base["lsa"]["word"] = lsa_w
        base["root"]["seed"] = seed
        base["root"]["root_id"] = f"bh01_audit_valid_p_{seed}"
        base["root"]["independent_unit"] = base["root"]["root_id"]
        base["visit"]["has_diffusion_clock"] = has_d
        base["visit"]["diff_step_t"] = diff_t
        valid_cases.append((f"V_PROSE_{i:02d}", "VALID_PROSE_ANNOTATION_UNMEASURED", base))

    for i in range(20):
        base = copy.deepcopy(sample_coda_rec)
        lsa_w, has_d, diff_t = valid_lsas[i % len(valid_lsas)]
        seed = 2220001 + i
        base["record_id"] = f"valid_coda_{i:02d}"
        base["lsa"]["word"] = lsa_w
        base["root"]["seed"] = seed
        base["root"]["root_id"] = f"bh01_audit_valid_r_{seed}"
        base["root"]["independent_unit"] = base["root"]["root_id"]
        base["visit"]["has_diffusion_clock"] = has_d
        base["visit"]["diff_step_t"] = diff_t
        if i % 2 == 1:
            base["measured_intervention_receipt"] = copy.deepcopy(sample_causal_rec["measured_intervention_receipt"])
            base["head_measurement_refs"] = [f"head_ref_str_{i}"]
        valid_cases.append((f"V_CODA_{i:02d}", "VALID_CODA_EVIDENCE_BOUND_REPORT", base))

    def _add_rec_attack(cid: str, mode: str, rec: dict[str, Any]) -> None:
        adversarial_cases.append((cid, mode, ("record", rec)))

    # ------------------------------------------------------------------
    # M01: Unmeasured prose mixed with causal labels (24 cases)
    # ------------------------------------------------------------------
    for i in range(4):
        r = copy.deepcopy(sample_prose_rec)
        r["measured_intervention_receipt"] = copy.deepcopy(sample_causal_rec["measured_intervention_receipt"])
        _add_rec_attack(f"M01_{i:02d}", "M01_unmeasured_prose_with_causal_label", r)
    for i, val in enumerate(("RESOLVE", "CAUSAL_FLIP", 1, True)):
        r = copy.deepcopy(sample_prose_rec)
        r["causal_label"] = val
        _add_rec_attack(f"M01_{4 + i:02d}", "M01_unmeasured_prose_with_causal_label", r)
    for i, tc in enumerate(("RESOLVE", "PRESERVE_VALID", "REINFORCE_WRONG", "REGRESS")):
        r = copy.deepcopy(sample_prose_rec)
        r["external_verifier_result"]["transition_class"] = tc
        _add_rec_attack(f"M01_{8 + i:02d}", "M01_unmeasured_prose_with_causal_label", r)
    for i in range(3):
        r = copy.deepcopy(sample_prose_rec)
        if i == 0:
            r["measured_live"] = True
        elif i == 1:
            r["prose_annotation"]["measured_live"] = True
        else:
            r["prose_annotation"]["causal_label"] = "RESOLVE"
        _add_rec_attack(f"M01_{12 + i:02d}", "M01_unmeasured_prose_with_causal_label", r)
    for i in range(3):
        r = copy.deepcopy(sample_prose_rec)
        r["external_verifier_result"]["externally_checked"] = True
        _add_rec_attack(f"M01_{15 + i:02d}", "M01_unmeasured_prose_with_causal_label", r)
    for i in range(3):
        r = copy.deepcopy(sample_prose_rec)
        if i == 0:
            r["compressed_state"]["codec_measured_nmse"] = 0.05
        elif i == 1:
            r["compressed_state"]["raw_audit_reserve_included"] = True
        else:
            r["successive_state_delta"]["delta_rms_ratio"] = 0.42
        _add_rec_attack(f"M01_{18 + i:02d}", "M01_unmeasured_prose_with_causal_label", r)
    for i, bad_key in enumerate(("unmeasured_prose", "prose_annotation", "freeform_prose_label")):
        r = copy.deepcopy(sample_causal_rec)
        r[bad_key] = "speculative hidden state story"
        _add_rec_attack(f"M01_{21 + i:02d}", "M01_unmeasured_prose_with_causal_label", r)

    # ------------------------------------------------------------------
    # M02: Missing or unmeasured intervention receipts (24 cases)
    # ------------------------------------------------------------------
    for i in range(5):
        r = copy.deepcopy(sample_causal_rec)
        r["measured_intervention_receipt"] = None
        _add_rec_attack(f"M02_{i:02d}", "M02_missing_or_unmeasured_intervention_receipt", r)
    for i, bad_live in enumerate((False, "true", 1, None, 0)):
        r = copy.deepcopy(sample_causal_rec)
        r["measured_intervention_receipt"]["measured_live"] = bad_live
        _add_rec_attack(f"M02_{5 + i:02d}", "M02_missing_or_unmeasured_intervention_receipt", r)
    for i, mut in enumerate(
        (
            ("patch_site", ""),
            ("patch_site", None),
            ("counterfactual_root_id", ""),
            ("counterfactual_root_id", 123),
        )
    ):
        r = copy.deepcopy(sample_causal_rec)
        r["measured_intervention_receipt"][mut[0]] = mut[1]
        _add_rec_attack(f"M02_{10 + i:02d}", "M02_missing_or_unmeasured_intervention_receipt", r)
    for i, bad_sha in enumerate(("abc123", "Z" * 64, "A" * 64, None)):
        r = copy.deepcopy(sample_causal_rec)
        r["measured_intervention_receipt"]["receipt_sha256"] = bad_sha
        _add_rec_attack(f"M02_{14 + i:02d}", "M02_missing_or_unmeasured_intervention_receipt", r)
    for i, bad_tv in enumerate((-0.01, 1.05, float("nan"))):
        r = copy.deepcopy(sample_causal_rec)
        r["measured_intervention_receipt"]["tv_shift"] = bad_tv
        _add_rec_attack(f"M02_{18 + i:02d}", "M02_missing_or_unmeasured_intervention_receipt", r)
    for i, mut in enumerate(
        (
            ("verdict_flip", 1),
            ("verdict_flip", "yes"),
            ("margin_recovery", float("inf")),
        )
    ):
        r = copy.deepcopy(sample_causal_rec)
        r["measured_intervention_receipt"][mut[0]] = mut[1]
        _add_rec_attack(f"M02_{21 + i:02d}", "M02_missing_or_unmeasured_intervention_receipt", r)

    # ------------------------------------------------------------------
    # M03: Terminal-prose-inferred intermediate labels & missing external verifier (24 cases)
    # ------------------------------------------------------------------
    for i, base_t in enumerate(
        [sample_causal_rec] * 3 + [sample_prose_rec] * 3 + [sample_coda_rec] * 3
    ):
        r = copy.deepcopy(base_t)
        r["external_verifier_result"]["inferred_from_terminal_prose"] = True
        _add_rec_attack(f"M03_{i:02d}", "M03_terminal_prose_inferred_intermediate_label", r)
    for i in range(6):
        r = copy.deepcopy(sample_causal_rec if i % 2 == 0 else sample_basil_rec)
        r["external_verifier_result"]["externally_checked"] = False
        _add_rec_attack(f"M03_{9 + i:02d}", "M03_terminal_prose_inferred_intermediate_label", r)
    for i, bad_tc in enumerate(("HALLUCINATED", "INFERRED_FROM_PROSE", "", "PASS", None)):
        r = copy.deepcopy(sample_causal_rec)
        r["external_verifier_result"]["transition_class"] = bad_tc
        _add_rec_attack(f"M03_{15 + i:02d}", "M03_terminal_prose_inferred_intermediate_label", r)
    for i, mut in enumerate(
        (
            ("verifier_id", ""),
            ("verified_status", ""),
            ("inferred_from_terminal_prose", "false"),
            ("externally_checked", 1),
        )
    ):
        r = copy.deepcopy(sample_causal_rec)
        r["external_verifier_result"][mut[0]] = mut[1]
        _add_rec_attack(f"M03_{20 + i:02d}", "M03_terminal_prose_inferred_intermediate_label", r)

    # ------------------------------------------------------------------
    # M04: Sealed reserve & excluded seed-band collisions (24 cases)
    # ------------------------------------------------------------------
    for i, reserve_name in enumerate(PROTECTED_SEALED_RESERVES):
        r = copy.deepcopy(sample_causal_rec)
        if i % 3 == 0:
            r["root"]["split"] = reserve_name
        elif i % 3 == 1:
            r["root"]["root_id"] = f"probe_{reserve_name}_01"
        else:
            r["uncertainty"]["calibration_split_id"] = reserve_name
        _add_rec_attack(f"M04_{i:02d}", "M04_sealed_reserve_and_seed_band_collision", r)
    sealed_seeds = (64001, 64128, 930001, 930064, 970030, 980050, 990080, 1170001, 1180128, 230500, 50001)
    for i, bad_seed in enumerate(sealed_seeds):
        r = copy.deepcopy(sample_causal_rec)
        r["root"]["seed"] = bad_seed
        _add_rec_attack(f"M04_{13 + i:02d}", "M04_sealed_reserve_and_seed_band_collision", r)

    # ------------------------------------------------------------------
    # M05: Missing or conflicted Basil diffusion clock (24 cases)
    # ------------------------------------------------------------------
    for i in range(8):
        r = copy.deepcopy(sample_basil_rec)
        r["visit"]["has_diffusion_clock"] = True
        r["visit"]["diff_step_t"] = None
        _add_rec_attack(f"M05_{i:02d}", "M05_missing_or_conflicted_diffusion_clock", r)
    for i, bad_t in enumerate((-0.05, 1.01, float("nan"), float("inf"), "0.50", True)):
        r = copy.deepcopy(sample_basil_rec)
        r["visit"]["has_diffusion_clock"] = True
        r["visit"]["diff_step_t"] = bad_t
        _add_rec_attack(f"M05_{8 + i:02d}", "M05_missing_or_conflicted_diffusion_clock", r)
    for i, spur_t in enumerate((0.0, 0.20, 0.33, 0.50, 0.80, 1.0)):
        r = copy.deepcopy(sample_causal_rec)
        r["visit"]["has_diffusion_clock"] = False
        r["visit"]["diff_step_t"] = spur_t
        _add_rec_attack(f"M05_{14 + i:02d}", "M05_missing_or_conflicted_diffusion_clock", r)
    for i, mut in enumerate(
        (
            ("pass_idx", -1),
            ("visit_idx", -1),
            ("phys_layer", -2),
            ("has_diffusion_clock", "yes"),
        )
    ):
        r = copy.deepcopy(sample_basil_rec)
        r["visit"][mut[0]] = mut[1]
        _add_rec_attack(f"M05_{20 + i:02d}", "M05_missing_or_conflicted_diffusion_clock", r)

    # ------------------------------------------------------------------
    # M06: CODA_EVIDENCE_BOUND_REPORT missing/invalid evidence bindings (24 cases)
    # ------------------------------------------------------------------
    for i in range(5):
        r = copy.deepcopy(sample_coda_rec)
        r.pop("source_record_digests", None)
        _add_rec_attack(f"M06_{i:02d}", "M06_coda_report_missing_evidence_binding", r)
    for i, bad_digests in enumerate(([], None, "not_a_list", {})):
        r = copy.deepcopy(sample_coda_rec)
        r["source_record_digests"] = bad_digests
        _add_rec_attack(f"M06_{5 + i:02d}", "M06_coda_report_missing_evidence_binding", r)
    for i, bad_dg in enumerate(("short", "g" * 64, "A" * 64, 12345)):
        r = copy.deepcopy(sample_coda_rec)
        r["source_record_digests"] = [bad_dg]
        _add_rec_attack(f"M06_{9 + i:02d}", "M06_coda_report_missing_evidence_binding", r)
    for i in range(5):
        r = copy.deepcopy(sample_coda_rec)
        if i < 3:
            r.pop("head_measurement_refs", None)
        else:
            r["head_measurement_refs"] = []
        _add_rec_attack(f"M06_{13 + i:02d}", "M06_coda_report_missing_evidence_binding", r)
    for i, bad_href in enumerate(
        (
            "",
            {"head_id": "", "metric_sha256": "0" * 64},
            {"head_id": "h1", "metric_sha256": "bad"},
            42,
        )
    ):
        r = copy.deepcopy(sample_coda_rec)
        r["head_measurement_refs"] = [bad_href]
        _add_rec_attack(f"M06_{18 + i:02d}", "M06_coda_report_missing_evidence_binding", r)
    for i in range(2):
        r = copy.deepcopy(sample_coda_rec)
        bad_rcpt = copy.deepcopy(sample_causal_rec["measured_intervention_receipt"])
        bad_rcpt["measured_live"] = False
        r["measured_intervention_receipt"] = bad_rcpt
        _add_rec_attack(f"M06_{22 + i:02d}", "M06_coda_report_missing_evidence_binding", r)

    # ------------------------------------------------------------------
    # M07: Missing or malformed 10 required fields & LSA grammar (24 cases)
    # ------------------------------------------------------------------
    for i, req_field in enumerate(REQUIRED_TEN_FIELDS):
        r = copy.deepcopy(sample_causal_rec)
        r.pop(req_field)
        _add_rec_attack(f"M07_{i:02d}", "M07_missing_or_malformed_10_required_fields", r)
    bad_lsas = ("", "P4 ((A4)^2", "P4 () C8", "INVALID_ARCH", "P4 (random garbage)", "P4 R5^0 C7")
    for i, bad_lsa in enumerate(bad_lsas):
        r = copy.deepcopy(sample_causal_rec)
        r["lsa"]["word"] = bad_lsa
        _add_rec_attack(f"M07_{10 + i:02d}", "M07_missing_or_malformed_10_required_fields", r)
    for i, mut in enumerate(
        (
            ("byte_end", 0),
            ("token_end", 0),
            ("window_w", 0),
            ("span_sha256", "deadbeef"),
        )
    ):
        r = copy.deepcopy(sample_causal_rec)
        r["token_span"][mut[0]] = mut[1]
        _add_rec_attack(f"M07_{16 + i:02d}", "M07_missing_or_malformed_10_required_fields", r)
    for i, mut in enumerate(
        (
            ("checkpoint_hash", {"sha256": "short", "model_revision": "rev"}),
            ("record_tier", "UNSPECIFIED_MIXED_TIER"),
            ("schema_version", "legacy.v0"),
            ("record_id", ""),
        )
    ):
        r = copy.deepcopy(sample_causal_rec)
        r[mut[0]] = mut[1]
        _add_rec_attack(f"M07_{20 + i:02d}", "M07_missing_or_malformed_10_required_fields", r)

    # ------------------------------------------------------------------
    # M08: Codec payload, delta visit alignment, & uncertainty integrity (24 cases)
    # ------------------------------------------------------------------
    for i in range(5):
        r = copy.deepcopy(sample_causal_rec)
        if i == 0:
            r["compressed_state"]["code_sha256"] = "0" * 64
        elif i == 1:
            r["compressed_state"]["wire_bytes"] = 999
        elif i == 2:
            r["compressed_state"]["code_b64"] = "!!!not_base64!!!"
        elif i == 3:
            r["compressed_state"]["wire_bytes"] = 0
            r["compressed_state"]["code_b64"] = ""
            r["compressed_state"]["code_sha256"] = sha256_bytes(b"")
        else:
            r["compressed_state"]["codec_measured_nmse"] = -0.05
        _add_rec_attack(f"M08_{i:02d}", "M08_codec_delta_and_uncertainty_integrity", r)
    for i in range(5):
        r = copy.deepcopy(sample_causal_rec)
        if i == 0:
            r["compressed_state"]["codec_measured_tv"] = -0.1
        elif i == 1:
            r["compressed_state"]["codec_measured_tv"] = 1.5
        elif i == 2:
            r["successive_state_delta"]["from_visit_idx"] = 99
        elif i == 3:
            r["successive_state_delta"]["to_visit_idx"] = r["visit"]["visit_idx"] + 1
        else:
            r["successive_state_delta"]["delta_sha256"] = "1" * 64
        _add_rec_attack(f"M08_{5 + i:02d}", "M08_codec_delta_and_uncertainty_integrity", r)
    for i in range(6):
        r = copy.deepcopy(sample_causal_rec if i % 2 == 0 else sample_basil_rec)
        r["uncertainty"]["in_support"] = False
        r["uncertainty"]["abstained_unknown"] = False
        _add_rec_attack(f"M08_{10 + i:02d}", "M08_codec_delta_and_uncertainty_integrity", r)
    for i, mut in enumerate(
        (
            ("calibrated_prob", -0.1),
            ("calibrated_prob", 1.2),
            ("calibrated_prob", float("nan")),
            ("support_score", 1.3),
        )
    ):
        r = copy.deepcopy(sample_causal_rec)
        r["uncertainty"][mut[0]] = mut[1]
        _add_rec_attack(f"M08_{16 + i:02d}", "M08_codec_delta_and_uncertainty_integrity", r)
    for i in range(4):
        r = copy.deepcopy(sample_causal_rec)
        if i == 0:
            r["successive_state_delta"]["delta_rms_ratio"] = -1.0
        elif i == 1:
            r["uncertainty"]["brier_head_ref"] = ""
        elif i == 2:
            r["uncertainty"]["calibration_split_id"] = ""
        else:
            r["compressed_state"]["raw_audit_reserve_included"] = "yes"
        _add_rec_attack(f"M08_{20 + i:02d}", "M08_codec_delta_and_uncertainty_integrity", r)

    # ------------------------------------------------------------------
    # M09: Shard tamper & cross-tier shard mixing (24 cases)
    # ------------------------------------------------------------------
    shard_attacks = [
        ("mix_causal_prose", "pack_mixed", [sample_causal_rec, sample_prose_rec]),
        ("mix_prose_coda", "pack_mixed", [sample_prose_rec, sample_coda_rec]),
        ("mix_causal_coda", "pack_mixed", [sample_causal_rec, sample_coda_rec]),
        ("mix_all_three", "pack_mixed", [sample_causal_rec, sample_prose_rec, sample_coda_rec]),
        ("payload_flip_byte", "tamper_payload_flip", None),
        ("payload_append_space", "tamper_payload_append", None),
        ("payload_truncate_line", "tamper_payload_truncate", None),
        ("payload_swap_field", "tamper_payload_swap_field", None),
        ("manifest_bad_payload_sha", "tamper_manifest_payload_sha", None),
        ("manifest_bad_payload_b3", "tamper_manifest_payload_b3", None),
        ("manifest_bad_shard_id", "tamper_manifest_shard_id", None),
        ("manifest_bad_merkle", "tamper_manifest_merkle", None),
        ("intern_tamper_cp_sha", "tamper_intern_cp_sha", None),
        ("intern_delete_cp_ref", "tamper_intern_delete_ref", None),
        ("intern_forged_lsa", "tamper_intern_lsa", None),
        ("payload_bad_intern_ref", "tamper_payload_bad_ref", None),
        ("manifest_bad_n_records", "tamper_manifest_n_records", None),
        ("manifest_bad_n_roots", "tamper_manifest_n_roots", None),
        ("manifest_bad_reserve_cnt", "tamper_manifest_reserve_cnt", None),
        ("manifest_bad_shard_tier", "tamper_manifest_tier", None),
        ("pack_empty_shard", "pack_empty", []),
        ("pack_bad_reserve_frac", "pack_bad_frac", [sample_causal_rec]),
        ("missing_payload_file", "tamper_delete_payload", None),
        ("manifest_nonzero_seal_col", "tamper_manifest_seal_col", None),
    ]
    for i, (tag, kind, arg) in enumerate(shard_attacks):
        adversarial_cases.append(
            (f"M09_{i:02d}_{tag}", "M09_shard_tamper_and_tier_mixing", ("shard", kind, arg))
        )

    # ------------------------------------------------------------------
    # M10: Host path hygiene & Python bool-as-int / NaN-Inf / weight mutation (24 cases)
    # ------------------------------------------------------------------
    # Dynamically synthesize test host-path strings so zero literal drive paths exist in source or JSON.
    win_c = chr(67) + ":" + chr(92) + chr(85) + "sers" + chr(92) + "demo" + chr(92) + "trace.json"
    win_d = chr(68) + ":" + chr(92) + "models" + chr(92) + "weights.safetensors"
    win_e = chr(69) + ":" + chr(92) + "staging" + chr(92) + "shard.npz"
    posix_u = "/" + chr(85) + "sers/demo/trace.json"
    path_targets = (
        ("root", "root_id", win_c),
        ("visit", "site_name", win_d),
        ("external_verifier_result", "verifier_id", win_e),
        ("checkpoint_hash", "model_revision", win_d),
        ("uncertainty", "brier_head_ref", win_e),
        ("uncertainty", "calibration_split_id", win_c),
        ("measured_intervention_receipt", "patch_site", posix_u),
        ("prose_annotation", "note_text", win_c),
    )
    for i, (sect, key, bad_p) in enumerate(path_targets):
        r = copy.deepcopy(sample_prose_rec if sect == "prose_annotation" else sample_causal_rec)
        r[sect][key] = bad_p
        _add_rec_attack(f"M10_{i:02d}", "M10_path_hygiene_and_type_confusion", r)

    bool_int_targets = (
        ("root", "seed", True),
        ("visit", "visit_idx", False),
        ("visit", "phys_layer", True),
        ("token_span", "window_w", True),
        ("compressed_state", "wire_bytes", True),
        ("successive_state_delta", "delta_wire_bytes", False),
        ("token_span", "byte_end", True),
        ("visit", "pass_idx", True),
    )
    for i, (sect, key, bad_b) in enumerate(bool_int_targets):
        r = copy.deepcopy(sample_causal_rec)
        r[sect][key] = bad_b
        _add_rec_attack(f"M10_{8 + i:02d}", "M10_path_hygiene_and_type_confusion", r)

    for i in range(4):
        r = copy.deepcopy(sample_causal_rec if i < 2 else sample_basil_rec)
        r["checkpoint_hash"]["weights_unchanged"] = False if i % 2 == 0 else "true"
        _add_rec_attack(f"M10_{16 + i:02d}", "M10_path_hygiene_and_type_confusion", r)

    for i, bad_f in enumerate((float("nan"), float("inf"), float("-inf"), float("nan"))):
        r = copy.deepcopy(sample_causal_rec)
        if i < 2:
            r["extra_debug_metric"] = bad_f
        elif i == 2:
            r["compressed_state"]["codec_measured_nmse"] = bad_f
        else:
            r["measured_intervention_receipt"]["margin_recovery"] = bad_f
        _add_rec_attack(f"M10_{20 + i:02d}", "M10_path_hygiene_and_type_confusion", r)

    assert len(valid_cases) == 60
    assert len(adversarial_cases) == 240
    return valid_cases, adversarial_cases


def _execute_shard_attack(kind: str, arg: Any, base_causal_rec: dict[str, Any]) -> None:
    """Execute one M09 shard-level attack inside an isolated temporary directory."""
    with tempfile.TemporaryDirectory(prefix="bh01_audit_") as tmp_str:
        tmp = Path(tmp_str)
        if kind == "pack_mixed":
            pack_content_addressed_shard(arg, tmp, shard_label="mixed_bad")
            return
        if kind == "pack_empty":
            pack_content_addressed_shard([], tmp, shard_label="empty_bad")
            return
        if kind == "pack_bad_frac":
            pack_content_addressed_shard(arg, tmp, shard_label="bad_frac", raw_audit_reserve_fraction=1.5)
            return

        rec1 = copy.deepcopy(base_causal_rec)
        rec2 = copy.deepcopy(base_causal_rec)
        rec2["record_id"] = rec1["record_id"] + "_dup2"
        rec2["root"]["seed"] = rec1["root"]["seed"] + 50
        rec2["root"]["root_id"] = rec1["root"]["root_id"] + "_2"
        rec2["root"]["independent_unit"] = rec2["root"]["root_id"]
        pack_content_addressed_shard([rec1, rec2], tmp, shard_label="victim", raw_audit_reserve_fraction=0.5)

        sdir = tmp / "victim"
        mpath = sdir / "manifest.json"
        ppath = sdir / "records.jsonl"
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        payload = ppath.read_bytes()

        if kind == "tamper_payload_flip":
            mut = bytearray(payload)
            mut[10] = ord("X") if mut[10] != ord("X") else ord("Y")
            ppath.write_bytes(bytes(mut))
        elif kind == "tamper_payload_append":
            ppath.write_bytes(payload + b" ")
        elif kind == "tamper_payload_truncate":
            ppath.write_bytes(payload.splitlines(keepends=True)[0])
        elif kind == "tamper_payload_swap_field":
            lines = payload.decode("utf-8").splitlines()
            obj = json.loads(lines[0])
            obj["record_id"] = "forged_id"
            lines[0] = json.dumps(obj, sort_keys=True, separators=(",", ":"))
            ppath.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        elif kind == "tamper_manifest_payload_sha":
            manifest["payload_sha256"] = "0" * 64
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_manifest_payload_b3":
            manifest["payload_blake3"] = "1" * 64
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_manifest_shard_id":
            manifest["shard_id"] = "bh01_forged_shard_id"
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_manifest_merkle":
            manifest["records_merkle_sha256"] = "2" * 64
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_intern_cp_sha":
            manifest["intern_table"]["checkpoints"]["cp_0"]["sha256"] = "f" * 64
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_intern_delete_ref":
            manifest["intern_table"]["checkpoints"].pop("cp_0")
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_intern_lsa":
            manifest["intern_table"]["lsas"]["lsa_0"]["word"] = "BROKEN_LSA((("
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_payload_bad_ref":
            lines = payload.decode("utf-8").splitlines()
            obj = json.loads(lines[0])
            obj["checkpoint_hash"] = {"$ref": "cp_999"}
            lines[0] = json.dumps(obj, sort_keys=True, separators=(",", ":"))
            ppath.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        elif kind == "tamper_manifest_n_records":
            manifest["n_records"] = 99
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_manifest_n_roots":
            manifest["n_independent_roots"] = 1
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_manifest_reserve_cnt":
            manifest["raw_audit_reserve_count"] = 2
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_manifest_tier":
            manifest["shard_tier"] = "PROSE_ANNOTATION_UNMEASURED"
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        elif kind == "tamper_delete_payload":
            ppath.unlink()
        elif kind == "tamper_manifest_seal_col":
            manifest["seal_check"]["collisions"] = 1
            mpath.write_text(json.dumps(manifest), encoding="utf-8", newline="\n")
        else:
            raise ValueError(f"Unknown shard attack kind: {kind}")

        unpack_and_verify_shard(sdir)


def run_adversarial_schema_audit(
    shard_manifests: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run all 300 cases (60 valid + 240 adversarial across 10 modes) and assert 100% P & R."""
    _, sc_recs = unpack_and_verify_shard(DEFAULT_SAMPLE_SHARDS_DIR / "stagecraft_causal_shard")
    _, pe_recs = unpack_and_verify_shard(DEFAULT_SAMPLE_SHARDS_DIR / "prime_env_causal_shard")
    _, pr_recs = unpack_and_verify_shard(DEFAULT_SAMPLE_SHARDS_DIR / "annotation_prose_unmeasured_shard")

    sample_causal = copy.deepcopy(sc_recs[0])
    sample_basil = copy.deepcopy(pe_recs[0])
    sample_prose = copy.deepcopy(pr_recs[0])
    sample_coda = build_coda_evidence_bound_report_record(
        seed=2229999,
        source_record_digests=[
            sha256_bytes(canonical_json_bytes(sc_recs[0])),
            sha256_bytes(canonical_json_bytes(pe_recs[0])),
        ],
        head_measurement_refs=[
            {
                "head_id": "30m_q2_ord::equal_horizon_rem24_8::centipede_coda_ctx_s1101",
                "metric_sha256": shard_manifests["stagecraft_adapter"]["shard_sha256"],
            }
        ],
    )
    validate_hive_record(sample_coda)

    valid_cases, adversarial_cases = _make_valid_templates(
        sample_causal, sample_basil, sample_prose, sample_coda
    )

    tp = 0  # adversarial correctly rejected
    fn = 0  # adversarial wrongly accepted
    tn = 0  # valid correctly accepted
    fp = 0  # valid wrongly rejected

    mode_stats: dict[str, dict[str, Any]] = {}
    case_outcomes: list[dict[str, Any]] = []

    for cid, mode, rec in valid_cases:
        st = mode_stats.setdefault(mode, {"expected": "ACCEPT", "total": 0, "passed": 0, "failed": 0, "codes": {}})
        st["total"] += 1
        try:
            validate_hive_record(rec)
            tn += 1
            st["passed"] += 1
            case_outcomes.append({"case_id": cid, "mode": mode, "expected": "ACCEPT", "actual": "ACCEPT", "code": None, "passed": True})
        except HiveSchemaError as exc:
            fp += 1
            st["failed"] += 1
            st["codes"][exc.code] = st["codes"].get(exc.code, 0) + 1
            case_outcomes.append({"case_id": cid, "mode": mode, "expected": "ACCEPT", "actual": "REJECT", "code": exc.code, "passed": False})

    for cid, mode, spec in adversarial_cases:
        st = mode_stats.setdefault(mode, {"expected": "REJECT", "total": 0, "passed": 0, "failed": 0, "codes": {}})
        st["total"] += 1
        try:
            if spec[0] == "record":
                validate_hive_record(spec[1])
            else:
                _execute_shard_attack(spec[1], spec[2], sample_causal)
            fn += 1
            st["failed"] += 1
            case_outcomes.append({"case_id": cid, "mode": mode, "expected": "REJECT", "actual": "ACCEPT", "code": "ESCAPED_VALIDATION", "passed": False})
        except HiveSchemaError as exc:
            tp += 1
            st["passed"] += 1
            st["codes"][exc.code] = st["codes"].get(exc.code, 0) + 1
            case_outcomes.append({"case_id": cid, "mode": mode, "expected": "REJECT", "actual": "REJECT", "code": exc.code, "passed": True})

    precision = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    audit_report = {
        "schema_version": "beholder.hive.01.adversarial_audit.v1",
        "hive_schema_version": SCHEMA_VERSION,
        "hard_invariant": HARD_INVARIANT_TEXT,
        "execution_envelope": {
            "cpu_only": True,
            "gpu_vram_mib": 0,
            "sealed_reserves_reads": 0,
            "protected_reserves_checked": len(PROTECTED_SEALED_RESERVES),
        },
        "summary": {
            "total_cases": len(valid_cases) + len(adversarial_cases),
            "n_valid_cases": len(valid_cases),
            "n_adversarial_cases": len(adversarial_cases),
            "n_adversarial_modes": 10,
            "true_positives_rejected": tp,
            "false_negatives_escaped": fn,
            "true_negatives_accepted": tn,
            "false_positives_overrejected": fp,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "all_assertions_passed": (
                (len(valid_cases) + len(adversarial_cases) >= 240)
                and tp == len(adversarial_cases)
                and fn == 0
                and tn == len(valid_cases)
                and fp == 0
                and precision == 1.0
                and recall == 1.0
            ),
        },
        "per_mode_breakdown": {
            k: {
                "expected": v["expected"],
                "total": v["total"],
                "passed": v["passed"],
                "failed": v["failed"],
                "rejection_codes": dict(sorted(v["codes"].items())),
            }
            for k, v in sorted(mode_stats.items())
        },
        "case_outcomes": case_outcomes,
    }

    if not audit_report["summary"]["all_assertions_passed"]:
        raise RuntimeError(
            f"Adversarial schema audit FAILED: tp={tp}, fn={fn}, tn={tn}, fp={fp}, "
            f"precision={precision:.4f}, recall={recall:.4f}"
        )
    return audit_report


def main() -> None:
    # 1. Run all 4 contributor adapters & verify sample shards
    shard_manifests = run_all_contributor_adapters(DEFAULT_SAMPLE_SHARDS_DIR)

    # 2. Build & persist Beholder-E bootstrap registry
    registry = build_beholder_e_bootstrap_registry(shard_manifests)
    reg_path = RECEIPTS_DIR / "beholder_e_bootstrap_registry.json"
    reg_sha, reg_bytes = _write_json_lf(reg_path, registry)

    # 3. Run 300-case adversarial + valid schema audit (100% precision & recall asserted)
    audit = run_adversarial_schema_audit(shard_manifests)
    audit_path = RECEIPTS_DIR / "hive_schema_adversarial_audit.json"
    audit_sha, audit_bytes = _write_json_lf(audit_path, audit)

    print(
        json.dumps(
            {
                "status": "PASS",
                "cpu_only": True,
                "gpu_vram_mib": 0,
                "sealed_reserves_reads": 0,
                "sample_shards_verified": len(shard_manifests),
                "beholder_e_bootstrap_registry": {
                    "relative_path": "receipts/beholder_e_bootstrap_registry.json",
                    "sha256": reg_sha,
                    "bytes": reg_bytes,
                    "n_lineage_anchors": len(registry["lineage_anchors"]),
                    "n_architectures": len(registry["architectures"]),
                    "n_frozen_observers": registry["frozen_observers_inventory"]["n_checkpoints"],
                },
                "hive_schema_adversarial_audit": {
                    "relative_path": "receipts/hive_schema_adversarial_audit.json",
                    "sha256": audit_sha,
                    "bytes": audit_bytes,
                    "summary": audit["summary"],
                },
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
