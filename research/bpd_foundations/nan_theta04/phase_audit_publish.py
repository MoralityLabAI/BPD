"""NAN-THETA-04 Pure-CPU Statistical Audit, Pinned EvalMath Strict Preflight & Scrubbed Receipt Packager.

Consumes completed P0, P1, P2, P3 outputs from --out-dir, verifies exact pinned EvalMath blob SHA-1
(`bc45006d675378ab963aae42dd3270939e25e150`), runs `--strict --report` on all new empirical contrasts
(preserving exact exit codes and BLOCKED/development_only verdicts), scrubs all local paths/secrets,
and stages reproducible JSON artifacts into `research/bpd_foundations/nan_theta04/`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..nan_theta02.logic_evals import LOGIC_FAMILIES
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.phase_e_audit import (
    EXPECTED_EVALMATH_BLOB,
    _scrub_obj,
    assert_scrubbed,
    run_pinned_evalmath,
)


def _save_clean(path: Path, obj: Any, label: str) -> None:
    import getpass

    path.parent.mkdir(parents=True, exist_ok=True)
    clean_txt = json.dumps(_scrub_obj(obj), indent=2) + "\n"
    assert_scrubbed(clean_txt, label)
    user = getpass.getuser().lower()
    if len(user) >= 3 and (f"\\{user}\\" in clean_txt.lower() or f"/{user}/" in clean_txt.lower()):
        raise ValueError(f"Scrub violation in {label}: local home path leaked")
    path.write_text(clean_txt, encoding="utf-8")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit_publish(
    out_dir: Path,
    repo_dir: Path,
    evalmath_script: Path,
    run_start_iso: str = "",
    run_end_iso: str = "",
) -> Dict[str, Any]:
    print("=== NAN-THETA-04 STATISTICAL AUDIT, EVALMATH PREFLIGHT & RECEIPT STAGING ===", flush=True)
    nan04_repo = repo_dir / "research" / "bpd_foundations" / "nan_theta04"
    receipts_repo = nan04_repo / "receipts"
    receipts_repo.mkdir(parents=True, exist_ok=True)

    p0 = json.loads((out_dir / "p0_factorial_summary.json").read_text(encoding="utf-8")) if (out_dir / "p0_factorial_summary.json").is_file() else None
    p1 = json.loads((out_dir / "ROUTER_RISK.json").read_text(encoding="utf-8")) if (out_dir / "ROUTER_RISK.json").is_file() else None
    p2 = json.loads((out_dir / "SEQUENTIAL_HANDOFF.json").read_text(encoding="utf-8")) if (out_dir / "SEQUENTIAL_HANDOFF.json").is_file() else None
    p3 = json.loads((out_dir / "p3_positive_gain_summary.json").read_text(encoding="utf-8")) if (out_dir / "p3_positive_gain_summary.json").is_file() else None

    evalmath_reports: Dict[str, Any] = {}

    # 1. P0 EvalMath Strict Preflight: complete 2x2 factorial + repaired same-bg shams
    if p0 is not None and (out_dir / "p0_factorial_world_interactions.json").is_file():
        w_int = json.loads((out_dir / "p0_factorial_world_interactions.json").read_text(encoding="utf-8"))
        # Load per-world outcomes for cell_00, full_v2, loop1_only, and repaired shams
        r_full = {r["world"]: int(r["correct"]) for r in json.loads((out_dir / "p0_cond_full_v2_routed.json").read_text(encoding="utf-8"))["rows"] if r["family"] in LOGIC_FAMILIES}
        r_l1 = {r["world"]: int(r["correct"]) for r in json.loads((out_dir / "p0_cond_no_loop0_adapters.json").read_text(encoding="utf-8"))["rows"] if r["family"] in LOGIC_FAMILIES}
        r_bg = {r["world"]: int(r["correct"]) for r in json.loads((out_dir / "p0_cond_both_adapters_off_bg_on.json").read_text(encoding="utf-8"))["rows"] if r["family"] in LOGIC_FAMILIES}
        r_sb1 = {r["world"]: int(r["correct"]) for r in json.loads((out_dir / "p0_cond_sham_both_bg_on_s1.json").read_text(encoding="utf-8"))["rows"] if r["family"] in LOGIC_FAMILIES}
        r_sb2 = {r["world"]: int(r["correct"]) for r in json.loads((out_dir / "p0_cond_sham_both_bg_on_s2.json").read_text(encoding="utf-8"))["rows"] if r["family"] in LOGIC_FAMILIES}
        r_sl1 = {r["world"]: int(r["correct"]) for r in json.loads((out_dir / "p0_cond_sham_loop1_bg_on_s1.json").read_text(encoding="utf-8"))["rows"] if r["family"] in LOGIC_FAMILIES}
        r_sl2 = {r["world"]: int(r["correct"]) for r in json.loads((out_dir / "p0_cond_sham_loop1_bg_on_s2.json").read_text(encoding="utf-8"))["rows"] if r["family"] in LOGIC_FAMILIES}
        worlds_160 = sorted(w_int.keys())

        # 1a. Complete 2x2 factorial half-interaction (d_w/2 in [-1, +1] required by EvalMath bounded effect schema) on all 160 worlds
        pilot_p0_int = {
            "schema_version": 1,
            "experiment_id": "nan-theta04-p0-complete-2x2-factorial-half-interaction-160worlds",
            "independent_unit": "fresh_canonical_task_world_conditional_on_one_checkpoint_root_half_interaction_scale",
            "alpha": "0.05",
            "scientific_min_effect": "0.04",
            "target_effect": "0.075",
            "measurement_resolution": "0.50",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 15,
            "confirm_units_planned": 160,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": w,
                    "paired_effect": f"{w_int[w] / 2.0:.6f}",
                    "sham_effects": [f"{(r_sb1[w] - r_bg[w]) / 2.0:.6f}", f"{(r_sb2[w] - r_bg[w]) / 2.0:.6f}"],
                }
                for w in worlds_160
            ],
        }
        evalmath_reports["p0_factorial_half_interaction_160worlds"] = run_pinned_evalmath(
            pilot_p0_int,
            out_dir / "evalmath_pilot_p0_factorial_160.json",
            out_dir / "evalmath_report_p0_factorial_160.json",
            evalmath_script,
        )

        # 1b. Same-background full_v2 vs cell_00 with repaired same-background shams (80 disjoint pairs)
        rows_80 = []
        for i in range(80):
            ws = worlds_160[2 * i : 2 * i + 2]
            pe = sum(r_full[w] - r_bg[w] for w in ws) / 2.0
            sh1 = sum(r_sb1[w] - r_bg[w] for w in ws) / 2.0
            sh2 = sum(r_sb2[w] - r_bg[w] for w in ws) / 2.0
            rows_80.append({"unit_id": f"p0_pair_{i:02d}", "paired_effect": f"{pe:.6f}", "sham_effects": [f"{sh1:.6f}", f"{sh2:.6f}"]})
        pilot_p0_bg = {
            "schema_version": 1,
            "experiment_id": "nan-theta04-p0-full-vs-cell00-repaired-same-bg-sham-80pairs",
            "independent_unit": "fresh_disjoint_world_pairs_conditional_on_one_checkpoint_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.15",
            "measurement_resolution": "0.50",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 15,
            "confirm_units_planned": 80,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": rows_80,
        }
        evalmath_reports["p0_full_vs_cell00_repaired_sham_80pairs"] = run_pinned_evalmath(
            pilot_p0_bg,
            out_dir / "evalmath_pilot_p0_same_bg_80pairs.json",
            out_dir / "evalmath_report_p0_same_bg_80pairs.json",
            evalmath_script,
        )

        # 1c. Same-background loop1_only vs cell_00 with repaired loop1 same-background shams (160 worlds)
        pilot_p0_l1 = {
            "schema_version": 1,
            "experiment_id": "nan-theta04-p0-loop1-vs-cell00-repaired-loop1-sham-160worlds",
            "independent_unit": "fresh_canonical_task_world_conditional_on_one_checkpoint_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.15",
            "measurement_resolution": "0.50",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 15,
            "confirm_units_planned": 160,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": w,
                    "paired_effect": f"{r_l1[w] - r_bg[w]:.6f}",
                    "sham_effects": [f"{r_sl1[w] - r_bg[w]:.6f}", f"{r_sl2[w] - r_bg[w]:.6f}"],
                }
                for w in worlds_160
            ],
        }
        evalmath_reports["p0_loop1_vs_cell00_repaired_sham_160worlds"] = run_pinned_evalmath(
            pilot_p0_l1,
            out_dir / "evalmath_pilot_p0_loop1_160.json",
            out_dir / "evalmath_report_p0_loop1_160.json",
            evalmath_script,
        )

    # 2. P1 EvalMath Strict Preflight: Locked Primary Router vs Tuned Original on 200 fresh para+novel worlds
    if p1 is not None and (out_dir / "p1_router_rows.json").is_file():
        r1 = json.loads((out_dir / "p1_router_rows.json").read_text(encoding="utf-8"))
        prim_name = p1["selection_exposure"]["locked_primary_router"]
        prim_rows = r1["routers"][prim_name]["paraphrase"] + r1["routers"][prim_name]["novel"]
        tuned_rows = r1["routers"]["orig_embed_recalibrated"]["paraphrase"] + r1["routers"]["orig_embed_recalibrated"]["novel"]
        lex_rows = r1["routers"]["lexical_tfidf_len"]["paraphrase"] + r1["routers"]["lexical_tfidf_len"]["novel"]
        concat_rows = r1["routers"]["concat_embed_L14_centered_centroid"]["paraphrase"] + r1["routers"]["concat_embed_L14_centered_centroid"]["novel"]
        ps_p1 = paired_score(tuned_rows, prim_rows)
        # Empirical null-policy comparator residuals (primary vs lexical / concat locked zero-OOD policies)
        ps_p1_null1 = paired_score(lex_rows, prim_rows)["world_effects"]
        ps_p1_null2 = paired_score(concat_rows, prim_rows)["world_effects"]
        pilot_p1 = {
            "schema_version": 1,
            "experiment_id": "nan-theta04-p1-primary-router-vs-tuned-orig-200worlds",
            "independent_unit": "fresh_paraphrase_and_novel_task_worlds_single_checkpoint_root_policy_null_floor",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.12",
            "measurement_resolution": "0.005",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": p1["selection_exposure"]["n_router_families_compared"],
            "confirm_units_planned": 200,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": w,
                    "paired_effect": f"{v:.6f}",
                    "sham_effects": [f"{ps_p1_null1[w]:.6f}", f"{ps_p1_null2[w]:.6f}"],
                }
                for w, v in sorted(ps_p1["world_effects"].items())
            ],
        }
        evalmath_reports["p1_primary_vs_tuned_orig_200worlds"] = run_pinned_evalmath(
            pilot_p1,
            out_dir / "evalmath_pilot_p1_router_200.json",
            out_dir / "evalmath_report_p1_router_200.json",
            evalmath_script,
        )

    # 3. P2 EvalMath Strict Preflight: Autonomous Sequential vs Compute-Matched Two-Stage Base on 72 fresh mixed worlds
    if p2 is not None and (out_dir / "p2_sequential_rows.json").is_file():
        r2 = json.loads((out_dir / "p2_sequential_rows.json").read_text(encoding="utf-8"))
        ps_p2 = paired_score(r2["two_stage_base_base"], r2["autonomous_parser_seq_p1"])
        # Empirical same-compute placebo control: non-switching static-expert 2-stage minus two_stage_base_base,
        # plus 1-shot P1 routed minus 1-shot Base (no sequential handoff)
        ps_p2_null1 = paired_score(r2["two_stage_base_base"], r2["two_stage_same_expert_static"])["world_effects"]
        ps_p2_null2 = paired_score(r2["single_shot_base"], r2["single_shot_p1_routed"])["world_effects"]
        pilot_p2 = {
            "schema_version": 1,
            "experiment_id": "nan-theta04-p2-autonomous-seq-vs-two-stage-base-72worlds",
            "independent_unit": "fresh_mixed_multi_regime_task_worlds_single_checkpoint_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.15",
            "measurement_resolution": "0.0139",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 10,
            "confirm_units_planned": 72,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": True,
            "pilot": [
                {
                    "unit_id": w,
                    "paired_effect": f"{v:.6f}",
                    "sham_effects": [f"{ps_p2_null1[w]:.6f}", f"{ps_p2_null2[w]:.6f}"],
                }
                for w, v in sorted(ps_p2["world_effects"].items())
            ],
        }
        evalmath_reports["p2_autonomous_seq_vs_two_stage_base_72worlds"] = run_pinned_evalmath(
            pilot_p2,
            out_dir / "evalmath_pilot_p2_sequential_72.json",
            out_dir / "evalmath_report_p2_sequential_72.json",
            evalmath_script,
        )
        if "autonomous_lm_planner_seq_p1" in r2:
            ps_p2_lm = paired_score(r2["two_stage_base_base"], r2["autonomous_lm_planner_seq_p1"])
            pilot_p2_lm = {
                **pilot_p2,
                "experiment_id": "nan-theta04-p2-lm-planner-seq-vs-two-stage-base-72worlds",
                "pilot": [
                    {
                        "unit_id": w,
                        "paired_effect": f"{v:.6f}",
                        "sham_effects": [f"{ps_p2_null1[w]:.6f}", f"{ps_p2_null2[w]:.6f}"],
                    }
                    for w, v in sorted(ps_p2_lm["world_effects"].items())
                ],
            }
            evalmath_reports["p2_lm_planner_vs_two_stage_base_72worlds"] = run_pinned_evalmath(
                pilot_p2_lm,
                out_dir / "evalmath_pilot_p2_lm_planner_72.json",
                out_dir / "evalmath_report_p2_lm_planner_72.json",
                evalmath_script,
            )

    # 4. P3 EvalMath Strict Preflight: Positive-Gain V_grad Decoupled vs Tied (64 worlds, units_independent=False for model-root transfer!)
    if p3 is not None:
        r_dec_ord = out_dir / "p3_run_VGRAD_DECOUPLED__constraint_order__s30391.json"
        r_dec_syl = out_dir / "p3_run_VGRAD_DECOUPLED__syllogism_fol__s30391.json"
        r_tie_ord = out_dir / "p3_run_VGRAD_TIED__constraint_order__s30391.json"
        r_tie_syl = out_dir / "p3_run_VGRAD_TIED__syllogism_fol__s30391.json"
        if all(x.is_file() for x in (r_dec_ord, r_dec_syl, r_tie_ord, r_tie_syl)):
            dec_rows = json.loads(r_dec_ord.read_text(encoding="utf-8"))["fixed_final_direct_rows"] + json.loads(r_dec_syl.read_text(encoding="utf-8"))["fixed_final_direct_rows"]
            tie_rows = json.loads(r_tie_ord.read_text(encoding="utf-8"))["fixed_final_direct_rows"] + json.loads(r_tie_syl.read_text(encoding="utf-8"))["fixed_final_direct_rows"]
            ps_p3 = paired_score(tie_rows, dec_rows)
            # Check if 2nd seed exists for within-arm repeatability sham
            sham_map = {}
            r_tie2_ord = out_dir / "p3_run_VGRAD_TIED__constraint_order__s30491.json"
            r_tie2_syl = out_dir / "p3_run_VGRAD_TIED__syllogism_fol__s30491.json"
            if r_tie2_ord.is_file() and r_tie2_syl.is_file():
                tie2_rows = json.loads(r_tie2_ord.read_text(encoding="utf-8"))["fixed_final_direct_rows"] + json.loads(r_tie2_syl.read_text(encoding="utf-8"))["fixed_final_direct_rows"]
                sham_map = paired_score(tie_rows, tie2_rows)["world_effects"]
            p3_pilot_rows = []
            for w, v in sorted(ps_p3["world_effects"].items()):
                row = {"unit_id": w, "paired_effect": f"{v:.6f}"}
                if w in sham_map:
                    row["sham_effects"] = [f"{sham_map[w]:.6f}"]
                p3_pilot_rows.append(row)
            pilot_p3 = {
                "schema_version": 1,
                "experiment_id": "nan-theta04-p3-vgrad-decoupled-vs-tied-positive-gain-64worlds",
                "independent_unit": "fresh_primary_task_worlds_single_model_root_NOT_independent_model_roots",
                "alpha": "0.05",
                "scientific_min_effect": "0.08",
                "target_effect": "0.15",
                "measurement_resolution": "0.50",
                "sham_quantile": "0.95",
                "sham_confidence": "0.95",
                "planned_comparisons": max(1, len(p3.get("matched_contrasts_fixed_final", {}))),
                "confirm_units_planned": 64,
                "pilot_from_development_only": True,
                "heldout_sealed": False,
                "units_independent": False,  # Architecture transfer claim has n_model_roots = 1!
                "pilot": p3_pilot_rows,
            }
            evalmath_reports["p3_vgrad_decoupled_vs_tied_64worlds"] = run_pinned_evalmath(
                pilot_p3,
                out_dir / "evalmath_pilot_p3_decoupled_vs_tied_64.json",
                out_dir / "evalmath_report_p3_decoupled_vs_tied_64.json",
                evalmath_script,
            )
            r_curv_ord = out_dir / "p3_run_VGRAD_DECOUPLED_CURV__constraint_order__s30391.json"
            r_curv_syl = out_dir / "p3_run_VGRAD_DECOUPLED_CURV__syllogism_fol__s30391.json"
            if r_curv_ord.is_file() and r_curv_syl.is_file():
                curv_rows = json.loads(r_curv_ord.read_text(encoding="utf-8"))["fixed_final_direct_rows"] + json.loads(r_curv_syl.read_text(encoding="utf-8"))["fixed_final_direct_rows"]
                ps_curv = paired_score(dec_rows, curv_rows)
                pilot_curv = {
                    **pilot_p3,
                    "experiment_id": "nan-theta04-p3-curv-vs-decoupled-64worlds",
                    "pilot": [
                        {"unit_id": w, "paired_effect": f"{v:.6f}"}
                        for w, v in sorted(ps_curv["world_effects"].items())
                    ],
                }
                evalmath_reports["p3_curv_vs_decoupled_64worlds"] = run_pinned_evalmath(
                    pilot_curv,
                    out_dir / "evalmath_pilot_p3_curv_vs_decoupled_64.json",
                    out_dir / "evalmath_report_p3_curv_vs_decoupled_64.json",
                    evalmath_script,
                )

    npu_rec_path = out_dir / "npu_qwen3_theta_receipt.json"
    npu_rec_data = json.loads(npu_rec_path.read_text(encoding="utf-8")) if npu_rec_path.is_file() else None

    # 5. Build REGISTRATION.json, environment.json, COMPUTE_RECEIPT.json
    git_head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    registration = {
        "campaign_id": "NAN-THETA-04",
        "branch": "research/nan-theta04-router-synergy",
        "starting_commit": "39aeedfaee71fc0b25cd3439004adf5de7f1b5bf",
        "base_commit_at_audit": git_head,
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "sealed_cohorts_accessed": False,
        "confirmation_authorized": False,
        "n_model_roots": 1,
        "base_model_repo": "Nanbeige/Nanbeige4.3-3B",
        "base_model_revision": "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de",
        "npu_delegation": {
            "backend": npu_rec_data["backend"] if npu_rec_data else None,
            "discrete_gpu_vram_mib": npu_rec_data["discrete_gpu_vram_mib"] if npu_rec_data else None,
            "cuda_initialized": npu_rec_data["cuda_initialized_in_npu_process"] if npu_rec_data else None,
            "delegated_models": ["Qwen3-Embedding-8B", "Theta-1B"] if npu_rec_data else [],
        },
        "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB,
        "worlds04_namespace": "nan_theta04_dev_20261214_v1",
        "worlds04_sha256": p0["worlds04_sha256"] if p0 else None,
        "scientific_floors": {
            "p0_factorial_floor_pp": 8.0,
            "p0_factorial_target_pp": 15.0,
            "p1_abstention_reduction_pp": 20.0,
            "p1_task_acc_gain_vs_tuned_orig_pp": 8.0,
            "p1_wrong_expert_max_pct": 2.0,
            "p1_ood_95pct_ucb_max_pct": 5.0,
            "p2_seq_vs_two_stage_base_pp": 8.0,
            "p3_positive_gain_vs_base_and_tied_pp": 8.0,
        },
        "evalmath_verdicts": {
            k: {
                "exit_code": v["exit_code"],
                "verdict": v["report"]["verdict"] if v.get("report") else None,
                "statistical_gate": v["report"]["statistical_gate"] if v.get("report") else None,
                "reasons": v["report"]["reasons"] if v.get("report") else None,
            }
            for k, v in evalmath_reports.items()
        },
    }

    import torch
    env_doc = {
        "campaign_id": "NAN-THETA-04",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB,
        "colab_cus_used": 0,
        "run_start_iso": run_start_iso,
        "run_end_iso": run_end_iso,
    }

    p0_s = float(p0["total_elapsed_s"]) if p0 else 0.0
    p1_s = float(p1["total_elapsed_s"]) if p1 else 0.0
    p2_s = float(p2["total_elapsed_s"]) if p2 else 0.0
    p3_s = float(p3["total_elapsed_s"]) if p3 else 0.0
    tot_s = round(p0_s + p1_s + p2_s + p3_s, 2)

    p3_runs = p3.get("runs", {}) if p3 else {}
    compute_receipt = {
        "campaign_id": "NAN-THETA-04",
        "hardware": env_doc["gpu_name"],
        "colab_cus_used": 0,
        "phase_timings_s": {
            "p0_synergy_factorial": p0_s,
            "p1_internal_router": p1_s,
            "p2_autonomous_sequential": p2_s,
            "p3_positive_gain_tournament": p3_s,
            "total_gpu_wall_s": tot_s,
            "total_gpu_wall_hours": round(tot_s / 3600.0, 3),
        },
        "peak_vram_gib_by_phase": {
            "p0": p0.get("peak_vram_gib") if p0 else None,
            "p1": p1.get("peak_vram_gib") if p1 else None,
            "p2": p2.get("peak_vram_gib") if p2 else None,
            "p3_max_run": max((r["compute"]["peak_vram_gib"] for r in p3_runs.values()), default=None),
        },
        "npu_delegation_compute": {
            "backend": npu_rec_data["backend"] if npu_rec_data else None,
            "discrete_gpu_vram_mib": 0,
            "total_npu_wall_s": float(npu_rec_data["total_elapsed_s"]) if npu_rec_data else 0.0,
            "qwen3_8b_npu_peak_rss_gb": npu_rec_data["qwen3_8b_npu"]["peak_rss_gb"] if npu_rec_data else None,
            "theta_1b_npu_peak_rss_gb": npu_rec_data["theta_1b_npu"]["peak_rss_gb"] if npu_rec_data else None,
        },
        "p3_totals": {
            "completed_runs": len(p3_runs),
            "skipped_due_to_deadline": p3.get("skipped_due_to_deadline", []) if p3 else [],
            "total_updates": sum(r["compute"]["total_updates"] for r in p3_runs.values()),
            "total_context_tokens": sum(r["compute"]["total_context_tokens"] for r in p3_runs.values()),
            "total_nonpadding_supervised_tokens": sum(r["compute"]["nonpadding_supervised_tokens"] for r in p3_runs.values()),
            "total_simpo_neg_pairs_evaluated": sum(r["compute"]["simpo_neg_pairs_evaluated"] for r in p3_runs.values()),
        },
        "p3_per_run_compute": {rk: r["compute"] for rk, r in p3_runs.items()},
    }

    # 6. Stage scrubbed top-level JSONs and compact receipts cleanly into repo!
    _save_clean(nan04_repo / "REGISTRATION.json", registration, "REGISTRATION.json")
    _save_clean(nan04_repo / "environment.json", env_doc, "environment.json")
    _save_clean(nan04_repo / "COMPUTE_RECEIPT.json", compute_receipt, "COMPUTE_RECEIPT.json")
    if p1 is not None:
        _save_clean(nan04_repo / "ROUTER_RISK.json", p1, "ROUTER_RISK.json")
    if p2 is not None:
        _save_clean(nan04_repo / "SEQUENTIAL_HANDOFF.json", p2, "SEQUENTIAL_HANDOFF.json")

    # Stage receipts/
    if p0 is not None:
        _save_clean(receipts_repo / "p0_factorial_summary.json", p0, "receipts/p0_factorial_summary.json")
        # Compact paired P0 prediction outcomes (without verbose completion text)
        p0_paired = {}
        for cname in p0["conditions"]:
            cf = out_dir / f"p0_cond_{cname}.json"
            if cf.is_file():
                p0_paired[cname] = [
                    {k: r[k] for k in ("id", "world", "family", "gold", "pred", "correct", "proof_valid", "routed_expert", "router_sim", "decode_tokens")}
                    for r in json.loads(cf.read_text(encoding="utf-8"))["rows"]
                ]
        _save_clean(receipts_repo / "p0_paired_predictions.json", p0_paired, "receipts/p0_paired_predictions.json")

    if p1 is not None and (out_dir / "p1_router_rows.json").is_file():
        r1 = json.loads((out_dir / "p1_router_rows.json").read_text(encoding="utf-8"))
        _save_clean(receipts_repo / "p1_router_predictions.json", r1, "receipts/p1_router_predictions.json")
        if (out_dir / "p1_locked_router.json").is_file():
            lr = json.loads((out_dir / "p1_locked_router.json").read_text(encoding="utf-8"))
            _save_clean(receipts_repo / "p1_locked_router_policy.json", {k: v for k, v in lr.items() if k != "centroids"}, "receipts/p1_locked_router_policy.json")

    if p2 is not None and (out_dir / "p2_sequential_rows.json").is_file():
        r2 = json.loads((out_dir / "p2_sequential_rows.json").read_text(encoding="utf-8"))
        r2_compact = {
            arm: [{k: row[k] for k in row if k != "output"} for row in rows]
            for arm, rows in r2.items()
        }
        _save_clean(receipts_repo / "p2_sequential_predictions.json", r2_compact, "receipts/p2_sequential_predictions.json")

    if p3 is not None:
        _save_clean(receipts_repo / "p3_positive_gain_summary.json", p3, "receipts/p3_positive_gain_summary.json")
        if (out_dir / "p3_vgrad_and_curvature_audit.json").is_file():
            _save_clean(receipts_repo / "p3_vgrad_and_curvature_audit.json", json.loads((out_dir / "p3_vgrad_and_curvature_audit.json").read_text(encoding="utf-8")), "receipts/p3_vgrad_and_curvature_audit.json")
        p3_compact = {"runs": {}}
        for rk in p3["runs"]:
            rf = out_dir / f"p3_run_{rk}.json"
            if rf.is_file():
                d = json.loads(rf.read_text(encoding="utf-8"))
                p3_compact["runs"][rk] = {
                    "fixed_final_direct": [{k: x[k] for k in x if k != "output"} for x in d["fixed_final_direct_rows"]],
                    "val_selected_direct": [{k: x[k] for k in x if k != "output"} for x in d["val_selected_direct_rows"]],
                }
        _save_clean(receipts_repo / "p3_paired_predictions.json", p3_compact, "receipts/p3_paired_predictions.json")

    for p_em in sorted(out_dir.glob("evalmath_*.json")):
        _save_clean(receipts_repo / p_em.name, json.loads(p_em.read_text(encoding="utf-8")), f"receipts/{p_em.name}")

    if npu_rec_data is not None:
        _save_clean(receipts_repo / "npu_qwen3_theta_receipt.json", npu_rec_data, "receipts/npu_qwen3_theta_receipt.json")

    # Pure-CPU subspace comparison between AMD XDNA2 NPU Theta-1B priors and P3 train-only V_grad priors
    theta_npu_pt = out_dir / "p3_theta1b_npu_priors.pt"
    vgrad_pt = out_dir / "p3_vgrad_priors.pt"
    if theta_npu_pt.is_file() and vgrad_pt.is_file():
        th_d = torch.load(theta_npu_pt, map_location="cpu", weights_only=True)
        vg_d = torch.load(vgrad_pt, map_location="cpu", weights_only=True)
        sub_cmp: Dict[str, Any] = {"families": {}}
        for fam, th_mats in th_d.get("families", {}).items():
            if fam not in vg_d:
                continue
            fam_out = {}
            for k, v_npu in th_mats.items():
                if k not in vg_d[fam]["bases_decoupled"]:
                    continue
                v0, v1 = vg_d[fam]["bases_decoupled"][k]
                vt = vg_d[fam]["bases_tied"][k]
                q_n, _ = torch.linalg.qr(v_npu.float().T, mode="reduced")
                q_0, _ = torch.linalg.qr(v0.float().T, mode="reduced")
                q_1, _ = torch.linalg.qr(v1.float().T, mode="reduced")
                q_t, _ = torch.linalg.qr(vt.float().T, mode="reduced")
                in_f = int(v_npu.shape[1])
                r_n = int(q_n.shape[1])
                fam_out[k] = {
                    "in_features": in_f,
                    "rank_npu_theta1b": r_n,
                    "mean_sq_cos_vs_vgrad_loop0_r16": round(float(torch.linalg.svdvals(q_n.T @ q_0).pow(2).mean().item()), 6),
                    "mean_sq_cos_vs_vgrad_loop1_r16": round(float(torch.linalg.svdvals(q_n.T @ q_1).pow(2).mean().item()), 6),
                    "mean_sq_cos_vs_vgrad_tied_r32": round(float(torch.linalg.svdvals(q_n.T @ q_t).pow(2).mean().item()), 6),
                    "expected_random_overlap_r16": round(16.0 / float(in_f), 6),
                    "expected_random_overlap_r32": round(32.0 / float(in_f), 6),
                }
            sub_cmp["families"][fam] = fam_out
        _save_clean(receipts_repo / "npu_theta1b_vs_vgrad_subspace.json", sub_cmp, "receipts/npu_theta1b_vs_vgrad_subspace.json")

    # Stage worlds04 manifest metadata (without 2,880 redundant train_aug prompts so repo stays compact & <100 MB, while recording exact SHA256!)
    w04_path = out_dir / "worlds04_frozen.json"
    if w04_path.is_file():
        w04_full = json.loads(w04_path.read_text(encoding="utf-8"))
        w04_meta = {k: v for k, v in w04_full.items() if k != "suites"}
        w04_meta["full_frozen_file_sha256"] = _sha256_file(w04_path)
        w04_meta["suite_item_sha256"] = {
            sk: hashlib.sha256(json.dumps(sv, sort_keys=True).encode("utf-8")).hexdigest()
            for sk, sv in w04_full["suites"].items()
        }
        _save_clean(receipts_repo / "worlds04_manifest.json", w04_meta, "receipts/worlds04_manifest.json")

    print(f"[audit] Staged scrubbed artifacts and {len(evalmath_reports)} EvalMath strict reports.", flush=True)
    return {"registration": registration, "compute_receipt": compute_receipt, "evalmath": evalmath_reports}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--evalmath-script", type=Path, required=True)
    ap.add_argument("--run-start-iso", type=str, default="")
    ap.add_argument("--run-end-iso", type=str, default="")
    args = ap.parse_args()
    run_audit_publish(args.out_dir, args.repo_dir, args.evalmath_script, args.run_start_iso, args.run_end_iso)
    print("AUDIT_PUBLISH_COMPLETE", flush=True)
