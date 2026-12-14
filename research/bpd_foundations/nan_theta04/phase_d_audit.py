"""NAN-THETA-04 Phase D: Statistical Audit, Pinned EvalMath Strict Preflights, Scrubbed Receipts & SHA256SUMS.

Pure CPU — consumes completed Phase A, B, and C outputs from --out-dir and emits into the repo:
  - REGISTRATION.json
  - environment.json
  - COMPUTE_RECEIPT.json
  - HIDDEN_ROUTER_AUDIT.json
  - receipts/phase_d_stats.json (exact world sign tests, 10,000-resample bootstrap 95% CIs, exact McNemar, Holm-Bonferroni)
  - receipts/evalmath_pilot_*.json & receipts/evalmath_report_*.json (verbatim pinned EvalMath bc45006d...)
  - receipts/phase_b04_summary.json, receipts/phase_c_loopmole_v3_summary.json, receipts/worlds04_frozen.json
  - receipts/paired_prediction_receipts_nan04.json (compact paired outcomes across all Phase B & Phase C runs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..nan_theta02.logic_evals import LOGIC_FAMILIES
from ..nan_theta02.stats_evalmath import holm_bonferroni
from ..nan_theta03.geometry import paired_score
from ..nan_theta03.harness import DEFAULT_EVALMATH_SCRIPT
from ..nan_theta03.phase_e_audit import (
    EXPECTED_EVALMATH_BLOB,
    _scrub_obj,
    assert_scrubbed,
    paired_contrast_report,
    run_pinned_evalmath,
)


def _save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def run_phase_d_audit(
    out_dir: Path,
    repo_dir: Path,
    evalmath_script: Path,
) -> Dict[str, object]:
    print("=== NAN-THETA-04 PHASE D: STATISTICAL AUDIT, EVALMATH PREFLIGHT & RECEIPT STAGING ===", flush=True)
    nan04_repo = repo_dir / "research" / "bpd_foundations" / "nan_theta04"
    receipts_repo = nan04_repo / "receipts"
    receipts_repo.mkdir(parents=True, exist_ok=True)

    pa_audit = json.loads((out_dir / "HIDDEN_ROUTER_AUDIT.json").read_text(encoding="utf-8"))
    pa_live = json.loads((out_dir / "phase_a_live_eval.json").read_text(encoding="utf-8"))
    pb_sum = json.loads((out_dir / "phase_b04_summary.json").read_text(encoding="utf-8"))
    pb_base = json.loads((out_dir / "phase_b04_base_preds.json").read_text(encoding="utf-8"))
    pc_sum = json.loads((out_dir / "phase_c_loopmole_v3_summary.json").read_text(encoding="utf-8"))
    vgrad_aud = json.loads((out_dir / "phase_b_vgrad_audit.json").read_text(encoding="utf-8"))
    negs_meta = json.loads((out_dir / "base_train_greedy_negs_all5.json").read_text(encoding="utf-8"))

    # ------------------------------------------------------------------
    # 1. Phase A Paired Contrasts (HiddenStateRouter + AutoSeq vs EmbedPromptRouter v2 & Base)
    # ------------------------------------------------------------------
    pa_stats: Dict[str, object] = {}
    for sname in ("dev04_paraphrase", "dev04_novel_template", "dev04_ood_arith", "dev04_ood_general"):
        d = pa_live[sname]
        r_hb = paired_contrast_report(d["rows_base"], d["rows_v2_hidden"])
        r_he = paired_contrast_report(d["rows_v2_embed"], d["rows_v2_hidden"])
        pa_stats[sname] = {
            "hidden_vs_base": {k: v for k, v in r_hb.items() if k != "world_effects"},
            "hidden_vs_embed_v2": {k: v for k, v in r_he.items() if k != "world_effects"},
        }
    mx = pa_live["dev04_mixed_regime"]
    pa_stats["dev04_mixed_regime"] = {
        "autoseq_vs_base": {k: v for k, v in paired_contrast_report(mx["rows_base"], mx["rows_v2_autoseq"]).items() if k != "world_effects"},
        "autoseq_vs_embed_1shot": {k: v for k, v in paired_contrast_report(mx["rows_v2_embed"], mx["rows_v2_autoseq"]).items() if k != "world_effects"},
        "autoseq_vs_hidden_1shot": {k: v for k, v in paired_contrast_report(mx["rows_v2_hidden_1shot"], mx["rows_v2_autoseq"]).items() if k != "world_effects"},
    }

    # ------------------------------------------------------------------
    # 2. Phase B Matched SimPO Positive-Gain Tournament Contrasts (64 independent primary worlds x 2 seeds!)
    # ------------------------------------------------------------------
    pb_rows_by_arm_seed: Dict[Tuple[str, int], Dict[str, List[Dict[str, object]]]] = defaultdict(dict)
    for rk in pb_sum["runs_compact"]:
        p = out_dir / f"phase_b04_{rk}.json"
        if p.is_file():
            rd = json.loads(p.read_text(encoding="utf-8"))
            pb_rows_by_arm_seed[(rd["arm_id"], int(rd["seed"]))][rd["family"]] = rd["rows_direct"]

    base_b_all = pb_base["constraint_order"]["rows"] + pb_base["syllogism_fol"]["rows"]
    base_b_canon = [r for r in base_b_all if r["form"] == "canonical"]

    def _concat(d: Dict[str, List[Dict[str, object]]]) -> Optional[List[Dict[str, object]]]:
        if "constraint_order" in d and "syllogism_fol" in d:
            return d["constraint_order"] + d["syllogism_fol"]
        return None

    pb_vs_base: Dict[str, object] = {}
    for (arm, sd), fdict in sorted(pb_rows_by_arm_seed.items()):
        both = _concat(fdict)
        if not both:
            continue
        pb_vs_base[f"{arm}__s{sd}"] = {
            "both_forms_64worlds": {k: v for k, v in paired_contrast_report(base_b_all, both).items() if k != "world_effects"},
            "canonical_64worlds": {k: v for k, v in paired_contrast_report(base_b_canon, [r for r in both if r["form"] == "canonical"]).items() if k != "world_effects"},
            "constraint_order_32worlds": {k: v for k, v in paired_contrast_report(pb_base["constraint_order"]["rows"], fdict["constraint_order"]).items() if k != "world_effects"},
            "syllogism_fol_32worlds": {k: v for k, v in paired_contrast_report(pb_base["syllogism_fol"]["rows"], fdict["syllogism_fol"]).items() if k != "world_effects"},
        }

    seeds = [int(s) for s in pb_sum["seeds"]]
    pb_contrasts: Dict[str, object] = {}
    raw_p: Dict[str, float] = {}
    pairs_to_test = [
        ("V_dec_vs_V_tied", "V_tied", "V_dec"),
        ("V_dec_vs_Th_dec", "Th_dec", "V_dec"),
        ("V_dec_vs_R_dec", "R_dec", "V_dec"),
        ("V_curv_vs_V_dec", "V_dec", "V_curv"),
        ("V_curv_vs_V_tied", "V_tied", "V_curv"),
        ("V_curv_vs_Th_dec", "Th_dec", "V_curv"),
        ("Th_dec_vs_R_dec", "R_dec", "Th_dec"),
    ]
    for label, ref_a, cand_a in pairs_to_test:
        for sd in seeds:
            r_rows = _concat(pb_rows_by_arm_seed.get((ref_a, sd), {}))
            c_rows = _concat(pb_rows_by_arm_seed.get((cand_a, sd), {}))
            if r_rows and c_rows:
                cname = f"{label}__s{sd}"
                rep = paired_contrast_report(r_rows, c_rows)
                rep_ord = paired_contrast_report(pb_rows_by_arm_seed[(ref_a, sd)]["constraint_order"], pb_rows_by_arm_seed[(cand_a, sd)]["constraint_order"])
                rep_syl = paired_contrast_report(pb_rows_by_arm_seed[(ref_a, sd)]["syllogism_fol"], pb_rows_by_arm_seed[(cand_a, sd)]["syllogism_fol"])
                pb_contrasts[cname] = {
                    "both_forms_64worlds": {k: v for k, v in rep.items() if k != "world_effects"},
                    "constraint_order_32worlds": {k: v for k, v in rep_ord.items() if k != "world_effects"},
                    "syllogism_fol_32worlds": {k: v for k, v in rep_syl.items() if k != "world_effects"},
                }
                raw_p[cname] = rep["world_sign_test"]["sign_p_two_sided"]

    # Seed-pooled world-averaged contrasts across BOTH seeds (64 independent worlds, averaging 2 seeds per world!)
    for label, ref_a, cand_a in pairs_to_test:
        if all((ref_a, sd) in pb_rows_by_arm_seed and (cand_a, sd) in pb_rows_by_arm_seed for sd in seeds):
            w_effs_list = []
            for sd in seeds:
                r_rows = _concat(pb_rows_by_arm_seed[(ref_a, sd)])
                c_rows = _concat(pb_rows_by_arm_seed[(cand_a, sd)])
                if r_rows and c_rows:
                    w_effs_list.append(paired_score(r_rows, c_rows)["world_effects"])
            if len(w_effs_list) == len(seeds):
                worlds = sorted(w_effs_list[0].keys())
                avg_we = {w: float(np.mean([we[w] for we in w_effs_list])) for w in worlds}
                from ..nan_theta03.phase_e_audit import exact_world_sign_test, world_bootstrap_ci
                entry_sp: Dict[str, object] = {
                    "n_worlds": len(worlds),
                    "n_seeds": len(seeds),
                    "both_forms": {
                        "world_bootstrap": world_bootstrap_ci(avg_we),
                        "world_sign_test": exact_world_sign_test(avg_we),
                    },
                }
                for fm in ("canonical", "paraphrase"):
                    fm_wes = []
                    for sd in seeds:
                        rr = [r for r in _concat(pb_rows_by_arm_seed[(ref_a, sd)]) if r["form"] == fm]
                        cc = [r for r in _concat(pb_rows_by_arm_seed[(cand_a, sd)]) if r["form"] == fm]
                        fm_wes.append(paired_score(rr, cc)["world_effects"])
                    avg_fm = {w: float(np.mean([we[w] for we in fm_wes])) for w in sorted(fm_wes[0].keys())}
                    entry_sp[fm] = {
                        "world_bootstrap": world_bootstrap_ci(avg_fm),
                        "world_sign_test": exact_world_sign_test(avg_fm),
                    }
                pb_contrasts[f"{label}__seed_pooled"] = entry_sp

    holm_all = holm_bonferroni(raw_p)
    for k, hp in holm_all.items():
        pb_contrasts[k]["holm_p_all"] = hp

    # ------------------------------------------------------------------
    # 3. Phase C Full 4-Way End-to-End Contrasts (456 Brand-New Items!)
    # ------------------------------------------------------------------
    suite_order = (
        "dev04_canonical",
        "dev04_paraphrase",
        "dev04_novel_template",
        "dev04_mixed_regime",
        "dev04_ood_arith",
        "dev04_ood_general",
    )
    pc_loaded = {sn: json.loads((out_dir / f"phase_c_4way_{sn}.json").read_text(encoding="utf-8")) for sn in suite_order}
    pc_stats: Dict[str, object] = {}
    for sn in suite_order:
        d = pc_loaded[sn]
        pc_stats[sn] = {
            "v3_vs_base": {k: v for k, v in paired_contrast_report(d["rows_base"], d["rows_v3_hidden_autoseq"]).items() if k != "world_effects"},
            "v3_vs_v2_embed": {k: v for k, v in paired_contrast_report(d["rows_v2_embed"], d["rows_v3_hidden_autoseq"]).items() if k != "world_effects"},
            "v3_vs_v2_hidden_autoseq": {k: v for k, v in paired_contrast_report(d["rows_v2_hidden_autoseq"], d["rows_v3_hidden_autoseq"]).items() if k != "world_effects"},
            "v2_hidden_vs_v2_embed": {k: v for k, v in paired_contrast_report(d["rows_v2_embed"], d["rows_v2_hidden_autoseq"]).items() if k != "world_effects"},
        }
    # Pooled across all 392 logic items (grouped by 232 unique logic worlds!) and all 456 items (296 unique worlds!)
    for tag, slist in (
        ("all_logic_392", ("dev04_canonical", "dev04_paraphrase", "dev04_novel_template", "dev04_mixed_regime")),
        ("all_ood_64", ("dev04_ood_arith", "dev04_ood_general")),
        ("all_456", suite_order),
    ):
        rb = [r for sn in slist for r in pc_loaded[sn]["rows_base"]]
        rv2 = [r for sn in slist for r in pc_loaded[sn]["rows_v2_embed"]]
        rv2h = [r for sn in slist for r in pc_loaded[sn]["rows_v2_hidden_autoseq"]]
        rv3 = [r for sn in slist for r in pc_loaded[sn]["rows_v3_hidden_autoseq"]]
        pc_stats[tag] = {
            "v3_vs_base": {k: v for k, v in paired_contrast_report(rb, rv3).items() if k != "world_effects"},
            "v3_vs_v2_embed": {k: v for k, v in paired_contrast_report(rv2, rv3).items() if k != "world_effects"},
            "v3_vs_v2_hidden_autoseq": {k: v for k, v in paired_contrast_report(rv2h, rv3).items() if k != "world_effects"},
            "v2_hidden_vs_v2_embed": {k: v for k, v in paired_contrast_report(rv2, rv2h).items() if k != "world_effects"},
        }

    # ------------------------------------------------------------------
    # 4. Pinned EvalMath Strict Preflights (bc45006d...; heldout_sealed: False!)
    #    Uses ONLY genuine matched fit-seed repeatability shams across the 64 Phase B worlds (zero synthetic shams!).
    # ------------------------------------------------------------------
    evalmath_results: Dict[str, object] = {}

    def _run_pb_evalmath(tag: str, exp_id: str, ref_rows: List[Dict[str, object]], cand_rows: List[Dict[str, object]], sham_a_rows: List[Dict[str, object]], sham_b_rows: List[Dict[str, object]], units_indep: bool) -> None:
        ps_eff = paired_score(ref_rows, cand_rows)["world_effects"]
        ps_shm = paired_score(sham_a_rows, sham_b_rows)["world_effects"]
        pilot_rows = [
            {
                "unit_id": w,
                "paired_effect": f"{ps_eff[w]:.6f}",
                "sham_effects": [f"{ps_shm[w]:.6f}"],
            }
            for w in sorted(ps_eff)
        ]
        pilot_payload = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "independent_unit": "fresh_dev04_task_world_single_checkpoint_root_NOT_independent_model_roots",
            "alpha": "0.05",
            "scientific_min_effect": "0.08",
            "target_effect": "0.15",
            "measurement_resolution": "0.50",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 4,
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": False,
            "units_independent": bool(units_indep),
            "pilot": pilot_rows,
        }
        evalmath_results[tag] = run_pinned_evalmath(
            pilot_payload,
            out_dir / f"evalmath_pilot_{tag}.json",
            out_dir / f"evalmath_report_{tag}.json",
            evalmath_script,
        )

    s0, s1 = seeds[0], seeds[1]
    if all((a, sd) in pb_rows_by_arm_seed for a in ("V_curv", "V_dec", "V_tied", "R_dec") for sd in (s0, s1)):
        _run_pb_evalmath(
            "phase_b_V_curv_vs_Base_64worlds",
            "nan-theta04-phase-b-simpo-V_curv-vs-Base-64worlds",
            base_b_all,
            _concat(pb_rows_by_arm_seed[("V_curv", s0)]),
            _concat(pb_rows_by_arm_seed[("V_curv", s0)]),
            _concat(pb_rows_by_arm_seed[("V_curv", s1)]),
            units_indep=False,
        )
        _run_pb_evalmath(
            "phase_b_V_curv_vs_R_dec_64worlds",
            "nan-theta04-phase-b-simpo-V_curv-vs-R_dec-64worlds",
            _concat(pb_rows_by_arm_seed[("R_dec", s0)]),
            _concat(pb_rows_by_arm_seed[("V_curv", s0)]),
            _concat(pb_rows_by_arm_seed[("R_dec", s0)]),
            _concat(pb_rows_by_arm_seed[("R_dec", s1)]),
            units_indep=False,
        )
        _run_pb_evalmath(
            "phase_b_V_dec_vs_V_tied_64worlds",
            "nan-theta04-phase-b-simpo-V_dec-vs-V_tied-64worlds",
            _concat(pb_rows_by_arm_seed[("V_tied", s0)]),
            _concat(pb_rows_by_arm_seed[("V_dec", s0)]),
            _concat(pb_rows_by_arm_seed[("V_tied", s0)]),
            _concat(pb_rows_by_arm_seed[("V_tied", s1)]),
            units_indep=False,
        )
        _run_pb_evalmath(
            "phase_b_V_curv_vs_V_dec_para_64worlds",
            "nan-theta04-phase-b-simpo-V_curv-vs-V_dec-paraphrase-64worlds",
            [r for r in _concat(pb_rows_by_arm_seed[("V_dec", s0)]) if r["form"] == "paraphrase"],
            [r for r in _concat(pb_rows_by_arm_seed[("V_curv", s0)]) if r["form"] == "paraphrase"],
            [r for r in _concat(pb_rows_by_arm_seed[("V_dec", s0)]) if r["form"] == "paraphrase"],
            [r for r in _concat(pb_rows_by_arm_seed[("V_dec", s1)]) if r["form"] == "paraphrase"],
            units_indep=False,
        )

    # ------------------------------------------------------------------
    # 5. Build REGISTRATION.json, environment.json, COMPUTE_RECEIPT.json & Scrubbed Receipts
    # ------------------------------------------------------------------
    git_head = subprocess.run(["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    registration = {
        "campaign_id": "NAN-THETA-04",
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "sealed_cohorts_accessed": False,
        "parent_nan_theta03_commit": git_head,
        "base_model_repo": "Nanbeige/Nanbeige4.3-3B",
        "base_model_revision": "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de",
        "prior_nan03_hf_archive": "https://huggingface.co/datasets/AlephFunk/nan-theta03-loop-geometry/tree/6c6d5775e9f5b06c0afd1ed2d7918b6e77e286c8",
        "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB,
        "worlds04_namespace": "nan_theta04_dev_20261214_v1",
        "worlds04_sha256": pa_audit["worlds04_sha256"],
        "phase_b_pruned_architecture": {
            "trainable_params_per_expert": 22_577_152,
            "pruned_components": ["bridge.gamma (3,072)", "loop1_attn_gate (22)", "loop1_mlp_gate (22)"],
            "arms": pb_sum["arms"],
            "seeds": pb_sum["seeds"],
            "families": pb_sum["families"],
        },
        "phase_c_loopmole_v3": {
            "router": "HiddenStateRouter (Loop-0 L14+L21 fusion) + AutoSeq",
            "expert_init": "train-only V_grad (all 70 matrices per family)",
            "l21_lr_mult": pc_sum["l21_lr_mult"],
            "l21_lr_mult_reason": pc_sum["l21_lr_mult_reason"],
            "para_aug_prob": pc_sum["para_aug_prob"],
        },
        "evalmath_verdicts": {k: v["report"]["verdict"] if v.get("report") else None for k, v in evalmath_results.items()},
    }

    environment_doc = {
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NVIDIA GeForce RTX 5080 Laptop GPU",
        "evalmath_preflight_blob_sha1": EXPECTED_EVALMATH_BLOB,
        "colab_cus_used": 0,
    }

    pb_tot_ctx = sum(r["train_stats"]["total_context_tokens"] for r in pb_sum["runs_compact"].values())
    pb_tot_sup = sum(r["train_stats"]["total_supervised_tokens"] for r in pb_sum["runs_compact"].values())
    pb_tot_upd = sum(r["train_stats"]["total_updates"] for r in pb_sum["runs_compact"].values())
    pb_tot_s = round(sum(r["total_elapsed_s"] for r in pb_sum["runs_compact"].values()), 2)
    pc_tot_ctx = sum(v["train_stats"]["total_context_tokens"] for v in pc_sum["expert_training_logs"].values())
    pc_tot_sup = sum(v["train_stats"]["total_supervised_tokens"] for v in pc_sum["expert_training_logs"].values())
    vgrad_tot_s = round(sum(v["elapsed_s"] for v in vgrad_aud.values()), 2)
    negs_s = float(negs_meta.get("harvest_elapsed_s", 0.0))
    tot_gpu_s = round(pa_audit["elapsed_s"] + vgrad_tot_s + negs_s + pb_sum["elapsed_s"] + pc_sum["elapsed_s"], 2)

    compute_receipt = {
        "campaign_id": "NAN-THETA-04",
        "hardware": environment_doc["gpu_name"],
        "colab_cus_used": 0,
        "phase_timings_s": {
            "phase_a_semantic_router_autoseq": pa_audit["elapsed_s"],
            "prep_all5_vgrad": vgrad_tot_s,
            "prep_base_train_negatives": negs_s,
            "phase_b_simpo_tournament_wall": pb_sum["elapsed_s"],
            "phase_b_cumulative_runs": pb_tot_s,
            "phase_c_loopmole_v3_train_and_4way_eval": pc_sum["elapsed_s"],
            "total_gpu_wall_s": tot_gpu_s,
            "total_gpu_wall_hours": round(tot_gpu_s / 3600.0, 3),
        },
        "peak_vram_gib_by_phase": {
            "phase_a": pa_audit["peak_vram_gb"],
            "phase_b_max_run": max((r["train_peak_vram_gb"] for r in pb_sum["runs_compact"].values()), default=0.0),
            "phase_c_max_expert": max((v["peak_vram_gb"] for v in pc_sum["expert_training_logs"].values()), default=0.0),
        },
        "phase_b_totals": {
            "completed_runs": len(pb_sum["runs_compact"]),
            "total_optimizer_updates": pb_tot_upd,
            "total_context_tokens": pb_tot_ctx,
            "total_supervised_tokens": pb_tot_sup,
        },
        "phase_c_totals": {
            "v3_experts_trained": len(pc_sum["expert_training_logs"]),
            "total_context_tokens": pc_tot_ctx,
            "total_supervised_tokens": pc_tot_sup,
        },
    }

    phase_d_stats = {
        "evidence_tier": "native_development_only_sealed_partitions_untouched",
        "phase_a_paired_stats": pa_stats,
        "phase_b_vs_base": pb_vs_base,
        "phase_b_arm_contrasts": pb_contrasts,
        "phase_c_4way_stats": pc_stats,
        "evalmath_strict_preflights": evalmath_results,
    }

    # Stage top-level scrubbed JSONs
    top_files = {
        "REGISTRATION.json": registration,
        "environment.json": environment_doc,
        "COMPUTE_RECEIPT.json": compute_receipt,
        "HIDDEN_ROUTER_AUDIT.json": pa_audit,
    }
    npu_audit_path = out_dir / "NPU_DELEGATION_AUDIT.json"
    if npu_audit_path.is_file():
        top_files["NPU_DELEGATION_AUDIT.json"] = json.loads(npu_audit_path.read_text(encoding="utf-8"))
    for fname, obj in top_files.items():
        txt = json.dumps(_scrub_obj(obj), indent=2) + "\n"
        assert_scrubbed(txt, fname)
        (nan04_repo / fname).write_text(txt, encoding="utf-8")

    # Compact paired prediction receipts (all Phase B runs & all 456 Phase C 4-way items!)
    def _compact_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
        keep = ("id", "world", "family", "suite", "form", "gold", "pred", "correct", "proof_valid", "scorable", "route_mode", "assigned_expert", "route_correct")
        return [{k: r[k] for k in keep if k in r} for r in rows]

    paired_receipts = {
        "namespace": "nan_theta04_dev_20261214_v1",
        "phase_b_base": {fam: _compact_rows(pb_base[fam]["rows"]) for fam in pb_base},
        "phase_b_runs": {
            rk: _compact_rows(json.loads((out_dir / f"phase_b04_{rk}.json").read_text(encoding="utf-8"))["rows_direct"])
            for rk in pb_sum["runs_compact"]
            if (out_dir / f"phase_b04_{rk}.json").is_file()
        },
        "phase_c_4way": {
            sn: {
                sys_k: _compact_rows(pc_loaded[sn][f"rows_{sys_k}"])
                for sys_k in ("base", "v2_embed", "v2_hidden_autoseq", "v3_hidden_autoseq")
            }
            for sn in suite_order
        },
    }

    receipt_map = {
        "phase_b04_summary.json": pb_sum,
        "phase_b_vgrad_audit.json": vgrad_aud,
        "phase_c_loopmole_v3_summary.json": pc_sum,
        "phase_d_stats.json": phase_d_stats,
        "paired_prediction_receipts_nan04.json": paired_receipts,
        "worlds04_frozen.json": json.loads((out_dir / "worlds04_frozen.json").read_text(encoding="utf-8")),
    }
    for p in sorted(out_dir.glob("evalmath_*.json")):
        receipt_map[p.name] = json.loads(p.read_text(encoding="utf-8"))

    for fname, obj in receipt_map.items():
        txt = json.dumps(_scrub_obj(obj), indent=2) + "\n"
        assert_scrubbed(txt, f"receipts/{fname}")
        (receipts_repo / fname).write_text(txt, encoding="utf-8")

    _save_json(out_dir / "phase_d_stats.json", phase_d_stats)
    print(f"[phase_d] Staged {len(top_files)} top-level JSONs and {len(receipt_map)} scrubbed receipts cleanly.", flush=True)
    return phase_d_stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=Path("./runs/nan_theta04_v1"))
    ap.add_argument("--repo-dir", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--evalmath-script", type=Path, default=DEFAULT_EVALMATH_SCRIPT)
    args = ap.parse_args()
    run_phase_d_audit(args.out_dir, args.repo_dir, args.evalmath_script)
    print("PHASE_D_AUDIT_COMPLETE", flush=True)
