#!/usr/bin/env python3
"""Phase 2 Driver: Identical-Scale Overlays, Matched 30M Q1 vs Q2 Recurrence Contrast,
Anti-Goodhart #481 Codec Ladder, and Train-Fold-Only Localization Target Export."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deli_overlay_02.analysis import (
    analyze_checkpoint_plain_maps,
    build_root_quads,
    compute_shared_physical_scales_multi,
    run_codec_ladder_for_checkpoint,
    summarize_paired_roots,
)
from deli_overlay_02.bf16_runner import EXPECTED_CKPT_SHA256, build_visit_metadata, get_physical_order


def select_train_fold_localization_targets(
    ckpt_name: str,
    arm: str,
    bundle: dict[str, Any],
    bank: dict[str, np.ndarray],
    scales: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Select top flip-minus-preserve localized sites STRICTLY on train folds (`cv_fold != 3`, 24 roots/family!).

    Never touches fold 3 (`cv_fold == 3`, 8 held-out roots/family = 16 held-out roots total)!
    """
    plays = bundle["plays"]
    root_fold = {r["root_id"]: int(r["cv_fold"]) for r in bundle["roots"]}
    v_meta = build_visit_metadata(arm)

    targets_by_fam: dict[str, Any] = {}
    for fam in ("kv_recall", "logic_dependency"):
        tr_quads = [q for q in build_root_quads(plays, fam) if root_fold[q["root_id"]] != 3]
        candidates = []
        for comp_name, ll_key, act_key in [
            ("mixer_out", "ll_mixer_f32", "mixer_out_f16"),
            ("mlp_out", "ll_mlp_f32", "mlp_out_f16"),
        ]:
            ll = bank[ll_key].astype(np.float64)
            acts = bank[act_key].astype(np.float32)
            for vm in v_meta:
                v = vm["visit_idx"]
                phys = vm["phys_idx"]
                s_c = scales[comp_name][phys]
                # Score by train-fold root-mean signed flip logit-lens shift MINUS preserve |shift|
                gaps = []
                disp_gaps = []
                for q in tr_quads:
                    fv = float(np.mean([ll[a, v] - ll[b, v] for a, b in q["flip_edges"]]))
                    pv = float(np.mean([abs(ll[a, v] - ll[b, v]) for a, b in q["preserve_edges"]]))
                    gaps.append(fv - pv)
                    fd = float(np.mean([np.linalg.norm(acts[a, v] - acts[b, v]) / s_c for a, b in q["flip_edges"]]))
                    pd = float(np.mean([np.linalg.norm(acts[a, v] - acts[b, v]) / s_c for a, b in q["preserve_edges"]]))
                    disp_gaps.append(fd - pd)
                candidates.append({
                    "visit_idx": v,
                    "phys_idx": phys,
                    "occ": vm["occ"],
                    "stage": vm["stage"],
                    "layer_type": vm["layer_type"],
                    "component": comp_name,
                    "train_flip_minus_pres_ll": round(float(np.mean(gaps)), 6),
                    "train_flip_minus_pres_disp": round(float(np.mean(disp_gaps)), 6),
                })

        # Rank by train-fold flip_minus_pres_ll (direct semantic readout attribution on answer-changing vs preserving edges!)
        candidates.sort(key=lambda r: r["train_flip_minus_pres_ll"], reverse=True)
        top_overall = candidates[0]
        core_cands = [r for r in candidates if 4 <= r["phys_idx"] <= 15]
        top_core = core_cands[0]
        # Also rank strictly by displacement gap (non-readout geometric localization) inside core!
        core_by_disp = sorted(core_cands, key=lambda r: r["train_flip_minus_pres_disp"], reverse=True)
        top_core_disp = core_by_disp[0]

        def _pick_sham(target: dict[str, Any]) -> dict[str, Any]:
            pool = [
                r for r in candidates
                if r["component"] == target["component"]
                and r["layer_type"] == target["layer_type"]
                and r["phys_idx"] != target["phys_idx"]
                and abs(r["visit_idx"] - target["visit_idx"]) >= 2
            ]
            pool.sort(key=lambda r: abs(r["train_flip_minus_pres_ll"]))
            return pool[0]

        targets_by_fam[fam] = {
            "top_overall": top_overall,
            "sham_overall": _pick_sham(top_overall),
            "top_core": top_core,
            "sham_core": _pick_sham(top_core),
            "top_core_disp": top_core_disp,
            "sham_core_disp": _pick_sham(top_core_disp),
            "top8_train_candidates": candidates[:8],
        }
    return targets_by_fam


def compute_matched_30m_q2_vs_q1_contrast(
    bundle: dict[str, Any],
    rec_q2: dict[str, Any],
    rec_q1: dict[str, Any],
    plain_q2: dict[str, Any],
    plain_q1: dict[str, Any],
) -> dict[str, Any]:
    """Unconfounded matched-30M paired root contrast: nested Q2_ord vs flat Q1_ord (44v vs 44v)."""
    plays = bundle["plays"]
    contrast: dict[str, Any] = {"schema": "deli_overlay_02.matched_30m_q2_vs_q1.v1", "by_family": {}}
    for fam in ("kv_recall", "logic_dependency"):
        quads = build_root_quads(plays, fam)
        d_json_exact, d_dec_acc, d_gold_margin, d_flip_shift, d_pres_drift = [], [], [], [], []
        for q in quads:
            pids = [plays[i]["play_id"] for i in q["play_indices"]]
            je2 = float(np.mean([int(rec_q2[p]["json_exact"]) for p in pids]))
            je1 = float(np.mean([int(rec_q1[p]["json_exact"]) for p in pids]))
            da2 = float(np.mean([int(rec_q2[p]["decision_correct"]) for p in pids]))
            da1 = float(np.mean([int(rec_q1[p]["decision_correct"]) for p in pids]))
            gm2 = float(np.mean([rec_q2[p]["gold_margin"] for p in pids]))
            gm1 = float(np.mean([rec_q1[p]["gold_margin"] for p in pids]))
            fl2 = float(np.mean([rec_q2[plays[a]["play_id"]]["signed_margin"] - rec_q2[plays[b]["play_id"]]["signed_margin"] for a, b in q["flip_edges"]]))
            fl1 = float(np.mean([rec_q1[plays[a]["play_id"]]["signed_margin"] - rec_q1[plays[b]["play_id"]]["signed_margin"] for a, b in q["flip_edges"]]))
            pr2 = float(np.mean([abs(rec_q2[plays[a]["play_id"]]["signed_margin"] - rec_q2[plays[b]["play_id"]]["signed_margin"]) for a, b in q["preserve_edges"]]))
            pr1 = float(np.mean([abs(rec_q1[plays[a]["play_id"]]["signed_margin"] - rec_q1[plays[b]["play_id"]]["signed_margin"]) for a, b in q["preserve_edges"]]))
            d_json_exact.append(je2 - je1)
            d_dec_acc.append(da2 - da1)
            d_gold_margin.append(gm2 - gm1)
            d_flip_shift.append(fl2 - fl1)
            d_pres_drift.append(pr2 - pr1)

        # Compare peak core flip-minus-preserve logit-lens localization & mean A4 cross-occ reuse!
        def _mean_a4_reuse(plain_d: dict[str, Any], key: str) -> float:
            vals = []
            for blk in plain_d["physical_block_cross_occ_reuse"]:
                if blk["stage"] == "A4":
                    vals.extend([p[key] for p in blk["cross_occ_reuse"]])
            return round(float(np.mean(vals)), 5) if vals else 0.0

        def _mean_m4_reuse(plain_d: dict[str, Any], key: str) -> float:
            vals = []
            for blk in plain_d["physical_block_cross_occ_reuse"]:
                if blk["stage"] == "M4":
                    vals.extend([p[key] for p in blk["cross_occ_reuse"]])
            return round(float(np.mean(vals)), 5) if vals else 0.0

        contrast["by_family"][fam] = {
            "q2_minus_q1_json_exact_root_paired": summarize_paired_roots(d_json_exact),
            "q2_minus_q1_decision_acc_root_paired": summarize_paired_roots(d_dec_acc),
            "q2_minus_q1_gold_margin_root_paired": summarize_paired_roots(d_gold_margin),
            "q2_minus_q1_flip_margin_shift_root_paired": summarize_paired_roots(d_flip_shift),
            "q2_minus_q1_preserve_drift_root_paired": summarize_paired_roots(d_pres_drift),
            "geometry_a4_mean_reuse_cos_mixer": {
                "30M_Q2_ord": _mean_a4_reuse(plain_q2, "cos_mixer_out"),
                "30M_Q1_ord": _mean_a4_reuse(plain_q1, "cos_mixer_out"),
            },
            "geometry_m4_mean_reuse_cos_mixer": {
                "30M_Q2_ord": _mean_m4_reuse(plain_q2, "cos_mixer_out"),
                "30M_Q1_ord": _mean_m4_reuse(plain_q1, "cos_mixer_out"),
            },
        }
    return contrast


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/deli_overlay_02_cache")
    ap.add_argument("--active-rank-k", type=int, default=16)
    ap.add_argument("--sae-atoms", type=int, default=64)
    args = ap.parse_args()

    bundle = json.loads((args.cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    plays = bundle["plays"]
    ckpts = ["100M_Q2_ord", "30M_Q2_ord", "30M_Q1_ord"]

    banks: dict[str, tuple[str, dict[str, np.ndarray]]] = {}
    records: dict[str, dict[str, Any]] = {}
    for name in ckpts:
        arm, _ = EXPECTED_CKPT_SHA256[name]
        banks[name] = (arm, dict(np.load(args.cache_dir / f"bf16_bank_{name}.npz", allow_pickle=False)))
        records[name] = json.loads((args.cache_dir / f"bf16_records_{name}.json").read_text(encoding="utf-8"))

    # ONE shared physical-block RMS scale across ALL 3 checkpoints for strict identical-scale comparison!
    scales = compute_shared_physical_scales_multi(banks)

    plain_out: dict[str, Any] = {
        "schema": "deli_overlay_02.phase2_plain_component_overlays.v1",
        "shared_physical_scales": {k: [round(float(x), 5) for x in v] for k, v in scales.items()},
        "checkpoints": {},
    }
    codec_out: dict[str, Any] = {
        "schema": "deli_overlay_02.phase2_codec_ladder_anti_goodhart.v1",
        "anti_goodhart_481_compliance": {
            "equal_active_rank_k": args.active_rank_k,
            "matched_per_visit_normalization": True,
            "root_grouped_4fold_cv": True,
            "zero_readout_injection_into_unsupervised_codecs": True,
            "supervised_ceiling_explicitly_separated": True,
        },
        "checkpoints": {},
    }
    loc_meta: dict[str, Any] = {
        "heldout_root_ids": sorted({r["root_id"] for r in bundle["roots"] if r["cv_fold"] == 3}),
        "checkpoints": {},
    }
    loc_npz: dict[str, np.ndarray] = {}

    for name in ckpts:
        arm, bank = banks[name]
        plain_out["checkpoints"][name] = analyze_checkpoint_plain_maps(name, arm, plays, records[name], bank, scales)
        c_res, c_dirs = run_codec_ladder_for_checkpoint(
            name, arm, bundle, records[name], bank, active_rank_k=args.active_rank_k, sae_atoms=args.sae_atoms
        )
        codec_out["checkpoints"][name] = c_res
        loc_npz.update(c_dirs)
        loc_meta["checkpoints"][name] = {
            "arm": arm,
            "probe_visits": c_res["probe_visits"],
            "by_family": select_train_fold_localization_targets(name, arm, bundle, bank, scales),
        }

    matched_30m = compute_matched_30m_q2_vs_q1_contrast(
        bundle, records["30M_Q2_ord"], records["30M_Q1_ord"],
        plain_out["checkpoints"]["30M_Q2_ord"], plain_out["checkpoints"]["30M_Q1_ord"],
    )

    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "phase2_plain_component_overlays.json").write_text(json.dumps(plain_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (rec_dir / "phase2_codec_ladder_anti_goodhart.json").write_text(json.dumps(codec_out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (rec_dir / "phase2_matched_30m_q2_vs_q1.json").write_text(json.dumps(matched_30m, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (args.cache_dir / "phase2_localization_targets.json").write_text(json.dumps(loc_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    np.savez_compressed(args.cache_dir / "phase2_localization_targets.npz", **loc_npz)

    print("=== PHASE 2 HEADLINE ===")
    print("Matched 30M Q2 vs Q1:", json.dumps(matched_30m["by_family"], indent=2))
    for name in ckpts:
        print(f"\n--- {name} Train-Fold Localization Targets & Codecs ---")
        for fam in ("kv_recall", "logic_dependency"):
            t = loc_meta["checkpoints"][name]["by_family"][fam]
            print(f"  [{fam}] top_overall={t['top_overall']} | top_core={t['top_core']}")
            for m, mv in codec_out["checkpoints"][name]["by_family"][fam]["methods"].items():
                print(
                    f"    {m:26s} R2={mv['mean_recon_r2']:.3f} cls_AUC={mv['oof_answer_class_auroc']:.3f} "
                    f"flip_AUC={mv['mean_fold_flip_vs_preserve_auroc']:.3f} gap={mv['flip_minus_preserve_gap_root_paired']['mean']:+.3f}"
                )


if __name__ == "__main__":
    main()
