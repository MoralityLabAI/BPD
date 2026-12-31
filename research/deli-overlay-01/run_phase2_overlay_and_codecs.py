#!/usr/bin/env python3
"""Phase 2 Driver: Physical-Block Cross-Visit Overlays (Identical Scales) & Plain -> SAE/BAE Codecs.

Reads Phase 1 sequential Q0 (24v) & Q2 (44v) DeliHookBus banks on the 64-root pilot, runs:
  1. Shared identical-scale normalization per physical block across Q0 U Q2
  2. Plain component maps (mixer_out, mlp_out, SVD-32 physical component projections,
     direct logit-lens attributions, correct-vs-incorrect contrasts, constraint-flip vs rewrite specificity)
  3. Matched-budget SAE / BAE compression progression (Anti-Goodhart #481 equal active rank,
     matched per-visit normalization, zero readout injection, 4-fold root-grouped CV)
  4. Saves compact JSON receipts (`<= 2 MB`) to `receipts/` and exports strictly train-fold-fitted
     (`fold != 3`, 48 roots) localization targets for Phase 3 genuine live ablation on held-out roots (`fold == 3`, 16 roots).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deli_overlay.overlay_analysis import (
    analyze_plain_component_overlay,
    compute_shared_physical_block_scales,
    run_anti_goodhart_codec_progression,
)
from deli_overlay.resources import enforce_zero_gpu_env


def main() -> None:
    enforce_zero_gpu_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/deli_overlay_01_cache")
    ap.add_argument("--active-rank-k", type=int, default=16)
    ap.add_argument("--sae-atoms", type=int, default=64)
    args = ap.parse_args()

    bundle = json.loads((args.cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    plays = bundle["stagecraft_plays"] + bundle["sudoku_step_plays"] + bundle["sudoku_grid_plays"]
    q0_rec = json.loads((args.cache_dir / "phase1_q0_records.json").read_text(encoding="utf-8"))["records"]
    q2_rec = json.loads((args.cache_dir / "phase1_q2_records.json").read_text(encoding="utf-8"))["records"]
    q0_bank = dict(np.load(args.cache_dir / "phase1_q0_bank.npz", allow_pickle=False))
    q2_bank = dict(np.load(args.cache_dir / "phase1_q2_bank.npz", allow_pickle=False))

    scales = compute_shared_physical_block_scales(q0_bank, q2_bank)
    plain = analyze_plain_component_overlay(plays, q0_rec, q2_rec, q0_bank, q2_bank, scales)
    codecs = run_anti_goodhart_codec_progression(
        bundle, plays, q0_rec, q2_rec, q0_bank, q2_bank,
        active_rank_k=args.active_rank_k,
        sae_atoms=args.sae_atoms,
    )

    # Save train-fold-only localization directions for Phase 3 live ablation on held-out roots (fold == 3)
    loc_npz = {}
    loc_meta = {}
    for arm, exp in codecs["heldout_localization_exports"].items():
        loc_meta[arm] = {
            "probe_visits": exp["probe_visits"],
            "heldout_root_ids": exp["heldout_root_ids"],
        }
        for k, arr in exp["directions"].items():
            loc_npz[f"{arm}__{k}"] = arr

    # Also compute train-fold-only plain component localization ranking (top flip-specific `(visit, component)`)!
    root_fold = {r["root_id"]: int(r["cv_fold"]) for r in bundle["roots"]}
    tr_bin_indices = [
        i for i, pl in enumerate(plays)
        if pl["task_family"] in ("stagecraft", "sudoku_step") and root_fold[pl["root_id"]] != 3
    ]
    tr_plays = [plays[i] for i in tr_bin_indices]
    # Group train binary plays by root for flip-vs-rewrite localization strictly on train folds!
    tr_by_root: dict[str, dict[str, int]] = {}
    for local_i, pl in enumerate(tr_plays):
        tr_by_root.setdefault(pl["root_id"], {})[pl["variant"]] = tr_bin_indices[local_i]

    for arm, bank in [("Q0", q0_bank), ("Q2", q2_bank)]:
        V = bank["mixer_out_f16"].shape[1]
        order = [int(x) for x in bank["physical_order"]]
        seen: dict[int, int] = {}
        visit_meta = []
        for v_idx, phys in enumerate(order):
            occ = seen.get(phys, 0)
            seen[phys] = occ + 1
            visit_meta.append((v_idx, phys, occ))

        # Score each (visit, comp) by train-fold flip-vs-rewrite signed polarity margin attribution!
        comp_scores = []
        for comp_name, ll_key, act_key in [
            ("mixer_out", "ll_dmix_f32", "mixer_out_f16"),
            ("mlp_out", "ll_dmlp_f32", "mlp_out_f16"),
        ]:
            ll = bank[ll_key]  # [N, V, 9]
            pm = ll[:, :, 0].astype(np.float64) - ll[:, :, 1].astype(np.float64)
            acts = bank[act_key].astype(np.float64)  # [N, V, H]
            for v_idx, phys, occ in visit_meta:
                # Focus on interior computation blocks (exclude final output block C8? Keep all 0..23 and record both interior & overall!)
                fl_vals, rw_vals = [], []
                flip_vecs = []
                for rid, vmap in tr_by_root.items():
                    if all(k in vmap for k in ("orig_sat", "orig_unsat", "rew_sat", "rew_unsat")):
                        for a, b in [(vmap["orig_sat"], vmap["orig_unsat"]), (vmap["rew_sat"], vmap["rew_unsat"])]:
                            # Signed polarity shift aligned with True->False direction
                            fl_vals.append(abs(pm[a, v_idx] - pm[b, v_idx]))
                            # Direction pointing from False -> True
                            sign_a = 1.0 if plays[a]["gold_label"] == "True" else -1.0
                            flip_vecs.append(sign_a * (acts[a, v_idx] - acts[b, v_idx]))
                        for a, b in [(vmap["orig_sat"], vmap["rew_sat"]), (vmap["orig_unsat"], vmap["rew_unsat"])]:
                            rw_vals.append(abs(pm[a, v_idx] - pm[b, v_idx]))
                gap = float(np.mean(fl_vals) - np.mean(rw_vals))
                mean_vec = np.mean(np.stack(flip_vecs, axis=0), axis=0)
                mean_dir = mean_vec / (np.linalg.norm(mean_vec) + 1e-12)
                comp_scores.append({
                    "arm": arm,
                    "visit_idx": v_idx,
                    "phys_idx": phys,
                    "occ": occ,
                    "layer_type": "full_attention" if ((phys + 1) % 4 == 0) else "linear_attention",
                    "component": comp_name,
                    "train_flip_minus_rew_pm": round(gap, 6),
                    "train_flip_pm": round(float(np.mean(fl_vals)), 6),
                    "train_rew_pm": round(float(np.mean(rw_vals)), 6),
                    "mean_dir": mean_dir.astype(np.float32),
                })

        comp_scores.sort(key=lambda r: r["train_flip_minus_rew_pm"], reverse=True)
        # Pick top localized site overall AND top localized site inside repeated core (phys in 4..15)
        top_overall = comp_scores[0]
        core_only = [r for r in comp_scores if 4 <= r["phys_idx"] <= 15]
        top_core = core_only[0]
        # Pick matched non-localized sham block of SAME layer_type & component with lowest |gap|!
        def _pick_sham_site(target: dict) -> dict:
            cands = [
                r for r in comp_scores
                if r["component"] == target["component"]
                and r["layer_type"] == target["layer_type"]
                and r["phys_idx"] != target["phys_idx"]
                and abs(r["visit_idx"] - target["visit_idx"]) >= 2
            ]
            cands.sort(key=lambda r: abs(r["train_flip_minus_rew_pm"]))
            return cands[0]

        sham_overall = _pick_sham_site(top_overall)
        sham_core = _pick_sham_site(top_core)

        loc_meta[arm]["plain_top_overall"] = {k: v for k, v in top_overall.items() if k != "mean_dir"}
        loc_meta[arm]["plain_sham_overall"] = {k: v for k, v in sham_overall.items() if k != "mean_dir"}
        loc_meta[arm]["plain_top_core"] = {k: v for k, v in top_core.items() if k != "mean_dir"}
        loc_meta[arm]["plain_sham_core"] = {k: v for k, v in sham_core.items() if k != "mean_dir"}
        loc_meta[arm]["plain_top10_sites"] = [{k: v for k, v in r.items() if k != "mean_dir"} for r in comp_scores[:10]]
        loc_npz[f"{arm}__plain_top_overall_dir"] = top_overall["mean_dir"]
        loc_npz[f"{arm}__plain_top_core_dir"] = top_core["mean_dir"]

    np.savez_compressed(args.cache_dir / "phase2_localization_targets.npz", **loc_npz)
    (args.cache_dir / "phase2_localization_targets.json").write_text(
        json.dumps(loc_meta, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    (rec_dir / "phase2_plain_component_overlay.json").write_text(
        json.dumps(plain, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    codecs_public = {k: v for k, v in codecs.items() if k != "heldout_localization_exports"}
    codecs_public["train_fold_localization_selection"] = loc_meta
    (rec_dir / "phase2_codec_progression_anti_goodhart.json").write_text(
        json.dumps(codecs_public, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )

    print("=== Phase 2 Headline ===")
    print("Behavioral Q2 vs Q0:", json.dumps(plain["q2_vs_q0_behavioral_by_family"], indent=2))
    for arm in ("Q0", "Q2"):
        print(f"\n--- {arm} Anti-Goodhart Codec Progression ---")
        for m, vals in codecs["arms"][arm]["methods"].items():
            print(
                f"  {m:26s} [{vals['label_tag'][:10]}] R2={vals['mean_recon_r2']:.3f} "
                f"corr_AUC={vals['oof_correct_auroc']:.3f} sem_AUC={vals['oof_semantic_label_auroc']:.3f} "
                f"flip_AUC={vals['mean_fold_flip_vs_rewrite_auroc']:.3f}"
            )
        print("  Top overall plain site:", loc_meta[arm]["plain_top_overall"])
        print("  Top core    plain site:", loc_meta[arm]["plain_top_core"])


if __name__ == "__main__":
    main()
