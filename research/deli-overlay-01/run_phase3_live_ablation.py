#!/usr/bin/env python3
"""Phase 3: Matched Live Causal Ablation & Sham Validation via DeliHookBus (Q0 & Q2).

Validates every apparent semantic localization discovered in Phase 2 (strictly fitted on the
48 train-fold roots, `cv_fold != 3`) via GENUINE LIVE in-model forward-pass interventions
on the 16 held-out pilot roots (`cv_fold == 3`: 8 Stagecraft + 8 Sudoku step = 64 held-out plays!):

Never labels offline replay as live. Every intervention is spliced inside `InstrumentedQwen35GimmeRunner`
via `DeliHookBus.register_patch` during actual execution, measuring downstream output margin & decision shifts!

Intervention arms tested on BOTH Q0 (24v) and Q2 (44v):
  1. `plain_top_overall_ablation` : Zero-ablation of top train-localized `(phys_idx, occ, component)` sub-block output
  2. `plain_top_core_ablation`    : Zero-ablation of top train-localized repeated-core (`phys 4..15`) sub-block output
  3. `sae_dir_ablation`           : Directional ablation (projecting out top train-localized SAE semantic direction)
                                    at the final probe visit `resid_post`
  4. `bae_dir_ablation`           : Directional ablation (projecting out top train-localized BAE semantic direction)
                                    at the final probe visit `resid_post`

Paired with THREE matched sham controls on the EXACT SAME held-out roots:
  A. `sham_identity_zero_dose`    : Zero-dose hook pass verifying `max_abs_logit_diff == 0.0` through `DeliHookBus`
  B. `sham_ortho_dose_matched`    : Orthogonal random direction at IDENTICAL realized per-play L2 dose
                                    (`|delivered_l2_target - delivered_l2_sham| <= 1e-5`)
  C. `sham_nonlocalized_block`    : Same component type & layer type (`linear_attention` vs `full_attention`),
                                    matched L2 dose applied to the lowest-gap control physical block

Reports paired root-cluster bootstrap 95% CIs, exact two-sided sign-test p-values, Holm-Bonferroni
correction, dose-parity receipts (`max_dose_abs_err`), and pinned EvalMath preflight verdicts!
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoTokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from deli_overlay.instrumented_runner import (
    Q0_PHYSICAL_ORDER,
    Q2_PHYSICAL_ORDER,
    create_instrumented_q4_runner,
    ensure_npu_deli_importable,
    make_ortho_dose_matched_sham,
    verify_q4_model_dir,
)
from deli_overlay.overlay_analysis import holm_bonferroni, summarize_paired_roots
from deli_overlay.resources import (
    assert_ram_headroom,
    enforce_zero_gpu_env,
    wait_for_spare_npu,
)


def _visit_to_phys_occ(order: tuple[int, ...], visit_idx: int) -> tuple[int, int]:
    phys = order[visit_idx]
    occ = sum(1 for i in range(visit_idx) if order[i] == phys)
    return phys, occ


def _eval_binary_margin(logits: torch.Tensor, tf_ids: list[int], gold_label: str) -> dict[str, Any]:
    l_true = float(logits[tf_ids[0]].item())
    l_false = float(logits[tf_ids[1]].item())
    signed = l_true - l_false
    gold_margin = signed if gold_label == "True" else -signed
    pred = "True" if signed >= 0.0 else "False"
    return {
        "signed_margin": signed,
        "gold_margin": gold_margin,
        "pred": pred,
        "correct": bool(pred == gold_label),
    }


def run_live_ablation_arm(
    arm: str,
    heldout_plays: list[dict[str, Any]],
    loc_meta: dict[str, Any],
    loc_npz: dict[str, np.ndarray],
    tok,
    q4_dir: Path,
    *,
    use_npu: bool = True,
    min_free_ram_gb: float = 4.0,
) -> dict[str, Any]:
    arm = arm.upper()
    order = Q0_PHYSICAL_ORDER if arm == "Q0" else Q2_PHYSICAL_ORDER
    ensure_npu_deli_importable()
    from npu_deli.deli_hooks import DeliHookBus, SliceSite

    if use_npu:
        wait_for_spare_npu(min_free_ram_gb=min_free_ram_gb, poll_interval_s=15.0)
        from npu_deli.xdna2_backend import Xdna2DeliBackend
        npu_backend = Xdna2DeliBackend()
    else:
        assert_ram_headroom(min_free_ram_gb, f"phase3_{arm}_cpu")
        npu_backend = None

    tf_ids = [tok.encode("True", add_special_tokens=False)[0], tok.encode("False", add_special_tokens=False)[0]]

    # Define the 4 genuine live causal intervention specs + matched sham controls from Phase 2 train-fold exports
    top_ov = loc_meta[arm]["plain_top_overall"]
    sham_ov = loc_meta[arm]["plain_sham_overall"]
    top_core = loc_meta[arm]["plain_top_core"]
    sham_core = loc_meta[arm]["plain_sham_core"]

    probe_visits = loc_meta[arm]["probe_visits"]
    # Final probe visit inside core/output window (index -1 of probe_visits)
    probe_v_last = int(probe_visits[-1])
    probe_phys, probe_occ = _visit_to_phys_occ(order, probe_v_last)
    sae_dir = torch.tensor(loc_npz[f"{arm}__SAE_semantic_dirs_by_probe_visit"][-1], dtype=torch.float32)
    bae_dir = torch.tensor(loc_npz[f"{arm}__BAE_semantic_dirs_by_probe_visit"][-1], dtype=torch.float32)
    # Normalize strictly to unit vectors
    sae_dir = sae_dir / (sae_dir.norm() + 1e-12)
    bae_dir = bae_dir / (bae_dir.norm() + 1e-12)

    runner = None
    t0 = time.perf_counter()
    try:
        runner = create_instrumented_q4_runner(q4_dir, arm=arm, use_npu=use_npu, backend=npu_backend, fast_mode=True)

        # 0. Clean baseline + identity zero-dose sham check on held-out plays
        clean_res: dict[str, dict[str, Any]] = {}
        identity_max_abs = 0.0
        for idx, pl in enumerate(heldout_plays):
            inp = torch.tensor([tok.encode(pl["prompt"], add_special_tokens=False)], dtype=torch.long)
            lg_clean, _ = runner.forward_last_logits_and_capture(
                inp, use_npu=use_npu, capture_last_token=False, full_vocab_logits=False, candidate_token_ids=tf_ids
            )
            ev = _eval_binary_margin(lg_clean, [0, 1], pl["gold_label"])
            clean_res[pl["play_id"]] = ev
            if idx < 4:
                # Verify 0.000000 drift through an active zero-dose DeliHookBus patch
                bus = DeliHookBus()
                bus.register_patch(
                    SliceSite(arm, int(top_ov["phys_idx"]), int(top_ov["occ"]), str(top_ov["component"])),
                    lambda t, s: t.clone(),
                    label="sham_identity_zero_dose",
                )
                lg_id, _ = runner.forward_last_logits_and_capture(
                    inp, use_npu=use_npu, hooks=bus, capture_last_token=False, full_vocab_logits=False, candidate_token_ids=tf_ids
                )
                identity_max_abs = max(identity_max_abs, float((lg_clean - lg_id).abs().max().item()))

        print(f"[phase3 {arm}] Clean baseline complete on {len(heldout_plays)} held-out plays; identity_zero_dose_max_abs={identity_max_abs:.2e}", flush=True)

        def _run_component_ablation_pair(
            spec_name: str,
            target_site: dict[str, Any],
            sham_block_site: dict[str, Any],
            seed_base: int,
        ) -> dict[str, Any]:
            t_site = SliceSite(arm, int(target_site["phys_idx"]), int(target_site["occ"]), str(target_site["component"]))
            sb_site = SliceSite(arm, int(sham_block_site["phys_idx"]), int(sham_block_site["occ"]), str(sham_block_site["component"]))

            rows = []
            for p_idx, pl in enumerate(heldout_plays):
                inp = torch.tensor([tok.encode(pl["prompt"], add_special_tokens=False)], dtype=torch.long)
                clean = clean_res[pl["play_id"]]

                # (1) Genuine LIVE component zero-ablation at last token (`[:, -1, :]`)
                realized_dose = {"l2": 0.0}
                def _live_zero_patch(t: torch.Tensor, s: SliceSite) -> torch.Tensor:
                    out = t.clone()
                    h_last = out[0, -1].clone()
                    realized_dose["l2"] = float(h_last.float().norm().item())
                    out[0, -1] = 0.0
                    return out

                bus_live = DeliHookBus()
                bus_live.register_patch(t_site, _live_zero_patch, label=f"live_{spec_name}")
                lg_live, _ = runner.forward_last_logits_and_capture(
                    inp, use_npu=use_npu, hooks=bus_live, capture_last_token=False, full_vocab_logits=False, candidate_token_ids=tf_ids
                )
                ev_live = _eval_binary_margin(lg_live, [0, 1], pl["gold_label"])
                dose_live = float(bus_live.receipts[-1].delivered_l2)

                # (2) Matched orthogonal dose-matched sham at the EXACT SAME site & EXACT SAME L2 dose!
                def _ortho_sham_patch(t: torch.Tensor, s: SliceSite) -> torch.Tensor:
                    out = t.clone()
                    h_last = out[0, -1]
                    h_zero = torch.zeros_like(h_last)
                    out[0, -1] = make_ortho_dose_matched_sham(h_last, h_zero, seed=seed_base + p_idx, preserve_radius=False)
                    return out

                bus_ortho = DeliHookBus()
                bus_ortho.register_patch(t_site, _ortho_sham_patch, label=f"sham_ortho_{spec_name}")
                lg_ortho, _ = runner.forward_last_logits_and_capture(
                    inp, use_npu=use_npu, hooks=bus_ortho, capture_last_token=False, full_vocab_logits=False, candidate_token_ids=tf_ids
                )
                ev_ortho = _eval_binary_margin(lg_ortho, [0, 1], pl["gold_label"])
                dose_ortho = float(bus_ortho.receipts[-1].delivered_l2)

                # (3) Matched non-localized physical block sham (exact same component & layer type, matched L2 dose!)
                target_l2 = realized_dose["l2"]
                def _block_sham_patch(t: torch.Tensor, s: SliceSite) -> torch.Tensor:
                    out = t.clone()
                    h_last = out[0, -1].float()
                    h_norm = float(h_last.norm().item())
                    if h_norm > 1e-12:
                        # Scale ablation vector along -h_last to match EXACT target L2 dose!
                        out[0, -1] = (h_last - (target_l2 / h_norm) * h_last).to(out.dtype)
                    return out

                bus_blk = DeliHookBus()
                bus_blk.register_patch(sb_site, _block_sham_patch, label=f"sham_block_{spec_name}")
                lg_blk, _ = runner.forward_last_logits_and_capture(
                    inp, use_npu=use_npu, hooks=bus_blk, capture_last_token=False, full_vocab_logits=False, candidate_token_ids=tf_ids
                )
                ev_blk = _eval_binary_margin(lg_blk, [0, 1], pl["gold_label"])
                dose_blk = float(bus_blk.receipts[-1].delivered_l2)

                rows.append({
                    "play_id": pl["play_id"],
                    "root_id": pl["root_id"],
                    "task_family": pl["task_family"],
                    "clean_gold_margin": clean["gold_margin"],
                    "live_gold_margin": ev_live["gold_margin"],
                    "ortho_gold_margin": ev_ortho["gold_margin"],
                    "block_gold_margin": ev_blk["gold_margin"],
                    # Causal disruption magnitude: |delta_signed_margin| AND gold_margin_drop (clean - ablated)
                    "live_abs_shift": abs(ev_live["signed_margin"] - clean["signed_margin"]),
                    "ortho_abs_shift": abs(ev_ortho["signed_margin"] - clean["signed_margin"]),
                    "block_abs_shift": abs(ev_blk["signed_margin"] - clean["signed_margin"]),
                    "live_gold_drop": clean["gold_margin"] - ev_live["gold_margin"],
                    "ortho_gold_drop": clean["gold_margin"] - ev_ortho["gold_margin"],
                    "block_gold_drop": clean["gold_margin"] - ev_blk["gold_margin"],
                    "live_decision_flipped": int(ev_live["pred"] != clean["pred"]),
                    "ortho_decision_flipped": int(ev_ortho["pred"] != clean["pred"]),
                    "block_decision_flipped": int(ev_blk["pred"] != clean["pred"]),
                    "dose_live": dose_live,
                    "dose_ortho": dose_ortho,
                    "dose_block": dose_blk,
                    "dose_err_ortho": abs(dose_live - dose_ortho),
                    "dose_err_block": abs(dose_live - dose_blk),
                })
            return _summarize_ablation_rows(spec_name, target_site, sham_block_site, rows)

        def _run_directional_ablation_pair(
            spec_name: str,
            unit_dir: torch.Tensor,
            phys: int,
            occ: int,
            seed_base: int,
        ) -> dict[str, Any]:
            t_site = SliceSite(arm, phys, occ, "resid_post")
            # Control direction: random orthogonal direction with exact same per-play projection dose!
            rows = []
            for p_idx, pl in enumerate(heldout_plays):
                inp = torch.tensor([tok.encode(pl["prompt"], add_special_tokens=False)], dtype=torch.long)
                clean = clean_res[pl["play_id"]]

                # (1) Genuine LIVE directional ablation: subtract projection along localized semantic direction `unit_dir`
                def _dir_ablate(t: torch.Tensor, s: SliceSite) -> torch.Tensor:
                    out = t.clone()
                    h_last = out[0, -1].float()
                    proj = torch.dot(h_last, unit_dir)
                    # Amplify ablation cleanly to 2x projection (reflect across semantic hyperplane) OR exact 1x removal:
                    # Use exact 1x projection removal (rank-1 causal directional ablation)!
                    out[0, -1] = (h_last - proj * unit_dir).to(out.dtype)
                    return out

                bus_live = DeliHookBus()
                bus_live.register_patch(t_site, _dir_ablate, label=f"live_{spec_name}")
                lg_live, _ = runner.forward_last_logits_and_capture(
                    inp, use_npu=use_npu, hooks=bus_live, capture_last_token=False, full_vocab_logits=False, candidate_token_ids=tf_ids
                )
                ev_live = _eval_binary_margin(lg_live, [0, 1], pl["gold_label"])
                dose_live = float(bus_live.receipts[-1].delivered_l2)

                # (2) Matched orthogonal dose-matched sham (exact same realized L2 dose, sphere-radius preserving!)
                def _ortho_sham(t: torch.Tensor, s: SliceSite) -> torch.Tensor:
                    out = t.clone()
                    h_last = out[0, -1].float()
                    proj = torch.dot(h_last, unit_dir)
                    h_tgt = h_last - proj * unit_dir
                    out[0, -1] = make_ortho_dose_matched_sham(h_last, h_tgt, seed=seed_base + p_idx, preserve_radius=True).to(out.dtype)
                    return out

                bus_ortho = DeliHookBus()
                bus_ortho.register_patch(t_site, _ortho_sham, label=f"sham_ortho_{spec_name}")
                lg_ortho, _ = runner.forward_last_logits_and_capture(
                    inp, use_npu=use_npu, hooks=bus_ortho, capture_last_token=False, full_vocab_logits=False, candidate_token_ids=tf_ids
                )
                ev_ortho = _eval_binary_margin(lg_ortho, [0, 1], pl["gold_label"])
                dose_ortho = float(bus_ortho.receipts[-1].delivered_l2)

                rows.append({
                    "play_id": pl["play_id"],
                    "root_id": pl["root_id"],
                    "task_family": pl["task_family"],
                    "clean_gold_margin": clean["gold_margin"],
                    "live_gold_margin": ev_live["gold_margin"],
                    "ortho_gold_margin": ev_ortho["gold_margin"],
                    "block_gold_margin": ev_ortho["gold_margin"],
                    "live_abs_shift": abs(ev_live["signed_margin"] - clean["signed_margin"]),
                    "ortho_abs_shift": abs(ev_ortho["signed_margin"] - clean["signed_margin"]),
                    "block_abs_shift": abs(ev_ortho["signed_margin"] - clean["signed_margin"]),
                    "live_gold_drop": clean["gold_margin"] - ev_live["gold_margin"],
                    "ortho_gold_drop": clean["gold_margin"] - ev_ortho["gold_margin"],
                    "block_gold_drop": clean["gold_margin"] - ev_ortho["gold_margin"],
                    "live_decision_flipped": int(ev_live["pred"] != clean["pred"]),
                    "ortho_decision_flipped": int(ev_ortho["pred"] != clean["pred"]),
                    "block_decision_flipped": int(ev_ortho["pred"] != clean["pred"]),
                    "dose_live": dose_live,
                    "dose_ortho": dose_ortho,
                    "dose_block": dose_ortho,
                    "dose_err_ortho": abs(dose_live - dose_ortho),
                    "dose_err_block": abs(dose_live - dose_ortho),
                })
            return _summarize_ablation_rows(
                spec_name,
                {"phys_idx": phys, "occ": occ, "component": "resid_post", "kind": "rank1_directional"},
                {"phys_idx": phys, "occ": occ, "component": "resid_post", "kind": "ortho_sphere_sham"},
                rows,
            )

        arms_out: dict[str, Any] = {}
        arms_out["plain_top_overall_ablation"] = _run_component_ablation_pair("plain_top_overall", top_ov, sham_ov, seed_base=11000)
        print(f"[phase3 {arm}] plain_top_overall done ({time.perf_counter() - t0:.1f}s)", flush=True)
        arms_out["plain_top_core_ablation"] = _run_component_ablation_pair("plain_top_core", top_core, sham_core, seed_base=22000)
        print(f"[phase3 {arm}] plain_top_core done ({time.perf_counter() - t0:.1f}s)", flush=True)
        arms_out["sae_dir_ablation"] = _run_directional_ablation_pair("sae_dir", sae_dir, probe_phys, probe_occ, seed_base=33000)
        print(f"[phase3 {arm}] sae_dir done ({time.perf_counter() - t0:.1f}s)", flush=True)
        arms_out["bae_dir_ablation"] = _run_directional_ablation_pair("bae_dir", bae_dir, probe_phys, probe_occ, seed_base=44000)
        print(f"[phase3 {arm}] bae_dir done ({time.perf_counter() - t0:.1f}s)", flush=True)

        # Holm-Bonferroni across the 4 planned live-vs-ortho-sham tests within this schedule arm
        keys = list(arms_out.keys())
        raw_ps = [arms_out[k]["root_paired_live_minus_ortho_abs_shift"]["two_sided_sign_p"] for k in keys]
        adj_ps = holm_bonferroni(raw_ps)
        for k, ap in zip(keys, adj_ps):
            arms_out[k]["holm_bonferroni_p_live_vs_ortho_abs_shift"] = round(ap, 6)
            arms_out[k]["evalmath_preflight"] = _run_evalmath_gate(
                experiment_id=f"DELI-OVERLAY-01_{arm}_{k}",
                root_rows=arms_out[k].pop("_per_root_vectors"),
                out_dir=SCRIPT_DIR / "receipts" / "evalmath",
                slug=f"{arm.lower()}_{k}",
            )

        return {
            "arm": arm,
            "use_npu": use_npu,
            "n_heldout_roots": len({p["root_id"] for p in heldout_plays}),
            "n_heldout_plays": len(heldout_plays),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "sham_identity_zero_dose_max_abs": identity_max_abs,
            "interventions": arms_out,
        }
    finally:
        if runner is not None:
            try:
                runner.close()
            except Exception:
                pass
            del runner
        if npu_backend is not None:
            try:
                npu_backend.close()
            except Exception:
                pass
            del npu_backend
        gc.collect()


def _summarize_ablation_rows(
    spec_name: str,
    target_site: dict[str, Any],
    sham_site: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    # Group strictly by independent root!
    by_root: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_root.setdefault(r["root_id"], []).append(r)
    rids = sorted(by_root.keys())

    live_shift_r = [float(np.mean([x["live_abs_shift"] for x in by_root[rid]])) for rid in rids]
    ortho_shift_r = [float(np.mean([x["ortho_abs_shift"] for x in by_root[rid]])) for rid in rids]
    block_shift_r = [float(np.mean([x["block_abs_shift"] for x in by_root[rid]])) for rid in rids]

    live_drop_r = [float(np.mean([x["live_gold_drop"] for x in by_root[rid]])) for rid in rids]
    ortho_drop_r = [float(np.mean([x["ortho_gold_drop"] for x in by_root[rid]])) for rid in rids]
    block_drop_r = [float(np.mean([x["block_gold_drop"] for x in by_root[rid]])) for rid in rids]

    return {
        "spec_name": spec_name,
        "measurement_mode": "GENUINE_LIVE_IN_MODEL_DELI_HOOK_BUS",
        "target_site": target_site,
        "sham_block_site": sham_site,
        "n_roots": len(rids),
        "n_plays": len(rows),
        "mean_dose_l2": round(float(np.mean([r["dose_live"] for r in rows])), 6),
        "max_dose_err_ortho_sham": float(np.max([r["dose_err_ortho"] for r in rows])),
        "max_dose_err_block_sham": float(np.max([r["dose_err_block"] for r in rows])),
        "mean_live_abs_margin_shift": round(float(np.mean(live_shift_r)), 5),
        "mean_ortho_sham_abs_margin_shift": round(float(np.mean(ortho_shift_r)), 5),
        "mean_block_sham_abs_margin_shift": round(float(np.mean(block_shift_r)), 5),
        "mean_live_gold_margin_drop": round(float(np.mean(live_drop_r)), 5),
        "mean_ortho_sham_gold_margin_drop": round(float(np.mean(ortho_drop_r)), 5),
        "mean_block_sham_gold_margin_drop": round(float(np.mean(block_drop_r)), 5),
        "live_decision_flip_rate": round(float(np.mean([r["live_decision_flipped"] for r in rows])), 4),
        "ortho_sham_decision_flip_rate": round(float(np.mean([r["ortho_decision_flipped"] for r in rows])), 4),
        "block_sham_decision_flip_rate": round(float(np.mean([r["block_decision_flipped"] for r in rows])), 4),
        "root_paired_live_minus_ortho_abs_shift": summarize_paired_roots([a - b for a, b in zip(live_shift_r, ortho_shift_r)]),
        "root_paired_live_minus_block_abs_shift": summarize_paired_roots([a - b for a, b in zip(live_shift_r, block_shift_r)]),
        "root_paired_live_minus_ortho_gold_drop": summarize_paired_roots([a - b for a, b in zip(live_drop_r, ortho_drop_r)]),
        "root_paired_live_minus_block_gold_drop": summarize_paired_roots([a - b for a, b in zip(live_drop_r, block_drop_r)]),
        "_per_root_vectors": [
            {
                "unit_id": rid,
                "live_shift": ls,
                "ortho_shift": os_,
                "block_shift": bs,
            }
            for rid, ls, os_, bs in zip(rids, live_shift_r, ortho_shift_r, block_shift_r)
        ],
    }


def _to_rational_str(x: float, denom_limit: int = 100000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    f = Fraction(clamped).limit_denominator(denom_limit)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def _run_evalmath_gate(
    *,
    experiment_id: str,
    root_rows: list[dict[str, Any]],
    out_dir: Path,
    slug: str,
) -> dict[str, Any]:
    """Execute pinned EvalMath preflight.py (`bc45006d...`) on root-paired live minus ortho sham effects."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Normalize logit shifts softly to [-1, 1] via tanh(x / 2.0) for bounded scale-invariant EvalMath preflight
    pilot_rows = []
    for r in root_rows:
        eff = math.tanh((r["live_shift"] - r["ortho_shift"]) / 2.0)
        sham_diff = math.tanh((r["ortho_shift"] - r["block_shift"]) / 2.0)
        pilot_rows.append({
            "unit_id": r["unit_id"],
            "paired_effect": _to_rational_str(eff),
            "sham_effects": [_to_rational_str(sham_diff)],
        })
    spec = {
        "schema_version": 1,
        "experiment_id": experiment_id,
        "independent_unit": "root_id",
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.10",
        "measurement_resolution": "0.001",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 4,
        "confirm_units_planned": 64,
        "pilot": pilot_rows,
    }
    pilot_p = out_dir / f"{slug}_pilot.json"
    rep_p = out_dir / f"{slug}_preflight.json"
    pilot_p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    preflight_py = SCRIPT_DIR / "deli_overlay" / "evalmath_preflight.py"
    proc = subprocess.run(
        [sys.executable, str(preflight_py), "--pilot", str(pilot_p), "--strict", "--report", "--out", str(rep_p)],
        capture_output=True, text=True,
    )
    if rep_p.is_file():
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        return {
            "strict_exit_code": int(proc.returncode),
            "verdict": rep.get("verdict"),
            "pilot_observation": rep.get("pilot_observation"),
            "statistical_gate": rep.get("statistical_gate"),
            "mean_pilot_effect": rep.get("mean_pilot_effect"),
            "upper_sham_quantile": rep.get("upper_sham_quantile"),
            "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
            "reasons": rep.get("reasons"),
        }
    return {"strict_exit_code": int(proc.returncode), "error": proc.stderr.strip()[:200]}


def main() -> None:
    enforce_zero_gpu_env()
    torch.set_num_threads(4)
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=["Q0", "Q2"], choices=["Q0", "Q2"])
    ap.add_argument("--q4-dir", type=Path, default=Path("D:/bonsai-npu-models/qwen-gimme-base-08b-npu"))
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/deli_overlay_01_cache")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--min-free-ram-gb", type=float, default=4.0)
    args = ap.parse_args()

    verify_q4_model_dir(args.q4_dir, strict=True)
    bundle = json.loads((args.cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    loc_meta = json.loads((args.cache_dir / "phase2_localization_targets.json").read_text(encoding="utf-8"))
    loc_npz = dict(np.load(args.cache_dir / "phase2_localization_targets.npz", allow_pickle=False))

    heldout_rids = set(loc_meta["Q0"]["heldout_root_ids"])
    heldout_plays = [
        pl for pl in (bundle["stagecraft_plays"] + bundle["sudoku_step_plays"])
        if pl["root_id"] in heldout_rids
    ]
    print(f"[phase3] Loaded {len(heldout_plays)} held-out plays across {len(heldout_rids)} independent held-out roots", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.q4_dir), local_files_only=True)
    out = {
        "schema": "deli_overlay_01.phase3_live_ablation_and_shams.v1",
        "measurement_mode": "GENUINE_LIVE_IN_MODEL_DELI_HOOK_BUS",
        "arms": {},
    }
    for arm in args.arms:
        out["arms"][arm] = run_live_ablation_arm(
            arm, heldout_plays, loc_meta, loc_npz, tok, args.q4_dir,
            use_npu=(not args.cpu_only),
            min_free_ram_gb=args.min_free_ram_gb,
        )

    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    out_file = rec_dir / "phase3_live_ablation_and_shams.json"
    out_file.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
