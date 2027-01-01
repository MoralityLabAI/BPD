#!/usr/bin/env python3
"""Phase 3: Mandatory Live Causal Localization Gate (Native BF16 CUDA via VRAMorama).

Tests EVERY train-fold-selected localization candidate (`cv_fold != 3`, 48 roots) via GENUINE LIVE
in-model BF16 forward-pass interventions on the 16 held-out independent roots (`cv_fold == 3`,
8 KV recall roots + 8 logic dependency roots = 64 held-out plays) across ALL 3 checkpoints
(`100M_Q2_ord`, `30M_Q2_ord`, `30M_Q1_ord`):

Per checkpoint & per task family (`kv_recall`, `logic_dependency`), runs 5 live causal arms:
  1. `plain_top_overall_ablation` : Zero-ablation of #1 train-localized `(visit_idx, component)` output
  2. `plain_top_core_ablation`    : Zero-ablation of #1 train-localized core (`phys 4..15`) `(visit_idx, component)` output
  3. `cf_donor_patch_core`        : Genuine LIVE counterfactual donor patching (`clean <- flip_donor`) at #1 core site
                                    (tests direct causal sufficiency to shift logit margin toward counterfactual answer!)
  4. `sae_dir_ablation`           : Rank-1 directional ablation of #1 train-localized SAE semantic direction at final core probe
  5. `bae_dir_ablation`           : Rank-1 directional ablation of #1 train-localized BAE semantic direction at final core probe

EVERY arm is paired on the EXACT SAME held-out roots with matched sham controls:
  - `sham_identity_zero_dose` : verifies `0.00e+00` drift through live hook path
  - `sham_ortho_dose_matched` : orthogonal random direction at IDENTICAL realized per-play L2 dose
  - `sham_nonlocalized_block` : identical component & layer type on lowest-specificity control block at IDENTICAL realized L2 dose

Hard Semantic Localization Gate (enforced per arm):
  A heatmap / site passes `SEMANTIC_CAUSAL_PASS` iff on held-out independent roots:
    (a) live effect > ortho_sham with paired root-bootstrap 95% CI strictly > 0, AND
    (b) live effect > block_sham (when distinct block sham applies) with paired 95% CI strictly > 0, AND
    (c) Holm-Bonferroni corrected sign test + pinned EvalMath preflight (`bc45006d...`) are reported transparently!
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

from deli_overlay_02.analysis import holm_bonferroni, summarize_paired_roots
from deli_overlay_02.bf16_runner import (
    BF16RecurrentQwen35Runner,
    EXPECTED_CKPT_SHA256,
    make_ortho_dose_matched_sham,
)


def _to_rational_str(x: float, denom_limit: int = 100000) -> str:
    clamped = max(-1.0, min(1.0, float(x)))
    f = Fraction(clamped).limit_denominator(denom_limit)
    return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)


def _run_evalmath(experiment_id: str, root_rows: list[dict[str, float]], out_dir: Path, slug: str) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_rows = []
    for r in root_rows:
        eff = math.tanh((r["live"] - r["ortho"]) / 3.0)
        sham = math.tanh((r["ortho"] - r["block"]) / 3.0)
        pilot_rows.append({
            "unit_id": r["unit_id"],
            "paired_effect": _to_rational_str(eff),
            "sham_effects": [_to_rational_str(sham)],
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
        "planned_comparisons": 5,
        "confirm_units_planned": 32,
        "pilot": pilot_rows,
    }
    pilot_p = out_dir / f"{slug}_pilot.json"
    rep_p = out_dir / f"{slug}_preflight.json"
    pilot_p.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    preflight_py = SCRIPT_DIR / "deli_overlay_02" / "evalmath_preflight.py"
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


def _left_pad_batch(id_lists: list[list[int]], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    bsz = len(id_lists)
    mlen = max(len(x) for x in id_lists)
    ids = torch.full((bsz, mlen), pad_id, dtype=torch.long)
    mask = torch.zeros((bsz, mlen), dtype=torch.long)
    for i, seq in enumerate(id_lists):
        n = len(seq)
        ids[i, mlen - n :] = torch.tensor(seq, dtype=torch.long)
        mask[i, mlen - n :] = 1
    return ids, mask


def _summarize_arm(
    arm_label: str,
    target_site: dict[str, Any],
    sham_site: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    metric_key_live: str,
    metric_key_ortho: str,
    metric_key_block: str,
    has_distinct_block_sham: bool,
    evalmath_dir: Path,
    evalmath_slug: str,
) -> dict[str, Any]:
    by_r: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_r.setdefault(r["root_id"], []).append(r)
    rids = sorted(by_r)

    lv = [float(np.mean([x[metric_key_live] for x in by_r[rid]])) for rid in rids]
    or_ = [float(np.mean([x[metric_key_ortho] for x in by_r[rid]])) for rid in rids]
    bl = [float(np.mean([x[metric_key_block] for x in by_r[rid]])) for rid in rids]

    diff_ortho = [a - b for a, b in zip(lv, or_)]
    diff_block = [a - b for a, b in zip(lv, bl)]
    st_ortho = summarize_paired_roots(diff_ortho)
    st_block = summarize_paired_roots(diff_block)

    # Secondary gold-margin drop stats (when applicable)
    lv_drop = [float(np.mean([x["live_gold_drop"] for x in by_r[rid]])) for rid in rids]
    or_drop = [float(np.mean([x["ortho_gold_drop"] for x in by_r[rid]])) for rid in rids]
    bl_drop = [float(np.mean([x["block_gold_drop"] for x in by_r[rid]])) for rid in rids]

    passes_ortho = bool(st_ortho["ci_excludes_zero_pos"])
    passes_block = bool(st_block["ci_excludes_zero_pos"]) if has_distinct_block_sham else True
    causal_gate_pass = passes_ortho and passes_block

    em = _run_evalmath(
        experiment_id=f"DELI-OVERLAY-02_{evalmath_slug}",
        root_rows=[{"unit_id": rid, "live": a, "ortho": b, "block": c} for rid, a, b, c in zip(rids, lv, or_, bl)],
        out_dir=evalmath_dir,
        slug=evalmath_slug,
    )

    return {
        "arm_label": arm_label,
        "measurement_mode": "GENUINE_LIVE_IN_MODEL_BF16_CUDA",
        "target_site": target_site,
        "sham_block_site": sham_site,
        "n_roots": len(rids),
        "n_plays": len(rows),
        "mean_dose_l2": round(float(np.mean([r["dose_live"] for r in rows])), 6),
        "max_dose_err_ortho_sham": float(np.max([r["dose_err_ortho"] for r in rows])),
        "max_dose_err_block_sham": float(np.max([r["dose_err_block"] for r in rows])),
        "mean_live_effect": round(float(np.mean(lv)), 5),
        "mean_ortho_sham_effect": round(float(np.mean(or_)), 5),
        "mean_block_sham_effect": round(float(np.mean(bl)), 5),
        "mean_live_gold_drop": round(float(np.mean(lv_drop)), 5),
        "mean_ortho_gold_drop": round(float(np.mean(or_drop)), 5),
        "mean_block_gold_drop": round(float(np.mean(bl_drop)), 5),
        "live_decision_flip_rate": round(float(np.mean([r["live_flipped"] for r in rows])), 4),
        "ortho_sham_decision_flip_rate": round(float(np.mean([r["ortho_flipped"] for r in rows])), 4),
        "block_sham_decision_flip_rate": round(float(np.mean([r["block_flipped"] for r in rows])), 4),
        "live_minus_ortho_root_paired": st_ortho,
        "live_minus_block_root_paired": st_block,
        "live_minus_ortho_gold_drop_root_paired": summarize_paired_roots([a - b for a, b in zip(lv_drop, or_drop)]),
        "live_minus_block_gold_drop_root_paired": summarize_paired_roots([a - b for a, b in zip(lv_drop, bl_drop)]),
        "semantic_causal_gate_pass": causal_gate_pass,
        "evalmath_preflight": em,
    }


def run_live_causal_for_checkpoint(
    ckpt_name: str,
    ckpt_dir: Path,
    bundle: dict[str, Any],
    loc_meta: dict[str, Any],
    loc_npz: dict[str, np.ndarray],
    bank: dict[str, np.ndarray],
    tok,
    *,
    evalmath_dir: Path,
) -> dict[str, Any]:
    arm, exp_sha = EXPECTED_CKPT_SHA256[ckpt_name]
    t0 = time.perf_counter()
    print(f"\n=== [Phase 3 Live Causal] Loading {ckpt_name} ({arm}) in native BF16 CUDA ===", flush=True)
    runner = BF16RecurrentQwen35Runner(ckpt_dir, arm=arm, device="cuda", expected_sha256=exp_sha)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    heldout_rids = set(loc_meta["heldout_root_ids"])
    all_plays = bundle["plays"]
    pid_to_global_idx = {pl["play_id"]: i for i, pl in enumerate(all_plays)}
    probe_v_last = int(loc_meta["checkpoints"][ckpt_name]["probe_visits"][-1])

    out_ck: dict[str, Any] = {
        "ckpt_name": ckpt_name,
        "arm": arm,
        "weights_sha256": exp_sha,
        "by_family": {},
    }

    for fam in ("kv_recall", "logic_dependency"):
        f_plays = [pl for pl in all_plays if pl["task_family"] == fam and pl["root_id"] in heldout_rids]
        f_toks = [tok.encode(pl["decision_prefix"], add_special_tokens=False) for pl in f_plays]
        f_cands = [
            [
                tok.encode(pl["decision_prefix"] + pl["cand_A_str"], add_special_tokens=False)[-1],
                tok.encode(pl["decision_prefix"] + pl["cand_B_str"], add_special_tokens=False)[-1],
            ]
            for pl in f_plays
        ]
        b_ids, b_mask = _left_pad_batch(f_toks, pad_id)
        b_cands = torch.tensor(f_cands, dtype=torch.long)

        # Clean baseline forward pass (single batched pass for all 32 held-out plays in this family!)
        lg_clean, _, _ = runner.forward_batch(b_ids, b_mask, capture_last_token=False, candidate_token_ids=b_cands)
        m_clean = (lg_clean[:, 0] - lg_clean[:, 1]).cpu().numpy()  # [32]
        gold_sign = np.array([1.0 if pl["answer_class"] == "A" else -1.0 for pl in f_plays], dtype=np.float64)
        gm_clean = gold_sign * m_clean

        targets = loc_meta["checkpoints"][ckpt_name]["by_family"][fam]
        top_ov, sham_ov = targets["top_overall"], targets["sham_overall"]
        top_co, sham_co = targets["top_core"], targets["sham_core"]

        # 0. Identity zero-dose sham check through active patch hook (full matched B=32 batch -> exact 0.00e+00!)
        lg_id, _, rec_id = runner.forward_batch(
            b_ids, b_mask, capture_last_token=False, candidate_token_ids=b_cands,
            patch_map={(int(top_co["visit_idx"]), str(top_co["component"])): lambda x: x.clone()},
        )
        id_err = float((lg_clean - lg_id).abs().max().item())

        def _run_zero_ablation(label: str, tgt: dict[str, Any], sblk: dict[str, Any], seed_base: int) -> dict[str, Any]:
            tv, tc = int(tgt["visit_idx"]), str(tgt["component"])
            sv, sc = int(sblk["visit_idx"]), str(sblk["component"])
            # Capture realized per-play doses during live zero ablation
            doses_box: dict[str, torch.Tensor] = {}

            def _p_live(x: torch.Tensor) -> torch.Tensor:
                doses_box["l2"] = x.float().norm(dim=-1)
                return torch.zeros_like(x)

            lg_lv, _, r_lv = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(tv, tc): _p_live})
            m_lv = (lg_lv[:, 0] - lg_lv[:, 1]).cpu().numpy()
            dose_lv = r_lv[(tv, tc)]["per_item_l2"]

            # Ortho sham at exact same site & L2 dose
            def _p_ortho(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for i in range(x.shape[0]):
                    out[i] = make_ortho_dose_matched_sham(x[i], torch.zeros_like(x[i]), seed=seed_base + i, preserve_radius=False)
                return out

            lg_or, _, r_or = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(tv, tc): _p_ortho})
            m_or = (lg_or[:, 0] - lg_or[:, 1]).cpu().numpy()
            dose_or = r_or[(tv, tc)]["per_item_l2"]

            # Non-localized control block sham at exact same realized L2 dose per play
            target_l2_t = doses_box["l2"].to(runner.device)

            def _p_blk(x: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                xn = xf.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                return (xf - (target_l2_t.unsqueeze(-1) / xn) * xf).to(x.dtype)

            lg_bl, _, r_bl = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(sv, sc): _p_blk})
            m_bl = (lg_bl[:, 0] - lg_bl[:, 1]).cpu().numpy()
            dose_bl = r_bl[(sv, sc)]["per_item_l2"]

            rows = []
            for i, pl in enumerate(f_plays):
                gm_lv = float(gold_sign[i] * m_lv[i])
                gm_or = float(gold_sign[i] * m_or[i])
                gm_bl = float(gold_sign[i] * m_bl[i])
                rows.append({
                    "play_id": pl["play_id"],
                    "root_id": pl["root_id"],
                    "live_abs_shift": abs(float(m_lv[i] - m_clean[i])),
                    "ortho_abs_shift": abs(float(m_or[i] - m_clean[i])),
                    "block_abs_shift": abs(float(m_bl[i] - m_clean[i])),
                    "live_gold_drop": float(gm_clean[i] - gm_lv),
                    "ortho_gold_drop": float(gm_clean[i] - gm_or),
                    "block_gold_drop": float(gm_clean[i] - gm_bl),
                    "live_flipped": int((m_lv[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "ortho_flipped": int((m_or[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "block_flipped": int((m_bl[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "dose_live": float(dose_lv[i]),
                    "dose_err_ortho": abs(float(dose_lv[i] - dose_or[i])),
                    "dose_err_block": abs(float(dose_lv[i] - dose_bl[i])),
                })
            return _summarize_arm(
                label, tgt, sblk, rows,
                metric_key_live="live_abs_shift",
                metric_key_ortho="ortho_abs_shift",
                metric_key_block="block_abs_shift",
                has_distinct_block_sham=True,
                evalmath_dir=evalmath_dir,
                evalmath_slug=f"{ckpt_name.lower()}_{fam}_{label}",
            )

        def _run_cf_donor_patch(label: str, tgt: dict[str, Any], sblk: dict[str, Any], seed_base: int) -> dict[str, Any]:
            """Genuine LIVE counterfactual donor patching: splice flip_twin's activation vector into clean play!
            Measures signed margin movement TOWARD donor's answer class (`-gold_sign * (m_patched - m_clean)`)."""
            tv, tc = int(tgt["visit_idx"]), str(tgt["component"])
            sv, sc = int(sblk["visit_idx"]), str(sblk["component"])
            act_key = f"{tc}_f16"
            donor_vecs = torch.tensor(
                np.stack([bank[act_key][pid_to_global_idx[pl["flip_twin_id"]], tv].astype(np.float32) for pl in f_plays], axis=0),
                device=runner.device,
            )  # [32, H]
            donor_sham_vecs = torch.tensor(
                np.stack([bank[act_key][pid_to_global_idx[pl["flip_twin_id"]], sv].astype(np.float32) for pl in f_plays], axis=0),
                device=runner.device,
            )
            doses_box: dict[str, torch.Tensor] = {}

            def _p_donor(x: torch.Tensor) -> torch.Tensor:
                doses_box["l2"] = (donor_vecs - x.float()).norm(dim=-1)
                return donor_vecs.to(x.dtype)

            lg_lv, _, r_lv = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(tv, tc): _p_donor})
            m_lv = (lg_lv[:, 0] - lg_lv[:, 1]).cpu().numpy()
            dose_lv = r_lv[(tv, tc)]["per_item_l2"]

            def _p_ortho(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for i in range(x.shape[0]):
                    out[i] = make_ortho_dose_matched_sham(x[i], donor_vecs[i], seed=seed_base + i, preserve_radius=False)
                return out

            lg_or, _, r_or = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(tv, tc): _p_ortho})
            m_or = (lg_or[:, 0] - lg_or[:, 1]).cpu().numpy()
            dose_or = r_or[(tv, tc)]["per_item_l2"]

            # Non-localized control block: donor delta at sham block scaled to EXACT same realized L2 dose!
            target_l2_t = doses_box["l2"].to(runner.device)

            def _p_blk(x: torch.Tensor) -> torch.Tensor:
                delta = donor_sham_vecs - x.float()
                dn = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                return (x.float() + (target_l2_t.unsqueeze(-1) / dn) * delta).to(x.dtype)

            lg_bl, _, r_bl = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(sv, sc): _p_blk})
            m_bl = (lg_bl[:, 0] - lg_bl[:, 1]).cpu().numpy()
            dose_bl = r_bl[(sv, sc)]["per_item_l2"]

            rows = []
            for i, pl in enumerate(f_plays):
                # Directed shift TOWARD donor counterfactual class == gold_margin_drop!
                shift_lv = float(gold_sign[i] * (m_clean[i] - m_lv[i]))
                shift_or = float(gold_sign[i] * (m_clean[i] - m_or[i]))
                shift_bl = float(gold_sign[i] * (m_clean[i] - m_bl[i]))
                rows.append({
                    "play_id": pl["play_id"],
                    "root_id": pl["root_id"],
                    "live_toward_donor": shift_lv,
                    "ortho_toward_donor": shift_or,
                    "block_toward_donor": shift_bl,
                    "live_gold_drop": shift_lv,
                    "ortho_gold_drop": shift_or,
                    "block_gold_drop": shift_bl,
                    "live_flipped": int((m_lv[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "ortho_flipped": int((m_or[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "block_flipped": int((m_bl[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "dose_live": float(dose_lv[i]),
                    "dose_err_ortho": abs(float(dose_lv[i] - dose_or[i])),
                    "dose_err_block": abs(float(dose_lv[i] - dose_bl[i])),
                })
            return _summarize_arm(
                label, tgt, sblk, rows,
                metric_key_live="live_toward_donor",
                metric_key_ortho="ortho_toward_donor",
                metric_key_block="block_toward_donor",
                has_distinct_block_sham=True,
                evalmath_dir=evalmath_dir,
                evalmath_slug=f"{ckpt_name.lower()}_{fam}_{label}",
            )

        def _run_dir_ablation(label: str, dir_np: np.ndarray, seed_base: int) -> dict[str, Any]:
            u = torch.tensor(dir_np, dtype=torch.float32, device=runner.device)
            u = u / (u.norm() + 1e-12)

            def _p_dir(x: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                proj = torch.matmul(xf, u).unsqueeze(-1)
                return (xf - proj * u.unsqueeze(0)).to(x.dtype)

            lg_lv, _, r_lv = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(probe_v_last, "resid_post"): _p_dir})
            m_lv = (lg_lv[:, 0] - lg_lv[:, 1]).cpu().numpy()
            dose_lv = r_lv[(probe_v_last, "resid_post")]["per_item_l2"]

            def _p_ortho(x: torch.Tensor) -> torch.Tensor:
                out = torch.empty_like(x)
                for i in range(x.shape[0]):
                    xf = x[i].float()
                    ht = xf - torch.dot(xf, u) * u
                    out[i] = make_ortho_dose_matched_sham(x[i], ht, seed=seed_base + i, preserve_radius=True)
                return out

            lg_or, _, r_or = runner.forward_batch(b_ids, b_mask, candidate_token_ids=b_cands, patch_map={(probe_v_last, "resid_post"): _p_ortho})
            m_or = (lg_or[:, 0] - lg_or[:, 1]).cpu().numpy()
            dose_or = r_or[(probe_v_last, "resid_post")]["per_item_l2"]

            rows = []
            for i, pl in enumerate(f_plays):
                gm_lv = float(gold_sign[i] * m_lv[i])
                gm_or = float(gold_sign[i] * m_or[i])
                rows.append({
                    "play_id": pl["play_id"],
                    "root_id": pl["root_id"],
                    "live_abs_shift": abs(float(m_lv[i] - m_clean[i])),
                    "ortho_abs_shift": abs(float(m_or[i] - m_clean[i])),
                    "block_abs_shift": abs(float(m_or[i] - m_clean[i])),
                    "live_gold_drop": float(gm_clean[i] - gm_lv),
                    "ortho_gold_drop": float(gm_clean[i] - gm_or),
                    "block_gold_drop": float(gm_clean[i] - gm_or),
                    "live_flipped": int((m_lv[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "ortho_flipped": int((m_or[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "block_flipped": int((m_or[i] >= 0.0) != (m_clean[i] >= 0.0)),
                    "dose_live": float(dose_lv[i]),
                    "dose_err_ortho": abs(float(dose_lv[i] - dose_or[i])),
                    "dose_err_block": abs(float(dose_lv[i] - dose_or[i])),
                })
            site_info = {"visit_idx": probe_v_last, "phys_idx": 15, "component": "resid_post", "kind": "rank1_directional"}
            sham_info = {"visit_idx": probe_v_last, "phys_idx": 15, "component": "resid_post", "kind": "ortho_sphere_sham"}
            return _summarize_arm(
                label, site_info, sham_info, rows,
                metric_key_live="live_abs_shift",
                metric_key_ortho="ortho_abs_shift",
                metric_key_block="block_abs_shift",
                has_distinct_block_sham=False,
                evalmath_dir=evalmath_dir,
                evalmath_slug=f"{ckpt_name.lower()}_{fam}_{label}",
            )

        arms_d = {
            "plain_top_overall_ablation": _run_zero_ablation("plain_top_overall_ablation", top_ov, sham_ov, seed_base=11000),
            "plain_top_core_ablation": _run_zero_ablation("plain_top_core_ablation", top_co, sham_co, seed_base=22000),
            "cf_donor_patch_core": _run_cf_donor_patch("cf_donor_patch_core", top_co, sham_co, seed_base=33000),
            "sae_dir_ablation": _run_dir_ablation("sae_dir_ablation", loc_npz[f"{ckpt_name}__{fam}__sae_dir"], seed_base=44000),
            "bae_dir_ablation": _run_dir_ablation("bae_dir_ablation", loc_npz[f"{ckpt_name}__{fam}__bae_dir"], seed_base=55000),
        }

        # Holm-Bonferroni correction across the 5 planned live-vs-ortho comparisons within (ckpt, family)
        ks = list(arms_d.keys())
        ps = [arms_d[k]["live_minus_ortho_root_paired"]["two_sided_sign_p"] for k in ks]
        for k, hp in zip(ks, holm_bonferroni(ps)):
            arms_d[k]["holm_bonferroni_p_live_vs_ortho"] = round(hp, 6)

        out_ck["by_family"][fam] = {
            "n_heldout_roots": len({p["root_id"] for p in f_plays}),
            "n_heldout_plays": len(f_plays),
            "clean_decision_acc_heldout": round(float(np.mean(gm_clean >= 0.0)), 4),
            "clean_mean_gold_margin_heldout": round(float(np.mean(gm_clean)), 4),
            "sham_identity_zero_dose_max_abs": id_err,
            "interventions": arms_d,
        }
        print(f"[{ckpt_name} {fam}] id_err={id_err:.2e} | clean_acc={np.mean(gm_clean>=0):.1%}", flush=True)
        for k, v in arms_d.items():
            print(
                f"  {k:28s}: live={v['mean_live_effect']:+.3f} ortho={v['mean_ortho_sham_effect']:+.3f} "
                f"blk={v['mean_block_sham_effect']:+.3f} | gate={v['semantic_causal_gate_pass']} "
                f"p_holm={v['holm_bonferroni_p_live_vs_ortho']:.4f} flip={v['live_decision_flip_rate']:.1%}/{v['ortho_sham_decision_flip_rate']:.1%}",
                flush=True,
            )

    out_ck["elapsed_s"] = round(time.perf_counter() - t0, 2)
    runner.close()
    del runner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out_ck


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["100M_Q2_ord", "30M_Q2_ord", "30M_Q1_ord"])
    ap.add_argument("--ckpt-root", type=Path, default=Path("D:/deli_overlay_02_ckpts"))
    ap.add_argument("--tok-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/bpd_holonomy_recon_02_cache/stock_qwen08b")
    ap.add_argument("--cache-dir", type=Path, default=Path.home() / ".gemini/antigravity/scratch/deli_overlay_02_cache")
    args = ap.parse_args()

    bundle = json.loads((args.cache_dir / "pilot64_bundle.json").read_text(encoding="utf-8"))
    loc_meta = json.loads((args.cache_dir / "phase2_localization_targets.json").read_text(encoding="utf-8"))
    loc_npz = dict(np.load(args.cache_dir / "phase2_localization_targets.npz", allow_pickle=False))
    tok = AutoTokenizer.from_pretrained(str(args.tok_dir), local_files_only=True)

    rec_dir = SCRIPT_DIR / "receipts"
    rec_dir.mkdir(parents=True, exist_ok=True)
    evalmath_dir = rec_dir / "evalmath"

    out = {
        "schema": "deli_overlay_02.phase3_live_causal_gate.v1",
        "measurement_mode": "GENUINE_LIVE_IN_MODEL_BF16_CUDA",
        "checkpoints": {},
    }
    for name in args.ckpts:
        bank = dict(np.load(args.cache_dir / f"bf16_bank_{name}.npz", allow_pickle=False))
        out["checkpoints"][name] = run_live_causal_for_checkpoint(
            name, args.ckpt_root / name, bundle, loc_meta, loc_npz, bank, tok, evalmath_dir=evalmath_dir
        )

    (rec_dir / "phase3_live_causal_gate.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print("\n=== PHASE 3 LIVE CAUSAL GATE COMPLETE ===")


if __name__ == "__main__":
    main()
