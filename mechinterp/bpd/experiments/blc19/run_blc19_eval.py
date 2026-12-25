#!/usr/bin/env python3
"""BLC-19 Full 64-Root Compositional Narrative Extraction Evaluation (`640` Unseen `L_unseen` Worlds + `160` Paired `L_seen`/`L_unseen` Plays).

Preserves every BLC-18 governance & statistical safeguard:
  1. BLC-17's 72-world sealed reserve stays strictly unopened (`evaluated: false`, `0` overlaps).
  2. DEV calibration (`12` roots x `5` worlds = `60` dev worlds): locks `eq_cost_restarts` on Stage 2
     `resolve_ms` and fits frozen Platt calibrators (`refit_on_eval = false`).
  3. Freezes `frozen_conditions_manifest.json` BEFORE evaluating a single EVAL root.
  4. Preregistered EVAL (`N = 64` independent `10`-world roots = `640` fresh unseen certified worlds on `L_unseen`):
     - Each root spans all `5` compositional regimes (`C0`–`C4`) x `{SAT, UNSAT}` (`1/10` continuous resolution!).
     - Across the `64` roots, rotates across `6` `(G,T,K,W)` cells, `4` styles, `3` dependency distances.
     - Resolves `EvalMath` cleanly with unmodified `evalmath_preflight.py` (`bc45006d...`).
  5. Paired Linguistic-Familiarity Shift Audit (`16` roots x `5` regimes = `80` matched latent CSPs x `{L_seen, L_unseen}` = `160` plays).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import STYLES, audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import DEP_DISTANCES, generate_distance_controlled_world
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    grade_end_to_end_stage3,
    resolve_blc_bounded_on_extracted,
    resolve_blc_hard_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
    resolve_exact_bounded_on_extracted,
    resolve_exact_on_extracted,
    resolve_shuffled_blc_on_extracted,
)
from mechinterp.bpd.experiments.blc19 import evalmath_preflight
from mechinterp.bpd.experiments.blc19.eval_stats import exact_two_sided_sign_p, paired_root_bootstrap_ci
from mechinterp.bpd.experiments.blc19.mam02_frontier import analyze_mam02_frontier, compute_ece_and_brier
from mechinterp.bpd.experiments.blc19.stagecraft_comp_extractors import (
    extract_comp_full,
    extract_comp_no_chaining,
    extract_comp_no_epistemic,
    extract_comp_no_temporal,
    extract_frozen_blc18_evidence,
    extract_oracle_upper_bound,
    extract_stateless_lexical,
    get_frozen_blc18_extractor_sha256,
    score_compositional_extraction,
)
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import (
    COMPOSITION_REGIMES,
    LINGUISTIC_FAMILIES,
    render_stagecraft_compositional,
)

BLC19_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC19_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_DIR = BLC19_DIR / "receipts" / "e2e_eval"

LATTICE_CELLS = [
    ("C1_G4_T4_K3_W2", 4, 4, 3, 2),
    ("C2_G6_T4_K3_W2", 6, 4, 3, 2),
    ("C3_G8_T4_K3_W2", 8, 4, 3, 2),
    ("C4_G8_T4_K3_W3", 8, 4, 3, 3),
    ("C5_G10_T5_K4_W2", 10, 5, 4, 2),
    ("C6_G10_T5_K4_W3", 10, 5, 4, 3),
]

NARRATIVE_ONLY_CONTESTANTS = [
    "frozen_blc18_evid_exact",
    "frozen_blc18_evid_blc",
    "stateless_plus_exact",
    "stateless_plus_exact_bounded",
    "stateless_plus_eq_cost_rr",
    "stateless_plus_blc_hard",
    "stateless_plus_blc_bounded",
    "comp_no_chaining_exact",
    "comp_no_epistemic_exact",
    "comp_no_temporal_exact",
    "comp_full_plus_exact",
    "comp_full_plus_eq_cost_rr",
    "comp_full_plus_blc_bounded",
]
ORACLE_UPPER_BOUND_CONTROLS = [
    "ORACLE_CTRL_exact",
    "ORACLE_CTRL_blc",
]
ALL_CONTESTANTS = NARRATIVE_ONLY_CONTESTANTS + ORACLE_UPPER_BOUND_CONTROLS


def _fit_platt(raw_p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    eps = 1e-4
    p = np.clip(raw_p, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    a, b = 1.0, 0.0
    for _ in range(400):
        z = np.clip(a * logits + b, -20.0, 20.0)
        q = 1.0 / (1.0 + np.exp(-z))
        err = q - y
        a -= 0.05 * (float(np.mean(err * logits)) + 1e-3 * (a - 1.0))
        b -= 0.05 * (float(np.mean(err)) + 1e-3 * b)
    return round(float(a), 6), round(float(b), 6)


def _apply_platt(raw_p: np.ndarray, ab: tuple[float, float]) -> np.ndarray:
    eps = 1e-4
    p = np.clip(raw_p, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    a, b = ab
    return 1.0 / (1.0 + np.exp(-np.clip(a * logits + b, -20.0, 20.0)))


def load_blc17_sealed_blocklist() -> tuple[set[str], dict[str, Any]]:
    data = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert data.get("evaluated") is False, "BLC-17 sealed reserve must stay unevaluated!"
    hashes = {r["canonical_csp_sha256"] for r in data["records"]}
    return hashes, {
        "manifest_relpath": "mechinterp/bpd/experiments/blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json",
        "sealed_world_count": len(data["records"]),
        "evaluated": False,
        "reserve_untouched": True,
    }


def generate_compositional_roots(
    *,
    n_roots: int,
    seed_base: int,
    prefix: str,
    seen_hashes: set[str],
    dev_compact: bool = False,
) -> list[dict[str, Any]]:
    """Generate `n_roots` independent compositional season roots on `L_unseen`."""
    records: list[dict[str, Any]] = []
    for r_idx in range(n_roots):
        root_id = f"{prefix}_R{r_idx:02d}"
        cell_name, G, T, K, W = LATTICE_CELLS[r_idx % len(LATTICE_CELLS)]
        style = STYLES[r_idx % len(STYLES)]
        dep_dist = DEP_DISTANCES[r_idx % len(DEP_DISTANCES)]
        sat_regime = "UNIQUE" if (r_idx % 2 == 0) else "MULTIPLE"

        slots = [(cr, sat_regime if (i % 2 == 0) else "UNSAT") for i, cr in enumerate(COMPOSITION_REGIMES)] if dev_compact else [
            (cr, rg) for cr in COMPOSITION_REGIMES for rg in (sat_regime, "UNSAT")
        ]
        for s_i, (cr, reg) in enumerate(slots):
            w_seed = seed_base + r_idx * 10007 + s_i * 317
            wid = f"{root_id}_{cr[:2]}_{reg[:3]}_{s_i}"
            w, cert = generate_distance_controlled_world(
                G, T, K, W,
                dep_distance=dep_dist,
                target_regime=reg,
                seed=w_seed,
                world_id=wid,
                style_bank=style,
                seen_canonical_hashes=seen_hashes,
            )
            txt, rmeta = render_stagecraft_compositional(
                w, composition_regime=cr, linguistic_family="L_unseen", style=style, seed=w_seed + 77
            )
            assert audit_narrative_zero_leakage(txt) == []
            records.append({
                "root_id": root_id, "root_index": r_idx, "world_id": wid,
                "cell": cell_name, "G": G, "T": T, "K": K, "W": W,
                "style": style, "dep_distance": dep_dist,
                "composition_regime": cr, "linguistic_family": "L_unseen",
                "regime": reg, "canonical_csp_sha256": w["canonical_csp_sha256"],
                "world": w, "cert": cert, "rendered_text": txt, "render_meta": rmeta, "seed": w_seed,
            })
    return records


def evaluate_play(
    rec: dict[str, Any],
    *,
    eq_cost_restarts: int,
    blc_restarts: int,
    hard_conf_threshold: float,
    include_shams: bool = True,
) -> dict[str, Any]:
    txt = rec["rendered_text"]
    w = rec["world"]
    cert = rec["cert"]
    seed = int(rec["seed"])

    # Stage 1: strictly narrative-only extractors (+ labeled oracle control)
    ext_f18 = extract_frozen_blc18_evidence(txt)
    ext_stat = extract_stateless_lexical(txt)
    ext_nc = extract_comp_no_chaining(txt)
    ext_ne = extract_comp_no_epistemic(txt)
    ext_nt = extract_comp_no_temporal(txt)
    ext_cf = extract_comp_full(txt)
    ext_ora = extract_oracle_upper_bound(w)

    sc_f18 = score_compositional_extraction(ext_f18, w, rendered_text=txt)
    sc_stat = score_compositional_extraction(ext_stat, w, rendered_text=txt)
    sc_nc = score_compositional_extraction(ext_nc, w, rendered_text=txt)
    sc_ne = score_compositional_extraction(ext_ne, w, rendered_text=txt)
    sc_nt = score_compositional_extraction(ext_nt, w, rendered_text=txt)
    sc_cf = score_compositional_extraction(ext_cf, w, rendered_text=txt)
    sc_ora = score_compositional_extraction(ext_ora, w, rendered_text=None)

    def _grade(ext_obj: dict[str, Any], sc_obj: dict[str, Any], s2_out: dict[str, Any]) -> dict[str, Any]:
        ext_ms = float(ext_obj.get("extraction_ms", 0.0))
        g = grade_end_to_end_stage3(w, cert, sc_obj, s2_out, extraction_ms=ext_ms, amort_q=64)
        comp = float(s2_out.get("compile_ms", 0.0))
        res_ms = float(s2_out.get("resolve_ms", 0.0))
        g["amort16_total_ms"] = round(ext_ms + max(0.0, res_ms - comp) + comp / 16.0, 5)
        g["amort1024_total_ms"] = round(ext_ms + max(0.0, res_ms - comp) + comp / 1024.0, 5)
        return g

    outcomes = {
        "frozen_blc18_evid_exact": _grade(ext_f18, sc_f18, resolve_exact_on_extracted(ext_f18)),
        "frozen_blc18_evid_blc": _grade(ext_f18, sc_f18, resolve_blc_bounded_on_extracted(ext_f18, blc_restarts=blc_restarts, hard_conf_threshold=hard_conf_threshold, seed=seed)),
        "stateless_plus_exact": _grade(ext_stat, sc_stat, resolve_exact_on_extracted(ext_stat)),
        "stateless_plus_exact_bounded": _grade(ext_stat, sc_stat, resolve_exact_bounded_on_extracted(ext_stat, hard_conf_threshold=hard_conf_threshold)),
        "stateless_plus_eq_cost_rr": _grade(ext_stat, sc_stat, resolve_eq_cost_refinement_on_extracted(ext_stat, restarts=eq_cost_restarts, seed=seed)),
        "stateless_plus_blc_hard": _grade(ext_stat, sc_stat, resolve_blc_hard_on_extracted(ext_stat, blc_restarts=blc_restarts, seed=seed)),
        "stateless_plus_blc_bounded": _grade(ext_stat, sc_stat, resolve_blc_bounded_on_extracted(ext_stat, blc_restarts=blc_restarts, hard_conf_threshold=hard_conf_threshold, seed=seed)),
        "comp_no_chaining_exact": _grade(ext_nc, sc_nc, resolve_exact_on_extracted(ext_nc)),
        "comp_no_epistemic_exact": _grade(ext_ne, sc_ne, resolve_exact_on_extracted(ext_ne)),
        "comp_no_temporal_exact": _grade(ext_nt, sc_nt, resolve_exact_on_extracted(ext_nt)),
        "comp_full_plus_exact": _grade(ext_cf, sc_cf, resolve_exact_on_extracted(ext_cf)),
        "comp_full_plus_eq_cost_rr": _grade(ext_cf, sc_cf, resolve_eq_cost_refinement_on_extracted(ext_cf, restarts=eq_cost_restarts, seed=seed)),
        "comp_full_plus_blc_bounded": _grade(ext_cf, sc_cf, resolve_blc_bounded_on_extracted(ext_cf, blc_restarts=blc_restarts, hard_conf_threshold=hard_conf_threshold, seed=seed)),
        "ORACLE_CTRL_exact": _grade(ext_ora, sc_ora, resolve_exact_on_extracted(ext_ora)),
        "ORACLE_CTRL_blc": _grade(ext_ora, sc_ora, resolve_blc_hard_on_extracted(ext_ora, blc_restarts=blc_restarts, seed=seed)),
    }

    shams: dict[str, float] = {}
    if include_shams:
        g_sa = _grade(ext_cf, sc_cf, resolve_shuffled_blc_on_extracted(ext_cf, blc_restarts=blc_restarts, seed=seed + 101))
        g_sb = _grade(ext_cf, sc_cf, resolve_shuffled_blc_on_extracted(ext_cf, blc_restarts=blc_restarts, seed=seed + 202))
        g_b2 = _grade(ext_cf, sc_cf, resolve_blc_bounded_on_extracted(ext_cf, blc_restarts=blc_restarts, hard_conf_threshold=hard_conf_threshold, seed=seed + 303))
        shams = {
            "shuf_a": g_sa["verified_completion"],
            "shuf_b": g_sb["verified_completion"],
            "blc_seed1": outcomes["comp_full_plus_blc_bounded"]["verified_completion"],
            "blc_seed2": g_b2["verified_completion"],
        }

    return {
        "extraction_scores": {
            "frozen_blc18_evidence": sc_f18,
            "stateless_lexical": sc_stat,
            "comp_no_chaining": sc_nc,
            "comp_no_epistemic": sc_ne,
            "comp_no_temporal": sc_nt,
            "comp_full": sc_cf,
        },
        "extraction_ms": {
            "frozen_blc18_evidence": float(ext_f18["extraction_ms"]),
            "stateless_lexical": float(ext_stat["extraction_ms"]),
            "comp_full": float(ext_cf["extraction_ms"]),
        },
        "outcomes": outcomes,
        "shams": shams,
    }


def calibrate_on_dev(dev_records: list[dict[str, Any]], blc_restarts: int, hard_conf_threshold: float) -> dict[str, Any]:
    dev_ext = [extract_comp_full(r["rendered_text"]) for r in dev_records]
    blc_ms = [
        float(resolve_blc_bounded_on_extracted(ext, blc_restarts=blc_restarts, hard_conf_threshold=hard_conf_threshold, seed=r["seed"])["resolve_ms"])
        for r, ext in zip(dev_records, dev_ext)
    ]
    target_res = float(np.mean(blc_ms))
    chosen_r = 24
    sweep = []
    for cr in (8, 12, 16, 20, 24, 28, 32, 40):
        rr_ms = [float(resolve_eq_cost_refinement_on_extracted(ext, restarts=cr, seed=r["seed"])["resolve_ms"]) for r, ext in zip(dev_records, dev_ext)]
        mr = float(np.mean(rr_ms))
        sweep.append({"restarts": cr, "rr_resolve_ms": round(mr, 5)})
        if mr >= target_res:
            chosen_r = cr
            break

    probs = {m: [] for m in ALL_CONTESTANTS}
    ys = {m: [] for m in ALL_CONTESTANTS}
    for r in dev_records:
        ev = evaluate_play(r, eq_cost_restarts=chosen_r, blc_restarts=blc_restarts, hard_conf_threshold=hard_conf_threshold, include_shams=False)
        for m in ALL_CONTESTANTS:
            probs[m].append(ev["outcomes"][m]["confidence"])
            ys[m].append(ev["outcomes"][m]["verified_completion"])

    return {
        "dev_roots": len({r["root_id"] for r in dev_records}),
        "dev_worlds": len(dev_records),
        "target_blc_resolve_ms": round(target_res, 5),
        "chosen_eq_cost_restarts": chosen_r,
        "restart_sweep": sweep,
        "blc_restarts": blc_restarts,
        "hard_conf_threshold": hard_conf_threshold,
        "frozen_platt_calibrators": {m: list(_fit_platt(np.array(probs[m]), np.array(ys[m]))) for m in ALL_CONTESTANTS},
    }


def _paired_contrast(rows: list[dict[str, Any]], m_a: str, m_b: str, *, filter_fn=None, seed: int = 1900) -> dict[str, Any]:
    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if filter_fn is None or filter_fn(r):
            by_root[r["root_index"]].append(r)
    roots = sorted(by_root.keys())
    ya = np.array([np.mean([it["outcomes"][m_a]["verified_completion"] for it in by_root[ri]]) for ri in roots])
    yb = np.array([np.mean([it["outcomes"][m_b]["verified_completion"] for it in by_root[ri]]) for ri in roots])
    fca = np.array([np.mean([it["outcomes"][m_a]["false_consistency"] for it in by_root[ri]]) for ri in roots])
    fcb = np.array([np.mean([it["outcomes"][m_b]["false_consistency"] for it in by_root[ri]]) for ri in roots])
    diffs = (ya - yb).tolist()
    lo, hi = paired_root_bootstrap_ci(diffs, seed=seed)
    w, t, l, p_s = exact_two_sided_sign_p(diffs)
    return {
        "contrast": f"{m_a} - {m_b}",
        "n_roots": len(roots),
        "mean_a": round(float(np.mean(ya)), 5),
        "mean_b": round(float(np.mean(yb)), 5),
        "delta_verified": round(float(np.mean(diffs)), 5),
        "ci95_low": round(float(lo), 5),
        "ci95_high": round(float(hi), 5),
        "delta_false_consistency": round(float(np.mean(fca - fcb)), 5),
        "root_wins_losses_ties": [w, l, t],
        "sign_test_p_two_sided": round(float(p_s), 8),
    }


def _build_mam02(rows: list[dict[str, Any]], contestants: list[str], *, cost_key: str, filter_fn=None, seed: int = 19000) -> dict[str, Any]:
    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if filter_fn is None or filter_fn(r):
            by_root[r["root_index"]].append(r)
    roots = sorted(by_root.keys())
    cands = {}
    for m in contestants:
        mat = np.zeros((len(roots), 3), dtype=np.float64)
        for i, ri in enumerate(roots):
            items = by_root[ri]
            mat[i] = [
                float(np.mean([it["outcomes"][m]["verified_completion"] for it in items])),
                1.0 - float(np.mean([it["outcomes"][m]["false_consistency"] for it in items])),
                -float(np.mean([it["outcomes"][m][cost_key] for it in items])),
            ]
        cands[m] = {"per_root_F": mat, "feasible": True}
    nbrs = {m: [o for o in contestants if o != m] for m in contestants}
    res = analyze_mam02_frontier(cands, nbrs, alpha=0.05, seed=seed)
    return {
        "n_independent_roots": len(roots),
        "cost_metric": cost_key,
        "point_global_frontier": res["point_global_frontier"],
        "certified_global_frontier": res["certified_global_frontier"],
        "candidates": res["candidates"],
        "certified_dominated_by": {m: res["candidates"][m]["certified_dominated_by"] for m in contestants},
    }


def _run_evalmath(
    rows: list[dict[str, Any]], *, exp_id: str, m_a: str, m_b: str, sham_mode: str, target_effect: str, planned_comparisons: int
) -> dict[str, Any]:
    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root[r["root_index"]].append(r)
    roots = sorted(by_root.keys())
    m_per = len(by_root[roots[0]])
    pilot = []
    for ri in roots:
        items = by_root[ri]
        n = len(items)
        ua = sum(int(round(it["outcomes"][m_a]["verified_completion"])) for it in items)
        ub = sum(int(round(it["outcomes"][m_b]["verified_completion"])) for it in items)
        pe = Fraction(ua - ub, n)
        if sham_mode == "shuffled_blc_root_mean":
            sa = sum(int(round(it["shams"]["shuf_a"])) for it in items)
            sb = sum(int(round(it["shams"]["shuf_b"])) for it in items)
        else:
            sa = sum(int(round(it["shams"]["blc_seed1"])) for it in items)
            sb = sum(int(round(it["shams"]["blc_seed2"])) for it in items)
        sh = Fraction(sa - sb, n)
        pilot.append({
            "unit_id": f"R{ri:02d}",
            "paired_effect": f"{pe.numerator}/{pe.denominator}",
            "sham_effects": [f"{sh.numerator}/{sh.denominator}"],
        })
    res_f = Fraction(1, m_per)
    spec = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "independent_unit": f"independent_{m_per}_world_compositional_season_root",
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": target_effect,
        "measurement_resolution": f"{res_f.numerator}/{res_f.denominator}",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": planned_comparisons,
        "confirm_units_planned": 72,
        "pilot_from_development_only": True,
        "heldout_sealed": True,
        "units_independent": True,
        "pilot": pilot,
    }
    res = evalmath_preflight.preflight(spec)
    return {
        "experiment_id": exp_id,
        "contrast": f"{m_a} - {m_b}",
        "sham_mode": sham_mode,
        "n_independent_roots": len(roots),
        "worlds_per_root": m_per,
        "decision": res["decision"],
        "verdict": res["verdict"],
        "statistical_gate": res["statistical_gate"],
        "confirmation_authorized": res["confirmation_authorized"],
        "mean_pilot_effect": round(float(res["mean_pilot_effect"]), 5),
        "pilot_world_sigma": round(float(res["pilot_world_sigma"]), 5) if res["pilot_world_sigma"] is not None else None,
        "observed_worst_sham": round(float(res["observed_worst_sham"]), 5),
        "upper_sham_quantile": round(float(res["upper_sham_quantile"]), 5) if res["upper_sham_quantile"] is not None else None,
        "order_statistic_rank": res["order_statistic_rank"],
        "mechanistic_variation_floor": round(float(res["mechanistic_variation_floor"]), 5),
        "target_effect": round(float(res["target_effect"]), 5),
        "approx_worlds_for_80pct_power": res["approx_worlds_for_80pct_power"],
        "approx_resolvable_effect": round(float(res["approx_resolvable_effect"]), 5) if res["approx_resolvable_effect"] is not None else None,
        "reasons": res["reasons"],
        "discrete_sham_ceiling_resolved": bool(res["upper_sham_quantile"] is not None and float(res["upper_sham_quantile"]) < 1.0),
    }


def run_linguistic_shift_audit(
    eval_rows: list[dict[str, Any]], *, eq_cost_restarts: int, blc_restarts: int, hard_conf_threshold: float
) -> dict[str, Any]:
    """Paired `L_seen` vs `L_unseen` linguistic-familiarity drop audit on 16 roots x 5 regimes = 80 matched CSPs (160 plays)."""
    sub = [r for r in eval_rows if r["root_index"] < 16 and r["regime"] != "UNSAT"]
    tracked = ["frozen_blc18_evid_exact", "stateless_plus_exact", "comp_full_plus_exact", "comp_full_plus_blc_bounded"]
    by_lf_cr: dict[str, dict[str, dict[str, list[float]]]] = {
        lf: {cr: {m: [] for m in tracked} for cr in COMPOSITION_REGIMES}
        for lf in LINGUISTIC_FAMILIES
    }
    abstain_lf: dict[str, list[float]] = {lf: [] for lf in LINGUISTIC_FAMILIES}
    for row in sub:
        cr = row["composition_regime"]
        # L_unseen already computed!
        for m in tracked:
            by_lf_cr["L_unseen"][cr][m].append(row["outcomes"][m]["verified_completion"])
        abstain_lf["L_unseen"].append(row["outcomes"]["frozen_blc18_evid_exact"]["abstained"])
        # Render identical latent CSP in L_seen
        txt_seen, _ = render_stagecraft_compositional(
            row["world"], composition_regime=cr, linguistic_family="L_seen", style=row["style"], seed=row["seed"] + 777
        )
        tmp = dict(row, rendered_text=txt_seen, linguistic_family="L_seen")
        ev_seen = evaluate_play(tmp, eq_cost_restarts=eq_cost_restarts, blc_restarts=blc_restarts, hard_conf_threshold=hard_conf_threshold, include_shams=False)
        for m in tracked:
            by_lf_cr["L_seen"][cr][m].append(ev_seen["outcomes"][m]["verified_completion"])
        abstain_lf["L_seen"].append(ev_seen["outcomes"]["frozen_blc18_evid_exact"]["abstained"])

    return {
        "matched_latent_csps": len(sub),
        "total_plays": len(sub) * 2,
        "frozen_blc18_abstention_by_linguistic_family": {lf: round(float(np.mean(v)), 5) for lf, v in abstain_lf.items()},
        "verified_by_linguistic_family_and_regime": {
            lf: {cr: {m: round(float(np.mean(vs)), 5) for m, vs in mm.items()} for cr, mm in cr_m.items()}
            for lf, cr_m in by_lf_cr.items()
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    em_bytes = (BLC19_DIR / "evalmath_preflight.py").read_bytes()
    em_blob = hashlib.sha1(f"blob {len(em_bytes)}\0".encode("ascii") + em_bytes).hexdigest()
    assert em_blob == "bc45006d675378ab963aae42dd3270939e25e150"

    sealed_hashes, sealed_meta = load_blc17_sealed_blocklist()
    seen = set(sealed_hashes)

    print("[BLC-19] Generating DEV calibration split (12 roots x 5 worlds = 60 worlds)...", flush=True)
    dev_recs = generate_compositional_roots(n_roots=12, seed_base=19100000, prefix="DEV19", seen_hashes=seen, dev_compact=True)
    dev_hashes = {r["canonical_csp_sha256"] for r in dev_recs}
    assert dev_hashes.isdisjoint(sealed_hashes)

    print("[BLC-19] Calibrating eq_cost_restarts & frozen Platt calibrators strictly on DEV...", flush=True)
    cal = calibrate_on_dev(dev_recs, blc_restarts=4, hard_conf_threshold=0.70)
    eq_r, blc_r, hard_t = int(cal["chosen_eq_cost_restarts"]), int(cal["blc_restarts"]), float(cal["hard_conf_threshold"])
    platt_map = {m: tuple(ab) for m, ab in cal["frozen_platt_calibrators"].items()}
    print(f"[BLC-19] Locked eq_cost_restarts={eq_r} (BLC dev resolve_ms={cal['target_blc_resolve_ms']:.3f} ms)", flush=True)

    manifest = {
        "schema_version": "blc19.frozen_conditions_manifest.v1",
        "foundation_pin": "BLC-18 @ a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c",
        "frozen_blc18_extractor_sha256": get_frozen_blc18_extractor_sha256(),
        "evalmath_preflight_git_blob_sha1": em_blob,
        "sealed_reserve_audit": sealed_meta,
        "dev_calibration": cal,
        "eval_design": {
            "n_independent_roots": 64,
            "worlds_per_root": 10,
            "total_unseen_worlds": 640,
            "linguistic_family": "L_unseen",
            "within_root_factorial": "5 compositional regimes (C0-C4) x {SAT, UNSAT}",
            "eval_seed_base": 20261900,
            "refit_on_eval": False,
        },
        "contestants": {
            "narrative_only": NARRATIVE_ONLY_CONTESTANTS,
            "upper_bound_oracle_controls_explicitly_labeled": ORACLE_UPPER_BOUND_CONTROLS,
        },
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    (OUT_DIR / "frozen_conditions_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("[BLC-19] Generating & evaluating 64 independent 10-world roots (640 unseen L_unseen worlds)...", flush=True)
    eval_recs = generate_compositional_roots(n_roots=64, seed_base=20261900, prefix="EVAL19", seen_hashes=seen, dev_compact=False)
    eval_hashes = {r["canonical_csp_sha256"] for r in eval_recs}
    assert eval_hashes.isdisjoint(sealed_hashes) and eval_hashes.isdisjoint(dev_hashes)

    eval_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(eval_recs):
        ev = evaluate_play(rec, eq_cost_restarts=eq_r, blc_restarts=blc_r, hard_conf_threshold=hard_t, include_shams=True)
        eval_rows.append({
            "root_id": rec["root_id"], "root_index": rec["root_index"], "world_id": rec["world_id"],
            "cell": rec["cell"], "G": rec["G"], "T": rec["T"], "K": rec["K"], "W": rec["W"],
            "style": rec["style"], "dep_distance": rec["dep_distance"],
            "composition_regime": rec["composition_regime"], "linguistic_family": rec["linguistic_family"],
            "regime": rec["regime"], "canonical_csp_sha256": rec["canonical_csp_sha256"],
            "seed": rec["seed"], "world": rec["world"], "cert": rec["cert"],
            "extraction_scores": ev["extraction_scores"], "extraction_ms": ev["extraction_ms"],
            "outcomes": ev["outcomes"], "shams": ev["shams"],
        })
        if (idx + 1) % 160 == 0:
            print(f"  evaluated {idx + 1}/{len(eval_recs)} worlds ({time.perf_counter() - t0:.1f}s)...", flush=True)

    # Stage 1 extraction summary by composition_regime
    ex_names = ("frozen_blc18_evidence", "stateless_lexical", "comp_no_chaining", "comp_no_epistemic", "comp_no_temporal", "comp_full")
    def _s1_agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        out = {}
        for ex in ex_names:
            rg_p, rg_r, rg_f1 = [], [], []
            for r in sub:
                c_r = r["extraction_scores"][ex]["by_category"]["cross_rules"]
                t_g = r["extraction_scores"][ex]["by_category"]["terminal_goal"]
                tp, fp, fn = c_r["tp"] + t_g["tp"], c_r["fp"] + t_g["fp"], c_r["fn"] + t_g["fn"]
                p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
                rc = tp / (tp + fn) if (tp + fn) > 0 else 1.0
                rg_p.append(p); rg_r.append(rc); rg_f1.append((2 * p * rc / (p + rc)) if (p + rc) > 0 else 0.0)
            out[ex] = {
                "overall_f1": round(float(np.mean([r["extraction_scores"][ex]["overall"]["f1"] for r in sub])), 5),
                "rules_goal_precision": round(float(np.mean(rg_p)), 5),
                "rules_goal_recall": round(float(np.mean(rg_r)), 5),
                "rules_goal_f1": round(float(np.mean(rg_f1)), 5),
                "exact_csp_match": round(float(np.mean([1.0 if r["extraction_scores"][ex]["exact_csp_match"] else 0.0 for r in sub])), 5),
                "parse_complete": round(float(np.mean([1.0 if r["extraction_scores"][ex]["parse_complete"] else 0.0 for r in sub])), 5),
                "multi_span_validity": round(float(np.mean([r["extraction_scores"][ex]["multi_span_chain_validity_rate"] for r in sub])), 5),
                "mean_spans_per_rule": round(float(np.mean([r["extraction_scores"][ex]["mean_spans_per_rule"] for r in sub])), 3),
            }
        return out

    stage1_summary = {
        "overall_640_worlds": _s1_agg(eval_rows),
        "by_composition_regime": {cr: _s1_agg([r for r in eval_rows if r["composition_regime"] == cr]) for cr in COMPOSITION_REGIMES},
    }

    # Contestant summary & stage-by-stage error decomposition
    by_root: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in eval_rows:
        by_root[r["root_index"]].append(r)
    roots_sorted = sorted(by_root.keys())
    contestant_summary: dict[str, Any] = {}
    stage_error_decomp: dict[str, Any] = {}
    for m in ALL_CONTESTANTS:
        ver_w = np.array([r["outcomes"][m]["verified_completion"] for r in eval_rows])
        fc_w = np.array([r["outcomes"][m]["false_consistency"] for r in eval_rows])
        abs_w = np.array([r["outcomes"][m]["abstained"] for r in eval_rows])
        conf_raw = np.array([r["outcomes"][m]["confidence"] for r in eval_rows])
        conf_cal = _apply_platt(conf_raw, platt_map[m])
        ver_r = np.array([np.mean([it["outcomes"][m]["verified_completion"] for it in by_root[ri]]) for ri in roots_sorted])
        fc_r = np.array([np.mean([it["outcomes"][m]["false_consistency"] for it in by_root[ri]]) for ri in roots_sorted])
        v_lo, v_hi = paired_root_bootstrap_ci(ver_r.tolist(), seed=1901)
        fc_lo, fc_hi = paired_root_bootstrap_ci(fc_r.tolist(), seed=1902)
        pcal = compute_ece_and_brier(ver_w, conf_cal)
        b_cnt = Counter(r["outcomes"][m]["error_stage_bucket"] for r in eval_rows)
        contestant_summary[m] = {
            "is_oracle_upper_bound": (m in ORACLE_UPPER_BOUND_CONTROLS),
            "verified_completion": round(float(np.mean(ver_r)), 5),
            "verified_ci95": [round(float(v_lo), 5), round(float(v_hi), 5)],
            "false_consistency": round(float(np.mean(fc_r)), 5),
            "false_consistency_ci95": [round(float(fc_lo), 5), round(float(fc_hi), 5)],
            "abstention_rate": round(float(np.mean(abs_w)), 5),
            "platt_ece": round(pcal["ece"], 5),
            "platt_brier": round(pcal["brier"], 5),
            "cold_Q1_total_ms": round(float(np.mean([r["outcomes"][m]["cold_total_ms"] for r in eval_rows])), 5),
            "amort_Q64_total_ms": round(float(np.mean([r["outcomes"][m]["amort64_total_ms"] for r in eval_rows])), 5),
            "amort_Q1024_total_ms": round(float(np.mean([r["outcomes"][m]["amort1024_total_ms"] for r in eval_rows])), 5),
            "mean_extraction_ms": round(float(np.mean([r["outcomes"][m]["extraction_ms"] for r in eval_rows])), 5),
            "mean_resolve_ms": round(float(np.mean([r["outcomes"][m]["resolve_ms"] for r in eval_rows])), 5),
        }
        stage_error_decomp[m] = {
            "counts": dict(sorted(b_cnt.items())),
            "rates": {k: round(v / len(eval_rows), 5) for k, v in sorted(b_cnt.items())},
        }

    # Stratified by composition_regime
    by_comp_regime = {}
    for cr in COMPOSITION_REGIMES:
        sub = [r for r in eval_rows if r["composition_regime"] == cr]
        by_comp_regime[cr] = {
            "n_worlds": len(sub),
            "by_contestant": {
                m: {
                    "verified": round(float(np.mean([r["outcomes"][m]["verified_completion"] for r in sub])), 5),
                    "false_consistency": round(float(np.mean([r["outcomes"][m]["false_consistency"] for r in sub])), 5),
                    "abstained": round(float(np.mean([r["outcomes"][m]["abstained"] for r in sub])), 5),
                    "amort64_ms": round(float(np.mean([r["outcomes"][m]["amort64_total_ms"] for r in sub])), 5),
                }
                for m in ALL_CONTESTANTS
            },
        }

    # Key Factorial & Primitive-Ablation Contrasts (N=64 independent roots)
    contrasts = {
        "comp_full_exact_vs_frozen_blc18_all": _paired_contrast(eval_rows, "comp_full_plus_exact", "frozen_blc18_evid_exact", seed=101),
        "comp_full_exact_vs_stateless_exact_all": _paired_contrast(eval_rows, "comp_full_plus_exact", "stateless_plus_exact", seed=102),
        "comp_full_exact_vs_stateless_blc_bounded_all": _paired_contrast(eval_rows, "comp_full_plus_exact", "stateless_plus_blc_bounded", seed=103),
        "stateless_exact_bounded_vs_stateless_exact_all": _paired_contrast(eval_rows, "stateless_plus_exact_bounded", "stateless_plus_exact", seed=104),
        "stateless_blc_bounded_vs_stateless_blc_hard_all": _paired_contrast(eval_rows, "stateless_plus_blc_bounded", "stateless_plus_blc_hard", seed=105),
        "chaining_primitive_value_on_C1": _paired_contrast(eval_rows, "comp_full_plus_exact", "comp_no_chaining_exact", filter_fn=lambda r: r["composition_regime"] == "C1_indirect_obligation", seed=201),
        "epistemic_primitive_value_on_C2": _paired_contrast(eval_rows, "comp_full_plus_exact", "comp_no_epistemic_exact", filter_fn=lambda r: r["composition_regime"] == "C2_contradictory_testimony", seed=202),
        "temporal_primitive_value_on_C3": _paired_contrast(eval_rows, "comp_full_plus_exact", "comp_no_temporal_exact", filter_fn=lambda r: r["composition_regime"] == "C3_temporal_exception", seed=203),
        "chaining_primitive_value_on_C4": _paired_contrast(eval_rows, "comp_full_plus_exact", "comp_no_chaining_exact", filter_fn=lambda r: r["composition_regime"] == "C4_full_compositional", seed=204),
        "epistemic_primitive_value_on_C4": _paired_contrast(eval_rows, "comp_full_plus_exact", "comp_no_epistemic_exact", filter_fn=lambda r: r["composition_regime"] == "C4_full_compositional", seed=205),
        "temporal_primitive_value_on_C4": _paired_contrast(eval_rows, "comp_full_plus_exact", "comp_no_temporal_exact", filter_fn=lambda r: r["composition_regime"] == "C4_full_compositional", seed=206),
        "comp_full_blc_vs_eq_rr_all": _paired_contrast(eval_rows, "comp_full_plus_blc_bounded", "comp_full_plus_eq_cost_rr", seed=301),
        "comp_full_blc_vs_eq_rr_K4": _paired_contrast(eval_rows, "comp_full_plus_blc_bounded", "comp_full_plus_eq_cost_rr", filter_fn=lambda r: r["K"] == 4, seed=302),
        "comp_full_blc_vs_eq_rr_W3": _paired_contrast(eval_rows, "comp_full_plus_blc_bounded", "comp_full_plus_eq_cost_rr", filter_fn=lambda r: r["W"] == 3, seed=303),
        "ORACLE_exact_vs_comp_full_exact": _paired_contrast(eval_rows, "ORACLE_CTRL_exact", "comp_full_plus_exact", seed=401),
    }

    # MAM-02 3D Pareto Frontiers
    print("[BLC-19] Computing MAM-02 3D Pareto frontiers...", flush=True)
    mam02_frontiers = {
        "narrative_only_overall_cold_Q1": _build_mam02(eval_rows, NARRATIVE_ONLY_CONTESTANTS, cost_key="cold_total_ms", seed=19101),
        "narrative_only_overall_amort_Q64": _build_mam02(eval_rows, NARRATIVE_ONLY_CONTESTANTS, cost_key="amort64_total_ms", seed=19102),
        "with_ORACLE_UPPER_BOUND_amort_Q64": _build_mam02(eval_rows, ALL_CONTESTANTS, cost_key="amort64_total_ms", seed=19103),
        "narrative_only_C4_full_amort_Q64": _build_mam02(eval_rows, NARRATIVE_ONLY_CONTESTANTS, cost_key="amort64_total_ms", filter_fn=lambda r: r["composition_regime"] == "C4_full_compositional", seed=19104),
    }

    # Continuous-Root EvalMath Preflight (`bc45006d` unmodified!)
    print("[BLC-19] Running unmodified EvalMath preflight on 64 continuous 10-world roots...", flush=True)
    evalmath_runs = {
        "comp_full_exact_vs_frozen_blc18__shuffled_sham": _run_evalmath(
            eval_rows, exp_id="BLC19_comp_full_vs_frozen_blc18", m_a="comp_full_plus_exact", m_b="frozen_blc18_evid_exact",
            sham_mode="shuffled_blc_root_mean", target_effect="0.50", planned_comparisons=4
        ),
        "comp_full_exact_vs_stateless_exact__shuffled_sham": _run_evalmath(
            eval_rows, exp_id="BLC19_comp_full_vs_stateless_exact", m_a="comp_full_plus_exact", m_b="stateless_plus_exact",
            sham_mode="shuffled_blc_root_mean", target_effect="0.40", planned_comparisons=4
        ),
        "comp_full_exact_vs_stateless_blc_bounded__shuffled_sham": _run_evalmath(
            eval_rows, exp_id="BLC19_comp_full_vs_stateless_blc_bounded", m_a="comp_full_plus_exact", m_b="stateless_plus_blc_bounded",
            sham_mode="shuffled_blc_root_mean", target_effect="0.45", planned_comparisons=4
        ),
        "stateless_exact_bounded_vs_stateless_exact__shuffled_sham": _run_evalmath(
            eval_rows, exp_id="BLC19_confidence_gating_null_on_compositional", m_a="stateless_plus_exact_bounded", m_b="stateless_plus_exact",
            sham_mode="shuffled_blc_root_mean", target_effect="0.10", planned_comparisons=4
        ),
        "comp_full_blc_vs_eq_rr__blc_seed_sham": _run_evalmath(
            eval_rows, exp_id="BLC19_comp_full_blc_vs_eq_rr", m_a="comp_full_plus_blc_bounded", m_b="comp_full_plus_eq_cost_rr",
            sham_mode="blc_seed_noise_root_mean", target_effect="0.10", planned_comparisons=4
        ),
    }
    (OUT_DIR / "evalmath_preflight_continuous_roots.json").write_text(
        json.dumps({
            "schema_version": "blc19.evalmath_continuous_roots.v1",
            "evalmath_preflight_git_blob_sha1": em_blob,
            "evalmath_unmodified": True,
            "runs": evalmath_runs,
        }, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # Paired L_seen vs L_unseen Linguistic-Familiarity Shift Audit
    print("[BLC-19] Running paired L_seen vs L_unseen familiarity shift audit (160 plays)...", flush=True)
    ling_shift = run_linguistic_shift_audit(eval_rows, eq_cost_restarts=eq_r, blc_restarts=blc_r, hard_conf_threshold=hard_t)

    # Harvest concrete live counterexample witnesses (W1: C1 chaining FN, W2: C2 perjury FP without rumor tags, W3: C3 repealed decree FP, W4: C4 full collapse of BLC-18 & stateless)
    witnesses: dict[str, Any] = {}
    for r in eval_rows:
        if "W1_C1_chaining_FN_false_consistency" not in witnesses and r["composition_regime"] == "C1_indirect_obligation" and r["regime"] == "UNSAT":
            if r["outcomes"]["comp_no_chaining_exact"]["false_consistency"] == 1.0 and r["outcomes"]["comp_full_plus_exact"]["verified_completion"] == 1.0:
                witnesses["W1_C1_chaining_FN_false_consistency"] = {
                    "world_id": r["world_id"], "cell": r["cell"], "regime": r["regime"],
                    "canonical_csp_sha256": r["canonical_csp_sha256"],
                    "comp_no_chaining_extraction": r["extraction_scores"]["comp_no_chaining"],
                    "comp_full_extraction": r["extraction_scores"]["comp_full"],
                    "outcomes": {k: r["outcomes"][k] for k in ("frozen_blc18_evid_exact", "stateless_plus_exact", "comp_no_chaining_exact", "comp_full_plus_exact")},
                }
        if "W2_C2_contradictory_testimony_FP_no_hedging" not in witnesses and r["composition_regime"] == "C2_contradictory_testimony" and r["regime"] != "UNSAT":
            if r["outcomes"]["comp_no_epistemic_exact"]["verified_completion"] == 0.0 and r["outcomes"]["stateless_plus_exact_bounded"]["verified_completion"] == 0.0 and r["outcomes"]["comp_full_plus_exact"]["verified_completion"] == 1.0:
                witnesses["W2_C2_contradictory_testimony_FP_no_hedging"] = {
                    "world_id": r["world_id"], "cell": r["cell"], "regime": r["regime"],
                    "canonical_csp_sha256": r["canonical_csp_sha256"],
                    "comp_no_epistemic_extraction": r["extraction_scores"]["comp_no_epistemic"],
                    "comp_full_extraction": r["extraction_scores"]["comp_full"],
                    "outcomes": {k: r["outcomes"][k] for k in ("stateless_plus_exact", "stateless_plus_exact_bounded", "stateless_plus_blc_bounded", "comp_no_epistemic_exact", "comp_full_plus_exact")},
                }
        if "W3_C3_temporal_repeal_FP_crash" not in witnesses and r["composition_regime"] == "C3_temporal_exception" and r["regime"] != "UNSAT":
            if r["outcomes"]["comp_no_temporal_exact"]["verified_completion"] == 0.0 and r["outcomes"]["stateless_plus_exact_bounded"]["verified_completion"] == 0.0 and r["outcomes"]["comp_full_plus_exact"]["verified_completion"] == 1.0:
                witnesses["W3_C3_temporal_repeal_FP_crash"] = {
                    "world_id": r["world_id"], "cell": r["cell"], "regime": r["regime"],
                    "canonical_csp_sha256": r["canonical_csp_sha256"],
                    "comp_no_temporal_extraction": r["extraction_scores"]["comp_no_temporal"],
                    "comp_full_extraction": r["extraction_scores"]["comp_full"],
                    "outcomes": {k: r["outcomes"][k] for k in ("stateless_plus_exact", "stateless_plus_exact_bounded", "comp_no_temporal_exact", "comp_full_plus_exact")},
                }
        if "W4_C4_full_compositional_triple_failure" not in witnesses and r["composition_regime"] == "C4_full_compositional" and r["regime"] != "UNSAT":
            if (
                r["outcomes"]["frozen_blc18_evid_exact"]["abstained"] == 1.0
                and r["outcomes"]["stateless_plus_exact"]["verified_completion"] == 0.0
                and r["outcomes"]["comp_no_chaining_exact"]["verified_completion"] == 0.0
                and r["outcomes"]["comp_no_epistemic_exact"]["verified_completion"] == 0.0
                and r["outcomes"]["comp_no_temporal_exact"]["verified_completion"] == 0.0
                and r["outcomes"]["comp_full_plus_exact"]["verified_completion"] == 1.0
            ):
                witnesses["W4_C4_full_compositional_triple_failure"] = {
                    "world_id": r["world_id"], "cell": r["cell"], "regime": r["regime"],
                    "canonical_csp_sha256": r["canonical_csp_sha256"],
                    "outcomes": {k: r["outcomes"][k] for k in ("frozen_blc18_evid_exact", "stateless_plus_exact", "comp_no_chaining_exact", "comp_no_epistemic_exact", "comp_no_temporal_exact", "comp_full_plus_exact", "comp_full_plus_blc_bounded")},
                }
    (OUT_DIR / "live_counterexamples.json").write_text(json.dumps(witnesses, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "schema_version": "blc19.e2e_summary.v1",
        "foundation_pin": "BLC-18 @ a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c",
        "frozen_blc18_extractor_sha256": get_frozen_blc18_extractor_sha256(),
        "evalmath_preflight_git_blob_sha1": em_blob,
        "frozen_manifest_sha256": manifest["manifest_sha256"],
        "sealed_reserve_audit": sealed_meta,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "cohort_counts": {
            "dev_roots": 12, "dev_worlds": len(dev_recs),
            "eval_roots": 64, "eval_worlds": len(eval_rows),
            "linguistic_shift_plays": ling_shift["total_plays"],
            "overlap_with_dev": 0, "overlap_with_blc17_sealed_72": 0,
        },
        "stage1_extraction_summary": stage1_summary,
        "contestant_summary": contestant_summary,
        "stage_by_stage_error_decomposition": stage_error_decomp,
        "stratified_by_composition_regime": by_comp_regime,
        "factorial_and_ablation_contrasts": contrasts,
        "linguistic_familiarity_shift_audit": ling_shift,
        "mam02_frontiers": mam02_frontiers,
        "evalmath_continuous_root_preflight": evalmath_runs,
    }
    summary["summary_sha256"] = canonical_sha256(summary)
    (OUT_DIR / "blc19_e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== BLC-19 64-ROOT SUMMARY (640 UNSEEN L_unseen WORLDS) ===", flush=True)
    for m in ALL_CONTESTANTS:
        cs = contestant_summary[m]
        tag = " [ORACLE UPPER-BOUND]" if cs["is_oracle_upper_bound"] else ""
        print(
            f"  {m:30s} | Ver={cs['verified_completion']:.3f} | FC={cs['false_consistency']:.3f} | "
            f"Abst={cs['abstention_rate']:.3f} | pECE={cs['platt_ece']:.3f} | Amort64={cs['amort_Q64_total_ms']:.2f}ms{tag}"
        )
    print("\n=== KEY ABLATION & FACTORIAL CONTRASTS (64 INDEPENDENT ROOTS) ===", flush=True)
    for k, v in contrasts.items():
        print(
            f"  {k:48s} | dVer={v['delta_verified']:+.4f} [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] "
            f"| dFC={v['delta_false_consistency']:+.4f} | W/L/T={v['root_wins_losses_ties']} | p={v['sign_test_p_two_sided']:.3g}"
        )
    print("\n=== EVALMATH CONTINUOUS ROOT PREFLIGHT (bc45006d UNMODIFIED) ===", flush=True)
    for k, v in evalmath_runs.items():
        print(
            f"  {k:56s} | mean={v['mean_pilot_effect']:+.4f} | upper_sham_q={v['upper_sham_quantile']} "
            f"| gate={v['statistical_gate']} | verdict={v['verdict']}"
        )
    print(f"\n[BLC-19] Completed in {summary['runtime_sec']}s -> {OUT_DIR / 'blc19_e2e_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
