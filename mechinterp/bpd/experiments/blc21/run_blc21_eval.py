#!/usr/bin/env python3
"""BLC-21 64-Root Quad-Play Evaluation (`512` Quads = `2,048` Unseen Plays):
Evidence-Checked Directed Paired Flips, Meaning-Preserving Rewrite Invariance,
Quantitative Authorship-Independence Audit & `CB22-BLC` / `EvalMath` Handoff v2.

Governance & Safeguards:
  1. BLC-17's 72-world reserve stays strictly unopened (`evaluated: false`, `0` overlaps).
  2. DEV calibration (`12` roots x `3` N1-N3 quads = `36` quads = `144` plays) locks `eq_cost_restarts`
     on Stage 2 `resolve_ms` and freezes `frozen_conditions_manifest.json` BEFORE running EVAL.
  3. Preregistered EVAL: `N = 64` independent roots x `8` quads/root (`2x N1`, `2x N2`, `2x N3`, `2x N4`)
     = `512` quads = `2,048` fresh unseen plays (`1,536` structured N1-N3 + `512` N4 Author A vs Author B).
  4. Quantitatively audits authorship independence across all `64` roots (`384` N1-N3 pairs vs `128` N4_A vs `128` N4_B).
  5. Evaluates 3D + Invariance Anti-Goodhart MAM-02 frontiers and unmodified `evalmath_preflight.py` (`bc45006d...`),
     exporting `cb22_evalmath_handoff_v2.json` (`schema_version = stagecraft.cb22_evalmath_handoff.v2`).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import STYLES, audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import DEP_DISTANCES
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    grade_end_to_end_stage3,
    resolve_blc_bounded_on_extracted,
    resolve_blc_hard_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
    resolve_exact_on_extracted,
    resolve_shuffled_blc_on_extracted,
)
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    NESTED_REGIMES,
    generate_counterfactual_twin_pair,
)
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import (
    evaluate_goodhart_feasibility_gate,
    extract_frozen_blc18_evidence,
    extract_frozen_blc19_comp_full,
    extract_goodhart_overconstrain,
    extract_oracle_upper_bound,
    get_frozen_blc19_extractor_sha256,
    score_extraction_with_negatives,
)
from mechinterp.bpd.experiments.blc21 import evalmath_preflight
from mechinterp.bpd.experiments.blc21.eval_stats import exact_two_sided_sign_p, paired_root_bootstrap_ci
from mechinterp.bpd.experiments.blc21.mam02_frontier import analyze_mam02_frontier
from mechinterp.bpd.experiments.blc21.stagecraft_quad_extractors import (
    extract_nested_evidence_ref,
    extract_ungrounded_no_void_evidence,
    extract_unstable_rewrite_sensitive,
    verify_dual_side_pivot_evidence,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import (
    audit_authorship_independence,
    render_quad_play,
)

BLC21_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC21_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_DIR = BLC21_DIR / "receipts" / "e2e_eval"

LATTICE_CELLS = [
    ("C1_G4_T4_K3_W2", 4, 4, 3, 2),
    ("C2_G6_T4_K3_W2", 6, 4, 3, 2),
    ("C3_G8_T4_K3_W2", 8, 4, 3, 2),
    ("C4_G8_T4_K3_W3", 8, 4, 3, 3),
    ("C5_G10_T5_K4_W2", 10, 5, 4, 2),
    ("C6_G10_T5_K4_W3", 10, 5, 4, 3),
]

NARRATIVE_CONTESTANTS = [
    "frozen_blc18_evid_exact",
    "frozen_blc19_comp_full_exact",
    "goodhart_overconstrain_exact",
    "ungrounded_no_void_evid_exact",
    "unstable_rewrite_sens_exact",
    "nested_evid_ref_plus_exact",
    "nested_evid_ref_plus_eq_cost_rr",
    "nested_evid_ref_plus_blc_bounded",
]
ORACLE_CONTROLS = ["ORACLE_CTRL_exact", "ORACLE_CTRL_blc"]
ALL_CONTESTANTS = NARRATIVE_CONTESTANTS + ORACLE_CONTROLS


def generate_quad_roots(
    *, n_roots: int, seed_base: int, prefix: str, seen_hashes: set[str], dev_compact: bool = False
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for r_idx in range(n_roots):
        root_id = f"{prefix}_R{r_idx:02d}"
        cell_name, G, T, K, W = LATTICE_CELLS[r_idx % len(LATTICE_CELLS)]
        style = STYLES[r_idx % len(STYLES)]
        dep_dist = DEP_DISTANCES[r_idx % len(DEP_DISTANCES)]
        slots = list(NESTED_REGIMES[:3]) if dev_compact else [nr for nr in NESTED_REGIMES for _ in range(2)]
        for s_i, nr in enumerate(slots):
            t_seed = seed_base + r_idx * 10009 + s_i * 331
            tid = f"{root_id}_{nr[:2]}_{s_i}"
            twin = generate_counterfactual_twin_pair(
                G, T, K, W, dep_distance=dep_dist, seed=t_seed, twin_id=tid,
                style_bank=style, seen_canonical_hashes=seen_hashes,
            )
            quad = render_quad_play(twin, nested_regime=nr, style=style, seed=t_seed + 67)
            for vk in ("orig", "rewrite"):
                assert audit_narrative_zero_leakage(quad[vk]["sat_text"]) == []
                assert audit_narrative_zero_leakage(quad[vk]["unsat_text"]) == []
            records.append({
                "root_id": root_id, "root_index": r_idx, "twin_id": tid,
                "cell": cell_name, "G": G, "T": T, "K": K, "W": W,
                "style": style, "dep_distance": dep_dist, "nested_regime": nr,
                "seed": t_seed, "twin": twin, "quad": quad,
            })
    return records


def evaluate_quad_record(
    rec: dict[str, Any], *, eq_cost_restarts: int, blc_restarts: int, include_shams: bool = True
) -> dict[str, Any]:
    """Evaluate all 10 contestants across all 4 plays of a Quad, reusing Stage 1 extractions cleanly."""
    twin = rec["twin"]
    quad = rec["quad"]
    seed = int(rec["seed"])

    def _run_side(
        txt: str, w: dict[str, Any], cert: dict[str, Any], negs: list[dict[str, Any]],
        *, expect_active: bool, anchors: list[str], s_off: int,
    ) -> dict[str, Any]:
        ext_map = {
            "f18": extract_frozen_blc18_evidence(txt),
            "f19": extract_frozen_blc19_comp_full(txt),
            "gh": extract_goodhart_overconstrain(txt),
            "ung": extract_ungrounded_no_void_evidence(txt),
            "uns": extract_unstable_rewrite_sensitive(txt),
            "nr": extract_nested_evidence_ref(txt),
            "ora": extract_oracle_upper_bound(w),
        }
        sc_map = {
            k: score_extraction_with_negatives(e, w, negs, None if k == "ora" else txt)
            for k, e in ext_map.items()
        }
        ev_map = {
            k: verify_dual_side_pivot_evidence(e, twin["pivot_rule"], expect_active=expect_active, required_anchors=anchors, rendered_text=txt)
            for k, e in ext_map.items()
        }

        def _gr(ek: str, s2_o: dict[str, Any]) -> dict[str, Any]:
            e = ext_map[ek]
            sc = sc_map[ek]
            ev = ev_map[ek]
            ext_ms = float(e.get("extraction_ms", 0.0))
            g = grade_end_to_end_stage3(w, cert, sc, s2_o, extraction_ms=ext_ms, amort_q=64)
            comp = float(s2_o.get("compile_ms", 0.0))
            res_ms = float(s2_o.get("resolve_ms", 0.0))
            g["amort1024_total_ms"] = round(ext_ms + max(0.0, res_ms - comp) + comp / 1024.0, 5)
            g["assignment"] = list(s2_o["assignment"]) if s2_o.get("assignment") is not None else None
            g["s1"] = sc["anti_goodhart_stage1"]
            g["chain_valid"] = sc["multi_span_chain_validity_rate"]
            g["ev_ok"] = 1.0 if ev["evidence_verified"] else 0.0
            return g

        out = {
            "frozen_blc18_evid_exact": _gr("f18", resolve_exact_on_extracted(ext_map["f18"])),
            "frozen_blc19_comp_full_exact": _gr("f19", resolve_exact_on_extracted(ext_map["f19"])),
            "goodhart_overconstrain_exact": _gr("gh", resolve_exact_on_extracted(ext_map["gh"])),
            "ungrounded_no_void_evid_exact": _gr("ung", resolve_exact_on_extracted(ext_map["ung"])),
            "unstable_rewrite_sens_exact": _gr("uns", resolve_exact_on_extracted(ext_map["uns"])),
            "nested_evid_ref_plus_exact": _gr("nr", resolve_exact_on_extracted(ext_map["nr"])),
            "nested_evid_ref_plus_eq_cost_rr": _gr("nr", resolve_eq_cost_refinement_on_extracted(ext_map["nr"], restarts=eq_cost_restarts, seed=seed + s_off)),
            "nested_evid_ref_plus_blc_bounded": _gr("nr", resolve_blc_bounded_on_extracted(ext_map["nr"], blc_restarts=blc_restarts, seed=seed + s_off)),
            "ORACLE_CTRL_exact": _gr("ora", resolve_exact_on_extracted(ext_map["ora"])),
            "ORACLE_CTRL_blc": _gr("ora", resolve_blc_hard_on_extracted(ext_map["ora"], blc_restarts=blc_restarts, seed=seed + s_off)),
        }
        shams = {}
        if include_shams:
            ga = _gr("nr", resolve_shuffled_blc_on_extracted(ext_map["nr"], blc_restarts=blc_restarts, seed=seed + s_off + 101))
            gb = _gr("nr", resolve_shuffled_blc_on_extracted(ext_map["nr"], blc_restarts=blc_restarts, seed=seed + s_off + 202))
            gb2 = _gr("nr", resolve_blc_bounded_on_extracted(ext_map["nr"], blc_restarts=blc_restarts, seed=seed + s_off + 303))
            shams = {"shuf_a": ga, "shuf_b": gb, "blc1": out["nested_evid_ref_plus_blc_bounded"], "blc2": gb2}
        return {"outcomes": out, "shams": shams}

    def _eval_variant(vdict: dict[str, Any], s_base: int) -> dict[str, Any]:
        rs = _run_side(
            vdict["sat_text"], twin["w_sat"], twin["cert_sat"], vdict["sat_negative_constraints"],
            expect_active=False, anchors=vdict["sat_void_anchors"], s_off=s_base,
        )
        ru = _run_side(
            vdict["unsat_text"], twin["w_unsat"], twin["cert_unsat"], vdict["unsat_negative_constraints"],
            expect_active=True, anchors=vdict["unsat_active_anchors"], s_off=s_base + 1,
        )
        return {"sat": rs, "unsat": ru}

    v_orig = _eval_variant(quad["orig"], 1)
    v_rew = _eval_variant(quad["rewrite"], 17)

    def _pair_evid_flip(os_: dict[str, Any], ou_: dict[str, Any]) -> tuple[float, float]:
        nf = 1.0 if (os_["verified_completion"] > 0.5 and ou_["verified_completion"] > 0.5) else 0.0
        ef = 1.0 if (nf > 0.5 and os_["ev_ok"] > 0.5 and ou_["ev_ok"] > 0.5) else 0.0
        return nf, ef

    def _inv_pair(os_o: dict[str, Any], ou_o: dict[str, Any], os_r: dict[str, Any], ou_r: dict[str, Any]) -> float:
        s_inv = (
            os_o["predicted_status"] == os_r["predicted_status"]
            and os_o["verified_completion"] == os_r["verified_completion"]
            and os_o["assignment"] == os_r["assignment"]
        )
        u_inv = (
            ou_o["predicted_status"] == ou_r["predicted_status"]
            and ou_o["verified_completion"] == ou_r["verified_completion"]
        )
        return 1.0 if (s_inv and u_inv) else 0.0

    quad_res: dict[str, Any] = {}
    for m in ALL_CONTESTANTS:
        os_o, ou_o = v_orig["sat"]["outcomes"][m], v_orig["unsat"]["outcomes"][m]
        os_r, ou_r = v_rew["sat"]["outcomes"][m], v_rew["unsat"]["outcomes"][m]
        nf_o, ef_o = _pair_evid_flip(os_o, ou_o)
        nf_r, ef_r = _pair_evid_flip(os_r, ou_r)
        inv = _inv_pair(os_o, ou_o, os_r, ou_r)
        joint = 1.0 if (ef_o > 0.5 and ef_r > 0.5 and inv > 0.5) else 0.0
        all4 = (os_o, ou_o, os_r, ou_r)
        quad_res[m] = {
            "sat_verified": 0.5 * (os_o["verified_completion"] + os_r["verified_completion"]),
            "unsat_verified": 0.5 * (ou_o["verified_completion"] + ou_r["verified_completion"]),
            "naive_paired_flip_orig": nf_o,
            "naive_paired_flip_mean": 0.5 * (nf_o + nf_r),
            "evid_flip_orig": ef_o,
            "evid_flip_rew": ef_r,
            "evid_flip_mean": 0.5 * (ef_o + ef_r),
            "sat_void_evid_ok": 0.5 * (os_o["ev_ok"] + os_r["ev_ok"]),
            "unsat_active_evid_ok": 0.5 * (ou_o["ev_ok"] + ou_r["ev_ok"]),
            "rewrite_invariance": inv,
            "joint_evid_flip_and_invariance": joint,
            "pos_recall": float(np.mean([x["s1"]["pos_recall"] for x in all4])),
            "neg_specificity": float(np.mean([x["s1"]["neg_specificity"] for x in all4])),
            "balanced_extraction_fidelity": float(np.mean([x["s1"]["balanced_extraction_fidelity"] for x in all4])),
            "chain_valid": float(np.mean([x["chain_valid"] for x in all4])),
            "false_consistency": float(np.mean([x["false_consistency"] for x in all4])),
            "abstained": float(np.mean([x["abstained"] for x in all4])),
            "cold_total_ms": float(np.mean([x["cold_total_ms"] for x in all4])),
            "amort64_total_ms": float(np.mean([x["amort64_total_ms"] for x in all4])),
            "amort1024_total_ms": float(np.mean([x["amort1024_total_ms"] for x in all4])),
        }

    sh_quad = {}
    if include_shams:
        for sk in ("shuf_a", "shuf_b", "blc1", "blc2"):
            os_o, ou_o = v_orig["sat"]["shams"][sk], v_orig["unsat"]["shams"][sk]
            os_r, ou_r = v_rew["sat"]["shams"][sk], v_rew["unsat"]["shams"][sk]
            _, ef_o = _pair_evid_flip(os_o, ou_o)
            _, ef_r = _pair_evid_flip(os_r, ou_r)
            inv = _inv_pair(os_o, ou_o, os_r, ou_r)
            sh_quad[f"{sk}_joint"] = 1.0 if (ef_o > 0.5 and ef_r > 0.5 and inv > 0.5) else 0.0
    return {"quad": quad_res, "shams": sh_quad}


def calibrate_on_dev(dev_recs: list[dict[str, Any]], blc_restarts: int) -> dict[str, Any]:
    dev_ext = []
    for r in dev_recs:
        for vk in ("orig", "rewrite"):
            dev_ext.append((r["seed"], extract_nested_evidence_ref(r["quad"][vk]["sat_text"])))
            dev_ext.append((r["seed"] + 1, extract_nested_evidence_ref(r["quad"][vk]["unsat_text"])))
    blc_ms = [float(resolve_blc_bounded_on_extracted(ext, blc_restarts=blc_restarts, seed=sd)["resolve_ms"]) for sd, ext in dev_ext]
    target = float(np.mean(blc_ms))
    chosen = 24
    sweep = []
    for cr in (8, 12, 16, 20, 24, 28, 32, 40):
        ms = [float(resolve_eq_cost_refinement_on_extracted(ext, restarts=cr, seed=sd)["resolve_ms"]) for sd, ext in dev_ext]
        mr = float(np.mean(ms))
        sweep.append({"restarts": cr, "rr_resolve_ms": round(mr, 5)})
        if mr >= target:
            chosen = cr
            break
    return {
        "dev_roots": len({r["root_id"] for r in dev_recs}),
        "dev_quads": len(dev_recs),
        "dev_plays": len(dev_recs) * 4,
        "target_blc_resolve_ms": round(target, 5),
        "chosen_eq_cost_restarts": chosen,
        "blc_restarts": blc_restarts,
        "restart_sweep": sweep,
    }


def _paired_contrast(
    rows: list[dict[str, Any]], m_a: str, m_b: str, *, metric: str = "joint_evid_flip_and_invariance", filter_fn=None, seed: int = 2100
) -> dict[str, Any]:
    by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if filter_fn is None or filter_fn(r):
            by_r[r["root_index"]].append(r)
    roots = sorted(by_r.keys())
    ya = np.array([np.mean([it["quad"][m_a][metric] for it in by_r[ri]]) for ri in roots])
    yb = np.array([np.mean([it["quad"][m_b][metric] for it in by_r[ri]]) for ri in roots])
    diffs = (ya - yb).tolist()
    lo, hi = paired_root_bootstrap_ci(diffs, seed=seed)
    w, t, l, ps = exact_two_sided_sign_p(diffs)
    return {
        "contrast": f"{m_a} - {m_b}", "metric": metric, "n_roots": len(roots),
        "mean_a": round(float(np.mean(ya)), 5), "mean_b": round(float(np.mean(yb)), 5),
        "delta": round(float(np.mean(diffs)), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "root_wins_losses_ties": [w, l, t], "sign_test_p": round(float(ps), 8),
    }


def _build_3d_invariance_mam02(
    rows: list[dict[str, Any]], contestants: list[str], *, gate_map: dict[str, dict[str, Any]], cost_key: str, seed: int = 21100
) -> dict[str, Any]:
    """3D + Invariance Anti-Goodhart MAM-02 Frontier: (Balanced Extraction Fidelity, Joint Evid-Flip-AND-Invariance, -Cost)."""
    by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_r[r["root_index"]].append(r)
    roots = sorted(by_r.keys())
    cands = {}
    for m in contestants:
        mat = np.zeros((len(roots), 3), dtype=np.float64)
        for i, ri in enumerate(roots):
            items = by_r[ri]
            mat[i] = [
                float(np.mean([it["quad"][m]["balanced_extraction_fidelity"] for it in items])),
                float(np.mean([it["quad"][m]["joint_evid_flip_and_invariance"] for it in items])),
                -float(np.mean([it["quad"][m][cost_key] for it in items])),
            ]
        cands[m] = {"per_root_F": mat, "feasible": bool(gate_map[m]["feasible_anti_goodhart"]), "meta": gate_map[m]}
    nbrs = {m: [o for o in contestants if o != m] for m in contestants}
    res = analyze_mam02_frontier(
        cands, nbrs,
        coord_names=("balanced_extraction_fidelity", "joint_evid_flip_and_invariance", "neg_complete_cost_ms"),
        alpha=0.05, seed=seed,
    )
    return {
        "n_independent_roots": len(roots),
        "cost_metric": cost_key,
        "feasible_contestants": [m for m in contestants if gate_map[m]["feasible_anti_goodhart"]],
        "disqualified_goodhart_or_collapsed": [m for m in contestants if not gate_map[m]["feasible_anti_goodhart"]],
        "point_global_frontier": res["point_global_frontier"],
        "certified_global_frontier": res["certified_global_frontier"],
        "candidates": res["candidates"],
    }


def _run_evalmath(
    rows: list[dict[str, Any]], *, exp_id: str, m_a: str, m_b: str, sham_mode: str, target_effect: str
) -> dict[str, Any]:
    by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_r[r["root_index"]].append(r)
    roots = sorted(by_r.keys())
    m_per = len(by_r[roots[0]])
    pilot = []
    for ri in roots:
        items = by_r[ri]
        n = len(items)
        ua = sum(int(round(it["quad"][m_a]["joint_evid_flip_and_invariance"])) for it in items)
        ub = sum(int(round(it["quad"][m_b]["joint_evid_flip_and_invariance"])) for it in items)
        pe = Fraction(ua - ub, n)
        if sham_mode == "shuffled_blc_joint":
            sa = sum(int(round(it["shams"]["shuf_a_joint"])) for it in items)
            sb = sum(int(round(it["shams"]["shuf_b_joint"])) for it in items)
        else:
            sa = sum(int(round(it["shams"]["blc1_joint"])) for it in items)
            sb = sum(int(round(it["shams"]["blc2_joint"])) for it in items)
        sh = Fraction(sa - sb, n)
        pilot.append({"unit_id": f"R{ri:02d}", "paired_effect": f"{pe.numerator}/{pe.denominator}", "sham_effects": [f"{sh.numerator}/{sh.denominator}"]})
    res_f = Fraction(1, m_per)
    spec = {
        "schema_version": 1, "experiment_id": exp_id,
        "independent_unit": f"independent_{m_per}_quad_season_root",
        "alpha": "0.05", "scientific_min_effect": "0.05", "target_effect": target_effect,
        "measurement_resolution": f"{res_f.numerator}/{res_f.denominator}",
        "sham_quantile": "0.95", "sham_confidence": "0.95",
        "planned_comparisons": 4, "confirm_units_planned": 72,
        "pilot_from_development_only": True, "heldout_sealed": True, "units_independent": True,
        "pilot": pilot,
    }
    res = evalmath_preflight.preflight(spec)
    return {
        "experiment_id": exp_id, "contrast": f"{m_a} - {m_b}", "sham_mode": sham_mode,
        "n_independent_roots": len(roots), "quads_per_root": m_per,
        "decision": res["decision"], "verdict": res["verdict"],
        "statistical_gate": res["statistical_gate"], "confirmation_authorized": res["confirmation_authorized"],
        "mean_pilot_effect": round(float(res["mean_pilot_effect"]), 5),
        "upper_sham_quantile": round(float(res["upper_sham_quantile"]), 5) if res["upper_sham_quantile"] is not None else None,
        "mechanistic_variation_floor": round(float(res["mechanistic_variation_floor"]), 5),
        "target_effect": round(float(res["target_effect"]), 5),
        "approx_worlds_for_80pct_power": res["approx_worlds_for_80pct_power"],
        "reasons": res["reasons"],
        "discrete_sham_ceiling_resolved": bool(res["upper_sham_quantile"] is not None and float(res["upper_sham_quantile"]) < 1.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    em_bytes = (BLC21_DIR / "evalmath_preflight.py").read_bytes()
    em_blob = hashlib.sha1(f"blob {len(em_bytes)}\0".encode("ascii") + em_bytes).hexdigest()
    assert em_blob == "bc45006d675378ab963aae42dd3270939e25e150"

    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False and len(sealed["records"]) == 72
    sealed_hashes = {r["canonical_csp_sha256"] for r in sealed["records"]}
    seen = set(sealed_hashes)

    print("[BLC-21] Generating DEV split (12 roots x 3 N1-N3 quads = 36 quads / 144 plays)...", flush=True)
    dev_recs = generate_quad_roots(n_roots=12, seed_base=21100000, prefix="DEV21", seen_hashes=seen, dev_compact=True)
    dev_hashes = {r["twin"]["w_sat"]["canonical_csp_sha256"] for r in dev_recs} | {r["twin"]["w_unsat"]["canonical_csp_sha256"] for r in dev_recs}
    assert dev_hashes.isdisjoint(sealed_hashes)

    cal = calibrate_on_dev(dev_recs, blc_restarts=4)
    eq_r, blc_r = int(cal["chosen_eq_cost_restarts"]), int(cal["blc_restarts"])
    print(f"[BLC-21] Locked eq_cost_restarts={eq_r} (BLC dev resolve_ms={cal['target_blc_resolve_ms']:.3f} ms)", flush=True)

    manifest = {
        "schema_version": "blc21.frozen_conditions_manifest.v1",
        "foundation_pin": "BLC-20 @ caa66b34afe8cfe64221d0776493f895c34ab63b",
        "frozen_blc19_extractor_sha256": get_frozen_blc19_extractor_sha256(),
        "evalmath_preflight_git_blob_sha1": em_blob,
        "sealed_reserve_untouched": True,
        "dev_calibration": cal,
        "eval_design": {
            "n_independent_roots": 64, "quads_per_root": 8,
            "total_quads": 512, "total_unseen_plays": 2048,
            "within_root_slots": "2x N1_repealed_protocol, 2x N2_perjured_supersession, 2x N3_corroborated_indirect, 2x N4_independent_prose (Author A vs Author B)",
            "primary_metric": "joint_evid_flip_and_invariance = evid_flip(orig) AND evid_flip(rewrite) AND rewrite_invariance",
            "anti_goodhart_gate": {"min_neg_specificity": 0.50, "min_auroc": 0.55},
        },
        "contestants": {"narrative_only": NARRATIVE_CONTESTANTS, "upper_bound_oracle_controls": ORACLE_CONTROLS},
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    (OUT_DIR / "frozen_conditions_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("[BLC-21] Generating & evaluating 64 independent roots (512 quads = 2,048 unseen plays)...", flush=True)
    eval_recs = generate_quad_roots(n_roots=64, seed_base=21262000, prefix="EVAL21", seen_hashes=seen, dev_compact=False)
    eval_hashes = {r["twin"]["w_sat"]["canonical_csp_sha256"] for r in eval_recs} | {r["twin"]["w_unsat"]["canonical_csp_sha256"] for r in eval_recs}
    assert eval_hashes.isdisjoint(sealed_hashes) and eval_hashes.isdisjoint(dev_hashes)

    # Full 64-root Quantitative Authorship-Independence Audit
    n1_n3_audit = [(r["quad"]["orig"]["sat_text"], r["quad"]["orig"]["unsat_text"], r["twin"]["w_sat"]) for r in eval_recs if r["nested_regime"] != "N4_independent_prose"]
    n4_a_audit = [(r["quad"]["orig"]["sat_text"], r["quad"]["orig"]["unsat_text"], r["twin"]["w_sat"]) for r in eval_recs if r["nested_regime"] == "N4_independent_prose"]
    n4_b_audit = [(r["quad"]["rewrite"]["sat_text"], r["quad"]["rewrite"]["unsat_text"], r["twin"]["w_sat"]) for r in eval_recs if r["nested_regime"] == "N4_independent_prose"]
    auth_audit_64 = audit_authorship_independence(n1_n3_audit, n4_a_audit, n4_b_audit)

    eval_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(eval_recs):
        ev = evaluate_quad_record(rec, eq_cost_restarts=eq_r, blc_restarts=blc_r, include_shams=True)
        eval_rows.append({
            "root_id": rec["root_id"], "root_index": rec["root_index"], "twin_id": rec["twin_id"],
            "cell": rec["cell"], "G": rec["G"], "T": rec["T"], "K": rec["K"], "W": rec["W"],
            "style": rec["style"], "dep_distance": rec["dep_distance"],
            "nested_regime": rec["nested_regime"],
            "sat_sha256": rec["twin"]["w_sat"]["canonical_csp_sha256"],
            "unsat_sha256": rec["twin"]["w_unsat"]["canonical_csp_sha256"],
            "quad": ev["quad"], "shams": ev["shams"],
        })
        if (idx + 1) % 128 == 0:
            print(f"  evaluated {idx + 1}/{len(eval_recs)} quads ({(idx + 1) * 4} plays, {time.perf_counter() - t0:.1f}s)...", flush=True)

    def _scorecard_v2(rows_sub: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows_sub:
            by_r[r["root_index"]].append(r)
        roots = sorted(by_r.keys())
        cards: dict[str, Any] = {}
        gates: dict[str, dict[str, Any]] = {}
        for m in ALL_CONTESTANTS:
            pos_r = float(np.mean([r["quad"][m]["pos_recall"] for r in rows_sub]))
            neg_s = float(np.mean([r["quad"][m]["neg_specificity"] for r in rows_sub]))
            bal_f = float(np.mean([r["quad"][m]["balanced_extraction_fidelity"] for r in rows_sub]))
            ch_v = float(np.mean([r["quad"][m]["chain_valid"] for r in rows_sub]))
            sat_v = float(np.mean([r["quad"][m]["sat_verified"] for r in rows_sub]))
            uns_v = float(np.mean([r["quad"][m]["unsat_verified"] for r in rows_sub]))
            j_r = np.array([np.mean([it["quad"][m]["joint_evid_flip_and_invariance"] for it in by_r[ri]]) for ri in roots])
            j_lo, j_hi = paired_root_bootstrap_ci(j_r.tolist(), seed=2151)
            gate = evaluate_goodhart_feasibility_gate(mean_neg_specificity=neg_s, mean_pos_recall=pos_r)
            gates[m] = gate
            cards[m] = {
                "is_oracle_upper_bound": (m in ORACLE_CONTROLS),
                "is_generated_grammar_reference_ceiling": (m.startswith("nested_evid_ref")),
                "dim1_semantic_extraction_and_dual_evidence": {
                    "pos_recall": round(pos_r, 5),
                    "neg_specificity": round(neg_s, 5),
                    "balanced_extraction_fidelity": round(bal_f, 5),
                    "multi_span_provenance_validity": round(ch_v, 5),
                    "sat_void_evidence_rate": round(float(np.mean([r["quad"][m]["sat_void_evid_ok"] for r in rows_sub])), 5),
                    "unsat_active_evidence_rate": round(float(np.mean([r["quad"][m]["unsat_active_evid_ok"] for r in rows_sub])), 5),
                    "goodhart_gate": gate,
                },
                "dim2_directed_flip_and_rewrite_invariance": {
                    "sat_verified": round(sat_v, 5),
                    "unsat_verified": round(uns_v, 5),
                    "naive_paired_flip_orig": round(float(np.mean([r["quad"][m]["naive_paired_flip_orig"] for r in rows_sub])), 5),
                    "evidence_checked_directed_flip_orig": round(float(np.mean([r["quad"][m]["evid_flip_orig"] for r in rows_sub])), 5),
                    "evidence_checked_directed_flip_rew": round(float(np.mean([r["quad"][m]["evid_flip_rew"] for r in rows_sub])), 5),
                    "rewrite_invariance": round(float(np.mean([r["quad"][m]["rewrite_invariance"] for r in rows_sub])), 5),
                    "joint_evid_flip_and_invariance": round(float(np.mean(j_r)), 5),
                    "joint_ci95": [round(float(j_lo), 5), round(float(j_hi), 5)],
                    "false_consistency": round(float(np.mean([r["quad"][m]["false_consistency"] for r in rows_sub])), 5),
                    "abstention_rate": round(float(np.mean([r["quad"][m]["abstained"] for r in rows_sub])), 5),
                },
                "dim3_end_to_end_cost": {
                    "cold_Q1_total_ms": round(float(np.mean([r["quad"][m]["cold_total_ms"] for r in rows_sub])), 5),
                    "amort_Q64_total_ms": round(float(np.mean([r["quad"][m]["amort64_total_ms"] for r in rows_sub])), 5),
                    "amort_Q1024_total_ms": round(float(np.mean([r["quad"][m]["amort1024_total_ms"] for r in rows_sub])), 5),
                },
            }
        return cards, gates

    n1_n3_rows = [r for r in eval_rows if r["nested_regime"] != "N4_independent_prose"]
    n4_rows = [r for r in eval_rows if r["nested_regime"] == "N4_independent_prose"]
    cards_all, gates_all = _scorecard_v2(eval_rows)
    cards_n1_n3, gates_n1_n3 = _scorecard_v2(n1_n3_rows)
    cards_n4, gates_n4 = _scorecard_v2(n4_rows)

    auth_audit_64["n_audited_pairs"] = {"N1_N3": len(n1_n3_audit), "N4_author_A": len(n4_a_audit), "N4_author_B": len(n4_b_audit)}
    auth_audit_64["cross_author_parser_transfer_joint_on_N4"] = {
        m: cards_n4[m]["dim2_directed_flip_and_rewrite_invariance"]["joint_evid_flip_and_invariance"]
        for m in NARRATIVE_CONTESTANTS
    }
    auth_audit_64["cross_author_parser_abstention_on_N4"] = {
        m: cards_n4[m]["dim2_directed_flip_and_rewrite_invariance"]["abstention_rate"]
        for m in NARRATIVE_CONTESTANTS
    }

    by_nested_regime = {}
    for nr in NESTED_REGIMES:
        sub = [r for r in eval_rows if r["nested_regime"] == nr]
        c_sub, _ = _scorecard_v2(sub)
        by_nested_regime[nr] = {
            "n_quads": len(sub), "n_plays": len(sub) * 4,
            "by_contestant": {
                m: {
                    "naive_orig": c_sub[m]["dim2_directed_flip_and_rewrite_invariance"]["naive_paired_flip_orig"],
                    "evid_orig": c_sub[m]["dim2_directed_flip_and_rewrite_invariance"]["evidence_checked_directed_flip_orig"],
                    "evid_rew": c_sub[m]["dim2_directed_flip_and_rewrite_invariance"]["evidence_checked_directed_flip_rew"],
                    "rew_inv": c_sub[m]["dim2_directed_flip_and_rewrite_invariance"]["rewrite_invariance"],
                    "joint": c_sub[m]["dim2_directed_flip_and_rewrite_invariance"]["joint_evid_flip_and_invariance"],
                    "abst": c_sub[m]["dim2_directed_flip_and_rewrite_invariance"]["abstention_rate"],
                }
                for m in ALL_CONTESTANTS
            },
        }

    contrasts = {
        "nested_ref_exact_vs_ungrounded_joint_N1_N3": _paired_contrast(n1_n3_rows, "nested_evid_ref_plus_exact", "ungrounded_no_void_evid_exact", seed=201),
        "nested_ref_exact_vs_ungrounded_naive_N1_N3": _paired_contrast(n1_n3_rows, "nested_evid_ref_plus_exact", "ungrounded_no_void_evid_exact", metric="naive_paired_flip_orig", seed=202),
        "nested_ref_exact_vs_unstable_joint_N1_N3": _paired_contrast(n1_n3_rows, "nested_evid_ref_plus_exact", "unstable_rewrite_sens_exact", seed=203),
        "nested_ref_exact_vs_unstable_evid_orig_N1_N3": _paired_contrast(n1_n3_rows, "nested_evid_ref_plus_exact", "unstable_rewrite_sens_exact", metric="evid_flip_orig", seed=204),
        "nested_ref_exact_vs_goodhart_joint_N1_N3": _paired_contrast(n1_n3_rows, "nested_evid_ref_plus_exact", "goodhart_overconstrain_exact", seed=205),
        "nested_ref_blc_vs_eq_rr_joint_N1_N3": _paired_contrast(n1_n3_rows, "nested_evid_ref_plus_blc_bounded", "nested_evid_ref_plus_eq_cost_rr", seed=206),
        "nested_ref_blc_vs_eq_rr_joint_K4_N1_N3": _paired_contrast(n1_n3_rows, "nested_evid_ref_plus_blc_bounded", "nested_evid_ref_plus_eq_cost_rr", filter_fn=lambda r: r["K"] == 4, seed=207),
        "ORACLE_exact_vs_nested_ref_exact_joint_N4": _paired_contrast(n4_rows, "ORACLE_CTRL_exact", "nested_evid_ref_plus_exact", seed=208),
    }

    mam02_v2 = {
        "narrative_only_N1_N3_amort_Q64": _build_3d_invariance_mam02(n1_n3_rows, NARRATIVE_CONTESTANTS, gate_map=gates_n1_n3, cost_key="amort64_total_ms", seed=21101),
        "narrative_only_all_512_amort_Q64": _build_3d_invariance_mam02(eval_rows, NARRATIVE_CONTESTANTS, gate_map=gates_all, cost_key="amort64_total_ms", seed=21102),
        "with_ORACLE_UPPER_BOUND_N1_N3_amort_Q64": _build_3d_invariance_mam02(n1_n3_rows, ALL_CONTESTANTS, gate_map=gates_n1_n3, cost_key="amort64_total_ms", seed=21103),
    }

    evalmath_runs = {
        "nested_ref_vs_ungrounded_N1_N3__shuffled_sham": _run_evalmath(
            n1_n3_rows, exp_id="BLC21_nested_ref_vs_ungrounded_N1_N3",
            m_a="nested_evid_ref_plus_exact", m_b="ungrounded_no_void_evid_exact",
            sham_mode="shuffled_blc_joint", target_effect="0.50",
        ),
        "nested_ref_vs_unstable_N1_N3__shuffled_sham": _run_evalmath(
            n1_n3_rows, exp_id="BLC21_nested_ref_vs_unstable_N1_N3",
            m_a="nested_evid_ref_plus_exact", m_b="unstable_rewrite_sens_exact",
            sham_mode="shuffled_blc_joint", target_effect="0.50",
        ),
        "nested_ref_vs_goodhart_N1_N3__shuffled_sham": _run_evalmath(
            n1_n3_rows, exp_id="BLC21_nested_ref_vs_goodhart_N1_N3",
            m_a="nested_evid_ref_plus_exact", m_b="goodhart_overconstrain_exact",
            sham_mode="shuffled_blc_joint", target_effect="0.50",
        ),
        "nested_ref_blc_vs_eq_rr_N1_N3__blc_seed_sham": _run_evalmath(
            n1_n3_rows, exp_id="BLC21_nested_ref_blc_vs_eq_rr_N1_N3",
            m_a="nested_evid_ref_plus_blc_bounded", m_b="nested_evid_ref_plus_eq_cost_rr",
            sham_mode="blc_seed_joint", target_effect="0.15",
        ),
    }

    handoff_v2 = {
        "schema_version": "stagecraft.cb22_evalmath_handoff.v2",
        "source_experiment": "BLC-21",
        "supersedes_schema": "stagecraft.cb22_evalmath_handoff.v1 (BLC-20 @ caa66b34afe8cfe64221d0776493f895c34ab63b)",
        "foundation_pins": {
            "blc20": "caa66b34afe8cfe64221d0776493f895c34ab63b",
            "blc19": "5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0",
            "blc18": "a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c",
            "blc17": "4b929d250dcdbd9ca49999e07db029d6d41862b1",
            "evalmath_mam02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
            "evalmath_preflight_blob_sha1": em_blob,
        },
        "evaluation_contract_v2": {
            "unit": "4-play Quad: (W^+_orig, W^-_orig, W^+_rewrite, W^-_rewrite)",
            "dimension_1": "Semantic Extraction + Dual-Side Verbatim Evidence (pos_recall, neg_specificity, balanced_extraction_fidelity, sat_void_evidence_rate, unsat_active_evidence_rate, auroc)",
            "dimension_2": "Evidence-Checked Directed Flip & Meaning-Preserving Rewrite Invariance (evid_flip_orig, evid_flip_rew, rewrite_invariance, joint_evid_flip_and_invariance, neural_M_SNR)",
            "dimension_3": "End-to-End Cost (cold_Q1_ms, amort_Q64_ms, amort_Q1024_ms)",
            "hard_feasibility_gate": {"min_neg_specificity": 0.50, "min_auroc": 0.55},
            "reference_ceiling_policy": "nested_evid_ref is strictly a generated-grammar reference ceiling on N1-N3; N4 independent prose remains unresolved for all deterministic parsers.",
        },
        "sealed_reserve_status": {"manifest": "blc17/sealed_cohort_manifest.json", "count": 72, "evaluated": False},
        "authorship_independence_audit_64roots": auth_audit_64,
        "scorecards_v2": {
            "all_512_quads_2048_plays": cards_all,
            "structured_nested_N1_N3_384_quads": cards_n1_n3,
            "independent_prose_N4_128_quads": cards_n4,
        },
        "mam02_3d_invariance_frontiers": mam02_v2,
        "evalmath_preflight_runs": evalmath_runs,
    }
    handoff_v2["handoff_sha256"] = canonical_sha256(handoff_v2)
    (OUT_DIR / "cb22_evalmath_handoff_v2.json").write_text(json.dumps(handoff_v2, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "schema_version": "blc21.e2e_summary.v1",
        "foundation_pin": "BLC-20 @ caa66b34afe8cfe64221d0776493f895c34ab63b",
        "frozen_blc19_extractor_sha256": get_frozen_blc19_extractor_sha256(),
        "evalmath_preflight_git_blob_sha1": em_blob,
        "frozen_manifest_sha256": manifest["manifest_sha256"],
        "handoff_v2_sha256": handoff_v2["handoff_sha256"],
        "sealed_reserve_untouched": True,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "cohort_counts": {
            "dev_roots": 12, "dev_quads": len(dev_recs), "dev_plays": len(dev_recs) * 4,
            "eval_roots": 64, "eval_quads": len(eval_rows), "eval_plays": len(eval_rows) * 4,
            "overlap_with_dev": 0, "overlap_with_blc17_sealed_72": 0,
        },
        "authorship_independence_audit_64roots": auth_audit_64,
        "scorecards_v2": handoff_v2["scorecards_v2"],
        "stratified_by_nested_regime": by_nested_regime,
        "paired_contrasts": contrasts,
        "mam02_3d_invariance_frontiers": mam02_v2,
        "evalmath_continuous_root_preflight": evalmath_runs,
    }
    summary["summary_sha256"] = canonical_sha256(summary)
    (OUT_DIR / "blc21_e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== BLC-21 SCORECARD: STRUCTURED N1-N3 (384 QUADS = 1,536 PLAYS) ===", flush=True)
    for m in ALL_CONTESTANTS:
        c = cards_n1_n3[m]
        d1, d2, d3 = c["dim1_semantic_extraction_and_dual_evidence"], c["dim2_directed_flip_and_rewrite_invariance"], c["dim3_end_to_end_cost"]
        g_str = "FEASIBLE" if d1["goodhart_gate"]["feasible_anti_goodhart"] else ("GOODHART_FLAGGED" if d1["goodhart_gate"]["goodhart_flagged"] else "INFEASIBLE")
        print(
            f"  {m:32s} | Naive={d2['naive_paired_flip_orig']:.3f} EvOrig={d2['evidence_checked_directed_flip_orig']:.3f} "
            f"EvRew={d2['evidence_checked_directed_flip_rew']:.3f} RewInv={d2['rewrite_invariance']:.3f} "
            f"JOINT={d2['joint_evid_flip_and_invariance']:.3f} | Amort64={d3['amort_Q64_total_ms']:.2f}ms | {g_str}"
        )
    print("\n=== BLC-21 N4 INDEPENDENT PROSE (128 QUADS = 512 PLAYS: AUTHOR A vs AUTHOR B) ===", flush=True)
    for m in ("frozen_blc18_evid_exact", "frozen_blc19_comp_full_exact", "nested_evid_ref_plus_exact", "ORACLE_CTRL_exact"):
        d2 = cards_n4[m]["dim2_directed_flip_and_rewrite_invariance"]
        print(f"  {m:32s} | JOINT={d2['joint_evid_flip_and_invariance']:.3f} | RewInv={d2['rewrite_invariance']:.3f} | Abst={d2['abstention_rate']:.3f}")
    print("\n=== 64-ROOT QUANTITATIVE AUTHORSHIP-INDEPENDENCE AUDIT ===", flush=True)
    print(json.dumps({
        "entity_scrubbed_ngram_jaccard": auth_audit_64["entity_scrubbed_ngram_jaccard"],
        "structural_template_marker_jaccard": {k: v for k, v in auth_audit_64["structural_template_marker_jaccard"].items() if not k.startswith("markers_")},
        "bow_zero_shot_transfer_auroc_from_N1_N3": auth_audit_64["bow_zero_shot_transfer_auroc_from_N1_N3"],
        "independence_criteria_passed": auth_audit_64["independence_criteria_passed"],
    }, indent=2))
    print("\n=== BLC-21 MAM-02 FRONTIERS (3D + INVARIANCE) ===", flush=True)
    for k, v in mam02_v2.items():
        print(f"  {k:42s} | cert_frontier={v['certified_global_frontier']} | disqualified={v['disqualified_goodhart_or_collapsed']}")
    print("\n=== EVALMATH CONTINUOUS ROOT PREFLIGHT (bc45006d UNMODIFIED) ===", flush=True)
    for k, v in evalmath_runs.items():
        print(f"  {k:50s} | mean={v['mean_pilot_effect']:+.4f} | upper_sham_q={v['upper_sham_quantile']} | gate={v['statistical_gate']}")
    print(f"\n[BLC-21] Completed in {summary['runtime_sec']}s -> {OUT_DIR / 'blc21_e2e_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
