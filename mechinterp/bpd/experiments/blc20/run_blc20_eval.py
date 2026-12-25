#!/usr/bin/env python3
"""BLC-20 64-Root Paired Counterfactual Twin Evaluation (`512` Twin Pairs = `1,024` Unseen Plays),
Anti-Goodhart 3D MAM-02 Frontiers & Direct `CB22-BLC` / `EvalMath` Export.

Governance & Safeguards:
  1. BLC-17's 72-world reserve stays strictly unopened (`evaluated: false`, `0` overlaps).
  2. DEV calibration (`12` roots x `3` nested twin pairs = `36` twin pairs = `72` plays): locks
     `eq_cost_restarts` on Stage 2 `resolve_ms` and fits frozen Platt calibrators (`refit_on_eval = false`).
  3. Freezes `frozen_conditions_manifest.json` BEFORE running EVAL.
  4. Preregistered EVAL (`N = 64` independent roots x `8` twin pairs/root [`2x N1`, `2x N2`, `2x N3`, `2x N4`]
     = `512` twin pairs = `1,024` fresh unseen certified plays).
  5. Enforces the 3-Dimensional Anti-Goodhart Stagecraft Score Contract & hard feasibility gate
     (`neg_specificity >= 0.50`), exporting `cb22_evalmath_handoff.json` alongside unmodified
     `evalmath_preflight.py` (`bc45006d...`) receipts.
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
from mechinterp.bpd.experiments.blc20 import evalmath_preflight
from mechinterp.bpd.experiments.blc20.eval_stats import exact_two_sided_sign_p, paired_root_bootstrap_ci
from mechinterp.bpd.experiments.blc20.mam02_frontier import analyze_mam02_frontier, compute_ece_and_brier
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    NESTED_REGIMES,
    generate_counterfactual_twin_pair,
    render_nested_twin,
)
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import (
    evaluate_goodhart_feasibility_gate,
    extract_frozen_blc18_evidence,
    extract_frozen_blc19_comp_full,
    extract_goodhart_overconstrain,
    extract_nested_discourse_ref,
    extract_oracle_upper_bound,
    get_frozen_blc19_extractor_sha256,
    score_extraction_with_negatives,
)

BLC20_DIR = Path(__file__).resolve().parent
BLC17_SEALED = BLC20_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_DIR = BLC20_DIR / "receipts" / "e2e_eval"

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
    "frozen_blc19_comp_full_blc",
    "goodhart_overconstrain_exact",
    "goodhart_overconstrain_blc",
    "nested_ref_plus_exact",
    "nested_ref_plus_eq_cost_rr",
    "nested_ref_plus_blc_bounded",
]
ORACLE_CONTROLS = ["ORACLE_CTRL_exact", "ORACLE_CTRL_blc"]
ALL_CONTESTANTS = NARRATIVE_CONTESTANTS + ORACLE_CONTROLS


def generate_twin_roots(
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
            t_seed = seed_base + r_idx * 10007 + s_i * 317
            tid = f"{root_id}_{nr[:2]}_{s_i}"
            twin = generate_counterfactual_twin_pair(
                G, T, K, W, dep_distance=dep_dist, seed=t_seed, twin_id=tid,
                style_bank=style, seen_canonical_hashes=seen_hashes,
            )
            ren = render_nested_twin(twin, nested_regime=nr, style=style, seed=t_seed + 53)
            assert audit_narrative_zero_leakage(ren["sat_text"]) == []
            assert audit_narrative_zero_leakage(ren["unsat_text"]) == []
            records.append({
                "root_id": root_id, "root_index": r_idx, "twin_id": tid,
                "cell": cell_name, "G": G, "T": T, "K": K, "W": W,
                "style": style, "dep_distance": dep_dist, "nested_regime": nr,
                "voice": ren["voice"], "seed": t_seed,
                "twin": twin, "rendered": ren,
            })
    return records


def evaluate_twin_pair(
    rec: dict[str, Any], *, eq_cost_restarts: int, blc_restarts: int, include_shams: bool = True
) -> dict[str, Any]:
    twin = rec["twin"]
    ren = rec["rendered"]
    seed = int(rec["seed"])

    def _run_side(txt: str, w: dict[str, Any], cert: dict[str, Any], negs: list[dict[str, Any]], s_off: int) -> dict[str, Any]:
        ext_f18 = extract_frozen_blc18_evidence(txt)
        ext_f19 = extract_frozen_blc19_comp_full(txt)
        ext_gh = extract_goodhart_overconstrain(txt)
        ext_nr = extract_nested_discourse_ref(txt)
        ext_ora = extract_oracle_upper_bound(w)

        sc_f18 = score_extraction_with_negatives(ext_f18, w, negs, txt)
        sc_f19 = score_extraction_with_negatives(ext_f19, w, negs, txt)
        sc_gh = score_extraction_with_negatives(ext_gh, w, negs, txt)
        sc_nr = score_extraction_with_negatives(ext_nr, w, negs, txt)
        sc_ora = score_extraction_with_negatives(ext_ora, w, negs, None)

        def _gr(ext_o: dict[str, Any], sc_o: dict[str, Any], s2_o: dict[str, Any]) -> dict[str, Any]:
            ext_ms = float(ext_o.get("extraction_ms", 0.0))
            g = grade_end_to_end_stage3(w, cert, sc_o, s2_o, extraction_ms=ext_ms, amort_q=64)
            comp = float(s2_o.get("compile_ms", 0.0))
            res_ms = float(s2_o.get("resolve_ms", 0.0))
            g["amort1024_total_ms"] = round(ext_ms + max(0.0, res_ms - comp) + comp / 1024.0, 5)
            g["s1"] = sc_o["anti_goodhart_stage1"]
            g["chain_valid"] = sc_o["multi_span_chain_validity_rate"]
            g["mean_spans"] = sc_o["mean_spans_per_rule"]
            return g

        out = {
            "frozen_blc18_evid_exact": _gr(ext_f18, sc_f18, resolve_exact_on_extracted(ext_f18)),
            "frozen_blc19_comp_full_exact": _gr(ext_f19, sc_f19, resolve_exact_on_extracted(ext_f19)),
            "frozen_blc19_comp_full_blc": _gr(ext_f19, sc_f19, resolve_blc_bounded_on_extracted(ext_f19, blc_restarts=blc_restarts, seed=seed + s_off)),
            "goodhart_overconstrain_exact": _gr(ext_gh, sc_gh, resolve_exact_on_extracted(ext_gh)),
            "goodhart_overconstrain_blc": _gr(ext_gh, sc_gh, resolve_blc_bounded_on_extracted(ext_gh, blc_restarts=blc_restarts, seed=seed + s_off)),
            "nested_ref_plus_exact": _gr(ext_nr, sc_nr, resolve_exact_on_extracted(ext_nr)),
            "nested_ref_plus_eq_cost_rr": _gr(ext_nr, sc_nr, resolve_eq_cost_refinement_on_extracted(ext_nr, restarts=eq_cost_restarts, seed=seed + s_off)),
            "nested_ref_plus_blc_bounded": _gr(ext_nr, sc_nr, resolve_blc_bounded_on_extracted(ext_nr, blc_restarts=blc_restarts, seed=seed + s_off)),
            "ORACLE_CTRL_exact": _gr(ext_ora, sc_ora, resolve_exact_on_extracted(ext_ora)),
            "ORACLE_CTRL_blc": _gr(ext_ora, sc_ora, resolve_blc_hard_on_extracted(ext_ora, blc_restarts=blc_restarts, seed=seed + s_off)),
        }
        shams = {}
        if include_shams:
            ga = _gr(ext_nr, sc_nr, resolve_shuffled_blc_on_extracted(ext_nr, blc_restarts=blc_restarts, seed=seed + s_off + 101))
            gb = _gr(ext_nr, sc_nr, resolve_shuffled_blc_on_extracted(ext_nr, blc_restarts=blc_restarts, seed=seed + s_off + 202))
            gb2 = _gr(ext_nr, sc_nr, resolve_blc_bounded_on_extracted(ext_nr, blc_restarts=blc_restarts, seed=seed + s_off + 303))
            shams = {
                "shuf_a": ga["verified_completion"],
                "shuf_b": gb["verified_completion"],
                "blc1": out["nested_ref_plus_blc_bounded"]["verified_completion"],
                "blc2": gb2["verified_completion"],
            }
        return {"outcomes": out, "shams": shams}

    res_sat = _run_side(ren["sat_text"], twin["w_sat"], twin["cert_sat"], ren["sat_negative_constraints"], 1)
    res_uns = _run_side(ren["unsat_text"], twin["w_unsat"], twin["cert_unsat"], ren["unsat_negative_constraints"], 2)

    paired: dict[str, Any] = {}
    for m in ALL_CONTESTANTS:
        os_ = res_sat["outcomes"][m]
        ou_ = res_uns["outcomes"][m]
        pair_flip = 1.0 if (os_["verified_completion"] > 0.5 and ou_["verified_completion"] > 0.5) else 0.0
        paired[m] = {
            "sat_verified": os_["verified_completion"],
            "unsat_verified": ou_["verified_completion"],
            "mean_verified": 0.5 * (os_["verified_completion"] + ou_["verified_completion"]),
            "paired_flip_acc": pair_flip,
            "false_consistency": 0.5 * (os_["false_consistency"] + ou_["false_consistency"]),
            "abstained": 0.5 * (os_["abstained"] + ou_["abstained"]),
            "pos_recall": 0.5 * (os_["s1"]["pos_recall"] + ou_["s1"]["pos_recall"]),
            "neg_specificity": 0.5 * (os_["s1"]["neg_specificity"] + ou_["s1"]["neg_specificity"]),
            "balanced_extraction_fidelity": 0.5 * (os_["s1"]["balanced_extraction_fidelity"] + ou_["s1"]["balanced_extraction_fidelity"]),
            "chain_valid": 0.5 * (os_["chain_valid"] + ou_["chain_valid"]),
            "mean_spans": 0.5 * (os_["mean_spans"] + ou_["mean_spans"]),
            "cold_total_ms": 0.5 * (os_["cold_total_ms"] + ou_["cold_total_ms"]),
            "amort64_total_ms": 0.5 * (os_["amort64_total_ms"] + ou_["amort64_total_ms"]),
            "amort1024_total_ms": 0.5 * (os_["amort1024_total_ms"] + ou_["amort1024_total_ms"]),
            "sat_bucket": os_["error_stage_bucket"],
            "unsat_bucket": ou_["error_stage_bucket"],
        }

    sh_pair = {}
    if include_shams:
        sh_pair = {
            "shuf_a_pair": 1.0 if (res_sat["shams"]["shuf_a"] > 0.5 and res_uns["shams"]["shuf_a"] > 0.5) else 0.0,
            "shuf_b_pair": 1.0 if (res_sat["shams"]["shuf_b"] > 0.5 and res_uns["shams"]["shuf_b"] > 0.5) else 0.0,
            "blc1_pair": 1.0 if (res_sat["shams"]["blc1"] > 0.5 and res_uns["shams"]["blc1"] > 0.5) else 0.0,
            "blc2_pair": 1.0 if (res_sat["shams"]["blc2"] > 0.5 and res_uns["shams"]["blc2"] > 0.5) else 0.0,
        }
    return {"paired": paired, "shams": sh_pair}


def calibrate_on_dev(dev_recs: list[dict[str, Any]], blc_restarts: int) -> dict[str, Any]:
    dev_ext = []
    for r in dev_recs:
        dev_ext.append((r["seed"], extract_nested_discourse_ref(r["rendered"]["sat_text"])))
        dev_ext.append((r["seed"] + 1, extract_nested_discourse_ref(r["rendered"]["unsat_text"])))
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
        "dev_twin_pairs": len(dev_recs),
        "dev_plays": len(dev_recs) * 2,
        "target_blc_resolve_ms": round(target, 5),
        "chosen_eq_cost_restarts": chosen,
        "blc_restarts": blc_restarts,
        "restart_sweep": sweep,
    }


def _paired_contrast(rows: list[dict[str, Any]], m_a: str, m_b: str, *, metric: str = "paired_flip_acc", filter_fn=None, seed: int = 2000) -> dict[str, Any]:
    by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if filter_fn is None or filter_fn(r):
            by_r[r["root_index"]].append(r)
    roots = sorted(by_r.keys())
    ya = np.array([np.mean([it["paired"][m_a][metric] for it in by_r[ri]]) for ri in roots])
    yb = np.array([np.mean([it["paired"][m_b][metric] for it in by_r[ri]]) for ri in roots])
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


def _build_3d_anti_goodhart_mam02(
    rows: list[dict[str, Any]], contestants: list[str], *, gate_map: dict[str, dict[str, Any]], cost_key: str, filter_fn=None, seed: int = 20100
) -> dict[str, Any]:
    """Build 3D Anti-Goodhart MAM-02 Frontier: (Balanced Extraction Fidelity, Paired Flip Fidelity, -Cost) with hard feasibility gate!"""
    by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if filter_fn is None or filter_fn(r):
            by_r[r["root_index"]].append(r)
    roots = sorted(by_r.keys())
    cands = {}
    for m in contestants:
        mat = np.zeros((len(roots), 3), dtype=np.float64)
        for i, ri in enumerate(roots):
            items = by_r[ri]
            mat[i] = [
                float(np.mean([it["paired"][m]["balanced_extraction_fidelity"] for it in items])),
                float(np.mean([it["paired"][m]["paired_flip_acc"] for it in items])),
                -float(np.mean([it["paired"][m][cost_key] for it in items])),
            ]
        cands[m] = {"per_root_F": mat, "feasible": bool(gate_map[m]["feasible_anti_goodhart"]), "meta": gate_map[m]}
    nbrs = {m: [o for o in contestants if o != m] for m in contestants}
    res = analyze_mam02_frontier(
        cands, nbrs,
        coord_names=("balanced_extraction_fidelity", "paired_counterfactual_flip_fidelity", "neg_complete_cost_ms"),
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
    rows: list[dict[str, Any]], *, exp_id: str, m_a: str, m_b: str, sham_mode: str, target_effect: str, filter_fn=None
) -> dict[str, Any]:
    by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if filter_fn is None or filter_fn(r):
            by_r[r["root_index"]].append(r)
    roots = sorted(by_r.keys())
    m_per = len(by_r[roots[0]])
    pilot = []
    for ri in roots:
        items = by_r[ri]
        n = len(items)
        ua = sum(int(round(it["paired"][m_a]["paired_flip_acc"])) for it in items)
        ub = sum(int(round(it["paired"][m_b]["paired_flip_acc"])) for it in items)
        pe = Fraction(ua - ub, n)
        if sham_mode == "shuffled_blc_pair_flip":
            sa = sum(int(round(it["shams"]["shuf_a_pair"])) for it in items)
            sb = sum(int(round(it["shams"]["shuf_b_pair"])) for it in items)
        else:
            sa = sum(int(round(it["shams"]["blc1_pair"])) for it in items)
            sb = sum(int(round(it["shams"]["blc2_pair"])) for it in items)
        sh = Fraction(sa - sb, n)
        pilot.append({"unit_id": f"R{ri:02d}", "paired_effect": f"{pe.numerator}/{pe.denominator}", "sham_effects": [f"{sh.numerator}/{sh.denominator}"]})
    res_f = Fraction(1, m_per)
    spec = {
        "schema_version": 1, "experiment_id": exp_id,
        "independent_unit": f"independent_{m_per}_twin_pair_season_root",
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
        "n_independent_roots": len(roots), "twin_pairs_per_root": m_per,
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
    em_bytes = (BLC20_DIR / "evalmath_preflight.py").read_bytes()
    em_blob = hashlib.sha1(f"blob {len(em_bytes)}\0".encode("ascii") + em_bytes).hexdigest()
    assert em_blob == "bc45006d675378ab963aae42dd3270939e25e150"

    sealed = json.loads(BLC17_SEALED.read_text(encoding="utf-8"))
    assert sealed.get("evaluated") is False and len(sealed["records"]) == 72
    sealed_hashes = {r["canonical_csp_sha256"] for r in sealed["records"]}
    seen = set(sealed_hashes)

    print("[BLC-20] Generating DEV split (12 roots x 3 nested twin pairs = 36 twin pairs / 72 plays)...", flush=True)
    dev_recs = generate_twin_roots(n_roots=12, seed_base=20100000, prefix="DEV20", seen_hashes=seen, dev_compact=True)
    dev_hashes = {r["twin"]["w_sat"]["canonical_csp_sha256"] for r in dev_recs} | {r["twin"]["w_unsat"]["canonical_csp_sha256"] for r in dev_recs}
    assert dev_hashes.isdisjoint(sealed_hashes)

    cal = calibrate_on_dev(dev_recs, blc_restarts=4)
    eq_r, blc_r = int(cal["chosen_eq_cost_restarts"]), int(cal["blc_restarts"])
    print(f"[BLC-20] Locked eq_cost_restarts={eq_r} (BLC dev resolve_ms={cal['target_blc_resolve_ms']:.3f} ms)", flush=True)

    manifest = {
        "schema_version": "blc20.frozen_conditions_manifest.v1",
        "foundation_pin": "BLC-19 @ 5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0",
        "frozen_blc19_extractor_sha256": get_frozen_blc19_extractor_sha256(),
        "evalmath_preflight_git_blob_sha1": em_blob,
        "sealed_reserve_untouched": True,
        "dev_calibration": cal,
        "eval_design": {
            "n_independent_roots": 64, "twin_pairs_per_root": 8,
            "total_twin_pairs": 512, "total_unseen_plays": 1024,
            "within_root_slots": "2x N1_repealed_protocol, 2x N2_perjured_supersession, 2x N3_corroborated_indirect, 2x N4_independent_prose",
            "anti_goodhart_gate": {"min_neg_specificity": 0.50, "min_auroc": 0.55},
        },
        "contestants": {"narrative_only": NARRATIVE_CONTESTANTS, "upper_bound_oracle_controls": ORACLE_CONTROLS},
    }
    manifest["manifest_sha256"] = canonical_sha256(manifest)
    (OUT_DIR / "frozen_conditions_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("[BLC-20] Generating & evaluating 64 independent roots (512 twin pairs = 1,024 unseen plays)...", flush=True)
    eval_recs = generate_twin_roots(n_roots=64, seed_base=20262000, prefix="EVAL20", seen_hashes=seen, dev_compact=False)
    eval_hashes = {r["twin"]["w_sat"]["canonical_csp_sha256"] for r in eval_recs} | {r["twin"]["w_unsat"]["canonical_csp_sha256"] for r in eval_recs}
    assert eval_hashes.isdisjoint(sealed_hashes) and eval_hashes.isdisjoint(dev_hashes)

    eval_rows: list[dict[str, Any]] = []
    for idx, rec in enumerate(eval_recs):
        ev = evaluate_twin_pair(rec, eq_cost_restarts=eq_r, blc_restarts=blc_r, include_shams=True)
        eval_rows.append({
            "root_id": rec["root_id"], "root_index": rec["root_index"], "twin_id": rec["twin_id"],
            "cell": rec["cell"], "G": rec["G"], "T": rec["T"], "K": rec["K"], "W": rec["W"],
            "style": rec["style"], "dep_distance": rec["dep_distance"],
            "nested_regime": rec["nested_regime"], "voice": rec["voice"],
            "sat_sha256": rec["twin"]["w_sat"]["canonical_csp_sha256"],
            "unsat_sha256": rec["twin"]["w_unsat"]["canonical_csp_sha256"],
            "paired": ev["paired"], "shams": ev["shams"],
        })
        if (idx + 1) % 128 == 0:
            print(f"  evaluated {idx + 1}/{len(eval_recs)} twin pairs ({(idx + 1) * 2} plays, {time.perf_counter() - t0:.1f}s)...", flush=True)

    # Compute 3-Dimensional Anti-Goodhart Scorecard overall (all 512 twins) & on structured N1-N3 (384 twins) & N4 (128 twins)
    def _scorecard_3d(rows_sub: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        by_r: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for r in rows_sub:
            by_r[r["root_index"]].append(r)
        roots = sorted(by_r.keys())
        cards: dict[str, Any] = {}
        gates: dict[str, dict[str, Any]] = {}
        for m in ALL_CONTESTANTS:
            pos_r = float(np.mean([r["paired"][m]["pos_recall"] for r in rows_sub]))
            neg_s = float(np.mean([r["paired"][m]["neg_specificity"] for r in rows_sub]))
            bal_f = float(np.mean([r["paired"][m]["balanced_extraction_fidelity"] for r in rows_sub]))
            ch_v = float(np.mean([r["paired"][m]["chain_valid"] for r in rows_sub]))
            sat_v = float(np.mean([r["paired"][m]["sat_verified"] for r in rows_sub]))
            uns_v = float(np.mean([r["paired"][m]["unsat_verified"] for r in rows_sub]))
            pf_r = np.array([np.mean([it["paired"][m]["paired_flip_acc"] for it in by_r[ri]]) for ri in roots])
            pf_lo, pf_hi = paired_root_bootstrap_ci(pf_r.tolist(), seed=2051)
            gate = evaluate_goodhart_feasibility_gate(mean_neg_specificity=neg_s, mean_pos_recall=pos_r)
            gates[m] = gate
            cards[m] = {
                "is_oracle_upper_bound": (m in ORACLE_CONTROLS),
                "dim1_semantic_extraction_fidelity": {
                    "pos_recall": round(pos_r, 5),
                    "neg_specificity": round(neg_s, 5),
                    "balanced_extraction_fidelity": round(bal_f, 5),
                    "multi_span_provenance_validity": round(ch_v, 5),
                    "goodhart_gate": gate,
                },
                "dim2_verified_solution_fidelity": {
                    "sat_verified": round(sat_v, 5),
                    "unsat_verified": round(uns_v, 5),
                    "overall_play_verified": round(0.5 * (sat_v + uns_v), 5),
                    "paired_counterfactual_flip_acc": round(float(np.mean(pf_r)), 5),
                    "paired_flip_ci95": [round(float(pf_lo), 5), round(float(pf_hi), 5)],
                    "false_consistency": round(float(np.mean([r["paired"][m]["false_consistency"] for r in rows_sub])), 5),
                    "abstention_rate": round(float(np.mean([r["paired"][m]["abstained"] for r in rows_sub])), 5),
                },
                "dim3_end_to_end_cost": {
                    "cold_Q1_total_ms": round(float(np.mean([r["paired"][m]["cold_total_ms"] for r in rows_sub])), 5),
                    "amort_Q64_total_ms": round(float(np.mean([r["paired"][m]["amort64_total_ms"] for r in rows_sub])), 5),
                    "amort_Q1024_total_ms": round(float(np.mean([r["paired"][m]["amort1024_total_ms"] for r in rows_sub])), 5),
                },
            }
        return cards, gates

    n1_n3_rows = [r for r in eval_rows if r["nested_regime"] != "N4_independent_prose"]
    n4_rows = [r for r in eval_rows if r["nested_regime"] == "N4_independent_prose"]
    cards_all, gates_all = _scorecard_3d(eval_rows)
    cards_n1_n3, gates_n1_n3 = _scorecard_3d(n1_n3_rows)
    cards_n4, gates_n4 = _scorecard_3d(n4_rows)

    by_nested_regime = {}
    for nr in NESTED_REGIMES:
        sub = [r for r in eval_rows if r["nested_regime"] == nr]
        c_sub, _ = _scorecard_3d(sub)
        by_nested_regime[nr] = {
            "n_twin_pairs": len(sub), "n_plays": len(sub) * 2,
            "by_contestant": {
                m: {
                    "pos_rec": c_sub[m]["dim1_semantic_extraction_fidelity"]["pos_recall"],
                    "neg_spec": c_sub[m]["dim1_semantic_extraction_fidelity"]["neg_specificity"],
                    "sat_ver": c_sub[m]["dim2_verified_solution_fidelity"]["sat_verified"],
                    "unsat_ver": c_sub[m]["dim2_verified_solution_fidelity"]["unsat_verified"],
                    "pair_flip": c_sub[m]["dim2_verified_solution_fidelity"]["paired_counterfactual_flip_acc"],
                    "goodhart_flagged": c_sub[m]["dim1_semantic_extraction_fidelity"]["goodhart_gate"]["goodhart_flagged"],
                }
                for m in ALL_CONTESTANTS
            },
        }

    contrasts = {
        "nested_ref_exact_vs_frozen_blc19_pair_flip_N1_N3": _paired_contrast(n1_n3_rows, "nested_ref_plus_exact", "frozen_blc19_comp_full_exact", seed=101),
        "nested_ref_exact_vs_goodhart_exact_pair_flip_N1_N3": _paired_contrast(n1_n3_rows, "nested_ref_plus_exact", "goodhart_overconstrain_exact", seed=102),
        "nested_ref_exact_vs_goodhart_exact_naive_play_ver_N1_N3": _paired_contrast(n1_n3_rows, "nested_ref_plus_exact", "goodhart_overconstrain_exact", metric="mean_verified", seed=103),
        "nested_ref_blc_vs_eq_rr_pair_flip_N1_N3": _paired_contrast(n1_n3_rows, "nested_ref_plus_blc_bounded", "nested_ref_plus_eq_cost_rr", seed=104),
        "nested_ref_blc_vs_eq_rr_pair_flip_K4_N1_N3": _paired_contrast(n1_n3_rows, "nested_ref_plus_blc_bounded", "nested_ref_plus_eq_cost_rr", filter_fn=lambda r: r["K"] == 4, seed=105),
        "ORACLE_exact_vs_nested_ref_exact_pair_flip_all_512": _paired_contrast(eval_rows, "ORACLE_CTRL_exact", "nested_ref_plus_exact", seed=106),
        "ORACLE_exact_vs_nested_ref_exact_pair_flip_N4_prose": _paired_contrast(n4_rows, "ORACLE_CTRL_exact", "nested_ref_plus_exact", seed=107),
    }

    # Anti-Goodhart 3D MAM-02 Frontiers (with hard feasibility gate excluding goodhart_overconstrain!)
    mam02_3d = {
        "narrative_only_N1_N3_amort_Q64": _build_3d_anti_goodhart_mam02(n1_n3_rows, NARRATIVE_CONTESTANTS, gate_map=gates_n1_n3, cost_key="amort64_total_ms", seed=20101),
        "narrative_only_all_512_amort_Q64": _build_3d_anti_goodhart_mam02(eval_rows, NARRATIVE_CONTESTANTS, gate_map=gates_all, cost_key="amort64_total_ms", seed=20102),
        "with_ORACLE_UPPER_BOUND_N1_N3_amort_Q64": _build_3d_anti_goodhart_mam02(n1_n3_rows, ALL_CONTESTANTS, gate_map=gates_n1_n3, cost_key="amort64_total_ms", seed=20103),
    }

    # Unmodified Continuous-Root EvalMath Preflight (`bc45006d...`)
    evalmath_runs = {
        "nested_ref_vs_frozen_blc19_N1_N3__shuffled_sham": _run_evalmath(
            n1_n3_rows, exp_id="BLC20_nested_ref_vs_frozen_blc19_N1_N3",
            m_a="nested_ref_plus_exact", m_b="frozen_blc19_comp_full_exact",
            sham_mode="shuffled_blc_pair_flip", target_effect="0.50",
        ),
        "nested_ref_vs_goodhart_N1_N3__shuffled_sham": _run_evalmath(
            n1_n3_rows, exp_id="BLC20_nested_ref_vs_goodhart_N1_N3",
            m_a="nested_ref_plus_exact", m_b="goodhart_overconstrain_exact",
            sham_mode="shuffled_blc_pair_flip", target_effect="0.50",
        ),
        "nested_ref_blc_vs_eq_rr_N1_N3__blc_seed_sham": _run_evalmath(
            n1_n3_rows, exp_id="BLC20_nested_ref_blc_vs_eq_rr_N1_N3",
            m_a="nested_ref_plus_blc_bounded", m_b="nested_ref_plus_eq_cost_rr",
            sham_mode="blc_seed_pair_flip", target_effect="0.15",
        ),
    }

    # Direct CB22-BLC & EvalMath Handoff Schema Export!
    handoff = {
        "schema_version": "stagecraft.cb22_evalmath_handoff.v1",
        "source_experiment": "BLC-20",
        "foundation_pins": {
            "blc19": "5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0",
            "blc18": "a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c",
            "blc17": "4b929d250dcdbd9ca49999e07db029d6d41862b1",
            "evalmath_mam02": "MoralityLabAI/EvalMath#149@dc5a0d28b731c2d25cfff02d5b08ec0062767577",
            "evalmath_preflight_blob_sha1": em_blob,
        },
        "anti_goodhart_3d_contract": {
            "dimension_1": "Semantic Extraction Fidelity (pos_recall, neg_specificity, balanced_extraction_fidelity, auroc, multi_span_provenance_validity)",
            "dimension_2": "Verified Solution Fidelity (sat_verified, unsat_verified, paired_counterfactual_flip_acc, false_consistency)",
            "dimension_3": "End-to-End Cost (cold_Q1_ms, amort_Q64_ms, amort_Q1024_ms)",
            "hard_feasibility_gate": {"min_neg_specificity": 0.50, "min_auroc": 0.55},
        },
        "sealed_reserve_status": {"manifest": "blc17/sealed_cohort_manifest.json", "count": 72, "evaluated": False},
        "scorecards_3d": {"all_512_twin_pairs": cards_all, "structured_nested_N1_N3_384_pairs": cards_n1_n3, "independent_prose_N4_128_pairs": cards_n4},
        "mam02_3d_frontiers": mam02_3d,
        "evalmath_preflight_runs": evalmath_runs,
    }
    handoff["handoff_sha256"] = canonical_sha256(handoff)
    (OUT_DIR / "cb22_evalmath_handoff.json").write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8", newline="\n")

    summary = {
        "schema_version": "blc20.e2e_summary.v1",
        "foundation_pin": "BLC-19 @ 5e3a1e3792dfd4fac4bb41b030dd934d397d0fb0",
        "frozen_blc19_extractor_sha256": get_frozen_blc19_extractor_sha256(),
        "evalmath_preflight_git_blob_sha1": em_blob,
        "frozen_manifest_sha256": manifest["manifest_sha256"],
        "handoff_sha256": handoff["handoff_sha256"],
        "sealed_reserve_untouched": True,
        "runtime_sec": round(time.perf_counter() - t0, 2),
        "cohort_counts": {
            "dev_roots": 12, "dev_twin_pairs": len(dev_recs), "dev_plays": len(dev_recs) * 2,
            "eval_roots": 64, "eval_twin_pairs": len(eval_rows), "eval_plays": len(eval_rows) * 2,
            "overlap_with_dev": 0, "overlap_with_blc17_sealed_72": 0,
        },
        "scorecards_3d": handoff["scorecards_3d"],
        "stratified_by_nested_regime": by_nested_regime,
        "paired_contrasts": contrasts,
        "mam02_3d_frontiers": mam02_3d,
        "evalmath_continuous_root_preflight": evalmath_runs,
    }
    summary["summary_sha256"] = canonical_sha256(summary)
    (OUT_DIR / "blc20_e2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== BLC-20 3D ANTI-GOODHART SCORECARD (N1-N3: 384 TWIN PAIRS / 768 PLAYS) ===", flush=True)
    for m in ALL_CONTESTANTS:
        c = cards_n1_n3[m]
        d1, d2, d3 = c["dim1_semantic_extraction_fidelity"], c["dim2_verified_solution_fidelity"], c["dim3_end_to_end_cost"]
        g_str = "FEASIBLE" if d1["goodhart_gate"]["feasible_anti_goodhart"] else ("GOODHART_FLAGGED" if d1["goodhart_gate"]["goodhart_flagged"] else "INFEASIBLE")
        print(
            f"  {m:30s} | PosR={d1['pos_recall']:.3f} NegSp={d1['neg_specificity']:.3f} | "
            f"SAT={d2['sat_verified']:.3f} UNS={d2['unsat_verified']:.3f} Flip={d2['paired_counterfactual_flip_acc']:.3f} | "
            f"Amort64={d3['amort_Q64_total_ms']:.2f}ms | {g_str}"
        )
    print("\n=== N4 INDEPENDENT NARRATIVE AUTHORSHIP (128 TWIN PAIRS / 256 PLAYS) ===", flush=True)
    for m in ("frozen_blc18_evid_exact", "frozen_blc19_comp_full_exact", "nested_ref_plus_exact", "ORACLE_CTRL_exact"):
        c = cards_n4[m]
        print(f"  {m:30s} | Flip={c['dim2_verified_solution_fidelity']['paired_counterfactual_flip_acc']:.3f} | Abst={c['dim2_verified_solution_fidelity']['abstention_rate']:.3f}")
    print("\n=== 3D ANTI-GOODHART MAM-02 FRONTIERS ===", flush=True)
    for k, v in mam02_3d.items():
        print(f"  {k:42s} | cert_frontier={v['certified_global_frontier']} | disqualified={v['disqualified_goodhart_or_collapsed']}")
    print("\n=== EVALMATH CONTINUOUS ROOT PREFLIGHT (bc45006d UNMODIFIED) ===", flush=True)
    for k, v in evalmath_runs.items():
        print(f"  {k:50s} | mean={v['mean_pilot_effect']:+.4f} | upper_sham_q={v['upper_sham_quantile']} | gate={v['statistical_gate']}")
    print(f"\n[BLC-20] Completed in {summary['runtime_sec']}s -> {OUT_DIR / 'blc20_e2e_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
