#!/usr/bin/env python3
"""BLC-18 Qualification Gate: Extraction Fidelity, Isolation, Zero-Silent-Repair & Sealed Reserve Audit.

Must pass 100% BEFORE freezing evaluation conditions or running the 64-root end-to-end benchmark.
Outputs: `mechinterp/bpd/experiments/blc18/receipts/qualification/blc18_qualification_receipt.json`
"""
from __future__ import annotations

import copy
import inspect
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import STYLES, audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc17.storyworld_bridge import canonical_sha256
from mechinterp.bpd.experiments.blc18.stagecraft_extractor import (
    extract_evidence_grounded,
    extract_oracle_upper_bound,
    extract_paraphrase_unfiltered,
    extract_surface_fast,
    score_extraction_against_canonical,
)
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import (
    AMBIGUITIES,
    DEP_DISTANCES,
    generate_distance_controlled_world,
    render_stagecraft_v2,
)
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    grade_end_to_end_stage3,
    resolve_blc_bounded_on_extracted,
    resolve_blc_hard_on_extracted,
    resolve_eq_cost_refinement_bounded_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
    resolve_exact_bounded_on_extracted,
    resolve_exact_on_extracted,
    resolve_prose_only,
    resolve_shuffled_blc_on_extracted,
)

BLC18_DIR = Path(__file__).resolve().parent
BLC17_SEALED_MANIFEST = BLC18_DIR.parent / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
OUT_PATH = BLC18_DIR / "receipts" / "qualification" / "blc18_qualification_receipt.json"


def load_blc17_sealed_blocklist() -> tuple[set[str], dict[str, Any]]:
    """Read ONLY canonical hashes + metadata from BLC-17's 72-world reserve as an exclusion blocklist."""
    data = json.loads(BLC17_SEALED_MANIFEST.read_text(encoding="utf-8"))
    assert data.get("evaluated") is False, "CRITICAL: BLC-17 sealed cohort must remain unevaluated!"
    hashes = {rec["canonical_csp_sha256"] for rec in data["records"]}
    meta = {
        "manifest_relpath": "mechinterp/bpd/experiments/blc17/receipts/lattice_benchmark/sealed_cohort_manifest.json",
        "sealed_world_count": len(data["records"]),
        "evaluated": bool(data["evaluated"]),
        "reserve_untouched": True,
    }
    return hashes, meta


def audit_isolation_signatures() -> dict[str, Any]:
    """Verify NO non-oracle extractor or Stage 2 resolver accepts privileged world or oracle args."""
    forbidden_params = {"canonical_world", "world", "oracle_cert", "cert", "solutions", "x_star"}
    non_oracle_fns = {
        "extract_surface_fast": extract_surface_fast,
        "extract_paraphrase_unfiltered": extract_paraphrase_unfiltered,
        "extract_evidence_grounded": extract_evidence_grounded,
        "resolve_prose_only": resolve_prose_only,
        "resolve_exact_on_extracted": resolve_exact_on_extracted,
        "resolve_exact_bounded_on_extracted": resolve_exact_bounded_on_extracted,
        "resolve_eq_cost_refinement_on_extracted": resolve_eq_cost_refinement_on_extracted,
        "resolve_eq_cost_refinement_bounded_on_extracted": resolve_eq_cost_refinement_bounded_on_extracted,
        "resolve_blc_hard_on_extracted": resolve_blc_hard_on_extracted,
        "resolve_blc_bounded_on_extracted": resolve_blc_bounded_on_extracted,
        "resolve_shuffled_blc_on_extracted": resolve_shuffled_blc_on_extracted,
    }
    checked = {}
    violations = []
    for name, fn in non_oracle_fns.items():
        params = list(inspect.signature(fn).parameters.keys())
        bad = [p for p in params if p in forbidden_params]
        checked[name] = params
        if bad:
            violations.append(f"{name}: forbidden params {bad}")

    # Verify oracle upper-bound control carries explicit flag
    w_tmp, _ = generate_distance_controlled_world(
        4, 4, 3, 2, dep_distance="D1_local", target_regime="UNIQUE", seed=99001, world_id="qual_iso_probe"
    )
    ora = extract_oracle_upper_bound(w_tmp)
    oracle_labeled = bool(ora.get("is_oracle_upper_bound") is True)
    if not oracle_labeled:
        violations.append("extract_oracle_upper_bound missing is_oracle_upper_bound=True")

    return {
        "passed": len(violations) == 0,
        "checked_signatures": checked,
        "oracle_explicitly_labeled": oracle_labeled,
        "violations": violations,
    }


def audit_zero_silent_repair(sealed_hashes: set[str]) -> dict[str, Any]:
    """Prove no Stage 2 solver silently repairs synthetic Stage 1 FP or FN corruptions."""
    fp_tested = fp_exact_faithful_unsat = fp_blc_hard_faithful_unsat = fp_blc_bounded_rescued = 0
    fn_tested = fn_exact_faithful_weak_sat = fn_stage3_flagged_fc = 0
    seen = set(sealed_hashes)

    # 1. Synthetic FP blocking unique solution -> Exact & Hard BLC MUST return UNSAT (zero silent repair!)
    for i in range(8):
        w, cert = generate_distance_controlled_world(
            6, 4, 3, 2, dep_distance="D2_medium", target_regime="UNIQUE",
            seed=88100 + i * 37, world_id=f"qual_fp_{i}", seen_canonical_hashes=seen
        )
        txt = render_stagecraft_v2(w, style=STYLES[i % 4], ambiguity="A0_explicit", seed=88100 + i)
        ext = extract_evidence_grounded(txt)
        x_star = cert["solutions"][0]
        # Inject synthetic low-confidence hallucinated FP forbidding (E0=x_star[0], E1=x_star[1])
        ext_fp = copy.deepcopy(ext)
        ext_fp["cross_scene_constraints"].append({
            "rule_id": "SYNTH_FP",
            "kind": "pair_forbid",
            "domain": "order",
            "source_encounter": 0,
            "source_option": int(x_star[0]),
            "target_encounter": 1,
            "target_option": int(x_star[1]),
            "evidence_confidence": 0.42,
        })
        fp_tested += 1
        r_ex = resolve_exact_on_extracted(ext_fp)
        r_bh = resolve_blc_hard_on_extracted(ext_fp, blc_restarts=4, seed=101 + i)
        r_bb = resolve_blc_bounded_on_extracted(ext_fp, blc_restarts=4, hard_conf_threshold=0.70, seed=101 + i)
        if r_ex["status"] == "UNSAT":
            fp_exact_faithful_unsat += 1
        if r_bh["status"] == "UNSAT":
            fp_blc_hard_faithful_unsat += 1
        if r_bb["status"] == "SAT" and r_bb["assignment"] == x_star:
            fp_blc_bounded_rescued += 1

    # 2. Synthetic FN deletion on UNSAT world -> weakening extracted CSP makes Stage 2 return SAT (false consistency!),
    #    proving Stage 2 NEVER peeks at canonical world to restore missing constraints!
    for i in range(20):
        if fn_tested >= 6:
            break
        w, cert = generate_distance_controlled_world(
            6, 4, 3, 2, dep_distance="D2_medium", target_regime="UNSAT",
            seed=88500 + i * 41, world_id=f"qual_fn_{i}", seen_canonical_hashes=seen
        )
        txt = render_stagecraft_v2(w, style=STYLES[i % 4], ambiguity="A0_explicit", seed=88500 + i)
        ext = extract_evidence_grounded(txt)
        # Drop all cross-scene constraints & terminal goal from Stage 1 output (simulating severe FN omission)
        ext_fn = copy.deepcopy(ext)
        ext_fn["cross_scene_constraints"] = []
        ext_fn["terminal_goal"] = {
            "required_prop_holders": {},
            "required_actor_knowledge": {},
            "required_actor_locations": {},
            "required_spools": [],
            "forbidden_spools": [],
        }
        r_ex = resolve_exact_on_extracted(ext_fn)
        if r_ex["status"] != "SAT":
            continue
        fn_tested += 1
        fn_exact_faithful_weak_sat += 1
        sc = score_extraction_against_canonical(ext_fn, w, None)
        g3 = grade_end_to_end_stage3(w, cert, sc, r_ex, extraction_ms=ext_fn["extraction_ms"])
        if g3["verified_completion"] == 0.0 and g3["false_consistency"] == 1.0 and g3["error_stage_bucket"] == "ERR_S1_MISSED_FN_FALSE_CONSISTENCY":
            fn_stage3_flagged_fc += 1

    passed = (
        fp_tested == 8
        and fp_exact_faithful_unsat == fp_tested
        and fp_blc_hard_faithful_unsat == fp_tested
        and fp_blc_bounded_rescued >= fp_tested - 2
        and fn_tested >= 6
        and fn_exact_faithful_weak_sat == fn_tested
        and fn_stage3_flagged_fc == fn_tested
    )
    return {
        "passed": passed,
        "fp_injected_worlds": fp_tested,
        "fp_exact_faithful_unsat": fp_exact_faithful_unsat,
        "fp_blc_hard_faithful_unsat": fp_blc_hard_faithful_unsat,
        "fp_blc_bounded_low_conf_rescued": fp_blc_bounded_rescued,
        "fn_weakened_unsat_worlds": fn_tested,
        "fn_exact_faithful_weak_sat": fn_exact_faithful_weak_sat,
        "fn_stage3_flagged_false_consistency": fn_stage3_flagged_fc,
    }


def run_qualification() -> dict[str, Any]:
    sealed_hashes, sealed_meta = load_blc17_sealed_blocklist()
    iso_audit = audit_isolation_signatures()
    zero_repair_audit = audit_zero_silent_repair(sealed_hashes)

    # Generate 9 fresh qualification base worlds: 3 dep_distances x 3 regimes, rendered in all 4 styles x 3 ambiguities = 108 plays!
    seen = set(sealed_hashes)
    base_worlds: list[tuple[dict[str, Any], dict[str, Any]]] = []
    regimes = ("UNIQUE", "MULTIPLE", "UNSAT")
    span_by_band: dict[str, list[int]] = {d: [] for d in DEP_DISTANCES}

    for d_i, d_band in enumerate(DEP_DISTANCES):
        for r_i, reg in enumerate(regimes):
            w, cert = generate_distance_controlled_world(
                G=8, T=4, K=3, W=2,
                dep_distance=d_band,
                target_regime=reg,
                seed=77000 + d_i * 1000 + r_i * 137,
                world_id=f"qual_{d_band}_{reg}",
                style_bank="elizabethan",
                seen_canonical_hashes=seen,
            )
            assert w["canonical_csp_sha256"] not in sealed_hashes, "Sealed overlap!"
            span_by_band[d_band].append(int(w["graph_metrics"]["max_temporal_span"]))
            base_worlds.append((w, cert))

    # Render & audit all 9 x 4 styles x 3 ambiguities = 108 plays across all 3 narrative extractors
    extractors = {
        "surface_fast": extract_surface_fast,
        "paraphrase_unfiltered": extract_paraphrase_unfiltered,
        "evidence_grounded": extract_evidence_grounded,
    }
    stats: dict[str, dict[str, dict[str, list[float]]]] = {
        ex: {
            amb: {"p": [], "r": [], "f1": [], "rg_p": [], "rg_r": [], "exact": [], "cite_valid": [], "parse_ok": []}
            for amb in AMBIGUITIES
        }
        for ex in extractors
    }
    style_f1_evid: dict[str, list[float]] = {st: [] for st in STYLES}
    leak_count = 0
    total_plays = 0
    debug_misses: list[dict[str, Any]] = []

    for w_idx, (w, cert) in enumerate(base_worlds):
        for st_idx, st in enumerate(STYLES):
            for amb_idx, amb in enumerate(AMBIGUITIES):
                txt = render_stagecraft_v2(w, style=st, ambiguity=amb, seed=79000 + w_idx * 97 + st_idx * 13 + amb_idx)
                total_plays += 1
                if audit_narrative_zero_leakage(txt):
                    leak_count += 1
                for ex_name, ex_fn in extractors.items():
                    ext = ex_fn(txt)
                    sc = score_extraction_against_canonical(ext, w, rendered_text=txt)
                    b = stats[ex_name][amb]
                    b["p"].append(sc["overall"]["precision"])
                    b["r"].append(sc["overall"]["recall"])
                    b["f1"].append(sc["overall"]["f1"])
                    # Also track Rules + Terminal Goal precision/recall separately (not diluted by ~100 option atoms!)
                    cr = sc["by_category"]["cross_rules"]
                    tg = sc["by_category"]["terminal_goal"]
                    rg_tp = cr["tp"] + tg["tp"]
                    rg_fp = cr["fp"] + tg["fp"]
                    rg_fn = cr["fn"] + tg["fn"]
                    b["rg_p"].append(rg_tp / (rg_tp + rg_fp) if (rg_tp + rg_fp) > 0 else 1.0)
                    b["rg_r"].append(rg_tp / (rg_tp + rg_fn) if (rg_tp + rg_fn) > 0 else 1.0)
                    b["exact"].append(1.0 if sc["exact_csp_match"] else 0.0)
                    b["cite_valid"].append(sc["evidence_citation_validity_rate"])
                    b["parse_ok"].append(1.0 if sc["parse_complete"] else 0.0)
                    if ex_name == "evidence_grounded":
                        style_f1_evid[st].append(sc["overall"]["f1"])
                        if not sc["exact_csp_match"] and len(debug_misses) < 10:
                            debug_misses.append({
                                "world_id": w["world_id"], "style": st, "ambiguity": amb,
                                "by_category": sc["by_category"], "warnings": ext["parse_warnings"][:5],
                            })

    def _mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 5) if xs else 0.0

    extraction_matrix = {
        ex: {
            amb: {k: _mean(v) for k, v in metrics.items()}
            for amb, metrics in amb_map.items()
        }
        for ex, amb_map in stats.items()
    }
    style_summary_evid = {st: _mean(vals) for st, vals in style_f1_evid.items()}
    mean_spans = {d: round(sum(v) / len(v), 3) for d, v in span_by_band.items()}

    # Qualification checks
    checks = {
        "isolation_signatures_clean": iso_audit["passed"],
        "zero_silent_repair_verified": zero_repair_audit["passed"],
        "zero_narrative_leakage": (leak_count == 0),
        "sealed_reserve_untouched_and_disjoint": sealed_meta["reserve_untouched"] and (sealed_meta["evaluated"] is False),
        "dep_distance_monotonic": (mean_spans["D1_local"] < mean_spans["D2_medium"] < mean_spans["D3_long"]),
        "verbatim_evidence_citations_100pct": all(
            extraction_matrix[ex][amb]["cite_valid"] == 1.0
            for ex in extractors for amb in AMBIGUITIES
        ),
        "evidence_grounded_f1_ge_099_all_ambiguities": all(
            extraction_matrix["evidence_grounded"][amb]["f1"] >= 0.99 for amb in AMBIGUITIES
        ),
        "surface_fast_genuine_fn_on_A1": extraction_matrix["surface_fast"]["A1_indirect"]["r"] < 0.92,
        "surface_fast_genuine_fp_and_fn_on_A2": (
            extraction_matrix["surface_fast"]["A2_noisy_rumor"]["p"] < 0.96
            and extraction_matrix["surface_fast"]["A2_noisy_rumor"]["r"] < 0.92
        ),
        "paraphrase_unfiltered_high_recall_A1_and_fp_A2": (
            extraction_matrix["paraphrase_unfiltered"]["A1_indirect"]["r"] >= 0.99
            and extraction_matrix["paraphrase_unfiltered"]["A2_noisy_rumor"]["rg_p"] < 0.85
            and extraction_matrix["paraphrase_unfiltered"]["A2_noisy_rumor"]["exact"] == 0.0
        ),
    }

    receipt = {
        "schema_version": "blc18.qualification_receipt.v1",
        "foundation_pin": "BLC-17 @ 4b929d250dcdbd9ca49999e07db029d6d41862b1",
        "sealed_reserve_audit": sealed_meta,
        "isolation_audit": iso_audit,
        "zero_silent_repair_audit": zero_repair_audit,
        "plays_audited": total_plays,
        "narrative_leaks_detected": leak_count,
        "dep_distance_mean_max_span": mean_spans,
        "extraction_matrix_by_ambiguity": extraction_matrix,
        "evidence_grounded_f1_by_style": style_summary_evid,
        "evidence_grounded_debug_misses": debug_misses,
        "qualification_checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    rec = run_qualification()
    print(json.dumps({
        "all_checks_passed": rec["all_checks_passed"],
        "qualification_checks": rec["qualification_checks"],
        "dep_distance_mean_max_span": rec["dep_distance_mean_max_span"],
        "extraction_matrix_by_ambiguity": rec["extraction_matrix_by_ambiguity"],
        "evidence_grounded_f1_by_style": rec["evidence_grounded_f1_by_style"],
        "evidence_grounded_debug_misses": rec["evidence_grounded_debug_misses"],
        "zero_silent_repair_audit": rec["zero_silent_repair_audit"],
    }, indent=2))
    sys.exit(0 if rec["all_checks_passed"] else 1)
