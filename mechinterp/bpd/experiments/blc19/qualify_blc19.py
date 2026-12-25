#!/usr/bin/env python3
"""BLC-19 Qualification Gate: Zero-Familiarity Collapse, Multi-Span Provenance & Ablation Orthogonality.

Must pass 100% BEFORE freezing evaluation conditions or launching the 64-root benchmark.
Outputs: `mechinterp/bpd/experiments/blc19/receipts/qualification/blc19_qualification_receipt.json`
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
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import generate_distance_controlled_world
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    grade_end_to_end_stage3,
    resolve_blc_hard_on_extracted,
    resolve_exact_on_extracted,
)
from mechinterp.bpd.experiments.blc19.stagecraft_comp_extractors import (
    extract_comp_full,
    extract_comp_no_chaining,
    extract_comp_no_epistemic,
    extract_comp_no_temporal,
    extract_frozen_blc18_evidence,
    extract_frozen_blc18_surface,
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
OUT_PATH = BLC19_DIR / "receipts" / "qualification" / "blc19_qualification_receipt.json"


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


def main() -> int:
    sealed_hashes, sealed_meta = load_blc17_sealed_blocklist()
    seen = set(sealed_hashes)

    # 1. Signature isolation audit
    forbidden = {"canonical_world", "world", "oracle_cert", "cert", "solutions", "x_star"}
    extractors = {
        "frozen_blc18_surface": extract_frozen_blc18_surface,
        "frozen_blc18_evidence": extract_frozen_blc18_evidence,
        "stateless_lexical": extract_stateless_lexical,
        "comp_no_chaining": extract_comp_no_chaining,
        "comp_no_epistemic": extract_comp_no_epistemic,
        "comp_no_temporal": extract_comp_no_temporal,
        "comp_full": extract_comp_full,
    }
    sig_violations = []
    for name, fn in extractors.items():
        bad = set(inspect.signature(fn).parameters.keys()) & forbidden
        if bad:
            sig_violations.append(f"{name}: {bad}")

    # 2. Generate 6 fresh qualification worlds (2 UNIQUE, 2 MULTIPLE, 2 UNSAT) rendered across
    #    5 composition regimes x 2 linguistic families = 60 compositional plays!
    worlds = []
    for idx, reg in enumerate(("UNIQUE", "MULTIPLE", "UNSAT", "UNIQUE", "MULTIPLE", "UNSAT")):
        w, cert = generate_distance_controlled_world(
            G=8, T=4, K=3, W=2,
            dep_distance=("D1_local", "D2_medium", "D3_long")[idx % 3],
            target_regime=reg,
            seed=190100 + idx * 97,
            world_id=f"qual19_{idx}_{reg[:3]}",
            style_bank=STYLES[idx % 4],
            seen_canonical_hashes=seen,
        )
        worlds.append((w, cert, STYLES[idx % 4]))

    stats: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {
        ex: {
            lf: {
                cr: {"p": [], "r": [], "f1": [], "rg_p": [], "rg_r": [], "exact": [], "parse_ok": [], "chain_valid": [], "mean_spans": []}
                for cr in COMPOSITION_REGIMES
            }
            for lf in LINGUISTIC_FAMILIES
        }
        for ex in extractors
    }
    leak_count = 0
    debug_misses = []
    total_plays = 0

    for w_i, (w, cert, st) in enumerate(worlds):
        for lf_i, lf in enumerate(LINGUISTIC_FAMILIES):
            for cr_i, cr in enumerate(COMPOSITION_REGIMES):
                txt, rmeta = render_stagecraft_compositional(
                    w, composition_regime=cr, linguistic_family=lf, style=st,
                    seed=190500 + w_i * 131 + lf_i * 31 + cr_i * 7,
                )
                total_plays += 1
                if audit_narrative_zero_leakage(txt):
                    leak_count += 1
                for ex_name, ex_fn in extractors.items():
                    ext = ex_fn(txt)
                    sc = score_compositional_extraction(ext, w, rendered_text=txt)
                    b = stats[ex_name][lf][cr]
                    b["p"].append(sc["overall"]["precision"])
                    b["r"].append(sc["overall"]["recall"])
                    b["f1"].append(sc["overall"]["f1"])
                    c_r = sc["by_category"]["cross_rules"]
                    t_g = sc["by_category"]["terminal_goal"]
                    tp, fp, fn = c_r["tp"] + t_g["tp"], c_r["fp"] + t_g["fp"], c_r["fn"] + t_g["fn"]
                    b["rg_p"].append(tp / (tp + fp) if (tp + fp) > 0 else 1.0)
                    b["rg_r"].append(tp / (tp + fn) if (tp + fn) > 0 else 1.0)
                    b["exact"].append(1.0 if sc["exact_csp_match"] else 0.0)
                    b["parse_ok"].append(1.0 if sc["parse_complete"] else 0.0)
                    b["chain_valid"].append(sc["multi_span_chain_validity_rate"])
                    b["mean_spans"].append(sc["mean_spans_per_rule"])
                    if ex_name == "comp_full" and not sc["exact_csp_match"] and len(debug_misses) < 8:
                        debug_misses.append({
                            "world_id": w["world_id"], "lf": lf, "cr": cr,
                            "by_category": sc["by_category"], "warnings": ext["parse_warnings"][:4],
                        })

    # 3. Synthetic Zero-Silent-Repair check on C4_full_compositional + L_unseen
    zsr_fp_unsat = zsr_fn_fc = 0
    for idx in range(4):
        w_s, cert_s = generate_distance_controlled_world(
            6, 4, 3, 2, dep_distance="D2_medium", target_regime="UNIQUE",
            seed=190900 + idx * 29, world_id=f"qual19_zsr_fp_{idx}", seen_canonical_hashes=seen
        )
        txt_s, _ = render_stagecraft_compositional(w_s, composition_regime="C4_full_compositional", linguistic_family="L_unseen", seed=190900 + idx)
        ext = extract_comp_full(txt_s)
        x_star = cert_s["solutions"][0]
        ext_fp = copy.deepcopy(ext)
        ext_fp["cross_scene_constraints"].append({
            "rule_id": "ZSR_FP", "kind": "pair_forbid", "domain": "order",
            "source_encounter": 0, "source_option": int(x_star[0]),
            "target_encounter": 1, "target_option": int(x_star[1]),
            "evidence_confidence": 0.96,
        })
        if resolve_exact_on_extracted(ext_fp)["status"] == "UNSAT" and resolve_blc_hard_on_extracted(ext_fp)["status"] == "UNSAT":
            zsr_fp_unsat += 1

    fn_tested = 0
    for idx in range(12):
        if fn_tested >= 4:
            break
        w_u, cert_u = generate_distance_controlled_world(
            6, 4, 3, 2, dep_distance="D2_medium", target_regime="UNSAT",
            seed=190950 + idx * 31, world_id=f"qual19_zsr_fn_{idx}", seen_canonical_hashes=seen
        )
        txt_u, _ = render_stagecraft_compositional(w_u, composition_regime="C4_full_compositional", linguistic_family="L_unseen", seed=190950 + idx)
        ext_fn = extract_comp_full(txt_u)
        ext_fn["cross_scene_constraints"] = []
        ext_fn["terminal_goal"] = {"required_prop_holders": {}, "required_actor_knowledge": {}, "required_actor_locations": {}, "required_spools": [], "forbidden_spools": []}
        r_ex = resolve_exact_on_extracted(ext_fn)
        if r_ex["status"] == "SAT":
            fn_tested += 1
            sc = score_compositional_extraction(ext_fn, w_u, None)
            g3 = grade_end_to_end_stage3(w_u, cert_u, sc, r_ex)
            if g3["verified_completion"] == 0.0 and g3["false_consistency"] == 1.0:
                zsr_fn_fc += 1

    def _m(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 5) if xs else 0.0

    matrix = {
        ex: {
            lf: {cr: {k: _m(v) for k, v in m_d.items()} for cr, m_d in cr_map.items()}
            for lf, cr_map in lf_map.items()
        }
        for ex, lf_map in stats.items()
    }

    checks = {
        "isolation_signatures_clean": len(sig_violations) == 0,
        "zero_narrative_leakage": leak_count == 0,
        "sealed_reserve_untouched": sealed_meta["reserve_untouched"] and (sealed_meta["evaluated"] is False),
        "zero_silent_repair_verified": (zsr_fp_unsat == 4 and fn_tested == 4 and zsr_fn_fc == 4),
        "frozen_blc18_collapses_on_L_unseen_0pct_exact": all(
            matrix["frozen_blc18_evidence"]["L_unseen"][cr]["exact"] == 0.0 for cr in COMPOSITION_REGIMES
        ),
        "frozen_blc18_fails_compositional_even_on_L_seen": all(
            matrix["frozen_blc18_evidence"]["L_seen"][cr]["exact"] == 0.0
            for cr in ("C1_indirect_obligation", "C2_contradictory_testimony", "C3_temporal_exception", "C4_full_compositional")
        ),
        "stateless_lexical_solves_C0_but_fails_C1_C2_C3_C4": (
            matrix["stateless_lexical"]["L_unseen"]["C0_direct_novel"]["exact"] == 1.0
            and all(
                matrix["stateless_lexical"]["L_unseen"][cr]["exact"] == 0.0
                for cr in ("C1_indirect_obligation", "C2_contradictory_testimony", "C3_temporal_exception", "C4_full_compositional")
            )
        ),
        "ablation_orthogonality_C1_C2_C3": (
            matrix["comp_no_chaining"]["L_unseen"]["C1_indirect_obligation"]["exact"] == 0.0
            and matrix["comp_no_chaining"]["L_unseen"]["C2_contradictory_testimony"]["exact"] == 1.0
            and matrix["comp_no_epistemic"]["L_unseen"]["C2_contradictory_testimony"]["exact"] == 0.0
            and matrix["comp_no_epistemic"]["L_unseen"]["C1_indirect_obligation"]["exact"] == 1.0
            and matrix["comp_no_temporal"]["L_unseen"]["C3_temporal_exception"]["exact"] == 0.0
            and matrix["comp_no_temporal"]["L_unseen"]["C1_indirect_obligation"]["exact"] == 1.0
        ),
        "comp_full_exact_100pct_and_multi_span_provenance_valid": (
            all(matrix["comp_full"][lf][cr]["exact"] == 1.0 for lf in LINGUISTIC_FAMILIES for cr in COMPOSITION_REGIMES)
            and all(matrix["comp_full"][lf][cr]["chain_valid"] == 1.0 for lf in LINGUISTIC_FAMILIES for cr in COMPOSITION_REGIMES)
            and matrix["comp_full"]["L_unseen"]["C4_full_compositional"]["mean_spans"] >= 1.5
        ),
    }

    receipt = {
        "schema_version": "blc19.qualification_receipt.v1",
        "foundation_pin": "BLC-18 @ a578c5dc90e6339a92a7d5dc0e2d77f2d1e8810c",
        "frozen_blc18_extractor_sha256": get_frozen_blc18_extractor_sha256(),
        "sealed_reserve_audit": sealed_meta,
        "plays_audited": total_plays,
        "narrative_leaks_detected": leak_count,
        "zero_silent_repair": {"fp_exact_and_blc_unsat": zsr_fp_unsat, "fn_stage3_fc": zsr_fn_fc},
        "extraction_matrix": matrix,
        "comp_full_debug_misses": debug_misses,
        "qualification_checks": checks,
        "all_checks_passed": all(checks.values()),
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(json.dumps({
        "all_checks_passed": receipt["all_checks_passed"],
        "qualification_checks": checks,
        "L_unseen_exact_match": {ex: {cr: matrix[ex]["L_unseen"][cr]["exact"] for cr in COMPOSITION_REGIMES} for ex in extractors},
        "L_seen_exact_match_frozen_blc18": {cr: matrix["frozen_blc18_evidence"]["L_seen"][cr]["exact"] for cr in COMPOSITION_REGIMES},
        "comp_full_L_unseen_mean_spans": {cr: matrix["comp_full"]["L_unseen"][cr]["mean_spans"] for cr in COMPOSITION_REGIMES},
        "comp_full_debug_misses": debug_misses,
    }, indent=2))
    return 0 if receipt["all_checks_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
