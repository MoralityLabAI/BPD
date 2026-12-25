#!/usr/bin/env python3
"""Build consolidated BLC-16 MAM-02 3D Frontier, Cold-vs-Amortized Cost, Calibration,
and EvalMath Preflight Summary across all 5 evaluation domains (CPU-Only).

Reads verified receipts from:
  - receipts/counterexamples_verified.json
  - receipts/published_ebr_vs_trm/published_ebr_vs_trm_summary.json
  - receipts/synthetic_complementarity/synthetic_complementarity_summary.json

Measures cold static peer/verifier table initialization cost for 9x9 Sudoku and GC10,
evaluates cold (Q=1) and amortized (Q=16, 64, 1024) complete compute costs, and writes:
  - receipts/mam02_frontier_consolidated.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc16.mam02_frontier import verify_mam02_rational_witness  # noqa: E402


def _measure_sudoku9_cold_setup_ms(reps: int = 50) -> float:
    """Measure cold peer-neighborhood & unit table construction for 9x9 Sudoku."""
    t0 = time.perf_counter()
    for _ in range(reps):
        units = (
            [[r * 9 + c for c in range(9)] for r in range(9)]
            + [[r * 9 + c for r in range(9)] for c in range(9)]
            + [
                [(br + dr) * 9 + (bc + dc) for dr in range(3) for dc in range(3)]
                for br in (0, 3, 6)
                for bc in (0, 3, 6)
            ]
        )
        peers = [set() for _ in range(81)]
        for u in units:
            su = set(u)
            for cell in u:
                peers[cell] |= su
        for i in range(81):
            peers[i].discard(i)
    return (time.perf_counter() - t0) * 1000.0 / reps


def _measure_gc10_cold_setup_ms(reps: int = 200) -> float:
    """Measure cold adjacency-index setup for 10-vertex 3-coloring verifier."""
    t0 = time.perf_counter()
    for _ in range(reps):
        _ = [(u, v) for u in range(10) for v in range(u + 1, 10)]
    return (time.perf_counter() - t0) * 1000.0 / reps


def _extract_frontier_table(frontier_obj: dict[str, Any], extra_cold_setup_ms: dict[str, float] | None = None) -> dict[str, Any]:
    rows = []
    for name, c in frontier_obj["candidates"].items():
        mF = c["mean_F"]
        keys = list(frontier_obj["coord_names"])
        u_val = float(mF[keys[0]])
        a_val = float(mF[keys[1]])
        cost_base = -float(mF[keys[2]])
        setup = float((extra_cold_setup_ms or {}).get(name, 0.0))
        rows.append(
            {
                "candidate": name,
                "feasible": bool(c["feasible"]),
                "n_roots": int(c["n_roots"]),
                "verified_solution_rate": round(u_val, 5),
                "one_minus_false_consistency": round(a_val, 5),
                "false_consistency_error": round(1.0 - a_val, 5),
                "complete_cost_ms_base": round(cost_base, 5),
                "complete_cost_ms_cold_Q1": round(cost_base + setup, 5),
                "complete_cost_ms_amort_Q16": round(cost_base + setup / 16.0, 5),
                "complete_cost_ms_amort_Q64": round(cost_base + setup / 64.0, 5),
                "complete_cost_ms_amort_Q1024": round(cost_base + setup / 1024.0, 5),
                "point_globally_nondominated": bool(c["point_globally_nondominated"]),
                "certified_globally_nondominated": bool(c["certified_globally_nondominated"]),
                "certified_local_frontier": bool(c["local_neighborhood"]["certified_local_frontier"]),
                "local_neighborhood_size": int(c["local_neighborhood"]["neighborhood_size"]),
                "certified_dominated_by": list(c["certified_dominated_by"]),
                "unresolved_comparisons": list(c["unresolved_comparisons"]),
            }
        )
    return {
        "n_roots": int(next(iter(frontier_obj["candidates"].values()))["n_roots"]),
        "coord_names": list(frontier_obj["coord_names"]),
        "alpha_simultaneous": float(frontier_obj["alpha_simultaneous"]),
        "n_pairwise_comparisons": len(frontier_obj["pairwise_simultaneous_differences"]),
        "point_global_frontier": list(frontier_obj["point_global_frontier"]),
        "certified_global_frontier": list(frontier_obj["certified_global_frontier"]),
        "candidates": rows,
    }


def main() -> int:
    ce = json.loads((THIS_DIR / "receipts" / "counterexamples_verified.json").read_text(encoding="utf-8"))
    pub = json.loads((THIS_DIR / "receipts" / "published_ebr_vs_trm" / "published_ebr_vs_trm_summary.json").read_text(encoding="utf-8"))
    syn = json.loads((THIS_DIR / "receipts" / "synthetic_complementarity" / "synthetic_complementarity_summary.json").read_text(encoding="utf-8"))

    assert ce["all_assertions_passed"] is True
    assert verify_mam02_rational_witness()["exact_rational_witness_verified"] is True

    s9_cold = _measure_sudoku9_cold_setup_ms()
    gc10_cold = _measure_gc10_cold_setup_ms()

    s9_extra = {
        "ebr_n2_exact_verified": s9_cold,
        "blc15_gprop_plus_ebr_verified": s9_cold,
        "exact_sym_gprop_fp": s9_cold,
        "exact_sym_mrv_cap500": s9_cold,
        "exact_sym_mrv_unbounded": s9_cold,
    }
    gc10_extra = {"exact_symbolic_solver": gc10_cold}

    # Consolidate all 12 frozen EvalMath preflight runs
    evalmath_ledger = []
    for k, ev in pub["sudoku9_audit"]["diagnostic_complementarity"]["evalmath"].items():
        evalmath_ledger.append(
            {
                "domain": "published_ebr_sudoku9",
                "contrast": k,
                "n_roots": pub["sudoku9_audit"]["diagnostic_complementarity"]["n_eval_boards"],
                "mean_pilot_effect": round(float(ev["mean_pilot_effect"]), 6),
                "upper_sham_quantile": ev["upper_sham_quantile"],
                "mechanistic_variation_floor": ev["mechanistic_variation_floor"],
                "verdict": ev["verdict"],
                "statistical_gate": ev["statistical_gate"],
                "confirmation_authorized": bool(ev["confirmation_authorized"]),
            }
        )
    for fam in ("sudoku4", "latin6_csp", "graph_3color"):
        fobj = syn["families"][fam]
        for k, ev in fobj["diagnostic_complementarity"]["evalmath"].items():
            evalmath_ledger.append(
                {
                    "domain": f"synthetic_{fam}",
                    "contrast": k,
                    "n_roots": int(fobj["n_eval_roots"]),
                    "mean_pilot_effect": round(float(ev["mean_pilot_effect"]), 6),
                    "upper_sham_quantile": ev["upper_sham_quantile"],
                    "mechanistic_variation_floor": ev["mechanistic_variation_floor"],
                    "verdict": ev["verdict"],
                    "statistical_gate": ev["statistical_gate"],
                    "confirmation_authorized": bool(ev["confirmation_authorized"]),
                }
            )

    assert all(not r["confirmation_authorized"] for r in evalmath_ledger)
    assert all(r["statistical_gate"] == "BLOCKED" for r in evalmath_ledger)

    # Calibration summary across all 4 diagnostic complementarity domains
    calibration_summary = {
        "published_ebr_sudoku9": pub["sudoku9_audit"]["diagnostic_complementarity"]["calibration"],
        "synthetic_sudoku4": syn["families"]["sudoku4"]["diagnostic_complementarity"]["calibration"],
        "synthetic_latin6_csp": syn["families"]["latin6_csp"]["diagnostic_complementarity"]["calibration"],
        "synthetic_graph_3color": syn["families"]["graph_3color"]["diagnostic_complementarity"]["calibration"],
    }

    out = {
        "schema": "blc16.mam02_frontier_consolidated.v1",
        "mam02_pr_commit": "dc5a0d28b731c2d25cfff02d5b08ec0062767577",
        "evalmath_preflight_blob_sha1": "bc45006d675378ab963aae42dd3270939e25e150",
        "mam02_rational_witness_verified": True,
        "counterexamples_all_passed": True,
        "confirmation_authorized": False,
        "total_independent_unseen_roots": (
            int(pub["sudoku9_audit"]["roster_summary"]["n_eval"])
            + int(pub["graph_coloring_10_audit"]["n_graphs"])
            + int(syn["total_unseen_eval_roots"])
        ),
        "cold_setup_costs_ms": {
            "sudoku9_peer_units_table": round(s9_cold, 5),
            "gc10_edge_index_table": round(gc10_cold, 5),
            "sudoku4_peer_table": syn["families"]["sudoku4"]["timings_ms"]["cold_peer_index_setup_ms"],
            "latin6_peer_table": syn["families"]["latin6_csp"]["timings_ms"]["cold_peer_index_setup_ms"],
            "graph3c_adj_index": syn["families"]["graph_3color"]["timings_ms"]["cold_peer_index_setup_ms"],
            "blc15_reference_inverse_table_amortization": {
                "source_commit": "31e5f577ef8c9a106d24741989dbd93d6536c25f",
                "rule": "Per BLC-15 compute_accounting.py, exact inverse-table cold build amortizes below single neural step once Q >= Q* = ceil(T_build / (T_fwd_step - T_lookup))",
            },
        },
        "frontiers": {
            "published_sudoku9_N72": _extract_frontier_table(pub["sudoku9_audit"]["mam02_frontier"], s9_extra),
            "published_gc10_N64": _extract_frontier_table(pub["graph_coloring_10_audit"]["mam02_frontier"], gc10_extra),
            "synthetic_sudoku4_cold_Q1_N96": _extract_frontier_table(syn["families"]["sudoku4"]["mam02_frontier_cold_Q1"]),
            "synthetic_sudoku4_amortized_Q64_N96": _extract_frontier_table(syn["families"]["sudoku4"]["mam02_frontier_amortized_Q64"]),
            "synthetic_latin6_cold_Q1_N96": _extract_frontier_table(syn["families"]["latin6_csp"]["mam02_frontier_cold_Q1"]),
            "synthetic_latin6_amortized_Q64_N96": _extract_frontier_table(syn["families"]["latin6_csp"]["mam02_frontier_amortized_Q64"]),
            "synthetic_graph3c_cold_Q1_N96": _extract_frontier_table(syn["families"]["graph_3color"]["mam02_frontier_cold_Q1"]),
            "synthetic_graph3c_amortized_Q64_N96": _extract_frontier_table(syn["families"]["graph_3color"]["mam02_frontier_amortized_Q64"]),
        },
        "cold_vs_amortized_frontier_flip_witness": {
            "domain": "synthetic_sudoku4_N96",
            "cold_Q1_certified_global_frontier": list(syn["families"]["sudoku4"]["mam02_frontier_cold_Q1"]["certified_global_frontier"]),
            "amortized_Q64_certified_global_frontier": list(syn["families"]["sudoku4"]["mam02_frontier_amortized_Q64"]["certified_global_frontier"]),
            "explanation": (
                "At cold Q=1, exact_symbolic_solver pays 1.3173 ms peer-table setup (total 1.3471 ms), so "
                "MiniRNN (U=1.0, 1-FC=1.0, 0.1121 ms) certified-dominates cold exact_symbolic_solver. "
                "Once setup amortizes over Q=64 queries (total 0.0504 ms), exact_symbolic_solver flips to "
                "sole certified global frontier member, dominating MiniRNN."
            ),
        },
        "calibration_summary": calibration_summary,
        "evalmath_preflight_ledger": evalmath_ledger,
    }

    out_path = THIS_DIR / "receipts" / "mam02_frontier_consolidated.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote consolidated MAM-02 report -> {out_path} (total unseen roots={out['total_independent_unseen_roots']}, EvalMath runs={len(evalmath_ledger)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
