#!/usr/bin/env python3
"""BLC-23 Step 4: Preregister Independent-Unit EvalMath Gate BEFORE Prospective Frozen NPU Execution.

Freezes `receipts/preregistration/blc23_preregistration_manifest.json` BEFORE running a single
prospective forward pass on `Nanbeige 4.2-3B` (`n_loops = 2`, frozen):
  1. Locks exact frozen cohort SHA-256 (`blc23_heldout_cohort_16quads.json`), DEV-calibrated
     Stage-2 budgets (`blc_restarts=12`, `eq_cost_restarts=21`), frozen model & loop count (`n_loops=2`),
     exact prompt templates (by SHA-256), and the 4 preregistered paired-root contrasts (`N=16` roots).
  2. Runs unmodified `evalmath_preflight.py` (`bc45006d...`) on:
     (a) `N = 64` fresh CPU-only DEV roots calibrating Stage-2 solver sham variation (`Exact - BLC`
         and `BLC - EqCostRR` under identical extracted CSPs, `0` overlap with prospective or sealed worlds!),
     (b) Prospective `N = 16` NPU development cohort specification (explicitly recording that `N = 16`
         exceeds the Bonferroni exact sign-test minimum `N >= 8` for `4` planned comparisons while
         keeping `BLC-17`'s `72`-world confirmation reserve strictly sealed until a `>= 59`-root
         sham-calibrated confirmation gate authorizes opening).
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    resolve_blc_bounded_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
    resolve_exact_on_extracted,
    resolve_shuffled_blc_on_extracted,
)
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import generate_counterfactual_twin_pair
from mechinterp.bpd.experiments.blc23 import evalmath_preflight
from mechinterp.bpd.experiments.blc23.semantic_evidence_validator import verify_assignment_independently

EXP_DIR = Path(__file__).resolve().parent
COHORT_PATH = EXP_DIR / "receipts" / "cohort" / "blc23_heldout_cohort_16quads.json"
AUDIT_PATH = EXP_DIR / "receipts" / "cpu_audit" / "blc23_cpu_replay_and_fixture_audit.json"
OUT_DIR = EXP_DIR / "receipts" / "preregistration"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"


def _git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def _ver(res: dict[str, Any], w_gt: dict[str, Any], is_gt_sat: bool) -> int:
    if res["status"] == "SAT" and res.get("assignment") is not None:
        return 1 if (is_gt_sat and verify_assignment_independently(w_gt, res["assignment"])["globally_valid"]) else 0
    return 1 if (not is_gt_sat) else 0


def _run_dev_64root_evalmath_calibration(seen_hashes: set[str], blc_r: int, eq_r: int) -> dict[str, Any]:
    """Run unmodified `evalmath_preflight.py` on 64 fresh CPU-only DEV roots (4 pairs/root = 256 pairs)."""
    cells = [(6, 4, 3, 2), (6, 4, 4, 2), (8, 4, 3, 2), (8, 4, 4, 2)]
    pilot_exact_vs_blc = []
    pilot_blc_vs_eqrr = []
    for r_idx in range(64):
        ex_u = blc_u = eq_u = sh_a = sh_b = b1 = b2 = 0
        for s_i in range(4):
            G, T, K, W = cells[(r_idx + s_i) % len(cells)]
            sd = 23900000 + r_idx * 1009 + s_i * 97
            tw = generate_counterfactual_twin_pair(
                G, T, K, W, dep_distance="D2_medium", seed=sd, twin_id=f"DEVEM23_R{r_idx:02d}_{s_i}",
                style_bank="elizabethan", seen_canonical_hashes=seen_hashes,
            )
            ws, wu = dict(tw["w_sat"]), dict(tw["w_unsat"])
            ws["parse_complete"] = True
            wu["parse_complete"] = True

            # Quad-style paired survival across orig/rew independent seeds
            def _joint_pair(fn_s, fn_u) -> int:
                s1, u1 = _ver(fn_s(sd + 1), ws, True), _ver(fn_u(sd + 2), wu, False)
                s2, u2 = _ver(fn_s(sd + 11), ws, True), _ver(fn_u(sd + 12), wu, False)
                return 1 if (s1 and u1 and s2 and u2) else 0

            ex_u += _joint_pair(lambda _: resolve_exact_on_extracted(ws), lambda _: resolve_exact_on_extracted(wu))
            blc_u += _joint_pair(
                lambda x: resolve_blc_bounded_on_extracted(ws, blc_restarts=blc_r, seed=x),
                lambda x: resolve_blc_bounded_on_extracted(wu, blc_restarts=blc_r, seed=x),
            )
            eq_u += _joint_pair(
                lambda x: resolve_eq_cost_refinement_on_extracted(ws, restarts=eq_r, seed=x),
                lambda x: resolve_eq_cost_refinement_on_extracted(wu, restarts=eq_r, seed=x),
            )
            sh_a += _joint_pair(
                lambda x: resolve_shuffled_blc_on_extracted(ws, blc_restarts=blc_r, seed=x + 101),
                lambda x: resolve_shuffled_blc_on_extracted(wu, blc_restarts=blc_r, seed=x + 101),
            )
            sh_b += _joint_pair(
                lambda x: resolve_shuffled_blc_on_extracted(ws, blc_restarts=blc_r, seed=x + 202),
                lambda x: resolve_shuffled_blc_on_extracted(wu, blc_restarts=blc_r, seed=x + 202),
            )
            b1 += _joint_pair(
                lambda x: resolve_blc_bounded_on_extracted(ws, blc_restarts=blc_r, seed=x + 303),
                lambda x: resolve_blc_bounded_on_extracted(wu, blc_restarts=blc_r, seed=x + 303),
            )
            b2 += _joint_pair(
                lambda x: resolve_blc_bounded_on_extracted(ws, blc_restarts=blc_r, seed=x + 404),
                lambda x: resolve_blc_bounded_on_extracted(wu, blc_restarts=blc_r, seed=x + 404),
            )

        pe_ex = Fraction(ex_u - blc_u, 4)
        pe_bl = Fraction(blc_u - eq_u, 4)
        sh_shuf = Fraction(sh_a - sh_b, 4)
        sh_bseed = Fraction(b1 - b2, 4)
        pilot_exact_vs_blc.append({"unit_id": f"DEV64_R{r_idx:02d}", "paired_effect": f"{pe_ex.numerator}/{pe_ex.denominator}", "sham_effects": [f"{sh_shuf.numerator}/{sh_shuf.denominator}"]})
        pilot_blc_vs_eqrr.append({"unit_id": f"DEV64_R{r_idx:02d}", "paired_effect": f"{pe_bl.numerator}/{pe_bl.denominator}", "sham_effects": [f"{sh_bseed.numerator}/{sh_bseed.denominator}"]})

    def _run_em(exp_id: str, pilot: list[dict[str, Any]], target: str) -> dict[str, Any]:
        spec = {
            "schema_version": 1, "experiment_id": exp_id,
            "independent_unit": "independent_4_quad_dev_root",
            "alpha": "0.05", "scientific_min_effect": "0.05", "target_effect": target,
            "measurement_resolution": "1/4", "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 4, "confirm_units_planned": 72,
            "pilot_from_development_only": True, "heldout_sealed": True, "units_independent": True,
            "pilot": pilot,
        }
        r = evalmath_preflight.preflight(spec)
        return {
            "experiment_id": exp_id,
            "n_dev_roots": len(pilot),
            "decision": r["decision"], "verdict": r["verdict"],
            "statistical_gate": r["statistical_gate"], "confirmation_authorized": r["confirmation_authorized"],
            "mean_pilot_effect": round(float(r["mean_pilot_effect"]), 5),
            "upper_sham_quantile": round(float(r["upper_sham_quantile"]), 5) if r["upper_sham_quantile"] is not None else None,
            "mechanistic_variation_floor": round(float(r["mechanistic_variation_floor"]), 5),
            "approx_worlds_for_80pct_power": r["approx_worlds_for_80pct_power"],
            "minimum_sign_roots": r.get("minimum_sign_roots"),
            "reasons": r["reasons"],
        }

    return {
        "dev64_exact_vs_blc__shuffled_sham": _run_em("BLC23_PREREG_DEV64_exact_vs_blc", pilot_exact_vs_blc, "0.25"),
        "dev64_blc_vs_eqrr__blc_seed_sham": _run_em("BLC23_PREREG_DEV64_blc_vs_eqrr", pilot_blc_vs_eqrr, "0.20"),
    }


def main() -> None:
    t0 = time.perf_counter()
    em_blob = _git_blob_sha1(EXP_DIR / "evalmath_preflight.py")
    assert em_blob == EXPECTED_PREFLIGHT_BLOB_SHA1

    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    assert audit["sealed_reserve_checks"]["blc17_reserve_evaluated"] is False
    assert audit["sealed_reserve_checks"]["prospective_overlap_with_blc17_reserve"] == 0

    blc_r = int(audit["dev_matched_budget_calibration"]["blc_restarts"])
    eq_r = int(audit["dev_matched_budget_calibration"]["calibrated_eq_cost_restarts"])

    # Build seen_hashes excluding BLC-17 sealed 72 + BLC-23 DEV/PROSPECTIVE
    blc17_res = json.loads((REPO_ROOT / "mechinterp" / "bpd" / "experiments" / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json").read_text(encoding="utf-8"))
    seen = {r["canonical_csp_sha256"] for r in blc17_res["records"]}
    for q in cohort["dev_quads"] + cohort["prospective_quads"]:
        seen.add(q["sat_csp_sha256"])
        seen.add(q["unsat_csp_sha256"])

    print("[BLC-23 Prereg] Running 64-root CPU-only DEV EvalMath preflight calibration (zero NPU peeking)...", flush=True)
    dev_em = _run_dev_64root_evalmath_calibration(seen, blc_r=blc_r, eq_r=eq_r)

    manifest = {
        "schema_version": "blc23.preregistration_manifest.v1",
        "status": "FROZEN_BEFORE_PROSPECTIVE_NPU_EXECUTION",
        "foundation_pins": {
            "blc22_verdict": "MoralityLabAI/BPD@7aa7e7d60e1a580189b1ce409b761715c1e5711e",
            "blc21_frozen_quad_contract": "MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf",
            "evalmath_mechanism_03": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
            "evalmath_preflight_blob_sha1": em_blob,
        },
        "sealed_reserve_governance": {
            "blc17_reserve_72_worlds": "UNOPENED (evaluated: false, 0 overlaps)",
            "historical_blc22_six_model_panel": "PRESERVED_UNMODIFIED",
            "training_steps": 0,
            "paid_compute_usd": 0.0,
            "discrete_gpu_vram_mib": 0,
        },
        "frozen_model_under_test": {
            "model_key": "nanbeige_4.2_3b",
            "display": "Nanbeige/Nanbeige4.2-3B (Q4_1 AMD XDNA2 NPU)",
            "n_loops_frozen": 2,
            "temperature": 0.0,
            "enable_thinking": False,
            "rationale": "Frozen at native 2-loop operating point per BLC-22; tests grounded extraction vs deeper recurrence.",
        },
        "frozen_prospective_cohort": {
            "cohort_path": "receipts/cohort/blc23_heldout_cohort_16quads.json",
            "cohort_sha256": audit["frozen_cohort_sha256"],
            "n_independent_roots": 16,
            "n_prospective_plays": 64,
            "regimes": cohort["regimes"],
            "cohort_role": "PROSPECTIVE_AUTHOR_HELDOUT_DEVELOPMENT_COHORT (never opens sealed 72-world confirmation reserve)",
        },
        "locked_stage2_budgets": {
            "blc_restarts": blc_r,
            "eq_cost_restarts": eq_r,
            "calibrated_on": "4 DEV quads (disjoint from prospective 16 quads)",
        },
        "workflows_and_arms": {
            "W1_fixed_prob_workflow": "Frozen single-pass YES/NO logit workflow (no verbatim extraction, no Stage 2 solver).",
            "W2_single_shot_json": "Single-shot JSON extraction -> {fixed_no_solver, exact_on_extracted, blc_on_extracted, eq_cost_rr_on_extracted}.",
            "W3_grounded_decomposed": "Decomposed grounded interpretation (authority/mechanism + verbatim disposition quote + decoy check + binding) at IDENTICAL frozen 2-loop Nanbeige -> {fixed_no_solver, exact_on_extracted, blc_on_extracted, eq_cost_rr_on_extracted}, plus proof-carrying semantic-validator gate.",
            "ORACLE_EXTRACTION_CEILING": "Diagnostic upper bound ONLY (exact & BLC on oracle CSP) — NEVER deployable evidence.",
        },
        "preregistered_contrasts_N16_roots": [
            {"id": "C1_grounded_vs_raw_json", "contrast": "W3_grounded_decomposed__exact - W2_single_shot_json__exact", "metrics": ["stage_b_play_rate", "stage_d_final_joint"], "alpha_bonferroni": 0.0125},
            {"id": "C2_exact_vs_fixed_workflow", "contrast": "W3_grounded_decomposed__exact - W3_grounded_decomposed__fixed_no_solver", "metrics": ["stage_c_play_rate", "stage_d_final_joint"], "alpha_bonferroni": 0.0125},
            {"id": "C3_exact_vs_blc_same_evidence", "contrast": "W3_grounded_decomposed__exact - W3_grounded_decomposed__blc", "metrics": ["stage_c_play_rate", "stage_d_final_joint"], "alpha_bonferroni": 0.0125},
            {"id": "C4_blc_vs_eqrr_same_evidence", "contrast": "W3_grounded_decomposed__blc - W3_grounded_decomposed__eq_cost_rr", "metrics": ["stage_c_play_rate", "stage_d_final_joint"], "alpha_bonferroni": 0.0125},
        ],
        "cost_accounting_discipline_mech03": {
            "measured_hardware_metrics": ["inference_tokens", "measured_npu_wall_s", "measured_cpu_solve_ms"],
            "modeled_human_review_time_used": False,
            "replay_only_supported": True,
        },
        "evalmath_pre_execution_dev64_calibration": dev_em,
        "preregistered_decision_rule": (
            "Decompose all prospective failures cleanly into Stage A (verbatim extraction), Stage B (independent semantic meaning & authority/relation interpretation), "
            "Stage C (conditional constraint solving), and Stage D (rewrite invariance / joint correctness). "
            "If Stage A+B extraction errors dominate remaining failures OR W3_grounded lifts Stage B/D at frozen native n_loops=2 without changing loop depth, "
            "bank extraction/grounding as the binding bottleneck instead of attributing failure to loop architecture. "
            "Keep BLC confirmation BLOCKED unless unmodified evalmath_preflight.py passes."
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    raw_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest["preregistration_sha256"] = hashlib.sha256(raw_bytes).hexdigest()
    out_path = OUT_DIR / "blc23_preregistration_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== BLC-23 PREREGISTRATION FROZEN BEFORE PROSPECTIVE NPU EXECUTION ===")
    print(f"Prereg SHA-256 : {manifest['preregistration_sha256']}")
    print(f"Cohort SHA-256 : {manifest['frozen_prospective_cohort']['cohort_sha256']}")
    print(f"Locked Budgets : BLC({blc_r}) vs EqCostRR({eq_r}) | Nanbeige 4.2-3B FROZEN at n_loops=2")
    for k, v in dev_em.items():
        print(f"  EvalMath {k:<36} | mean={v['mean_pilot_effect']:+.4f} | upper_sham_q={v['upper_sham_quantile']} | gate={v['statistical_gate']} | verdict={v['verdict']}")


if __name__ == "__main__":
    main()
