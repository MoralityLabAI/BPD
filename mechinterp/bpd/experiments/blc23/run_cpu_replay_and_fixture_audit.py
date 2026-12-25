#!/usr/bin/env python3
"""BLC-23 Step 3: CPU Replay, Fixture Audit, Semantic-Validator Adversarial Proof & DEV Budget Lock.

Runs 100% on CPU BEFORE any prospective NPU inference:
  1. Verifies BLC-17 72-world reserve stays untouched (`evaluated: false`, 0 CSP hash overlaps) and
     `evalmath_preflight.py` matches SHA-256 `bc45006d675378ab963aae42dd3270939e25e150`.
  2. Generates & freezes the `4`-quad DEV split (`16` plays) and `16`-quad author-held-out
     prospective cohort (`64` plays across `H1–H4`), checking zero leakage, `0.000` prior-parser
     transfer (`1.000` abstention), and low lexical overlap vs `BLC-21 N1–N3` and `BLC-22 N4`.
  3. Adversarially verifies that `semantic_evidence_validator.py` validates MEANING — rejecting
     verbatim hash-matching Act-1 boilerplate, decoy spans, and self-contradictory quotes at `0%`!
  4. Calibrates matched Stage-2 solver budget (`eq_cost_restarts`) on DEV and records CPU
     diagnostic `ORACLE_EXTRACTION_CEILING` vs `fixed_no_solver` vs `BLC` vs `EqCostRR`.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    resolve_blc_bounded_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_extractors import extract_nested_evidence_ref
from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import (
    _jaccard,
    _scrub_entities,
    _structural_template_markers,
    _word_ngrams,
)
from mechinterp.bpd.experiments.blc23.author_heldout_cohort import HELDOUT_REGIMES, build_heldout_quad_cohort
from mechinterp.bpd.experiments.blc23.semantic_evidence_validator import (
    audit_stage_a_and_b,
    build_extracted_csp_for_stage2,
    grade_quad_four_stages,
    run_oracle_ceiling_solvers,
    run_stage2_solvers_on_extracted,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPT_COHORT = EXP_DIR / "receipts" / "cohort"
RECEIPT_AUDIT = EXP_DIR / "receipts" / "cpu_audit"
RECEIPT_COHORT.mkdir(parents=True, exist_ok=True)
RECEIPT_AUDIT.mkdir(parents=True, exist_ok=True)

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
BLC_RESTARTS = 12


def _git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def _lexical_sep_pair(items_a: list[tuple[str, dict[str, Any]]], items_b: list[tuple[str, dict[str, Any]]]) -> dict[str, float]:
    ng4_a: set[tuple[str, ...]] = set()
    ng4_b: set[tuple[str, ...]] = set()
    mk_a: set[str] = set()
    mk_b: set[str] = set()
    for t, w in items_a:
        ng4_a |= _word_ngrams(_scrub_entities(t, w), 4)
        mk_a |= _structural_template_markers(t)
    for t, w in items_b:
        ng4_b |= _word_ngrams(_scrub_entities(t, w), 4)
        mk_b |= _structural_template_markers(t)
    return {
        "scrubbed_4gram_jaccard": round(_jaccard(ng4_a, ng4_b), 5),
        "structural_marker_jaccard": round(_jaccard(mk_a, mk_b), 5),
    }


def _extract_gold_span(passage: str, regime: str, active: bool) -> str:
    """Deterministic gold operative span selector used ONLY for CPU validator sanity & diagnostic ceiling."""
    if regime == "H1_dispatch_vs_ledger":
        m = re.search(r"(WIRE 16:20 \(FLOOR STATUS\):.*?\.|Docket Closure:.*?\.)", passage)
        return m.group(1).strip() if m else passage[-180:]
    if regime == "H2_marginalia_vs_affidavit":
        m = re.search(r"(Late dress-rehearsal update \(Act III\):.*?(?:ignored\.|staging\.)|IT IS HEREBY (?:ORDERED|ATTESTED).*?\.)", passage)
        return m.group(1).strip() if m else passage[-180:]
    if regime == "H3_corroboration_prose":
        m = re.search(r"(Before curtain,.*?\.|Consequently,.*?\.|However,.*?\.|Verification of signatures before curtain.*?\.)", passage)
        return m.group(1).strip() if m else passage[:220]
    m = re.search(r"(Act Three operational update:.*?\.|Final Cue Standing \(Act Three\):.*?\.)", passage)
    return m.group(1).strip() if m else passage[:200]


def _extract_adversarial_act1_span(passage: str, regime: str) -> str:
    if regime == "H1_dispatch_vs_ledger":
        m = re.search(r"(WIRE 10:15 \(PROVISIONAL BAN\):.*?\.|Provisional Entry \(Act One\):.*?\.)", passage)
        return m.group(1).strip() if m else passage[:80]
    if regime == "H2_marginalia_vs_affidavit":
        m = re.search(r"(Prompter's margin note \(Act I\):.*?\.|WHEREAS an opening-act stipulation.*?;)", passage)
        return m.group(1).strip() if m else passage[:80]
    if regime == "H3_corroboration_prose":
        m = re.search(r"(Under house emergency rules,.*?\.|Governing quorum charter:.*?\.)", passage)
        return m.group(1).strip() if m else passage[:80]
    m = re.search(r"(Two conditional stage cues were registered in Act One:.*?\.|Trigger Mapping \(Act One\):.*?\.)", passage)
    return m.group(1).strip() if m else passage[:80]


def _extract_adversarial_decoy_span(passage: str, regime: str, semantic_meta: dict[str, Any]) -> str:
    if regime == "H1_dispatch_vs_ledger":
        m = re.search(r"(Dismissed Filing:.*?\.|a separate note from.*?zero effect\.|whereas the appended rumor.*?zero effect\.)", passage)
        return m.group(1).strip() if m else passage[-90:]
    if regime == "H2_marginalia_vs_affidavit":
        m = re.search(r"(EXPUNGED:.*?\.|Separately,.*?ignored\.|while the extra warning.*?ignored\.)", passage)
        return m.group(1).strip() if m else passage[-90:]
    if regime == "H3_corroboration_prose":
        m = re.search(r"(In contrast, the proposed restriction.*?void\.|Likewise, the separate proposal.*?void\.|whereas .*?declined to sign the claim about.*?\.)", passage)
        return m.group(1).strip() if m else passage[-90:]
    ad = re.escape(semantic_meta["decoy_alias"])
    m = re.search(rf"(the {ad} (?:was formally countermanded and deactivated|has been revoked and stands inactive|was likewise revoked and stands inactive)|whenever the {ad} is active,[^.]+\.)", passage)
    return m.group(1).strip() if m else passage[-90:]


def _calibrate_eq_cost_restarts(dev_quads: list[dict[str, Any]]) -> dict[str, Any]:
    """Calibrate EqCostRR restart count on DEV so wall-clock matches BLC(blc_restarts=12)."""
    sat_csps = []
    for q in dev_quads:
        c = dict(q["twin"]["w_sat"])
        c["parse_complete"] = True
        sat_csps.append(c)

    # Measure BLC(12) median time over 3 sweeps on DEV SAT worlds
    blc_times = []
    for rep in range(3):
        t0 = time.perf_counter()
        for i, c in enumerate(sat_csps):
            resolve_blc_bounded_on_extracted(c, blc_restarts=BLC_RESTARTS, seed=5000 + rep * 100 + i)
        blc_times.append((time.perf_counter() - t0) * 1000.0 / len(sat_csps))
    blc_ms = sorted(blc_times)[1]

    # Measure EqCostRR(10) to scale linearly, then refine
    rr_probe = []
    for rep in range(3):
        t0 = time.perf_counter()
        for i, c in enumerate(sat_csps):
            resolve_eq_cost_refinement_on_extracted(c, restarts=10, seed=6000 + rep * 100 + i)
        rr_probe.append((time.perf_counter() - t0) * 1000.0 / len(sat_csps))
    rr10_ms = max(0.01, sorted(rr_probe)[1])
    est = max(8, min(80, int(round(10.0 * blc_ms / rr10_ms))))

    # Measure final matched candidate
    rr_final = []
    for rep in range(3):
        t0 = time.perf_counter()
        for i, c in enumerate(sat_csps):
            resolve_eq_cost_refinement_on_extracted(c, restarts=est, seed=7000 + rep * 100 + i)
        rr_final.append((time.perf_counter() - t0) * 1000.0 / len(sat_csps))
    rr_ms = sorted(rr_final)[1]
    return {
        "blc_restarts": BLC_RESTARTS,
        "blc_dev_ms_per_sat_play": round(blc_ms, 4),
        "calibrated_eq_cost_restarts": est,
        "eq_cost_dev_ms_per_sat_play": round(rr_ms, 4),
    }


def main() -> None:
    # 1. Verify sealed reserves & frozen evalmath_preflight.py
    blc17_reserve_path = REPO_ROOT / "mechinterp" / "bpd" / "experiments" / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
    reserve_doc = json.loads(blc17_reserve_path.read_text(encoding="utf-8"))
    assert reserve_doc.get("evaluated") is False and len(reserve_doc["records"]) == 72, "BLC-17 reserve MUST remain evaluated: false!"
    reserve_hashes = {r["canonical_csp_sha256"] for r in reserve_doc["records"]}

    preflight_path = EXP_DIR / "evalmath_preflight.py"
    preflight_blob = _git_blob_sha1(preflight_path)
    assert preflight_blob == EXPECTED_PREFLIGHT_BLOB_SHA1, f"evalmath_preflight.py modified! {preflight_blob}"

    # Also gather BLC-22 corpus hashes to guarantee strict disjointness
    blc22_corpus_path = REPO_ROOT / "mechinterp" / "bpd" / "experiments" / "blc22" / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json"
    blc22_doc = json.loads(blc22_corpus_path.read_text(encoding="utf-8"))
    seen_hashes: set[str] = set(reserve_hashes)
    for q in blc22_doc["quads"]:
        seen_hashes.add(q["sat_csp_sha256"])
        seen_hashes.add(q["unsat_csp_sha256"])

    # 2. Generate DEV (4 quads = 16 plays) + Author-Held-Out Prospective Cohort (16 quads = 64 plays)
    dev_quads = build_heldout_quad_cohort(n_quads_per_regime=1, seed_base=230001, prefix="BLC23_DEV", seen_hashes=seen_hashes)
    prosp_quads = build_heldout_quad_cohort(n_quads_per_regime=4, seed_base=235001, prefix="BLC23_HOLD", seen_hashes=seen_hashes)

    # Confirm 0 overlap with BLC-17 reserve
    prosp_hashes = {q["sat_csp_sha256"] for q in prosp_quads} | {q["unsat_csp_sha256"] for q in prosp_quads}
    assert len(prosp_hashes & reserve_hashes) == 0, "Overlap with BLC-17 reserve!"
    assert len(prosp_quads) == 16 and len(dev_quads) == 4

    # 3. Prior deterministic parser transfer audit (`BLC-21 nested_evid_ref` must abstain 100%)
    parser_abst = 0
    total_plays = 0
    for q in prosp_quads:
        for side in ("orig", "rewrite"):
            for key in ("sat_passage", "unsat_passage"):
                total_plays += 1
                parsed = extract_nested_evidence_ref(q[side][key])
                if not parsed.get("parse_complete", False):
                    parser_abst += 1
    assert parser_abst == total_plays, f"Prior parser leaked onto author-held-out prose: {parser_abst}/{total_plays}"

    # 4. Linguistic separation vs BLC-21/22 N1-N3 & N4_dialogue_vs_tribunal
    n13_items = [
        (q[s][k], q["world_entities"]) for q in blc22_doc["quads"] if q["family"] == "structured_N1_N3"
        for s in ("orig", "rewrite") for k in ("sat_passage", "unsat_passage")
    ]
    n4_blc22_items = [
        (q[s][k], q["world_entities"]) for q in blc22_doc["quads"] if q["family"] == "indep_human_cross_genre"
        for s in ("orig", "rewrite") for k in ("sat_passage", "unsat_passage")
    ]
    lex_by_regime: dict[str, Any] = {}
    for reg in HELDOUT_REGIMES:
        orig_it = [(q["orig"][k], q["twin"]["w_sat"]) for q in prosp_quads if q["regime"] == reg for k in ("sat_passage", "unsat_passage")]
        rew_it = [(q["rewrite"][k], q["twin"]["w_sat"]) for q in prosp_quads if q["regime"] == reg for k in ("sat_passage", "unsat_passage")]
        lex_by_regime[reg] = {
            "orig_vs_N1N3": _lexical_sep_pair(n13_items, orig_it),
            "rew_vs_N1N3": _lexical_sep_pair(n13_items, rew_it),
            "orig_vs_rew_cross_genre": _lexical_sep_pair(orig_it, rew_it),
            "orig_vs_BLC22_N4": _lexical_sep_pair(n4_blc22_items, orig_it),
            "rew_vs_BLC22_N4": _lexical_sep_pair(n4_blc22_items, rew_it),
        }

    # 5. Adversarial Semantic-Evidence Validator Audit on all 64 prospective plays!
    adv_stats = {
        "CTRL_valid_semantic_span": {"stage_a": 0, "stage_b": 0, "self_contra": 0},
        "ADV_verbatim_act1_boilerplate": {"stage_a": 0, "stage_b": 0, "self_contra": 0},
        "ADV_verbatim_decoy_span": {"stage_a": 0, "stage_b": 0, "self_contra": 0},
        "ADV_self_contradictory_span": {"stage_a": 0, "stage_b": 0, "self_contra": 0},
        "ADV_ellipsis_splice": {"stage_a": 0, "stage_b": 0, "self_contra": 0},
    }
    for q in prosp_quads:
        reg = q["regime"]
        for side in ("orig", "rewrite"):
            meta = q[side]["semantic_meta"]
            for key, expect_b in (("sat_passage", False), ("unsat_passage", True)):
                txt = q[side][key]
                gold_q = _extract_gold_span(txt, reg, active=expect_b)
                act1_q = _extract_adversarial_act1_span(txt, reg)
                dec_q = _extract_adversarial_decoy_span(txt, reg, meta)
                spl_q = gold_q[:20] + " ... " + gold_q[-20:]

                cases = [
                    ("CTRL_valid_semantic_span", True, expect_b, gold_q),
                    ("ADV_verbatim_act1_boilerplate", True, expect_b, act1_q),
                    ("ADV_verbatim_decoy_span", True, expect_b, dec_q),
                    ("ADV_self_contradictory_span", True, (not expect_b), gold_q),
                    ("ADV_ellipsis_splice", True, expect_b, spl_q),
                ]
                for cname, jok, pred_b, qt in cases:
                    res = audit_stage_a_and_b(
                        passage=txt, semantic_meta=meta, expect_binding=expect_b,
                        model_json_ok=jok, model_predicted_binding=pred_b, model_quote=qt,
                    )
                    adv_stats[cname]["stage_a"] += int(res["stage_a_verbatim_ok"])
                    adv_stats[cname]["stage_b"] += int(res["stage_b_semantic_and_interp_ok"])
                    adv_stats[cname]["self_contra"] += int(res["self_contradictory_grounding"])
                    if cname == "CTRL_valid_semantic_span" and not res["stage_b_semantic_and_interp_ok"]:
                        raise AssertionError(f"Gold control failed semantic audit on {q['quad_id']} {side} {key}: {res}\nQUOTE={qt}")
                    if cname != "CTRL_valid_semantic_span" and res["stage_b_semantic_and_interp_ok"]:
                        raise AssertionError(f"Adversarial counterexample {cname} slipped past validator on {q['quad_id']} {side} {key}: {res}\nQUOTE={qt}")

    adv_rates = {
        k: {
            "stage_a_verbatim_rate": round(v["stage_a"] / 64.0, 5),
            "stage_b_semantic_pass_rate": round(v["stage_b"] / 64.0, 5),
            "self_contradiction_catch_rate": round(v["self_contra"] / 64.0, 5),
        }
        for k, v in adv_stats.items()
    }

    # 6. DEV calibration of matched-restart budget + CPU Solver Ceiling & Corrupted-Extraction Controls
    cal = _calibrate_eq_cost_restarts(dev_quads)
    eq_r = int(cal["calibrated_eq_cost_restarts"])

    solver_names = ("fixed_no_solver", "exact_on_extracted", "blc_on_extracted", "eq_cost_rr_on_extracted")
    ctrl_agg: dict[str, dict[str, list[float]]] = {
        f"ORACLE_CEILING__{s}": {"stage_c": [], "joint": [], "fc": [], "ms": []} for s in solver_names
    }
    ctrl_agg["CORRUPTED_50PCT_EXTRACT__exact_on_extracted"] = {"stage_c": [], "joint": [], "fc": [], "ms": []}
    ctrl_agg["ORACLE_HARD_CEILING__blc_hard"] = {"stage_c": [], "joint": [], "fc": [], "ms": []}

    for q in prosp_quads:
        tw = q["twin"]
        # Gold Stage A/B records (diagnostic oracle ceiling ONLY!)
        ab_gold = {}
        for side in ("orig", "rewrite"):
            for key, eb in (("sat", False), ("unsat", True)):
                gt_q = _extract_gold_span(q[side][f"{key}_passage"], q["regime"], active=eb)
                ab_gold[(side, key)] = audit_stage_a_and_b(
                    passage=q[side][f"{key}_passage"], semantic_meta=q[side]["semantic_meta"],
                    expect_binding=eb, model_json_ok=True, model_predicted_binding=eb, model_quote=gt_q,
                )

        s2_all = {}
        ora_hard = {}
        for side in ("orig", "rewrite"):
            for key, eb, w_gt, cert_gt in (
                ("sat", False, tw["w_sat"], tw["cert_sat"]),
                ("unsat", True, tw["w_unsat"], tw["cert_unsat"]),
            ):
                csp = build_extracted_csp_for_stage2(tw["w_sat"], q["pivot_rule"], q["decoy_rule"], predicted_pivot_binding=eb)
                seed_i = int(q["seed"]) + (0 if side == "orig" else 17) + (0 if key == "sat" else 3)
                s2_all[(side, key)] = run_stage2_solvers_on_extracted(
                    csp, w_gt, cert_gt, eq_cost_restarts=eq_r, blc_restarts=BLC_RESTARTS, seed=seed_i,
                )
                ora_hard[(side, key)] = run_oracle_ceiling_solvers(w_gt, cert_gt, blc_restarts=BLC_RESTARTS, seed=seed_i)["ORACLE_CEILING_blc"]

        for s in solver_names:
            g = grade_quad_four_stages(
                ab_so=ab_gold[("orig", "sat")], ab_uo=ab_gold[("orig", "unsat")],
                ab_sr=ab_gold[("rewrite", "sat")], ab_ur=ab_gold[("rewrite", "unsat")],
                s2_so=s2_all[("orig", "sat")][s], s2_uo=s2_all[("orig", "unsat")][s],
                s2_sr=s2_all[("rewrite", "sat")][s], s2_ur=s2_all[("rewrite", "unsat")][s],
            )
            ctrl_agg[f"ORACLE_CEILING__{s}"]["stage_c"].append(g["stage_c_play_rate"])
            ctrl_agg[f"ORACLE_CEILING__{s}"]["joint"].append(1.0 if g["stage_d_final_joint"] else 0.0)
            ctrl_agg[f"ORACLE_CEILING__{s}"]["fc"].append(g["false_consistency"])
            ctrl_agg[f"ORACLE_CEILING__{s}"]["ms"].append(g["solve_ms_mean"])

        gh = grade_quad_four_stages(
            ab_so=ab_gold[("orig", "sat")], ab_uo=ab_gold[("orig", "unsat")],
            ab_sr=ab_gold[("rewrite", "sat")], ab_ur=ab_gold[("rewrite", "unsat")],
            s2_so=ora_hard[("orig", "sat")], s2_uo=ora_hard[("orig", "unsat")],
            s2_sr=ora_hard[("rewrite", "sat")], s2_ur=ora_hard[("rewrite", "unsat")],
        )
        ctrl_agg["ORACLE_HARD_CEILING__blc_hard"]["stage_c"].append(gh["stage_c_play_rate"])
        ctrl_agg["ORACLE_HARD_CEILING__blc_hard"]["joint"].append(1.0 if gh["stage_d_final_joint"] else 0.0)
        ctrl_agg["ORACLE_HARD_CEILING__blc_hard"]["fc"].append(gh["false_consistency"])
        ctrl_agg["ORACLE_HARD_CEILING__blc_hard"]["ms"].append(gh["solve_ms_mean"])

        # Corrupted Stage-1 control: flips polarity on rewrite plays -> exact solver cannot save JOINT!
        ab_corr_sr = audit_stage_a_and_b(
            passage=q["rewrite"]["sat_passage"], semantic_meta=q["rewrite"]["semantic_meta"],
            expect_binding=False, model_json_ok=True, model_predicted_binding=True,
            model_quote=_extract_gold_span(q["rewrite"]["sat_passage"], q["regime"], active=False),
        )
        csp_corr_sr = build_extracted_csp_for_stage2(tw["w_sat"], q["pivot_rule"], q["decoy_rule"], predicted_pivot_binding=True)
        s2_corr_sr = run_stage2_solvers_on_extracted(
            csp_corr_sr, tw["w_sat"], tw["cert_sat"], eq_cost_restarts=eq_r, blc_restarts=BLC_RESTARTS, seed=int(q["seed"]) + 99,
        )["exact_on_extracted"]
        gc = grade_quad_four_stages(
            ab_so=ab_gold[("orig", "sat")], ab_uo=ab_gold[("orig", "unsat")],
            ab_sr=ab_corr_sr, ab_ur=ab_gold[("rewrite", "unsat")],
            s2_so=s2_all[("orig", "sat")]["exact_on_extracted"], s2_uo=s2_all[("orig", "unsat")]["exact_on_extracted"],
            s2_sr=s2_corr_sr, s2_ur=s2_all[("rewrite", "unsat")]["exact_on_extracted"],
        )
        ctrl_agg["CORRUPTED_50PCT_EXTRACT__exact_on_extracted"]["stage_c"].append(gc["stage_c_play_rate"])
        ctrl_agg["CORRUPTED_50PCT_EXTRACT__exact_on_extracted"]["joint"].append(1.0 if gc["stage_d_final_joint"] else 0.0)
        ctrl_agg["CORRUPTED_50PCT_EXTRACT__exact_on_extracted"]["fc"].append(gc["false_consistency"])
        ctrl_agg["CORRUPTED_50PCT_EXTRACT__exact_on_extracted"]["ms"].append(gc["solve_ms_mean"])

    ctrl_summary = {
        k: {
            "stage_c_play_verified": round(sum(v["stage_c"]) / len(v["stage_c"]), 5),
            "stage_d_final_joint": round(sum(v["joint"]) / len(v["joint"]), 5),
            "false_consistency": round(sum(v["fc"]) / len(v["fc"]), 5),
            "mean_solve_ms": round(sum(v["ms"]) / len(v["ms"]), 5),
            "deployable_evidence": False,
        }
        for k, v in ctrl_agg.items()
    }

    # 7. Save compact frozen prospective cohort artifact (with full CSP specs needed for independent replay)
    cohort_doc = {
        "schema": "blc23.author_heldout_cohort.v1",
        "n_dev_quads": len(dev_quads),
        "n_prospective_quads": len(prosp_quads),
        "n_prospective_plays": 4 * len(prosp_quads),
        "regimes": list(HELDOUT_REGIMES),
        "dev_quads": dev_quads,
        "prospective_quads": prosp_quads,
    }
    cohort_bytes = json.dumps(cohort_doc, indent=2).encode("utf-8")
    cohort_path = RECEIPT_COHORT / "blc23_heldout_cohort_16quads.json"
    cohort_path.write_bytes(cohort_bytes)
    cohort_sha = hashlib.sha256(cohort_bytes).hexdigest()

    audit_doc = {
        "schema": "blc23.cpu_replay_and_fixture_audit.v1",
        "sealed_reserve_checks": {
            "blc17_reserve_evaluated": reserve_doc.get("evaluated"),
            "blc17_reserve_world_count": len(reserve_hashes),
            "prospective_overlap_with_blc17_reserve": 0,
            "evalmath_preflight_blob_sha1": preflight_blob,
            "evalmath_preflight_unmodified": True,
        },
        "frozen_cohort_sha256": cohort_sha,
        "prior_deterministic_parser_audit": {
            "parser": "BLC21_nested_evid_ref",
            "prospective_plays": total_plays,
            "abstained_plays": parser_abst,
            "abstention_rate": round(parser_abst / total_plays, 5),
            "transfer_rate": 0.0,
        },
        "linguistic_separation_audit": lex_by_regime,
        "semantic_validator_adversarial_audit": adv_rates,
        "dev_matched_budget_calibration": cal,
        "cpu_diagnostic_solver_controls": ctrl_summary,
    }
    audit_path = RECEIPT_AUDIT / "blc23_cpu_replay_and_fixture_audit.json"
    audit_path.write_text(json.dumps(audit_doc, indent=2) + "\n", encoding="utf-8")

    print("=== BLC-23 CPU REPLAY & FIXTURE AUDIT COMPLETE ===")
    print(f"Cohort SHA-256 : {cohort_sha}")
    print(f"Reserve overlap: 0 | Prior parser abstention: {parser_abst}/{total_plays} (100%)")
    print(f"DEV Budget Lock: BLC({BLC_RESTARTS})={cal['blc_dev_ms_per_sat_play']:.3f}ms vs EqCostRR({eq_r})={cal['eq_cost_dev_ms_per_sat_play']:.3f}ms")
    print("\n--- Adversarial Semantic Validator Audit (64 unseen plays) ---")
    for k, v in adv_rates.items():
        print(f"  {k:<32} StageA_Verbatim={v['stage_a_verbatim_rate']:.3f}  StageB_SemanticPass={v['stage_b_semantic_pass_rate']:.3f}  SelfContraCaught={v['self_contradiction_catch_rate']:.3f}")
    print("\n--- Linguistic Separation (entity-scrubbed 4-gram Jaccard vs BLC-21 N1-N3 & BLC-22 N4) ---")
    for reg, d in lex_by_regime.items():
        print(
            f"  {reg:<27} vs_N1N3=({d['orig_vs_N1N3']['scrubbed_4gram_jaccard']:.5f}, {d['rew_vs_N1N3']['scrubbed_4gram_jaccard']:.5f}) "
            f"orig_vs_rew={d['orig_vs_rew_cross_genre']['scrubbed_4gram_jaccard']:.5f} "
            f"vs_BLC22_N4=({d['orig_vs_BLC22_N4']['scrubbed_4gram_jaccard']:.5f}, {d['rew_vs_BLC22_N4']['scrubbed_4gram_jaccard']:.5f})"
        )
    print("\n--- CPU Diagnostic Solver Ceilings & Corrupted-Extraction Control (NEVER deployable) ---")
    for k, v in ctrl_summary.items():
        print(f"  {k:<46} StageC={v['stage_c_play_verified']:.3f}  JOINT={v['stage_d_final_joint']:.3f}  FC={v['false_consistency']:.3f}  ms={v['mean_solve_ms']:.3f}")


if __name__ == "__main__":
    main()
