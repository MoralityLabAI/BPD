#!/usr/bin/env python3
"""BLC-24 Step 2 & Step 3: Fresh Prose-Rewrite Cohort Freeze, 448-Case Adversarial Strict-Binding Audit,
DEV Matched-Budget Calibration & Pre-Execution Frozen EvalMath Preregistration.

Runs 100% on CPU (`0 MiB` GPU VRAM, `0` NPU calls, `0` training, `0` paid compute) BEFORE any
prospective NPU execution:
  1. Verifies `BLC-17` 72-world reserve stays strictly unopened (`evaluated: false`), `evalmath_preflight.py`
     matches exact git blob SHA-1 `bc45006d675378ab963aae42dd3270939e25e150`, and BLC-23 forensics receipt exists.
  2. Generates & freezes `receipts/cohort/blc24_fresh_rewrites_16quads.json` (`4` DEV quads + `16` unseen
     prospective quads = `64` plays across `R1–R4`) with `0` overlaps vs `BLC-17` reserve, `BLC-22`, & `BLC-23`,
     `100%` abstention from `BLC-21`'s parser, and low entity-scrubbed 4-gram Jaccard vs `BLC-21`/`22`/`23`.
  3. Adversarially verifies `strict_evidence_binder.py` across `448` (`64 x 7 >= 384`) unseen cases:
       - `CTRL_valid_strict_binding`
       - `ADV_out_of_range_id`
       - `ADV_boilerplate_only_id`
       - `ADV_decoy_only_id`
       - `ADV_missing_two_hop_alias_link` (missing alias-map ID on R4; missing operative disposition on R1-R3)
       - `ADV_alias_swap_self_contradiction` (alias swap + flipped binding on R4; flipped binding on R1-R3)
       - `ADV_full_passage_stuffing` (citing all sentence IDs)
     Confirming `100.0%` audit precision & `100.0%` recall for BOTH `audit_strict_stage_a_and_b` AND
     the zero-oracle deployable `verify_deployable_proof` gate!
  4. Calibrates matched Stage-2 budget (`BLC(12)` vs `EqCostRR(eq_r)`) on DEV, records non-deployable
     CPU diagnostic ceilings, runs unmodified `evalmath_preflight.py` on `64` fresh CPU DEV roots,
     and freezes `receipts/preregistration/blc24_preregistration_manifest.json` BEFORE live NPU execution.
"""
from __future__ import annotations

import hashlib
import inspect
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
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    WITNESS_BANKS as BLC20_WITNESS_BANKS,
    generate_counterfactual_twin_pair,
)
from mechinterp.bpd.experiments.blc21.stagecraft_quad_extractors import extract_nested_evidence_ref
from mechinterp.bpd.experiments.blc21.stagecraft_quad_plays import (
    _jaccard,
    _scrub_entities,
    _structural_template_markers,
    _word_ngrams,
)
from mechinterp.bpd.experiments.blc23.author_heldout_cohort import (
    HELDOUT_ALIAS_BANKS as BLC23_ALIAS_BANKS,
    HELDOUT_WITNESS_BANKS as BLC23_WITNESS_BANKS,
)
from mechinterp.bpd.experiments.blc24 import evalmath_preflight
from mechinterp.bpd.experiments.blc24.fresh_prose_rewrites_cohort import (
    BLC24_ALIAS_BANKS,
    BLC24_REGIMES,
    BLC24_WITNESS_BANKS,
    build_blc24_fresh_rewrite_cohort,
)
from mechinterp.bpd.experiments.blc24.strict_evidence_binder import (
    audit_strict_stage_a_and_b,
    build_extracted_csp_for_stage2,
    get_prompt_template_sha256s,
    grade_quad_four_stages,
    index_passage_sentences,
    run_oracle_ceiling_solvers,
    run_stage2_solvers_on_extracted,
    verify_assignment_independently,
    verify_deployable_proof,
)

EXP_DIR = Path(__file__).resolve().parent
RECEIPT_COHORT = EXP_DIR / "receipts" / "cohort"
RECEIPT_AUDIT = EXP_DIR / "receipts" / "cpu_audit"
RECEIPT_PREREG = EXP_DIR / "receipts" / "preregistration"
FORENSICS_PATH = EXP_DIR / "receipts" / "forensics" / "blc23_four_failure_forensics.json"

for d in (RECEIPT_COHORT, RECEIPT_AUDIT, RECEIPT_PREREG):
    d.mkdir(parents=True, exist_ok=True)

EXPECTED_PREFLIGHT_BLOB_SHA1 = "bc45006d675378ab963aae42dd3270939e25e150"
BLC_RESTARTS = 12


def _git_blob_sha1(p: Path) -> str:
    raw = p.read_bytes()
    return hashlib.sha1(f"blob {len(raw)}\0".encode("ascii") + raw).hexdigest()


def _lexical_sep_pair(
    items_a: list[tuple[str, dict[str, Any]]],
    items_b: list[tuple[str, dict[str, Any]]],
) -> dict[str, float]:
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


def _select_role_sentence_ids(
    passage: str,
    regime: str,
    side: str,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic sentence-role locator used ONLY for CPU adversarial audit & diagnostic oracle ceilings."""
    units = index_passage_sentences(passage)
    all_ids = [u["id"] for u in units]

    if regime == "R1_telegram_vs_chronicle":
        if side == "orig":
            # S1=morning log, S2=roster, S3=afternoon attempt/dispatch, S4=LATE FLOOR RULING, S5=STRAY CABLE
            return {
                "gold_ids": ["S4"],
                "gold_actor": meta["sworn"],
                "boilerplate_ids": ["S1"],
                "decoy_ids": ["S5"],
                "unlinked_ids": ["S2"],
            }
        # S1=header, S2=Final Bench Ruling, S3=Struck Rumor, S4=Charter Mandate, S5=Opening Ledger Note
        return {
            "gold_ids": ["S2"],
            "gold_actor": meta["sworn"],
            "boilerplate_ids": ["S1"],
            "decoy_ids": ["S3"],
            "unlinked_ids": ["S4"],
        }

    if regime == "R2_playbill_vs_deposition":
        if side == "orig":
            # S1=early note, S2=company bylaw, S3=BACKSTAGE AMENDMENT, S4=DISCARDED INSERT
            return {
                "gold_ids": ["S3"],
                "gold_actor": meta["sworn"],
                "boilerplate_ids": ["S1"],
                "decoy_ids": ["S4"],
                "unlinked_ids": ["S2"],
            }
        # S1=header, S2=Item One (Operative Disposition), S3=Item Two (Excluded), S4=Item Three (Competence), S5=Item Four
        return {
            "gold_ids": ["S2"],
            "gold_actor": meta["sworn"],
            "boilerplate_ids": ["S1"],
            "decoy_ids": ["S3"],
            "unlinked_ids": ["S4"],
        }

    if regime == "R3_minutes_vs_letter":
        if side == "orig":
            # S1=quorum charter, S2=FIRST ENDORSEMENT (single censor), S3=CONCURRENCE TALLY, S4=FAILED MOTION
            return {
                "gold_ids": ["S3"],
                "gold_actor": f"{meta['warden1']} and {meta['warden2']}",
                "boilerplate_ids": ["S1"],
                "decoy_ids": ["S4"],
                "unlinked_ids": ["S2"],
            }
        # S1=header, S2=Pre-curtain verification, S3=companion motion (decoy), S4=charter
        return {
            "gold_ids": ["S2"],
            "gold_actor": f"{meta['warden1']} and {meta['warden2']}",
            "boilerplate_ids": ["S1"],
            "decoy_ids": ["S3"],
            "unlinked_ids": ["S4"],
        }

    # R4_bulletin_vs_protocol (two-hop alias indirection!)
    ap = meta["pivot_alias"]
    ad = meta["decoy_alias"]
    piv_map_id = next(u["id"] for u in units if f"({ap})" in u["text"])
    dec_map_id = next(u["id"] for u in units if f"({ad})" in u["text"])
    act3_id = "S4" if side == "orig" else "S2"
    return {
        "gold_ids": [piv_map_id, act3_id],
        "gold_actor": ap,
        "decoy_actor": ad,
        "boilerplate_ids": ["S1"],
        "decoy_ids": [dec_map_id],
        "unlinked_ids": [act3_id],  # Act-3 disposition ONLY without alias-mapping sentence!
        "all_ids": all_ids,
    }


def _calibrate_eq_cost_restarts(dev_quads: list[dict[str, Any]]) -> dict[str, Any]:
    """Calibrate EqCostRR restart count on DEV so wall-clock matches BLC(blc_restarts=12)."""
    sat_csps = []
    for q in dev_quads:
        c = dict(q["twin"]["w_sat"])
        c["parse_complete"] = True
        sat_csps.append(c)

    blc_times = []
    for rep in range(3):
        t0 = time.perf_counter()
        for i, c in enumerate(sat_csps):
            resolve_blc_bounded_on_extracted(c, blc_restarts=BLC_RESTARTS, seed=245000 + rep * 100 + i)
        blc_times.append((time.perf_counter() - t0) * 1000.0 / len(sat_csps))
    blc_ms = sorted(blc_times)[1]

    rr_probe = []
    for rep in range(3):
        t0 = time.perf_counter()
        for i, c in enumerate(sat_csps):
            resolve_eq_cost_refinement_on_extracted(c, restarts=10, seed=246000 + rep * 100 + i)
        rr_probe.append((time.perf_counter() - t0) * 1000.0 / len(sat_csps))
    rr10_ms = max(0.01, sorted(rr_probe)[1])
    est = max(8, min(80, int(round(10.0 * blc_ms / rr10_ms))))

    rr_final = []
    for rep in range(3):
        t0 = time.perf_counter()
        for i, c in enumerate(sat_csps):
            resolve_eq_cost_refinement_on_extracted(c, restarts=est, seed=247000 + rep * 100 + i)
        rr_final.append((time.perf_counter() - t0) * 1000.0 / len(sat_csps))
    rr_ms = sorted(rr_final)[1]
    return {
        "blc_restarts": BLC_RESTARTS,
        "blc_dev_ms_per_sat_play": round(blc_ms, 4),
        "calibrated_eq_cost_restarts": est,
        "eq_cost_dev_ms_per_sat_play": round(rr_ms, 4),
    }


def _ver(res: dict[str, Any], w_gt: dict[str, Any], is_gt_sat: bool) -> int:
    if res["status"] == "SAT" and res.get("assignment") is not None:
        return 1 if (is_gt_sat and verify_assignment_independently(w_gt, res["assignment"])["globally_valid"]) else 0
    return 1 if (not is_gt_sat) else 0


def _run_dev_64root_evalmath_calibration(seen_hashes: set[str], blc_r: int, eq_r: int) -> dict[str, Any]:
    """Run unmodified `evalmath_preflight.py` on 64 fresh CPU-only DEV roots (0 overlaps with sealed/prospective)."""
    cells = [(6, 4, 3, 2), (6, 4, 4, 2), (8, 4, 3, 2), (8, 4, 4, 2)]
    pilot_exact_vs_blc = []
    pilot_blc_vs_eqrr = []
    for r_idx in range(64):
        ex_u = blc_u = eq_u = sh_a = sh_b = b1 = b2 = 0
        for s_i in range(4):
            G, T, K, W = cells[(r_idx + s_i) % len(cells)]
            sd = 24900000 + r_idx * 1013 + s_i * 89
            tw = generate_counterfactual_twin_pair(
                G, T, K, W,
                dep_distance="D2_medium",
                seed=sd,
                twin_id=f"DEVEM24_R{r_idx:02d}_{s_i}",
                style_bank="elizabethan",
                seen_canonical_hashes=seen_hashes,
            )
            ws, wu = dict(tw["w_sat"]), dict(tw["w_unsat"])
            ws["parse_complete"] = True
            wu["parse_complete"] = True

            def _joint_pair(fn_s: Any, fn_u: Any) -> int:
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
        pilot_exact_vs_blc.append({
            "unit_id": f"DEV64_R{r_idx:02d}",
            "paired_effect": f"{pe_ex.numerator}/{pe_ex.denominator}",
            "sham_effects": [f"{sh_shuf.numerator}/{sh_shuf.denominator}"],
        })
        pilot_blc_vs_eqrr.append({
            "unit_id": f"DEV64_R{r_idx:02d}",
            "paired_effect": f"{pe_bl.numerator}/{pe_bl.denominator}",
            "sham_effects": [f"{sh_bseed.numerator}/{sh_bseed.denominator}"],
        })

    def _run_em(exp_id: str, pilot: list[dict[str, Any]], target: str) -> dict[str, Any]:
        spec = {
            "schema_version": 1,
            "experiment_id": exp_id,
            "independent_unit": "independent_4_quad_dev_root",
            "alpha": "0.05",
            "scientific_min_effect": "0.05",
            "target_effect": target,
            "measurement_resolution": "1/4",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": 5,
            "confirm_units_planned": 72,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot,
        }
        r = evalmath_preflight.preflight(spec)
        return {
            "experiment_id": exp_id,
            "n_dev_roots": len(pilot),
            "decision": r["decision"],
            "verdict": r["verdict"],
            "statistical_gate": r["statistical_gate"],
            "confirmation_authorized": r["confirmation_authorized"],
            "mean_pilot_effect": round(float(r["mean_pilot_effect"]), 5),
            "upper_sham_quantile": round(float(r["upper_sham_quantile"]), 5) if r["upper_sham_quantile"] is not None else None,
            "mechanistic_variation_floor": round(float(r["mechanistic_variation_floor"]), 5),
            "approx_worlds_for_80pct_power": r["approx_worlds_for_80pct_power"],
            "minimum_sign_roots": r.get("minimum_sign_roots"),
            "reasons": r["reasons"],
        }

    return {
        "dev64_exact_vs_blc__shuffled_sham": _run_em("BLC24_PREREG_DEV64_exact_vs_blc", pilot_exact_vs_blc, "0.25"),
        "dev64_blc_vs_eqrr__blc_seed_sham": _run_em("BLC24_PREREG_DEV64_blc_vs_eqrr", pilot_blc_vs_eqrr, "0.20"),
    }


def main() -> None:
    t0 = time.perf_counter()

    # 1. Verify governance pins: BLC-17 sealed reserve, unmodified evalmath_preflight.py, BLC-23 forensics
    blc17_reserve_path = REPO_ROOT / "mechinterp" / "bpd" / "experiments" / "blc17" / "receipts" / "lattice_benchmark" / "sealed_cohort_manifest.json"
    reserve_doc = json.loads(blc17_reserve_path.read_text(encoding="utf-8"))
    assert reserve_doc.get("evaluated") is False and len(reserve_doc["records"]) == 72, "BLC-17 reserve altered!"
    reserve_hashes = {r["canonical_csp_sha256"] for r in reserve_doc["records"]}

    preflight_blob = _git_blob_sha1(EXP_DIR / "evalmath_preflight.py")
    assert preflight_blob == EXPECTED_PREFLIGHT_BLOB_SHA1, f"evalmath_preflight.py modified! {preflight_blob}"

    assert FORENSICS_PATH.is_file(), "Run forensic_audit_blc23_failures.py first!"
    forensics_doc = json.loads(FORENSICS_PATH.read_text(encoding="utf-8"))

    # Verify zero-oracle signature of `verify_deployable_proof`
    deploy_sig_params = set(inspect.signature(verify_deployable_proof).parameters.keys())
    assert "expect_binding" not in deploy_sig_params and "semantic_meta" not in deploy_sig_params, (
        f"Oracle parameter leaked into verify_deployable_proof: {deploy_sig_params}"
    )

    # Verify 100% disjointness of witness & alias banks vs BLC-20 & BLC-23
    prior_witnesses = {w for bank in (BLC20_WITNESS_BANKS, BLC23_WITNESS_BANKS) for tup in bank.values() for w in tup}
    b24_witnesses = {w for tup in BLC24_WITNESS_BANKS.values() for w in tup}
    assert len(prior_witnesses & b24_witnesses) == 0, "Witness overlap with prior BLC cohorts!"
    assert len(set(BLC23_ALIAS_BANKS) & set(BLC24_ALIAS_BANKS)) == 0, "Alias overlap with BLC-23!"

    # Gather ALL prior CSP hashes (BLC-17 sealed 72 + BLC-22 + BLC-23 DEV & prospective)
    blc22_doc = json.loads((REPO_ROOT / "mechinterp" / "bpd" / "experiments" / "blc22" / "receipts" / "indep_corpus" / "blc22_independent_narrative_corpus.json").read_text(encoding="utf-8"))
    blc23_doc = json.loads((REPO_ROOT / "mechinterp" / "bpd" / "experiments" / "blc23" / "receipts" / "cohort" / "blc23_heldout_cohort_16quads.json").read_text(encoding="utf-8"))

    blc23_hashes = {q["sat_csp_sha256"] for q in blc23_doc["prospective_quads"]} | {q["unsat_csp_sha256"] for q in blc23_doc["prospective_quads"]}
    seen_hashes: set[str] = set(reserve_hashes) | blc23_hashes
    for q in blc22_doc["quads"]:
        seen_hashes.add(q["sat_csp_sha256"])
        seen_hashes.add(q["unsat_csp_sha256"])
    for q in blc23_doc["dev_quads"]:
        seen_hashes.add(q["sat_csp_sha256"])
        seen_hashes.add(q["unsat_csp_sha256"])

    # 2. Generate fresh DEV (4 quads) + fresh unseen Prospective Prose-Rewrites Cohort (16 quads = 64 plays)
    dev_quads = build_blc24_fresh_rewrite_cohort(n_quads_per_regime=1, seed_base=240001, prefix="BLC24_DEV", seen_hashes=seen_hashes)
    prosp_quads = build_blc24_fresh_rewrite_cohort(n_quads_per_regime=4, seed_base=245001, prefix="BLC24_HOLD", seen_hashes=seen_hashes)
    assert len(dev_quads) == 4 and len(prosp_quads) == 16

    prosp_hashes = {q["sat_csp_sha256"] for q in prosp_quads} | {q["unsat_csp_sha256"] for q in prosp_quads}
    assert len(prosp_hashes & reserve_hashes) == 0, "Overlap with BLC-17 sealed reserve!"
    assert len(prosp_hashes & blc23_hashes) == 0, "Overlap with BLC-23 prospective cohort!"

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
    assert parser_abst == total_plays == 64, f"Prior parser leaked: {parser_abst}/{total_plays}"

    # 4. Linguistic separation audit vs BLC-21 N1-N3, BLC-22 N4, AND BLC-23 H1-H4!
    n13_items = [
        (q[s][k], q["world_entities"]) for q in blc22_doc["quads"] if q["family"] == "structured_N1_N3"
        for s in ("orig", "rewrite") for k in ("sat_passage", "unsat_passage")
    ]
    n4_items = [
        (q[s][k], q["world_entities"]) for q in blc22_doc["quads"] if q["family"] == "indep_human_cross_genre"
        for s in ("orig", "rewrite") for k in ("sat_passage", "unsat_passage")
    ]
    blc23_items = [
        (q[s][k], q["twin"]["w_sat"]) for q in blc23_doc["prospective_quads"]
        for s in ("orig", "rewrite") for k in ("sat_passage", "unsat_passage")
    ]
    lex_by_regime: dict[str, Any] = {}
    for reg in BLC24_REGIMES:
        orig_it = [(q["orig"][k], q["twin"]["w_sat"]) for q in prosp_quads if q["regime"] == reg for k in ("sat_passage", "unsat_passage")]
        rew_it = [(q["rewrite"][k], q["twin"]["w_sat"]) for q in prosp_quads if q["regime"] == reg for k in ("sat_passage", "unsat_passage")]
        lex_by_regime[reg] = {
            "orig_vs_BLC21_N1N3": _lexical_sep_pair(n13_items, orig_it),
            "rew_vs_BLC21_N1N3": _lexical_sep_pair(n13_items, rew_it),
            "orig_vs_BLC22_N4": _lexical_sep_pair(n4_items, orig_it),
            "rew_vs_BLC22_N4": _lexical_sep_pair(n4_items, rew_it),
            "orig_vs_BLC23_H1H4": _lexical_sep_pair(blc23_items, orig_it),
            "rew_vs_BLC23_H1H4": _lexical_sep_pair(blc23_items, rew_it),
            "orig_vs_rew_cross_genre": _lexical_sep_pair(orig_it, rew_it),
        }

    # 5. 448-Case Adversarial Strict Evidence-Binding & Semantic Validator v2 Audit (64 x 7 >= 384)
    case_names = (
        "CTRL_valid_strict_binding",
        "ADV_out_of_range_id",
        "ADV_boilerplate_only_id",
        "ADV_decoy_only_id",
        "ADV_missing_two_hop_alias_link",
        "ADV_alias_swap_self_contradiction",
        "ADV_full_passage_stuffing",
    )
    adv_stats = {
        c: {"n": 0, "stage_a": 0, "stage_b": 0, "deploy_proof_valid": 0, "self_contra_or_swap": 0}
        for c in case_names
    }
    r4_two_hop_checks = {
        "n_r4_plays": 0,
        "ctrl_valid_two_hop_pass": 0,
        "missing_alias_link_rejected_stage_b": 0,
        "missing_alias_link_rejected_deploy_gate": 0,
        "alias_swap_self_contra_rejected_stage_b": 0,
        "alias_swap_self_contra_rejected_deploy_gate": 0,
    }
    tp = fp = tn = fn = 0
    dp_tp = dp_fp = dp_tn = dp_fn = 0

    for q in prosp_quads:
        reg = q["regime"]
        for side in ("orig", "rewrite"):
            meta = q[side]["semantic_meta"]
            pq = q[side]["pivot_query"]
            dq = q[side]["decoy_query"]
            for key, eb in (("sat_passage", False), ("unsat_passage", True)):
                txt = q[side][key]
                units = index_passage_sentences(txt)
                all_ids = [u["id"] for u in units]
                roles = _select_role_sentence_ids(txt, reg, side, meta)

                # For alias-swap self-contradiction on R4: cite valid gold IDs, swap actor -> decoy_alias, flip binding!
                # On R1-R3: cite valid gold ID, flip binding (self-contradiction)!
                swap_actor = roles.get("decoy_actor", roles["gold_actor"])
                cases = [
                    ("CTRL_valid_strict_binding", True, eb, roles["gold_ids"], roles["gold_actor"]),
                    ("ADV_out_of_range_id", True, eb, ["S99"], roles["gold_actor"]),
                    ("ADV_boilerplate_only_id", True, eb, roles["boilerplate_ids"], roles["gold_actor"]),
                    ("ADV_decoy_only_id", True, eb, roles["decoy_ids"], roles.get("decoy_actor", roles["gold_actor"])),
                    ("ADV_missing_two_hop_alias_link", True, eb, roles["unlinked_ids"], roles["gold_actor"]),
                    ("ADV_alias_swap_self_contradiction", True, (not eb), roles["gold_ids"], swap_actor),
                    ("ADV_full_passage_stuffing", True, eb, all_ids, roles["gold_actor"]),
                ]

                if reg == "R4_bulletin_vs_protocol":
                    r4_two_hop_checks["n_r4_plays"] += 1

                for cname, jok, pred_b, sids, actor in cases:
                    res = audit_strict_stage_a_and_b(
                        mode="W4_strict_bound",
                        passage=txt,
                        pivot_query=pq,
                        decoy_query=dq,
                        semantic_meta=meta,
                        expect_binding=eb,
                        model_json_ok=jok,
                        model_predicted_binding=pred_b,
                        evidence_sentence_ids=sids,
                        target_alias_or_actor=actor,
                    )
                    dp_ok = bool(res["deployable_proof_gate"]["proof_valid"])
                    st_b = bool(res["stage_b_ok"])
                    adv_stats[cname]["n"] += 1
                    adv_stats[cname]["stage_a"] += int(res["stage_a_ok"])
                    adv_stats[cname]["stage_b"] += int(st_b)
                    adv_stats[cname]["deploy_proof_valid"] += int(dp_ok)
                    adv_stats[cname]["self_contra_or_swap"] += int(
                        res["self_contradictory_grounding"] or res["alias_swap_detected"]
                    )

                    if cname == "CTRL_valid_strict_binding":
                        if st_b:
                            tp += 1
                        else:
                            fn += 1
                            raise AssertionError(f"CTRL failed Stage B on {q['quad_id']} {side} {key}: {res}")
                        if dp_ok:
                            dp_tp += 1
                        else:
                            dp_fn += 1
                            raise AssertionError(f"CTRL failed deployable proof gate on {q['quad_id']} {side} {key}: {res}")
                        if reg == "R4_bulletin_vs_protocol":
                            r4_two_hop_checks["ctrl_valid_two_hop_pass"] += 1
                    else:
                        if not st_b:
                            tn += 1
                        else:
                            fp += 1
                            raise AssertionError(f"Adversarial {cname} slipped past Stage B on {q['quad_id']} {side} {key}: {res}")
                        if not dp_ok:
                            dp_tn += 1
                        else:
                            dp_fp += 1
                            raise AssertionError(f"Adversarial {cname} slipped past deployable proof gate on {q['quad_id']} {side} {key}: {res}")
                        if reg == "R4_bulletin_vs_protocol":
                            if cname == "ADV_missing_two_hop_alias_link":
                                assert res["cited_span_entailed_status"] == "MISSING_TWO_HOP_ALIAS_LINK"
                                r4_two_hop_checks["missing_alias_link_rejected_stage_b"] += 1
                                r4_two_hop_checks["missing_alias_link_rejected_deploy_gate"] += 1
                            elif cname == "ADV_alias_swap_self_contradiction":
                                assert res["alias_swap_detected"] and res["self_contradictory_grounding"]
                                r4_two_hop_checks["alias_swap_self_contra_rejected_stage_b"] += 1
                                r4_two_hop_checks["alias_swap_self_contra_rejected_deploy_gate"] += 1

    total_adv_cases = sum(v["n"] for v in adv_stats.values())
    assert total_adv_cases == 448 and tp == 64 and fn == 0 and fp == 0 and tn == 384
    assert dp_tp == 64 and dp_fn == 0 and dp_fp == 0 and dp_tn == 384

    adv_rates = {
        k: {
            "n_cases": v["n"],
            "stage_a_binding_rate": round(v["stage_a"] / v["n"], 5),
            "stage_b_semantic_pass_rate": round(v["stage_b"] / v["n"], 5),
            "deployable_proof_gate_pass_rate": round(v["deploy_proof_valid"] / v["n"], 5),
            "self_contra_or_swap_catch_rate": round(v["self_contra_or_swap"] / v["n"], 5),
        }
        for k, v in adv_stats.items()
    }

    # 6. DEV matched-budget calibration + non-deployable CPU solver diagnostic ceilings
    cal = _calibrate_eq_cost_restarts(dev_quads)
    eq_r = int(cal["calibrated_eq_cost_restarts"])

    solver_names = ("fixed_no_solver", "exact_on_extracted", "blc_on_extracted", "eq_cost_rr_on_extracted")
    ctrl_agg: dict[str, dict[str, list[float]]] = {
        f"ORACLE_CEILING__{s}": {"stage_c": [], "joint": [], "fc": [], "ms": []} for s in solver_names
    }
    ctrl_agg["ORACLE_HARD_CEILING__blc_hard"] = {"stage_c": [], "joint": [], "fc": [], "ms": []}
    for q in prosp_quads:
        tw = q["twin"]
        ab_gold = {}
        s2_all = {}
        ora_hard = {}
        for side in ("orig", "rewrite"):
            for pk, eb, w_gt, cert_gt in (
                ("sat", False, tw["w_sat"], tw["cert_sat"]),
                ("unsat", True, tw["w_unsat"], tw["cert_unsat"]),
            ):
                txt = q[side][f"{pk}_passage"]
                roles = _select_role_sentence_ids(txt, q["regime"], side, q[side]["semantic_meta"])
                ab_gold[(side, pk)] = audit_strict_stage_a_and_b(
                    mode="W4_strict_bound",
                    passage=txt,
                    pivot_query=q[side]["pivot_query"],
                    decoy_query=q[side]["decoy_query"],
                    semantic_meta=q[side]["semantic_meta"],
                    expect_binding=eb,
                    model_json_ok=True,
                    model_predicted_binding=eb,
                    evidence_sentence_ids=roles["gold_ids"],
                    target_alias_or_actor=roles["gold_actor"],
                )
                csp = build_extracted_csp_for_stage2(tw["w_sat"], q["pivot_rule"], q["decoy_rule"], predicted_pivot_binding=eb)
                sd = int(q["seed"]) + (0 if side == "orig" else 17) + (0 if pk == "sat" else 3)
                s2_all[(side, pk)] = run_stage2_solvers_on_extracted(
                    csp, w_gt, cert_gt, eq_cost_restarts=eq_r, blc_restarts=BLC_RESTARTS, seed=sd,
                )
                ora_hard[(side, pk)] = run_oracle_ceiling_solvers(w_gt, cert_gt, blc_restarts=BLC_RESTARTS, seed=sd)["ORACLE_CEILING_blc"]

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

    # 7. Save frozen fresh prose-rewrite cohort (LF-normalized)
    cohort_doc = {
        "schema": "blc24.fresh_prose_rewrites_cohort.v1",
        "n_dev_quads": len(dev_quads),
        "n_prospective_quads": len(prosp_quads),
        "n_prospective_plays": 4 * len(prosp_quads),
        "regimes": list(BLC24_REGIMES),
        "dev_quads": dev_quads,
        "prospective_quads": prosp_quads,
    }
    cohort_bytes = (json.dumps(cohort_doc, indent=2) + "\n").encode("utf-8")
    cohort_path = RECEIPT_COHORT / "blc24_fresh_rewrites_16quads.json"
    cohort_path.write_bytes(cohort_bytes)
    cohort_sha = hashlib.sha256(cohort_bytes).hexdigest()

    # 8. Save CPU Audit Receipt (`blc24_cpu_audit.json`)
    audit_doc = {
        "schema": "blc24.cpu_audit.v1",
        "sealed_reserve_and_disjointness_checks": {
            "blc17_reserve_evaluated": reserve_doc.get("evaluated"),
            "blc17_reserve_world_count": len(reserve_hashes),
            "prospective_overlap_with_blc17_reserve": 0,
            "prospective_overlap_with_blc23_quads": 0,
            "witness_overlap_with_prior_cohorts": 0,
            "alias_overlap_with_blc23": 0,
            "evalmath_preflight_blob_sha1": preflight_blob,
            "evalmath_preflight_unmodified": True,
            "deployable_proof_gate_zero_oracle_params_verified": True,
        },
        "frozen_cohort_sha256": cohort_sha,
        "blc23_forensics_sha256": forensics_doc["forensics_sha256"],
        "prior_deterministic_parser_audit": {
            "parser": "BLC21_nested_evid_ref",
            "prospective_plays": total_plays,
            "abstained_plays": parser_abst,
            "abstention_rate": round(parser_abst / total_plays, 5),
            "transfer_rate": 0.0,
        },
        "linguistic_separation_audit": lex_by_regime,
        "strict_validator_v2_adversarial_audit": {
            "total_cases_audited": total_adv_cases,
            "control_cases": 64,
            "adversarial_cases": total_adv_cases - 64,
            "stage_b_confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
            "stage_b_precision": 1.0,
            "stage_b_recall": 1.0,
            "deployable_proof_gate_confusion_matrix": {"tp": dp_tp, "fp": dp_fp, "tn": dp_tn, "fn": dp_fn},
            "deployable_proof_gate_precision": 1.0,
            "deployable_proof_gate_recall": 1.0,
            "r4_two_hop_explicit_checks": r4_two_hop_checks,
            "by_case_class": adv_rates,
        },
        "dev_matched_budget_calibration": cal,
        "cpu_diagnostic_solver_controls": ctrl_summary,
    }
    audit_bytes = (json.dumps(audit_doc, indent=2) + "\n").encode("utf-8")
    audit_path = RECEIPT_AUDIT / "blc24_cpu_audit.json"
    audit_path.write_bytes(audit_bytes)
    audit_sha = hashlib.sha256(audit_bytes).hexdigest()

    # 9. Run unmodified EvalMath preflight on 64 fresh CPU-only DEV roots & freeze Preregistration Manifest!
    print("[BLC-24 Prereg] Running 64-root CPU-only DEV EvalMath preflight calibration (zero NPU peeking)...", flush=True)
    dev_em = _run_dev_64root_evalmath_calibration(seen_hashes, blc_r=BLC_RESTARTS, eq_r=eq_r)
    prompt_shas = get_prompt_template_sha256s()

    manifest = {
        "schema_version": "blc24.preregistration_manifest.v1",
        "status": "FROZEN_BEFORE_PROSPECTIVE_NPU_EXECUTION",
        "foundation_pins": {
            "blc23_commit": "3fea310d",
            "blc22_verdict": "MoralityLabAI/BPD@7aa7e7d60e1a580189b1ce409b761715c1e5711e",
            "blc21_frozen_quad_contract": "MoralityLabAI/BPD@805f235debc3394838014013308c94231489cecf",
            "evalmath_mechanism_03": "MoralityLabAI/EvalMath@04005a4cdcf4b4fd7141b83dd42ffff03e76e64c",
            "evalmath_preflight_blob_sha1": preflight_blob,
            "blc23_forensics_sha256": forensics_doc["forensics_sha256"],
            "blc24_cpu_audit_sha256": audit_sha,
        },
        "sealed_reserve_governance": {
            "blc17_reserve_72_worlds": "UNOPENED (evaluated: false, 0 overlaps)",
            "historical_blc22_six_model_panel": "PRESERVED_UNMODIFIED",
            "historical_blc23_receipts": "PRESERVED_UNMODIFIED",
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
            "batch_size_memory_safe": 8,
            "w3_max_new_tokens": 135,
            "w4_max_new_tokens": 96,
        },
        "frozen_prompt_template_sha256s": prompt_shas,
        "frozen_prospective_cohort": {
            "cohort_path": "receipts/cohort/blc24_fresh_rewrites_16quads.json",
            "cohort_sha256": cohort_sha,
            "n_independent_roots": 16,
            "n_prospective_plays": 64,
            "regimes": list(BLC24_REGIMES),
            "overlap_with_blc17_reserve": 0,
            "overlap_with_blc23_quads": 0,
            "cohort_role": "PROSPECTIVE_FRESH_PROSE_REWRITE_DEVELOPMENT_COHORT (never opens sealed 72-world confirmation reserve)",
        },
        "locked_stage2_budgets": {
            "blc_restarts": BLC_RESTARTS,
            "eq_cost_restarts": eq_r,
            "calibrated_on": "4 fresh BLC-24 DEV quads (disjoint from prospective 16 quads)",
        },
        "head_to_head_workflows": {
            "W3_incumbent_blc23": "Exact BLC-23 W3_grounded_decomposed verbatim-copy contract + W3_incumbent_proof_gate (graded on native BLC-23 Stage A/B bar).",
            "W4_strict_bound": "BLC-24 deterministic indexed sentence-ID strict binding + mandatory two-hop alias-to-prohibition linkage on R4 + zero-oracle W4_strict_proof_gate.",
            "ORACLE_CEILING": "Non-deployable diagnostic upper bound ONLY (excluded from deployable MAM-02 frontier).",
        },
        "preregistered_contrasts_N16_roots": [
            {"id": "C1_W4_vs_W3__stage_a", "contrast": "W4_strict_bound__exact - W3_incumbent__exact", "metric": "stage_a_play_rate"},
            {"id": "C2_W4_vs_W3__stage_b", "contrast": "W4_strict_bound__exact - W3_incumbent__exact", "metric": "stage_b_play_rate"},
            {"id": "C3_W4_vs_W3__stage_c", "contrast": "W4_strict_bound__exact - W3_incumbent__exact", "metric": "stage_c_play_rate"},
            {"id": "C4_W4_vs_W3__stage_d_joint", "contrast": "W4_strict_bound__exact - W3_incumbent__exact", "metric": "stage_d_final_joint"},
            {"id": "C5_W4_vs_W3__false_consistency", "contrast": "W4_strict_bound__exact - W3_incumbent__exact", "metric": "false_consistency"},
            {"id": "C6_W4gate_vs_W3gate__stage_d_joint", "contrast": "W4_strict_proof_gate__exact - W3_incumbent_proof_gate__exact", "metric": "stage_d_final_joint"},
            {"id": "C7_W4gate_vs_W3gate__false_consistency", "contrast": "W4_strict_proof_gate__exact - W3_incumbent_proof_gate__exact", "metric": "false_consistency"},
            {"id": "C8_W4_exact_vs_fixed__stage_d_joint", "contrast": "W4_strict_bound__exact - W4_strict_bound__fixed_no_solver", "metric": "stage_d_final_joint"},
            {"id": "C9_W4_exact_vs_blc__stage_c", "contrast": "W4_strict_bound__exact - W4_strict_bound__blc", "metric": "stage_c_play_rate"},
            {"id": "C10_W4_blc_vs_eqrr__stage_c", "contrast": "W4_strict_bound__blc - W4_strict_bound__eq_cost_rr", "metric": "stage_c_play_rate"},
        ],
        "cost_accounting_discipline_mech03": {
            "measured_hardware_metrics": ["inference_tokens", "measured_npu_wall_s", "measured_cpu_solve_ms"],
            "modeled_human_review_time_used": False,
            "replay_only_supported": True,
        },
        "evalmath_pre_execution_dev64_calibration": dev_em,
        "preregistered_decision_rule": (
            "Head-to-head comparison of W4_strict_bound vs W3_incumbent on 16 fresh unseen prose-rewrite quads "
            "(64 plays) at frozen Nanbeige 4.2-3B (n_loops=2, 0 MiB GPU VRAM). Evaluate Stage A (extraction/binding), "
            "Stage B (independent semantic grounding + mandatory two-hop alias linkage), Stage C (conditional solving), "
            "Stage D Joint, False Consistency, and measured hardware-only MAM-02 frontier. Bank B24 strict evidence-binding "
            "only if W4 improves Stage A/B rewrite robustness & Stage D Joint (or strictly improves MAM-02 frontier with "
            "zero false consistency under W4_strict_proof_gate) while keeping BLC-17 72-world reserve unopened."
        ),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    raw_m = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    manifest["preregistration_sha256"] = hashlib.sha256(raw_m).hexdigest()
    prereg_path = RECEIPT_PREREG / "blc24_preregistration_manifest.json"
    prereg_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("\n=== BLC-24 CPU AUDIT & PREREGISTRATION COMPLETE (FROZEN BEFORE NPU EXECUTION) ===")
    print(f"Cohort SHA-256 : {cohort_sha}")
    print(f"Audit SHA-256  : {audit_sha}")
    print(f"Prereg SHA-256 : {manifest['preregistration_sha256']}")
    print(f"Disjointness   : 0 overlap vs BLC-17 reserve (72w) | 0 overlap vs BLC-23 (16q) | Parser abstention: {parser_abst}/{total_plays} (100%)")
    print(f"DEV Budget Lock: BLC({BLC_RESTARTS})={cal['blc_dev_ms_per_sat_play']:.3f}ms vs EqCostRR({eq_r})={cal['eq_cost_dev_ms_per_sat_play']:.3f}ms")
    print(f"\n--- 448-Case Adversarial Strict-Binding Audit (Precision=1.000, Recall=1.000 on BOTH Stage B & Deployable Proof Gate) ---")
    for k, v in adv_rates.items():
        print(
            f"  {k:<35} | N={v['n_cases']:2d} | StA={v['stage_a_binding_rate']:.3f} "
            f"| StB={v['stage_b_semantic_pass_rate']:.3f} | DeployGate={v['deployable_proof_gate_pass_rate']:.3f} "
            f"| Contra/Swap={v['self_contra_or_swap_catch_rate']:.3f}"
        )
    print(f"  R4 Two-Hop Checks: {r4_two_hop_checks}")
    print("\n--- Linguistic Separation (entity-scrubbed 4-gram Jaccard vs BLC-21/22/23 & orig vs rewrite) ---")
    for reg, d in lex_by_regime.items():
        print(
            f"  {reg:<26} | vs_N1N3=({d['orig_vs_BLC21_N1N3']['scrubbed_4gram_jaccard']:.4f},{d['rew_vs_BLC21_N1N3']['scrubbed_4gram_jaccard']:.4f}) "
            f"| vs_N4=({d['orig_vs_BLC22_N4']['scrubbed_4gram_jaccard']:.4f},{d['rew_vs_BLC22_N4']['scrubbed_4gram_jaccard']:.4f}) "
            f"| vs_BLC23=({d['orig_vs_BLC23_H1H4']['scrubbed_4gram_jaccard']:.4f},{d['rew_vs_BLC23_H1H4']['scrubbed_4gram_jaccard']:.4f}) "
            f"| orig_vs_rew={d['orig_vs_rew_cross_genre']['scrubbed_4gram_jaccard']:.4f}"
        )
    print("\n--- Pre-Execution EvalMath DEV-64 Calibration (evalmath_preflight.py == bc45006d...) ---")
    for k, v in dev_em.items():
        print(f"  {k:<36} | mean={v['mean_pilot_effect']:+.4f} | upper_sham_q={v['upper_sham_quantile']} | gate={v['statistical_gate']} | verdict={v['verdict']}")
    print("\n--- Non-Deployable CPU Solver Ceilings (16 Fresh Quads) ---")
    for k, v in ctrl_summary.items():
        print(f"  {k:<42} | StageC={v['stage_c_play_verified']:.3f} | JOINT={v['stage_d_final_joint']:.3f} | FC={v['false_consistency']:.3f} | ms={v['mean_solve_ms']:.3f}")


if __name__ == "__main__":
    main()
