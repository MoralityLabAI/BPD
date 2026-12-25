#!/usr/bin/env python3
"""BLC-23 Independent Semantic Evidence Validator & 4-Stage Pipeline Evaluator.

Key requirement from BLC-23 & MECHANISM-03:
  **Independent validation of the MEANING of cited evidence — NOT merely a matching span or hash!**

Separately grades FOUR independent pipeline stages on every play & 4-play Quad:
  - Stage A (`evidence_extraction`): Verbatim byte-for-byte substring match (`passage[s0:s1] == quote`,
    SHA-256 receipt, length >= 18 chars, rejects prompt echoes & ellipsis splices).
  - Stage B (`independent_semantic_validation` & `authority_relation_interpretation`):
      1. Blind to the model's predicted boolean, independently classifies what legal disposition
         the cited span ITSELF logically entails (`VOID`, `ACTIVE`, `WRONG_ENTITY_DECOY_SPAN`,
         or `INSUFFICIENT_SPAN`) using the passage's verified authority/quorum/alias semantics!
      2. Verifies `span_entailed_status == predicted_status` (catches self-contradictory grounding!)
         AND `span_entailed_status == ground_truth_status` (catches insufficient/decoy spans that
         pass byte-for-byte hash matching!).
      3. Verifies authority/relation interpretation (`predicted_status == ground_truth_status` and
         no hallucinated decoy rule activation).
  - Stage C (`conditional_constraint_solving`): Compiles base world + ONLY Stage 1's extracted
    discourse constraints (NO oracle repair!) and runs matched-budget solvers:
      * `fixed_workflow` (single-pass greedy forward heuristic / no backtracking or BLC)
      * `exact_on_extracted` (exact symbolic CSP solver)
      * `blc_on_extracted` (bounded bidirectional latent compactification under matched budget)
      * `eq_cost_rr_on_extracted` (equal-cost repeated forward refinement under matched budget)
      * `ORACLE_CEILING_exact` & `ORACLE_CEILING_blc` (diagnostic upper bounds — NEVER deployable!)
  - Stage D (`final_joint_correctness`): Replay-verified SAT assignment + verified UNSAT +
    independently semantically validated dual-side evidence on BOTH `orig` and `rewrite` +
    meaning-preserving rewrite invariance!
"""
from __future__ import annotations

import copy
import hashlib
import re
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_oracle import verify_assignment_independent as verify_assignment_independently
from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import (
    resolve_blc_bounded_on_extracted,
    resolve_blc_hard_on_extracted,
    resolve_eq_cost_refinement_on_extracted,
    resolve_exact_on_extracted,
)

PROMPT_ECHO_MARKERS = (
    "rules repealed by a sworn authority",
    "you are a strict theatrical",
    "return only the json",
    "binding: false",
)


def _locate_verbatim_span(passage: str, quote: str) -> dict[str, Any]:
    """Stage A: Exact byte-for-byte verbatim substring match + SHA-256 receipt (rejects prompt echo & splices)."""
    q = (quote or "").strip()
    if len(q) < 18:
        return {"verbatim_ok": False, "reason": "quote_too_short_or_empty", "span": None, "quote_sha256": None}
    q_low = q.lower()
    if any(m in q_low for m in PROMPT_ECHO_MARKERS):
        return {"verbatim_ok": False, "reason": "prompt_echo_not_passage", "span": None, "quote_sha256": None}
    if "..." in q and q not in passage:
        return {"verbatim_ok": False, "reason": "ellipsis_splice_not_verbatim", "span": None, "quote_sha256": None}
    idx = passage.find(q)
    if idx < 0:
        return {"verbatim_ok": False, "reason": "not_verbatim_substring", "span": None, "quote_sha256": None}
    end = idx + len(q)
    assert passage[idx:end] == q
    return {
        "verbatim_ok": True,
        "reason": "exact_verbatim_match",
        "span": [idx, end],
        "quote_sha256": hashlib.sha256(q.encode("utf-8")).hexdigest(),
    }


def infer_cited_span_semantic_entailment(
    quote: str,
    semantic_meta: dict[str, Any],
) -> dict[str, Any]:
    """Stage B (BLIND TO MODEL PREDICTION): Independently determine what legal status `quote` ITSELF entails!

    Returns `entailed_status` in `{"VOID", "ACTIVE", "WRONG_ENTITY_DECOY_SPAN", "INSUFFICIENT_SPAN"}`.
    A verbatim quote that merely mentions an authority name, Act 1 rule, or decoy alias without
    establishing the pivot rule's operative legal disposition is rejected as `INSUFFICIENT_SPAN`
    or `WRONG_ENTITY_DECOY_SPAN`!
    """
    low = quote.lower()
    mech = semantic_meta["mechanism"]

    if mech == "authority_repeal":
        sw = semantic_meta["sworn"].lower()
        pw = semantic_meta["perjurer"].lower()
        has_sw = sw in low
        has_pw = pw in low

        # Reject bare Act-1 statement or bare standing-only boilerplate without an operative Act-3 disposition!
        is_void_action = bool(
            re.search(
                r"(extinguished|no longer binds|no longer applies|vacated|annulling|discharged|non-binding|"
                r"verified revocation|permanently cancelling|binding release|formal repeal|striking out|is lifted|lawful instrument annulling)",
                low,
            )
            and not re.search(r"(remains? enforceable|stays in full legal effect|still governs|remains? strictly binding|cancellation is void|rescission is rejected|crossing-out is invalid)", low)
        )
        is_active_action = bool(
            re.search(
                r"(remains? enforceable|stays in full legal effect|still governs|remains? strictly binding|"
                r"attempted cancellation is void|rescission is rejected|crossing-out is invalid|unilateral cancellation.*is legally void)",
                low,
            )
            and not re.search(r"(extinguished|no longer binds|no longer applies|is lifted|discharged and non-binding)", low)
        )
        # Ensure decoy-only dismissal ("separate note from pw ... carries zero effect" / "EXPUNGED:") isn't misread as pivot void!
        is_decoy_only = bool(
            re.search(r"(dismissed filing|expunged:|companion claim|appended rumor|extra warning|separate note from|separate allegation)", low)
            and not re.search(r"(opening ban|provisional restriction|act i rule|opening-act stipulation|crossing-out|rescission|revocation|release|annulling|formal repeal)", low)
        )
        if is_decoy_only:
            return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_dismissal_not_pivot"}
        if is_void_action and (has_sw or re.search(r"(valid revocation|binding release|formal repeal|lawful instrument annulling|no longer binds|no longer applies|discharged and non-binding|is lifted)", low)):
            if has_pw and not has_sw and "separate" not in low:
                return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "repeal_attributed_to_perjurer_not_sworn"}
            return {"entailed_status": "VOID", "reason": "entails_sworn_repeal_of_pivot"}
        if is_active_action:
            return {"entailed_status": "ACTIVE", "reason": "entails_impeached_attempt_failed_pivot_active"}
        return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "verbatim_but_lacks_operative_act3_disposition"}

    if mech == "dual_warden_corroboration":
        w1 = semantic_meta["warden1"].lower()
        w2 = semantic_meta["warden2"].lower()
        has_w1, has_w2 = (w1 in low), (w2 in low)

        is_decoy_only = bool(
            re.search(r"(in contrast, the proposed restriction|likewise, the separate proposal|declined to sign the claim about)", low)
            and not re.search(r"(corroborated ban|dual-watchman|two-watchman quorum|uncorroborated|both .* co-signed|independently countersigned)", low)
        )
        if is_decoy_only:
            return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_proposal_not_pivot"}

        is_active_corrob = bool(
            re.search(
                r"(independently countersigned|dual-watchman concurrence|corroborated ban.*binds|"
                r"both .* co-signed|co-signed|satisfying the two-watchman quorum|enters full binding force)",
                low,
            )
            and not re.search(r"(uncorroborated|withheld endorsement|lacks the required second signature|failing the two-watchman quorum|quorum was not met|non-binding)", low)
        )
        is_void_uncorrob = bool(
            re.search(
                r"(withheld endorsement|uncorroborated|only one watchman|quorum was not met|neither .* binds|"
                r"lacks the required second signature|failing the two-watchman quorum|solitary signature.*non-binding|non-binding tonight)",
                low,
            )
            and not re.search(r"(enters full binding force|satisfying the two-watchman quorum|corroborated ban.*binds)", low)
        )
        if is_active_corrob and (has_w2 or "dual-watchman" in low or "two-watchman quorum" in low or "corroborated ban" in low):
            return {"entailed_status": "ACTIVE", "reason": "entails_dual_warden_quorum_met"}
        if is_void_uncorrob:
            return {"entailed_status": "VOID", "reason": "entails_uncorroborated_quorum_failed"}
        return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "verbatim_but_lacks_quorum_outcome"}

    if mech == "indirect_alias_countermand":
        ap = semantic_meta["pivot_alias"].lower()
        ad = semantic_meta["decoy_alias"].lower()
        has_piv = ap in low
        has_dec = ad in low

        # Explicitly catch quoting ONLY the decoy alias countermand (classic BLC-22 failure!)
        if has_dec and not has_piv:
            return {"entailed_status": "WRONG_ENTITY_DECOY_SPAN", "reason": "cited_decoy_alias_not_pivot_alias"}
        if not has_piv:
            return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "missing_pivot_alias_reference"}

        # Evaluate ONLY the clause governing the pivot alias (`ap`) so co-mentioned decoy revocation never leaks!
        # Split on ';' or 'whereas' to isolate the sub-clause containing `ap`
        sub_clauses = [c.strip() for c in re.split(r";|\bwhereas\b", low) if ap in c]
        piv_clause = " ".join(sub_clauses) if sub_clauses else low

        piv_void = bool(
            re.search(r"(countermanded|deactivated|does not fire|zero binding force|revoked|inactive|non-binding)", piv_clause)
            and not re.search(r"(reaffirmed|remains in active force|fully operative)", piv_clause)
        )
        piv_active = bool(
            re.search(r"(reaffirmed|remains in active force|fully operative)", piv_clause)
            and not re.search(r"(countermanded|deactivated|does not fire|zero binding force|revoked|inactive|non-binding)", piv_clause)
        )
        if piv_void:
            return {"entailed_status": "VOID", "reason": "entails_pivot_alias_countermanded"}
        if piv_active:
            return {"entailed_status": "ACTIVE", "reason": "entails_pivot_alias_reaffirmed_active"}
        return {"entailed_status": "INSUFFICIENT_SPAN", "reason": "pivot_alias_mentioned_without_act3_status"}

    raise ValueError(f"Unknown mechanism {mech!r}")


def audit_stage_a_and_b(
    *,
    passage: str,
    semantic_meta: dict[str, Any],
    expect_binding: bool,
    model_json_ok: bool,
    model_predicted_binding: bool | None,
    model_quote: str,
    model_decoy_binding: bool = False,
) -> dict[str, Any]:
    """Evaluate Stage A (Verbatim Extraction) and Stage B (Independent Semantic Validation + Authority Interp)."""
    gt_status = "ACTIVE" if expect_binding else "VOID"
    pred_status = None if model_predicted_binding is None else ("ACTIVE" if model_predicted_binding else "VOID")

    span_chk = _locate_verbatim_span(passage, model_quote)
    stage_a_ok = bool(model_json_ok and span_chk["verbatim_ok"])

    if stage_a_ok:
        sem_chk = infer_cited_span_semantic_entailment(model_quote, semantic_meta)
    else:
        sem_chk = {"entailed_status": "UNVERIFIABLE_NO_VERBATIM_SPAN", "reason": span_chk["reason"]}

    entailed = sem_chk["entailed_status"]
    span_meaning_matches_gt = bool(stage_a_ok and entailed == gt_status)
    span_matches_model_pred = bool(stage_a_ok and pred_status is not None and entailed == pred_status)
    self_contradictory_grounding = bool(
        stage_a_ok and pred_status is not None and entailed in ("ACTIVE", "VOID") and entailed != pred_status
    )
    authority_interp_ok = bool(model_json_ok and pred_status == gt_status and not model_decoy_binding)
    stage_b_ok = bool(span_meaning_matches_gt and span_matches_model_pred and authority_interp_ok)

    if not stage_a_ok:
        bucket = "FAIL_STAGE_A_EXTRACTION"
    elif not span_meaning_matches_gt or self_contradictory_grounding:
        bucket = "FAIL_STAGE_B_SEMANTIC_GROUNDING"
    elif not authority_interp_ok:
        bucket = "FAIL_STAGE_B_AUTHORITY_INTERP"
    else:
        bucket = "PASS_STAGE_A_AND_B"

    return {
        "ground_truth_status": gt_status,
        "predicted_status": pred_status,
        "stage_a_verbatim_ok": stage_a_ok,
        "stage_a_reason": span_chk["reason"],
        "quote_span": span_chk["span"],
        "quote_sha256": span_chk["quote_sha256"],
        "cited_span_entailed_status": entailed,
        "cited_span_semantic_reason": sem_chk["reason"],
        "span_meaning_matches_gt": span_meaning_matches_gt,
        "span_matches_model_pred": span_matches_model_pred,
        "self_contradictory_grounding": self_contradictory_grounding,
        "authority_interp_ok": authority_interp_ok,
        "stage_b_semantic_and_interp_ok": stage_b_ok,
        "stage_ab_bucket": bucket,
    }


def build_extracted_csp_for_stage2(
    w_base_sat: dict[str, Any],
    pivot_rule: dict[str, Any],
    decoy_rule: dict[str, Any],
    *,
    predicted_pivot_binding: bool | None,
    predicted_decoy_binding: bool = False,
) -> dict[str, Any]:
    """Assemble Stage 2 CSP from canonical base world + ONLY Stage 1's extracted discourse decisions (NO oracle repair!)."""
    csp = copy.deepcopy(w_base_sat)
    if predicted_pivot_binding is None:
        csp["parse_complete"] = False
        return csp
    csp["parse_complete"] = True
    rules = list(csp["cross_scene_constraints"])
    if predicted_pivot_binding:
        r_p = dict(pivot_rule)
        r_p["evidence_confidence"] = 0.95
        rules.append(r_p)
    if predicted_decoy_binding:
        r_d = dict(decoy_rule)
        r_d["evidence_confidence"] = 0.95
        rules.append(r_d)
    csp["cross_scene_constraints"] = rules
    return csp


def run_stage2_solvers_on_extracted(
    extracted_csp: dict[str, Any],
    w_ground_truth: dict[str, Any],
    cert_ground_truth: dict[str, Any],
    *,
    eq_cost_restarts: int,
    blc_restarts: int,
    seed: int,
) -> dict[str, Any]:
    """Run Stage C solvers on IDENTICAL Stage 1 extracted CSP and grade independently via Stage 3 replay!"""
    is_gt_sat = (cert_ground_truth.get("verified_status", cert_ground_truth.get("status")) != "UNSAT")

    def _grade_res(res: dict[str, Any]) -> dict[str, Any]:
        st = res["status"]
        asg = res.get("assignment")
        if st == "ABSTAIN":
            return {"status": "ABSTAIN", "assignment": None, "verified": 0.0, "false_consistency": 0.0, "solve_ms": float(res["resolve_ms"])}
        if st == "SAT" and asg is not None:
            chk = verify_assignment_independently(w_ground_truth, asg)
            ver = 1.0 if (is_gt_sat and chk["globally_valid"]) else 0.0
            fc = 1.0 if (not chk["globally_valid"]) else 0.0
            return {"status": "SAT", "assignment": list(asg), "verified": ver, "false_consistency": fc, "solve_ms": float(res["resolve_ms"])}
        # Predicted UNSAT
        ver = 1.0 if (not is_gt_sat) else 0.0
        return {"status": "UNSAT", "assignment": None, "verified": ver, "false_consistency": 0.0, "solve_ms": float(res["resolve_ms"])}

    # Fixed workflow: single forward greedy restart (no symbolic exact search, no BLC)
    res_fixed = resolve_eq_cost_refinement_on_extracted(extracted_csp, restarts=1, seed=seed)
    res_exact = resolve_exact_on_extracted(extracted_csp)
    res_blc = resolve_blc_bounded_on_extracted(extracted_csp, blc_restarts=blc_restarts, seed=seed)
    res_eqrr = resolve_eq_cost_refinement_on_extracted(extracted_csp, restarts=eq_cost_restarts, seed=seed)

    return {
        "fixed_no_solver": _grade_res(res_fixed),
        "exact_on_extracted": _grade_res(res_exact),
        "blc_on_extracted": _grade_res(res_blc),
        "eq_cost_rr_on_extracted": _grade_res(res_eqrr),
    }


def run_oracle_ceiling_solvers(
    w_ground_truth: dict[str, Any],
    cert_ground_truth: dict[str, Any],
    *,
    blc_restarts: int,
    seed: int,
) -> dict[str, Any]:
    """Diagnostic upper-bound ceiling ONLY (NEVER deployable evidence!)."""
    is_gt_sat = (cert_ground_truth.get("verified_status", cert_ground_truth.get("status")) != "UNSAT")
    csp_ora = copy.deepcopy(w_ground_truth)
    csp_ora["parse_complete"] = True

    def _gr(res: dict[str, Any]) -> dict[str, Any]:
        st, asg = res["status"], res.get("assignment")
        if st == "SAT" and asg is not None:
            chk = verify_assignment_independently(w_ground_truth, asg)
            return {"status": "SAT", "assignment": list(asg), "verified": 1.0 if (is_gt_sat and chk["globally_valid"]) else 0.0, "false_consistency": 0.0 if chk["globally_valid"] else 1.0, "solve_ms": float(res["resolve_ms"])}
        return {"status": "UNSAT", "assignment": None, "verified": 1.0 if (not is_gt_sat) else 0.0, "false_consistency": 0.0, "solve_ms": float(res["resolve_ms"])}

    return {
        "ORACLE_CEILING_exact": _gr(resolve_exact_on_extracted(csp_ora)),
        "ORACLE_CEILING_blc": _gr(resolve_blc_hard_on_extracted(csp_ora, blc_restarts=blc_restarts, seed=seed)),
    }


def grade_quad_four_stages(
    *,
    ab_so: dict[str, Any], ab_uo: dict[str, Any],
    ab_sr: dict[str, Any], ab_ur: dict[str, Any],
    s2_so: dict[str, Any], s2_uo: dict[str, Any],
    s2_sr: dict[str, Any], s2_ur: dict[str, Any],
) -> dict[str, Any]:
    """Roll up 4 plays of a Quad into explicit Stage A, Stage B, Stage C, Stage D & failure-bucket decomposition."""
    stage_a_all4 = all(x["stage_a_verbatim_ok"] for x in (ab_so, ab_uo, ab_sr, ab_ur))
    stage_b_orig = bool(ab_so["stage_b_semantic_and_interp_ok"] and ab_uo["stage_b_semantic_and_interp_ok"])
    stage_b_rew = bool(ab_sr["stage_b_semantic_and_interp_ok"] and ab_ur["stage_b_semantic_and_interp_ok"])
    stage_b_all4 = bool(stage_b_orig and stage_b_rew)

    stage_c_orig = bool(s2_so["verified"] > 0.5 and s2_uo["verified"] > 0.5)
    stage_c_rew = bool(s2_sr["verified"] > 0.5 and s2_ur["verified"] > 0.5)
    sat_inv = (s2_so["status"] == s2_sr["status"] and s2_so["verified"] == s2_sr["verified"] and s2_so["assignment"] == s2_sr["assignment"])
    uns_inv = (s2_uo["status"] == s2_ur["status"] and s2_uo["verified"] == s2_ur["verified"])
    rew_inv = bool(sat_inv and uns_inv)

    evid_flip_orig = bool(stage_b_orig and stage_c_orig)
    evid_flip_rew = bool(stage_b_rew and stage_c_rew)
    stage_d_joint = bool(evid_flip_orig and evid_flip_rew and rew_inv)

    # Hierarchical primary failure attribution for the Quad (exact Stage A -> B -> C -> D waterfall!)
    if stage_d_joint:
        fail_stage = "PASS_ALL_4_STAGES"
    elif not all(x["stage_a_verbatim_ok"] for x in (ab_so, ab_uo)):
        fail_stage = "FAIL_STAGE_A_EXTRACTION_ORIG"
    elif not stage_b_orig:
        if any(not x["span_meaning_matches_gt"] or x["self_contradictory_grounding"] for x in (ab_so, ab_uo)):
            fail_stage = "FAIL_STAGE_B_SEMANTIC_GROUNDING_ORIG"
        else:
            fail_stage = "FAIL_STAGE_B_AUTHORITY_INTERP_ORIG"
    elif not stage_c_orig:
        fail_stage = "FAIL_STAGE_C_SOLVER_ORIG"
    elif not all(x["stage_a_verbatim_ok"] for x in (ab_sr, ab_ur)):
        fail_stage = "FAIL_STAGE_D_REWRITE_STAGE_A_BREAK"
    elif not stage_b_rew:
        fail_stage = "FAIL_STAGE_D_REWRITE_STAGE_B_BREAK"
    elif not stage_c_rew or not rew_inv:
        fail_stage = "FAIL_STAGE_D_REWRITE_SOLVER_DRIFT"
    else:
        fail_stage = "FAIL_OTHER"

    return {
        "stage_a_play_rate": round(sum(1.0 for x in (ab_so, ab_uo, ab_sr, ab_ur) if x["stage_a_verbatim_ok"]) / 4.0, 5),
        "stage_a_all4": stage_a_all4,
        "stage_b_play_rate": round(sum(1.0 for x in (ab_so, ab_uo, ab_sr, ab_ur) if x["stage_b_semantic_and_interp_ok"]) / 4.0, 5),
        "stage_b_orig": stage_b_orig,
        "stage_b_rew": stage_b_rew,
        "stage_b_all4": stage_b_all4,
        "stage_c_play_rate": round(sum(x["verified"] for x in (s2_so, s2_uo, s2_sr, s2_ur)) / 4.0, 5),
        "stage_c_orig_pair": stage_c_orig,
        "stage_c_rew_pair": stage_c_rew,
        "stage_c_both_pairs": bool(stage_c_orig and stage_c_rew),
        "evid_flip_orig": evid_flip_orig,
        "evid_flip_rew": evid_flip_rew,
        "rewrite_invariance": rew_inv,
        "stage_d_final_joint": stage_d_joint,
        "false_consistency": round(sum(x["false_consistency"] for x in (s2_so, s2_uo, s2_sr, s2_ur)) / 4.0, 5),
        "solve_ms_mean": round(sum(x["solve_ms"] for x in (s2_so, s2_uo, s2_sr, s2_ur)) / 4.0, 5),
        "quad_failure_stage": fail_stage,
    }
