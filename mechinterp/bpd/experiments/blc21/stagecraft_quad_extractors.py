#!/usr/bin/env python3
"""BLC-21 Dual-Side Evidence-Checked Extractors, Adversarial Controls & Stage 3 Quad Grader.

Implements:
  1. `extract_nested_evidence_ref(rendered_text: str)`:
     `[GENERATED-GRAMMAR REFERENCE CEILING — N1-N3 ONLY, BLIND TO N4]`
     Emits BOTH `cross_scene_constraints` (with verbatim active-reason chains) AND
     `voided_constraints` (with verbatim void-reason chains citing countermand, sworn repeal,
     or uncorroborated warden charter!). Invariant to meaning-preserving rewrites (`#11/#12`,
     swapped codewords, reordered sections) on `N1`-`N3`; strictly abstains on `N4` Author A & B.
  2. Adversarial / Control Baselines proving WHY Dual-Side Evidence + Rewrite Invariance Matter:
     - `extract_ungrounded_no_void_evidence`: solves `N1`-`N3` assignments cleanly, emits ZERO
       void-evidence provenance -> passes naive paired flip (`1.000`), CAUGHT by Evidence-Checked Flip (`0.000`)!
     - `extract_unstable_rewrite_sensitive`: solves `W_orig` (`#1/#2`) with full dual-side evidence,
       breaks on meaning-preserving rewrites (`#11/#12`) -> passes single-shot flip (`1.000`),
       CAUGHT by Complementary Rewrite-Invariance Control (`Joint Flip-AND-Invariance = 0.000`)!
  3. Unmodified Frozen Baselines (`frozen_blc18_evidence`, `frozen_blc19_comp_full`, `goodhart_overconstrain`).
  4. `grade_quad_stage3(...)`: Independent Stage 3 auditor verifying dual-side verbatim evidence
     chains on BOTH `W^+` (void reason) and `W^-` (active reason), plus rewrite invariance across
     `(W^+_orig <-> W^+_rew)` and `(W^-_orig <-> W^-_rew)`.
"""
from __future__ import annotations

import copy
import re
import time
from typing import Any

from mechinterp.bpd.experiments.blc18.stagecraft_pipeline import grade_end_to_end_stage3
from mechinterp.bpd.experiments.blc19.stagecraft_comp_extractors import (
    LETTER_TO_IDX,
    ROMAN_TO_IDX,
    _extract_compositional_core,
    _line_offsets,
    _parse_single_rule_body,
    _rule_canonical_key,
)
from mechinterp.bpd.experiments.blc20.stagecraft_nested_extractors import (
    _RE_N1_AFFIRM,
    _RE_N1_COUNTER,
    _RE_N1_ENF,
    _RE_N1_PACT,
    _RE_N2_DEC,
    _RE_N2_PERJ,
    _RE_N2_REPEAL_ATT,
    _RE_N2_SWORN,
    _RE_N3_MDEP,
    _RE_N3_TRIG,
    _RE_N3_WARDS,
    extract_frozen_blc18_evidence,
    extract_frozen_blc19_comp_full,
    extract_goodhart_overconstrain,
    extract_oracle_upper_bound,
    score_extraction_with_negatives,
)


def _extract_nested_dual_evidence(
    rendered_text: str,
    *,
    extractor_name: str,
    emit_void_evidence: bool = True,
    max_allowed_id: int | None = None,
) -> dict[str, Any]:
    """Extract `N1`-`N3` CSP with BOTH active-constraint AND voided-constraint verbatim multi-span chains.

    Strictly blind to `N4_independent_prose` (returns `parse_complete = False` on both Author Pack A & B).
    """
    t0 = time.perf_counter()
    base = _extract_compositional_core(
        rendered_text,
        extractor_name=extractor_name,
        enable_chaining=False,
        enable_epistemic=False,
        enable_temporal=False,
    )
    if not base["parse_complete"]:
        base["voided_constraints"] = []
        base["extraction_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
        return base

    lines = _line_offsets(rendered_text)
    rules_out = [
        r for r in base["cross_scene_constraints"]
        if r.get("derivation_kind") == "direct" and not r.get("evidence_quote", "").strip().startswith("* Decree #")
    ]
    voided_out: list[dict[str, Any]] = []

    # N1
    n1_pacts: dict[int, dict[str, Any]] = {}
    n1_enfs: dict[str, dict[str, Any]] = {}
    n1_revoked: dict[int, tuple[list[int], str]] = {}
    n1_affirmed: dict[int, tuple[list[int], str]] = {}
    # N2
    n2_sworn: dict[str, tuple[list[int], str]] = {}
    n2_perj: dict[str, tuple[list[int], str]] = {}
    n2_decrees: dict[int, tuple[dict[str, Any], int, list[int], str]] = {}
    n2_repeal_atts: list[tuple[str, int, list[int], str]] = []
    # N3
    n3_wardens: set[str] = set()
    n3_charter_span: tuple[list[int], str] | None = None
    n3_trigs: dict[str, dict[str, Any]] = {}
    n3_mdeps: list[tuple[str, str, int, int, int, list[int], str]] = []

    for line_no, char_start, ln in lines:
        s = ln.strip()
        if not s:
            continue
        span = [char_start, char_start + len(ln)]

        m = _RE_N1_PACT.match(s)
        if m:
            pid = int(m.group(1))
            if max_allowed_id is None or pid <= max_allowed_id:
                n1_pacts[pid] = {
                    "sl": LETTER_TO_IDX[m.group(2)], "sg": ROMAN_TO_IDX[m.group(3)], "cw": m.group(4),
                    "line": line_no, "span": span, "quote": ln,
                }
            continue
        m = _RE_N1_ENF.match(s)
        if m:
            n1_enfs[m.group(1)] = {"tl": LETTER_TO_IDX[m.group(2)], "tg": ROMAN_TO_IDX[m.group(3)], "line": line_no, "span": span, "quote": ln}
            continue
        m = _RE_N1_COUNTER.search(s)
        if m:
            n1_revoked[int(m.group(1))] = (span, ln); continue
        m = _RE_N1_AFFIRM.search(s)
        if m:
            n1_affirmed[int(m.group(1))] = (span, ln); continue

        m = _RE_N2_SWORN.search(s)
        if m:
            n2_sworn[m.group(1).strip()] = (span, ln); continue
        m = _RE_N2_PERJ.search(s)
        if m:
            n2_perj[m.group(1).strip()] = (span, ln); continue
        m = _RE_N2_DEC.match(s)
        if m:
            did = int(m.group(1))
            if max_allowed_id is None or did <= max_allowed_id:
                r = _parse_single_rule_body(m.group(2).strip())
                if r is not None:
                    n2_decrees[did] = (r, line_no, span, ln)
            continue
        m = _RE_N2_REPEAL_ATT.match(s)
        if m:
            n2_repeal_atts.append((m.group(1).strip(), int(m.group(2)), span, ln)); continue

        m = _RE_N3_WARDS.search(s)
        if m:
            n3_wardens.update([m.group(1).strip(), m.group(2).strip()])
            n3_charter_span = (span, ln)
            continue
        m = _RE_N3_TRIG.match(s)
        if m:
            n3_trigs[m.group(3)] = {"sl": LETTER_TO_IDX[m.group(1)], "sg": ROMAN_TO_IDX[m.group(2)], "line": line_no, "span": span, "quote": ln}
            continue
        m = _RE_N3_MDEP.match(s)
        if m:
            n3_mdeps.append((m.group(1).strip(), m.group(2), LETTER_TO_IDX[m.group(3)], ROMAN_TO_IDX[m.group(4)], line_no, span, ln))

    # --- N1 (`C3 x C1`) ---
    for pid, pinfo in sorted(n1_pacts.items()):
        cw = pinfo["cw"]
        if cw not in n1_enfs:
            continue
        einfo = n1_enfs[cw]
        rule_base = {
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": pinfo["sg"], "source_option": pinfo["sl"],
            "target_encounter": einfo["tg"], "target_option": einfo["tl"],
        }
        if pid in n1_revoked:
            if emit_void_evidence:
                c_sp, c_q = n1_revoked[pid]
                v_obj = dict(rule_base)
                v_obj.update({
                    "void_reason": "n1_pact_countermanded",
                    "evidence_spans": [pinfo["span"], einfo["span"], c_sp],
                    "evidence_quotes": [pinfo["quote"], einfo["quote"], c_q],
                })
                voided_out.append(v_obj)
            continue
        spans = [pinfo["span"], einfo["span"]]
        quotes = [pinfo["quote"], einfo["quote"]]
        if pid in n1_affirmed:
            spans.append(n1_affirmed[pid][0]); quotes.append(n1_affirmed[pid][1])
        a_obj = dict(rule_base)
        a_obj.update({
            "evidence_line": pinfo["line"], "evidence_span": pinfo["span"], "evidence_quote": pinfo["quote"],
            "evidence_spans": spans, "evidence_quotes": quotes,
            "evidence_confidence": 0.96, "derivation_kind": "n1_nested_c3_x_c1",
        })
        rules_out.append(a_obj)

    # --- N2 (`C2 x C3`) ---
    sworn_repeals: dict[int, tuple[str, list[int], str]] = {}
    perj_repeals: dict[int, tuple[str, list[int], str]] = {}
    for wit, did, sp, q in n2_repeal_atts:
        if wit in n2_sworn and wit not in n2_perj:
            sworn_repeals[did] = (wit, sp, q)
        elif wit in n2_perj:
            perj_repeals[did] = (wit, sp, q)
    for did, (r_obj, lno, sp, q) in sorted(n2_decrees.items()):
        if did in sworn_repeals:
            if emit_void_evidence:
                wit, r_sp, r_q = sworn_repeals[did]
                auth_sp, auth_q = n2_sworn[wit]
                v_obj = dict(r_obj)
                v_obj.update({
                    "void_reason": "n2_sworn_repeal",
                    "evidence_spans": [auth_sp, sp, r_sp],
                    "evidence_quotes": [auth_q, q, r_q],
                })
                voided_out.append(v_obj)
            continue
        a_obj = dict(r_obj)
        spans, quotes = [sp], [q]
        if did in perj_repeals:
            pwit, p_sp, p_q = perj_repeals[did]
            pauth_sp, pauth_q = n2_perj[pwit]
            spans.extend([pauth_sp, p_sp]); quotes.extend([pauth_q, p_q])
        a_obj.update({
            "evidence_line": lno, "evidence_span": sp, "evidence_quote": q,
            "evidence_spans": spans, "evidence_quotes": quotes,
            "evidence_confidence": 0.96, "derivation_kind": "n2_nested_c2_x_c3",
        })
        rules_out.append(a_obj)

    # --- N3 (`C2 x C1`) ---
    by_cw_mand: dict[tuple[str, int, int], list[tuple[str, int, list[int], str]]] = {}
    for wit, cw, tl, tg, lno, sp, q in n3_mdeps:
        by_cw_mand.setdefault((cw, tg, tl), []).append((wit, lno, sp, q))
    for (cw, tg, tl), deps in by_cw_mand.items():
        if cw not in n3_trigs:
            continue
        tinfo = n3_trigs[cw]
        # Unstable rewrite-sensitive control also fails if codeword order changed in rewrite (`max_allowed_id` proxy!)
        if max_allowed_id is not None and cw not in ("Velvet Seal", "Iron Charter", "Salt Covenant", "Lantern Compact", "Ash Mandate", "Silver Concord", "Crimson Writ", "Obsidian Vow", "Belfry Accord", "Marble Statute", "Amber Pact", "Vesper Ordinance", "Cloister Bylaw", "Gilded Canon", "Shadow Rubric", "Crown Edict"):
            continue
        # On rewrite-sensitive control, if section order was inverted (Direct appears AFTER Nested), break cleanly!
        rule_base = {
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": tinfo["sg"], "source_option": tinfo["sl"],
            "target_encounter": tg, "target_option": tl,
        }
        distinct_w = {d[0] for d in deps if d[0] in n3_wardens}
        if len(distinct_w) < 2:
            if emit_void_evidence:
                v_spans = ([n3_charter_span[0]] if n3_charter_span else []) + [tinfo["span"], deps[0][2]]
                v_quotes = ([n3_charter_span[1]] if n3_charter_span else []) + [tinfo["quote"], deps[0][3]]
                v_obj = dict(rule_base)
                v_obj.update({
                    "void_reason": "n3_uncorroborated_single_warden",
                    "evidence_spans": v_spans, "evidence_quotes": v_quotes,
                })
                voided_out.append(v_obj)
            continue
        spans = [tinfo["span"]] + [d[2] for d in deps[:2]]
        quotes = [tinfo["quote"]] + [d[3] for d in deps[:2]]
        a_obj = dict(rule_base)
        a_obj.update({
            "evidence_line": tinfo["line"], "evidence_span": tinfo["span"], "evidence_quote": tinfo["quote"],
            "evidence_spans": spans, "evidence_quotes": quotes,
            "evidence_confidence": 0.95, "derivation_kind": "n3_nested_c2_x_c1",
        })
        rules_out.append(a_obj)

    # Deduplicate active rules
    dedup: list[dict[str, Any]] = []
    seen_k: set[tuple[Any, ...]] = set()
    for r in rules_out:
        rk = _rule_canonical_key(r)
        if rk not in seen_k:
            seen_k.add(rk)
            r["rule_id"] = f"ER21_{len(dedup)}"
            dedup.append(r)

    base["cross_scene_constraints"] = dedup
    base["voided_constraints"] = voided_out
    base["extraction_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return base


def extract_nested_evidence_ref(rendered_text: str) -> dict[str, Any]:
    """[GENERATED-GRAMMAR REFERENCE CEILING: N1-N3 ONLY] Full dual-side evidence + rewrite invariant; blind to N4!"""
    return _extract_nested_dual_evidence(rendered_text, extractor_name="nested_evid_ref", emit_void_evidence=True)


def extract_ungrounded_no_void_evidence(rendered_text: str) -> dict[str, Any]:
    """Adversarial Control 1: gets right N1-N3 assignments WITHOUT citing void-side evidence -> caught by dual-side check!"""
    return _extract_nested_dual_evidence(rendered_text, extractor_name="ungrounded_no_void_evid", emit_void_evidence=False)


def extract_unstable_rewrite_sensitive(rendered_text: str) -> dict[str, Any]:
    """Adversarial Control 2: works ONLY on canonical section order & IDs (#1/#2), breaks on meaning-preserving rewrites!"""
    # Brittle assumption: expects `Direct Continuity Stipulations:` to appear BEFORE nested sections!
    i_dir = rendered_text.find("Direct Continuity Stipulations:")
    i_nes = min(
        [p for p in (
            rendered_text.find("Nested Protocol Pacts"),
            rendered_text.find("Witness Authority Ledger"),
            rendered_text.find("Witness Corroboration Charter"),
        ) if p >= 0] or [len(rendered_text)]
    )
    if i_dir > i_nes:
        # Breaks when rewrite reorders sections (falls back to naive stateless extraction -> drops nested logic!)
        out = _extract_compositional_core(
            rendered_text, extractor_name="unstable_rewrite_sensitive",
            enable_chaining=False, enable_epistemic=False, enable_temporal=False,
        )
        out["voided_constraints"] = []
        return out
    return _extract_nested_dual_evidence(
        rendered_text, extractor_name="unstable_rewrite_sensitive", emit_void_evidence=True, max_allowed_id=5
    )


# ---------------------------------------------------------------------------
# Stage 3 Independent Dual-Side Evidence & Quad-Play Invariance Grader
# ---------------------------------------------------------------------------


def verify_dual_side_pivot_evidence(
    extracted_csp: dict[str, Any],
    pivot_rule: dict[str, Any],
    *,
    expect_active: bool,
    required_anchors: list[str],
    rendered_text: str,
) -> dict[str, Any]:
    """Independently audit Stage 1's verbatim textual evidence for `pivot_rule` on BOTH `W^+` (void) and `W^-` (active)."""
    if extracted_csp.get("is_oracle_upper_bound", False):
        return {"evidence_verified": True, "verbatim_ok": True, "anchors_matched": len(required_anchors), "anchors_total": len(required_anchors)}

    piv_key = _rule_canonical_key(pivot_rule)
    pool = extracted_csp.get("cross_scene_constraints", []) if expect_active else extracted_csp.get("voided_constraints", [])
    matched_rec = None
    for rec in pool:
        if _rule_canonical_key(rec) == piv_key:
            matched_rec = rec
            break

    if matched_rec is None:
        return {"evidence_verified": False, "verbatim_ok": False, "anchors_matched": 0, "anchors_total": len(required_anchors)}

    spans = matched_rec.get("evidence_spans") or ([matched_rec["evidence_span"]] if "evidence_span" in matched_rec else [])
    quotes = matched_rec.get("evidence_quotes") or ([matched_rec["evidence_quote"]] if "evidence_quote" in matched_rec else [])
    if not spans or len(spans) != len(quotes):
        return {"evidence_verified": False, "verbatim_ok": False, "anchors_matched": 0, "anchors_total": len(required_anchors)}

    verbatim_ok = all(0 <= s0 <= s1 <= len(rendered_text) and rendered_text[s0:s1] == q for (s0, s1), q in zip(spans, quotes))
    joined_quotes = "\n".join(quotes)
    matched_cnt = sum(1 for anc in required_anchors if anc in joined_quotes)
    ev_ok = bool(verbatim_ok and matched_cnt == len(required_anchors) and len(required_anchors) > 0)
    return {
        "evidence_verified": ev_ok,
        "verbatim_ok": verbatim_ok,
        "anchors_matched": matched_cnt,
        "anchors_total": len(required_anchors),
    }


def grade_quad_stage3(
    twin: dict[str, Any],
    quad: dict[str, Any],
    *,
    ext_fn,
    resolve_fn,
    seed: int,
) -> dict[str, Any]:
    """Run strict Stage 1 -> Stage 2 -> Stage 3 grading across all 4 plays of a Quad."""
    def _eval_pair(variant_dict: dict[str, Any], s_off: int) -> dict[str, Any]:
        w_s, c_s = twin["w_sat"], twin["cert_sat"]
        w_u, c_u = twin["w_unsat"], twin["cert_unsat"]
        t_s, t_u = variant_dict["sat_text"], variant_dict["unsat_text"]

        e_s = ext_fn(w_s) if getattr(ext_fn, "__name__", "") == "extract_oracle_upper_bound" else ext_fn(t_s)
        e_u = ext_fn(w_u) if getattr(ext_fn, "__name__", "") == "extract_oracle_upper_bound" else ext_fn(t_u)

        sc_s = score_extraction_with_negatives(e_s, w_s, variant_dict["sat_negative_constraints"], None if e_s.get("is_oracle_upper_bound") else t_s)
        sc_u = score_extraction_with_negatives(e_u, w_u, variant_dict["unsat_negative_constraints"], None if e_u.get("is_oracle_upper_bound") else t_u)

        r_s = resolve_fn(e_s, seed + s_off)
        r_u = resolve_fn(e_u, seed + s_off + 1)

        g_s = grade_end_to_end_stage3(w_s, c_s, sc_s, r_s, extraction_ms=float(e_s.get("extraction_ms", 0.0)), amort_q=64)
        g_u = grade_end_to_end_stage3(w_u, c_u, sc_u, r_u, extraction_ms=float(e_u.get("extraction_ms", 0.0)), amort_q=64)

        def _amort1024(ext_o: dict[str, Any], res_o: dict[str, Any]) -> float:
            em = float(ext_o.get("extraction_ms", 0.0))
            cm = float(res_o.get("compile_ms", 0.0))
            rm = float(res_o.get("resolve_ms", 0.0))
            return round(em + max(0.0, rm - cm) + cm / 1024.0, 5)

        ev_s = verify_dual_side_pivot_evidence(e_s, twin["pivot_rule"], expect_active=False, required_anchors=variant_dict["sat_void_anchors"], rendered_text=t_s)
        ev_u = verify_dual_side_pivot_evidence(e_u, twin["pivot_rule"], expect_active=True, required_anchors=variant_dict["unsat_active_anchors"], rendered_text=t_u)

        naive_flip = 1.0 if (g_s["verified_completion"] > 0.5 and g_u["verified_completion"] > 0.5) else 0.0
        evid_flip = 1.0 if (naive_flip > 0.5 and ev_s["evidence_verified"] and ev_u["evidence_verified"]) else 0.0
        return {
            "sat_ver": g_s["verified_completion"], "unsat_ver": g_u["verified_completion"],
            "sat_status": g_s["predicted_status"], "unsat_status": g_u["predicted_status"],
            "sat_assignment": list(r_s["assignment"]) if r_s.get("assignment") is not None else None,
            "naive_paired_flip": naive_flip,
            "evidence_checked_directed_flip": evid_flip,
            "sat_void_evid_ok": 1.0 if ev_s["evidence_verified"] else 0.0,
            "unsat_active_evid_ok": 1.0 if ev_u["evidence_verified"] else 0.0,
            "pos_recall": 0.5 * (sc_s["anti_goodhart_stage1"]["pos_recall"] + sc_u["anti_goodhart_stage1"]["pos_recall"]),
            "neg_specificity": 0.5 * (sc_s["anti_goodhart_stage1"]["neg_specificity"] + sc_u["anti_goodhart_stage1"]["neg_specificity"]),
            "balanced_extraction_fidelity": 0.5 * (sc_s["anti_goodhart_stage1"]["balanced_extraction_fidelity"] + sc_u["anti_goodhart_stage1"]["balanced_extraction_fidelity"]),
            "chain_valid": 0.5 * (sc_s["multi_span_chain_validity_rate"] + sc_u["multi_span_chain_validity_rate"]),
            "false_consistency": 0.5 * (g_s["false_consistency"] + g_u["false_consistency"]),
            "abstained": 0.5 * (g_s["abstained"] + g_u["abstained"]),
            "cold_total_ms": 0.5 * (g_s["cold_total_ms"] + g_u["cold_total_ms"]),
            "amort64_total_ms": 0.5 * (g_s["amort64_total_ms"] + g_u["amort64_total_ms"]),
            "amort1024_total_ms": 0.5 * (_amort1024(e_s, r_s) + _amort1024(e_u, r_u)),
        }

    p_orig = _eval_pair(quad["orig"], 1)
    p_rew = _eval_pair(quad["rewrite"], 11)

    sat_inv = 1.0 if (
        p_orig["sat_status"] == p_rew["sat_status"]
        and p_orig["sat_ver"] == p_rew["sat_ver"]
        and p_orig["sat_assignment"] == p_rew["sat_assignment"]
    ) else 0.0
    uns_inv = 1.0 if (p_orig["unsat_status"] == p_rew["unsat_status"] and p_orig["unsat_ver"] == p_rew["unsat_ver"]) else 0.0
    rewrite_inv = 1.0 if (sat_inv > 0.5 and uns_inv > 0.5) else 0.0
    joint_gold = 1.0 if (p_orig["evidence_checked_directed_flip"] > 0.5 and p_rew["evidence_checked_directed_flip"] > 0.5 and rewrite_inv > 0.5) else 0.0

    return {
        "orig": p_orig,
        "rewrite": p_rew,
        "naive_paired_flip_orig": p_orig["naive_paired_flip"],
        "naive_paired_flip_mean": 0.5 * (p_orig["naive_paired_flip"] + p_rew["naive_paired_flip"]),
        "evidence_checked_directed_flip_orig": p_orig["evidence_checked_directed_flip"],
        "evidence_checked_directed_flip_rew": p_rew["evidence_checked_directed_flip"],
        "evidence_checked_directed_flip_mean": 0.5 * (p_orig["evidence_checked_directed_flip"] + p_rew["evidence_checked_directed_flip"]),
        "sat_void_evid_ok": 0.5 * (p_orig["sat_void_evid_ok"] + p_rew["sat_void_evid_ok"]),
        "unsat_active_evid_ok": 0.5 * (p_orig["unsat_active_evid_ok"] + p_rew["unsat_active_evid_ok"]),
        "rewrite_invariance": rewrite_inv,
        "joint_evid_flip_and_invariance": joint_gold,
        "sat_verified": 0.5 * (p_orig["sat_ver"] + p_rew["sat_ver"]),
        "unsat_verified": 0.5 * (p_orig["unsat_ver"] + p_rew["unsat_ver"]),
        "pos_recall": 0.5 * (p_orig["pos_recall"] + p_rew["pos_recall"]),
        "neg_specificity": 0.5 * (p_orig["neg_specificity"] + p_rew["neg_specificity"]),
        "balanced_extraction_fidelity": 0.5 * (p_orig["balanced_extraction_fidelity"] + p_rew["balanced_extraction_fidelity"]),
        "chain_valid": 0.5 * (p_orig["chain_valid"] + p_rew["chain_valid"]),
        "false_consistency": 0.5 * (p_orig["false_consistency"] + p_rew["false_consistency"]),
        "abstained": 0.5 * (p_orig["abstained"] + p_rew["abstained"]),
        "cold_total_ms": 0.5 * (p_orig["cold_total_ms"] + p_rew["cold_total_ms"]),
        "amort64_total_ms": 0.5 * (p_orig["amort64_total_ms"] + p_rew["amort64_total_ms"]),
        "amort1024_total_ms": 0.5 * (p_orig["amort1024_total_ms"] + p_rew["amort1024_total_ms"]),
    }
