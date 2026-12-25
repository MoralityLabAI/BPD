#!/usr/bin/env python3
"""BLC-18 Strictly Isolated Stage 2 Resolvers & Stage 3 Independent Grading / Error Decomposition.

STRICT ANTI-LEAKAGE & NON-REPAIR GUARANTEE:
  - Every Stage 2 resolver accepts ONLY `extracted_csp: dict` (or `rendered_text: str` for
    `resolve_prose_only`). ZERO access to `canonical_world` or `oracle_cert`.
  - No resolver ever repairs missing/invented constraints from privileged world data.
  - Stage 3 (`grade_end_to_end_stage3`) independently verifies Stage 2's output against
    `canonical_world` via `StagecraftReplayEngine` and produces the exact stage-by-stage
    error decomposition (`VERIFIED_CORRECT`, `ABSTAINED`, `ERR_S1_FP_FALSE_UNSAT`,
    `ERR_S1_FN_FALSE_CONSISTENCY`, `ERR_S1_MIXED`, `ERR_S2_SOLVER_FAILURE`).
"""
from __future__ import annotations

import copy
import math
import random
import re
import time
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_blc import (
    _blc_backward_compaction,
    _rollout_forward_once,
)
from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (
    _compile_world_tables,
    solve_stagecraft_exact,
    verify_assignment_independent,
)
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS


def _is_extracted_runnable(extracted_csp: dict[str, Any]) -> bool:
    """Check strictly internal self-consistency of extracted CSP (NO canonical world lookup!)."""
    if not extracted_csp.get("parse_complete", False):
        return False
    G = int(extracted_csp["params"]["G"])
    K = int(extracted_csp["params"]["K"])
    if G <= 0 or K <= 0 or len(extracted_csp.get("encounters", [])) != G:
        return False
    init = extracted_csp.get("initial_state", {})
    actors = set(extracted_csp.get("actors", []))
    locs = set(extracted_csp.get("locations", []))
    props = set(extracted_csp.get("props", []))
    # Every actor referenced in encounters must have an extracted opening location,
    # and every prop referenced must have an extracted opening holder; otherwise ABSTAIN cleanly!
    for a in actors:
        if a not in init.get("actor_locations", {}):
            return False
    for p in props:
        if p not in init.get("prop_holders", {}):
            return False
    for r in extracted_csp.get("cross_scene_constraints", []):
        if int(r["source_encounter"]) >= G or int(r["target_encounter"]) >= G:
            return False
        if r["kind"] == "pair_forbid":
            if int(r["source_option"]) >= K or int(r["target_option"]) >= K:
                return False
        elif r["kind"] == "cast_bind_commitment":
            if r["required_actor"] not in actors:
                return False
        elif r["kind"] == "cast_forbid_commitment":
            if r["forbidden_actor"] not in actors:
                return False
    goal = extracted_csp.get("terminal_goal", {})
    for p, h in goal.get("required_prop_holders", {}).items():
        if p not in props or h not in actors:
            return False
    for a in goal.get("required_actor_knowledge", {}):
        if a not in actors:
            return False
    for a, loc in goal.get("required_actor_locations", {}).items():
        if a not in actors or loc not in locs:
            return False
    return True


def _filter_csp_by_evidence_confidence(
    extracted_csp: dict[str, Any],
    *,
    min_confidence: float,
) -> tuple[dict[str, Any], int]:
    """Create a relaxed copy dropping ONLY extracted rules/goal clauses with `evidence_confidence < min_confidence`.

    Uses strictly Stage 1's textual evidence confidence — ZERO privileged knowledge!
    """
    w_rel = copy.deepcopy(extracted_csp)
    orig_rules = extracted_csp.get("cross_scene_constraints", [])
    kept_rules = [r for r in orig_rules if float(r.get("evidence_confidence", 1.0)) >= min_confidence]
    dropped = len(orig_rules) - len(kept_rules)
    w_rel["cross_scene_constraints"] = kept_rules

    # Also relax low-confidence terminal goal clauses by rebuilding from surviving high-evidence citations!
    ge_list = extracted_csp.get("goal_evidence", [])
    if ge_list:
        high_ge = [ge for ge in ge_list if float(ge.get("evidence_confidence", 1.0)) >= min_confidence]
        low_cnt = len(ge_list) - len(high_ge)
        if low_cnt > 0:
            dropped += low_cnt
            rebuilt_props: dict[str, str] = {}
            rebuilt_know: dict[str, list[str]] = {}
            rebuilt_locs: dict[str, str] = {}
            rebuilt_req_sp: list[str] = []
            rebuilt_forb_sp: list[str] = []
            for ge in high_ge:
                cl = ge["clause"]
                if cl.startswith("prop:"):
                    pr, h = cl[5:].split("=", 1)
                    rebuilt_props[pr] = h
                elif cl.startswith("know:"):
                    a, sec = cl[5:].split(":", 1)
                    rebuilt_know.setdefault(a, []).append(sec)
                elif cl.startswith("loc:"):
                    a, loc = cl[4:].split("=", 1)
                    rebuilt_locs[a] = loc
                elif cl.startswith("req_spool:"):
                    rebuilt_req_sp.append(cl[10:])
                elif cl.startswith("forb_spool:"):
                    rebuilt_forb_sp.append(cl[11:])
            w_rel["terminal_goal"] = {
                "required_prop_holders": rebuilt_props,
                "required_actor_knowledge": {a: sorted(set(secs)) for a, secs in rebuilt_know.items()},
                "required_actor_locations": rebuilt_locs,
                "required_spools": sorted(set(rebuilt_req_sp)),
                "forbidden_spools": sorted(set(rebuilt_forb_sp)),
            }
            w_rel["goal_evidence"] = high_ge
    return w_rel, dropped


# ---------------------------------------------------------------------------
# Stage 2 Contestant 1: Direct Prose-Only Reasoning (NO Stage 1 CSP Extraction!)
# ---------------------------------------------------------------------------


def resolve_prose_only(rendered_text: str, *, seed: int = 42) -> dict[str, Any]:
    """Direct prose-only reasoning baseline reading ONLY `rendered_text: str` (ZERO CSP extraction!).

    Scores each encounter option by surface lexical overlap with Curtain Finale prose lines
    and penalizes explicit pairwise option mentions appearing in Continuity Constraints prose.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)
    lines = rendered_text.splitlines()
    m_st = re.search(r"Structure:\s*(\d+)\s*Encounters across\s*(\d+)\s*Acts \(Turns\),\s*(\d+)\s*Staging Options", rendered_text)
    if not m_st:
        return {
            "resolver": "prose_only",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.1,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    G, K = int(m_st.group(1)), int(m_st.group(3))

    # Extract raw finale prose tokens & rule prose tokens strictly as surface words
    goal_idx = next((i for i, l in enumerate(lines) if l.strip().startswith("Curtain Finale Requirements")), len(lines))
    rule_idx = next((i for i, l in enumerate(lines) if l.strip() == "Cross-Scene Continuity Constraints:"), goal_idx)
    goal_words = set(re.findall(r"[a-zA-Z]{4,}", " ".join(lines[goal_idx:]).lower()))
    rule_text = "\n".join(lines[rule_idx:goal_idx])

    # Collect option lines per encounter strictly from surface prose
    enc_lines: dict[int, list[tuple[int, str]]] = {}
    cur_g: int | None = None
    for ln in lines[:rule_idx]:
        me = re.match(r"^\s*Encounter E(\d+)", ln)
        if me:
            cur_g = int(me.group(1))
            enc_lines[cur_g] = []
            continue
        if cur_g is not None:
            mo = re.match(r"^\s*(?:\(([A-E])\)|\[([A-E])\]|Choice\s+([A-E]):|Option\s+([A-E]):)", ln)
            if mo:
                ltr = next(x for x in mo.groups() if x is not None)
                enc_lines[cur_g].append((OPTION_LETTERS.index(ltr), ln))

    if len(enc_lines) != G or any(len(enc_lines[g]) != K for g in range(G)):
        return {
            "resolver": "prose_only",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.1,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }

    assignment: list[int] = []
    confs: list[float] = []
    for g in range(G):
        scores = []
        for a_idx, oln in sorted(enc_lines[g]):
            words = set(re.findall(r"[a-zA-Z]{4,}", oln.lower()))
            overlap = len(words & goal_words)
            ltr = OPTION_LETTERS[a_idx]
            # Mild surface penalty if E{g} and letter appear together in continuity prose
            pen = 0.6 if re.search(rf"E{g}\b.{{0,18}}\b{ltr}\b", rule_text) else 0.0
            scores.append((a_idx, overlap - pen + rng.uniform(-0.05, 0.05)))
        max_s = max(sc for _, sc in scores)
        exps = [math.exp(max(-10.0, min(10.0, sc - max_s))) for _, sc in scores]
        probs = [e / sum(exps) for e in exps]
        best_i = max(range(len(scores)), key=lambda i: scores[i][1])
        assignment.append(scores[best_i][0])
        confs.append(probs[best_i])

    # Prose-only has no formal UNSAT proof; estimates SAT confidence from geometric mean option margin
    geo_c = math.exp(sum(math.log(max(c, 1e-4)) for c in confs) / max(G, 1))
    resolve_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "resolver": "prose_only",
        "status": "SAT",
        "assignment": assignment,
        "confidence": round(min(0.95, max(0.05, geo_c)), 5),
        "resolve_ms": round(resolve_ms, 5),
    }


# ---------------------------------------------------------------------------
# Stage 2 Contestant 2: Extracted CSP -> Exact Symbolic Solver (NO Silent Repair!)
# ---------------------------------------------------------------------------


def resolve_exact_on_extracted(extracted_csp: dict[str, Any]) -> dict[str, Any]:
    """Run exact symbolic solver directly on Stage 1's extracted CSP (NEVER repairs from canonical world!)."""
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "exact_solver",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    sol = solve_stagecraft_exact(extracted_csp, solution_limit=1, verify_solutions=False)
    if sol["status"] == "UNSAT":
        return {
            "resolver": "exact_solver",
            "status": "UNSAT",
            "assignment": None,
            "confidence": 0.94,
            "compile_ms": float(sol["compile_ms"]),
            "resolve_ms": float(sol["total_ms"]),
            "nodes_explored": int(sol["nodes_explored"]),
        }
    if sol["status"] == "TRUNCATED" or not sol["solutions"]:
        return {
            "resolver": "exact_solver",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.25,
            "compile_ms": float(sol["compile_ms"]),
            "resolve_ms": float(sol["total_ms"]),
        }
    return {
        "resolver": "exact_solver",
        "status": "SAT",
        "assignment": list(sol["solutions"][0]),
        "confidence": 0.96,
        "compile_ms": float(sol["compile_ms"]),
        "resolve_ms": float(sol["total_ms"]),
        "nodes_explored": int(sol["nodes_explored"]),
    }


def resolve_exact_bounded_on_extracted(
    extracted_csp: dict[str, Any],
    *,
    hard_conf_threshold: float = 0.70,
) -> dict[str, Any]:
    """Ablation control: exact symbolic solver with identical evidence-confidence relaxation on UNSAT."""
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "exact_evidence_bounded",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "relaxed_low_evidence_clauses": 0,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    res_full = resolve_exact_on_extracted(extracted_csp)
    relaxed_cnt = 0
    final_res = res_full
    if res_full["status"] == "UNSAT":
        w_rel, n_dropped = _filter_csp_by_evidence_confidence(extracted_csp, min_confidence=hard_conf_threshold)
        if n_dropped > 0 and _is_extracted_runnable(w_rel):
            res_rel = resolve_exact_on_extracted(w_rel)
            relaxed_cnt = n_dropped
            final_res = res_rel
            if res_rel["status"] == "SAT":
                final_res["confidence"] = round(min(0.92, max(0.55, res_rel["confidence"] - 0.06)), 5)
            else:
                final_res["confidence"] = round(min(0.97, res_rel["confidence"] + 0.02), 5)
    final_res["resolver"] = "exact_evidence_bounded"
    final_res["relaxed_low_evidence_clauses"] = relaxed_cnt
    final_res["resolve_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return final_res


def resolve_eq_cost_refinement_bounded_on_extracted(
    extracted_csp: dict[str, Any],
    *,
    restarts: int = 20,
    hard_conf_threshold: float = 0.70,
    seed: int = 42,
) -> dict[str, Any]:
    """Ablation control: equal-cost refinement with identical evidence-confidence relaxation on UNSAT."""
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "eq_cost_refinement_bounded",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "relaxed_low_evidence_clauses": 0,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    res_full = resolve_eq_cost_refinement_on_extracted(extracted_csp, restarts=restarts, seed=seed)
    relaxed_cnt = 0
    final_res = res_full
    if res_full["status"] == "UNSAT":
        w_rel, n_dropped = _filter_csp_by_evidence_confidence(extracted_csp, min_confidence=hard_conf_threshold)
        if n_dropped > 0 and _is_extracted_runnable(w_rel):
            res_rel = resolve_eq_cost_refinement_on_extracted(w_rel, restarts=restarts, seed=seed + 77)
            relaxed_cnt = n_dropped
            final_res = res_rel
            if res_rel["status"] == "SAT":
                final_res["confidence"] = round(min(0.90, max(0.50, res_rel["confidence"] - 0.06)), 5)
    final_res["resolver"] = "eq_cost_refinement_bounded"
    final_res["relaxed_low_evidence_clauses"] = relaxed_cnt
    final_res["resolve_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return final_res


# ---------------------------------------------------------------------------
# Stage 2 Contestant 3: Extracted CSP -> Equal-Cost Repeated Refinement
# ---------------------------------------------------------------------------


def resolve_eq_cost_refinement_on_extracted(
    extracted_csp: dict[str, Any],
    *,
    restarts: int = 20,
    seed: int = 42,
) -> dict[str, Any]:
    """Generic equal-cost repeated forward refinement on Stage 1's extracted CSP (no backward compaction)."""
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "eq_cost_refinement",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    tbl = _compile_world_tables(extracted_csp)
    g_count, k_width = tbl["G"], tbl["K"]
    full_doms = [set(range(k_width)) for _ in range(g_count)]
    rng = random.Random(seed)

    found = None
    best = None
    dead_ends = 0
    for r_i in range(restarts):
        cand = _rollout_forward_once(tbl, full_doms, rng=rng, temperature=(0.0 if r_i == 0 else 0.75))
        if cand["completed"]:
            if cand["goal_ok"]:
                found = cand
                break
            if best is None or cand["confidence"] > best["confidence"]:
                best = cand
        else:
            dead_ends += 1

    total_ms = (time.perf_counter() - t0) * 1000.0
    if found is not None:
        return {
            "resolver": "eq_cost_refinement",
            "status": "SAT",
            "assignment": list(found["assignment"]),
            "confidence": min(0.95, found["confidence"] + 0.15),
            "compile_ms": float(tbl["compile_ms"]),
            "resolve_ms": round(total_ms, 5),
        }
    if dead_ends >= max(1, restarts // 2) or best is None:
        return {
            "resolver": "eq_cost_refinement",
            "status": "UNSAT",
            "assignment": None,
            "confidence": 0.45 + 0.40 * (dead_ends / max(restarts, 1)),
            "compile_ms": float(tbl["compile_ms"]),
            "resolve_ms": round(total_ms, 5),
        }
    return {
        "resolver": "eq_cost_refinement",
        "status": "SAT",
        "assignment": list(best["assignment"]),
        "confidence": 0.42 * best["confidence"],
        "compile_ms": float(tbl["compile_ms"]),
        "resolve_ms": round(total_ms, 5),
    }


# ---------------------------------------------------------------------------
# Stage 2 Contestant 4a & 4b: Hard BLC vs Evidence-Confidence-Bounded BLC
# ---------------------------------------------------------------------------


def _run_blc_on_csp_dict(
    csp_dict: dict[str, Any],
    *,
    blc_restarts: int,
    seed: int,
    require_goal_ok: bool,
) -> dict[str, Any]:
    tbl = _compile_world_tables(csp_dict)
    bfp = _blc_backward_compaction(csp_dict, tbl, fixed_point=True)
    if bfp["unsat_detected"]:
        return {
            "status": "UNSAT",
            "assignment": None,
            "confidence": 0.96,
            "compile_ms": float(tbl["compile_ms"]),
            "pruned_fraction": float(bfp["pruned_fraction"]),
            "domain_sizes": list(bfp["domain_sizes"]),
            "early_unsat": True,
        }
    rng = random.Random(seed)
    found = None
    best = None
    dead_ends = 0
    for r_i in range(blc_restarts):
        cand = _rollout_forward_once(tbl, bfp["domains"], rng=rng, temperature=(0.0 if r_i == 0 else 0.70))
        if cand["completed"]:
            if cand["goal_ok"]:
                found = cand
                break
            if best is None or cand["confidence"] > best["confidence"]:
                best = cand
        else:
            dead_ends += 1

    if found is not None:
        return {
            "status": "SAT",
            "assignment": list(found["assignment"]),
            "confidence": min(0.97, found["confidence"] + 0.15),
            "compile_ms": float(tbl["compile_ms"]),
            "pruned_fraction": float(bfp["pruned_fraction"]),
            "domain_sizes": list(bfp["domain_sizes"]),
            "early_unsat": False,
        }
    if require_goal_ok or best is None or dead_ends >= max(1, blc_restarts // 2):
        return {
            "status": "UNSAT",
            "assignment": None,
            "confidence": 0.78 if require_goal_ok else 0.68,
            "compile_ms": float(tbl["compile_ms"]),
            "pruned_fraction": float(bfp["pruned_fraction"]),
            "domain_sizes": list(bfp["domain_sizes"]),
            "early_unsat": False,
        }
    return {
        "status": "SAT",
        "assignment": list(best["assignment"]),
        "confidence": 0.38 * best["confidence"],
        "compile_ms": float(tbl["compile_ms"]),
        "pruned_fraction": float(bfp["pruned_fraction"]),
        "domain_sizes": list(bfp["domain_sizes"]),
        "early_unsat": False,
    }


def resolve_blc_hard_on_extracted(
    extracted_csp: dict[str, Any],
    *,
    blc_restarts: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Standard hard multi-hop BLC treating all extracted constraints equally (zero confidence relaxation)."""
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "blc_hard",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    res = _run_blc_on_csp_dict(extracted_csp, blc_restarts=blc_restarts, seed=seed, require_goal_ok=True)
    res["resolver"] = "blc_hard"
    res["resolve_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return res


def resolve_blc_bounded_on_extracted(
    extracted_csp: dict[str, Any],
    *,
    blc_restarts: int = 4,
    hard_conf_threshold: float = 0.70,
    seed: int = 42,
) -> dict[str, Any]:
    """Evidence-confidence-bounded BLC (uses ONLY Stage 1's textual evidence confidence!).

    1. Runs bounded multi-hop BLC on the full extracted CSP.
    2. If full CSP yields UNSAT AND low-confidence hedged clauses (`evidence_confidence < hard_conf_threshold`)
       are present, relaxes ONLY those low-evidence clauses to prevent brittle FP false-UNSAT crashes,
       and re-runs bounded BLC on the high-evidence core!
    3. If `parse_warnings` is severe (incomplete options/structure), cleanly returns `ABSTAIN`.
    """
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "blc_evidence_bounded",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "relaxed_low_evidence_clauses": 0,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }

    res_full = _run_blc_on_csp_dict(extracted_csp, blc_restarts=blc_restarts, seed=seed, require_goal_ok=True)
    relaxed_cnt = 0
    final_res = res_full

    if res_full["status"] == "UNSAT":
        w_rel, n_dropped = _filter_csp_by_evidence_confidence(extracted_csp, min_confidence=hard_conf_threshold)
        if n_dropped > 0 and _is_extracted_runnable(w_rel):
            res_rel = _run_blc_on_csp_dict(w_rel, blc_restarts=blc_restarts, seed=seed + 77, require_goal_ok=True)
            relaxed_cnt = n_dropped
            if res_rel["status"] == "SAT":
                final_res = res_rel
                # Slightly discount confidence when low-evidence clauses were relaxed
                final_res["confidence"] = round(min(0.90, max(0.55, final_res["confidence"] - 0.06)), 5)
            else:
                # Both full AND high-evidence core are UNSAT -> high confidence UNSAT!
                final_res = res_rel
                final_res["confidence"] = round(min(0.97, final_res["confidence"] + 0.04), 5)

    final_res["resolver"] = "blc_evidence_bounded"
    final_res["relaxed_low_evidence_clauses"] = relaxed_cnt
    final_res["resolve_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return final_res


def resolve_shuffled_blc_on_extracted(
    extracted_csp: dict[str, Any],
    *,
    blc_restarts: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Matched-sparsity random domain-pruning control on Stage 1's extracted CSP (for EvalMath sham calibration)."""
    t0 = time.perf_counter()
    if not _is_extracted_runnable(extracted_csp):
        return {
            "resolver": "shuffled_blc",
            "status": "ABSTAIN",
            "assignment": None,
            "confidence": 0.15,
            "compile_ms": 0.0,
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    tbl = _compile_world_tables(extracted_csp)
    bfp = _blc_backward_compaction(extracted_csp, tbl, fixed_point=True)
    rng = random.Random(seed)
    k_width = tbl["K"]
    sh_doms = [set(rng.sample(range(k_width), min(sz, k_width))) if sz > 0 else set() for sz in bfp["domain_sizes"]]
    if any(len(d) == 0 for d in sh_doms):
        return {
            "resolver": "shuffled_blc",
            "status": "UNSAT",
            "assignment": None,
            "confidence": 0.50,
            "compile_ms": float(tbl["compile_ms"]),
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    found = None
    for r_i in range(blc_restarts):
        cand = _rollout_forward_once(tbl, sh_doms, rng=rng, temperature=(0.0 if r_i == 0 else 0.70))
        if cand["completed"] and cand["goal_ok"]:
            found = cand
            break
    if found is not None:
        return {
            "resolver": "shuffled_blc",
            "status": "SAT",
            "assignment": list(found["assignment"]),
            "confidence": found["confidence"],
            "compile_ms": float(tbl["compile_ms"]),
            "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
        }
    return {
        "resolver": "shuffled_blc",
        "status": "UNSAT",
        "assignment": None,
        "confidence": 0.50,
        "compile_ms": float(tbl["compile_ms"]),
        "resolve_ms": round((time.perf_counter() - t0) * 1000.0, 5),
    }


# ---------------------------------------------------------------------------
# Stage 3 Independent Verifier & Stage-by-Stage Error Decomposer
# ---------------------------------------------------------------------------


def grade_end_to_end_stage3(
    canonical_world: dict[str, Any],
    oracle_cert: dict[str, Any],
    extraction_score: dict[str, Any] | None,
    stage2_out: dict[str, Any],
    *,
    extraction_ms: float = 0.0,
    amort_q: int = 64,
) -> dict[str, Any]:
    """Independently verify Stage 2 output against canonical world & classify exact stage-by-stage error bucket."""
    true_unsat = (oracle_cert["verified_status"] == "UNSAT")
    pred_status = stage2_out["status"]
    assignment = stage2_out.get("assignment")

    # End-to-end latency: extraction + compile + resolve (cold Q=1 vs amortized Q=amort_q)
    compile_ms = float(stage2_out.get("compile_ms", 0.0))
    resolve_ms = float(stage2_out.get("resolve_ms", 0.0))
    cold_total_ms = extraction_ms + resolve_ms
    # Amortize only static compilation overhead (narrative extraction happens per play!)
    amort_total_ms = extraction_ms + max(0.0, resolve_ms - compile_ms) + compile_ms / float(amort_q)

    abstained = 1.0 if pred_status == "ABSTAIN" else 0.0
    if pred_status == "ABSTAIN":
        verified = 0.0
        false_consistency = 0.0
        bucket = "ABSTAINED_PARSE_OR_CONFLICT"
    elif pred_status == "UNSAT":
        verified = 1.0 if true_unsat else 0.0
        false_consistency = 0.0
        if verified > 0.5:
            bucket = "VERIFIED_CORRECT"
        else:
            # True world was SAT, contestant falsely returned UNSAT -> decompose Stage 1 FP vs Stage 2 failure!
            if extraction_score is None:
                bucket = "ERR_PROSE_ONLY_WRONG"
            elif extraction_score["overall"]["fp"] > 0 and extraction_score["overall"]["fn"] == 0:
                bucket = "ERR_S1_HALLUCINATED_FP_FALSE_UNSAT"
            elif extraction_score["overall"]["fp"] > 0 and extraction_score["overall"]["fn"] > 0:
                bucket = "ERR_S1_MIXED_EXTRACTION"
            elif extraction_score["overall"]["fn"] > 0:
                bucket = "ERR_S1_MISSED_FN_OTHER"
            else:
                bucket = "ERR_S2_SOLVER_FAILURE_UNDER_PERFECT_EXTRACTION"
    else:
        assert assignment is not None
        ver = verify_assignment_independent(canonical_world, assignment)
        verified = 1.0 if (not true_unsat and ver["globally_valid"]) else 0.0
        # False consistency: emitted a SAT assignment that passes local syntax / near-full prefix yet fails canonical world!
        t_depth = int(canonical_world["params"]["T"])
        locally_plausible = (ver["local_violation_count"] == 0 and ver["locally_consistent_prefix_turns"] >= max(1, t_depth - 1))
        false_consistency = 1.0 if (verified < 0.5 and (locally_plausible or true_unsat)) else 0.0
        if verified > 0.5:
            bucket = "VERIFIED_CORRECT"
        else:
            if extraction_score is None:
                bucket = "ERR_PROSE_ONLY_WRONG"
            elif extraction_score["overall"]["fn"] > 0 and extraction_score["overall"]["fp"] == 0:
                bucket = "ERR_S1_MISSED_FN_FALSE_CONSISTENCY"
            elif extraction_score["overall"]["fn"] > 0 and extraction_score["overall"]["fp"] > 0:
                bucket = "ERR_S1_MIXED_EXTRACTION"
            elif extraction_score["overall"]["fp"] > 0:
                bucket = "ERR_S1_HALLUCINATED_FP_OTHER"
            else:
                bucket = "ERR_S2_SOLVER_FAILURE_UNDER_PERFECT_EXTRACTION"

    return {
        "verified_completion": verified,
        "false_consistency": false_consistency,
        "abstained": abstained,
        "predicted_status": pred_status,
        "confidence": float(min(0.99, max(0.01, stage2_out.get("confidence", 0.5)))),
        "cold_total_ms": round(cold_total_ms, 5),
        "amort64_total_ms": round(amort_total_ms, 5),
        "extraction_ms": round(extraction_ms, 5),
        "resolve_ms": round(resolve_ms, 5),
        "error_stage_bucket": bucket,
    }
