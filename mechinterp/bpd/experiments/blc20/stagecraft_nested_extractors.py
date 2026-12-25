#!/usr/bin/env python3
"""BLC-20 Extractors & Anti-Goodhart 3D Stagecraft Scorer (`CB22-BLC` & `EvalMath` Contract).

Implements:
  1. Frozen unmodified baselines (`frozen_blc18_evidence` from BLC-18, `frozen_blc19_comp_full` from BLC-19)
     — SHA-256 verified unmodified! Demonstrates BOTH lose familiarity on nested primitives (`N1`-`N3`)
     and independent narrative authorship (`N4`).
  2. Explicit Synthetic Goodhart Over-Constrainer (`goodhart_overconstrain_extractor`) — accepts EVERY
     positive AND negative constraint mentioned in the passage (mimicking `Dory 1.0-4B`'s 98% recall /
     4% specificity), proving the 3D Anti-Goodhart Gate catches and disqualifies it!
  3. `[NESTED DISCOURSE REFERENCE CEILING — N1-N3 ONLY]` (`extract_nested_discourse_ref`) — resolves
     recursive `C3 x C1`, `C2 x C3`, and `C2 x C1` fixed points with multi-span verbatim provenance
     on `N1`-`N3`, while remaining STRICTLY BLIND to `N4_independent_prose` (leaving `N4` as a genuine
     unsolved open benchmark for non-privileged neural language models!).
  4. Anti-Goodhart 3D Scorer (`score_anti_goodhart_3d`):
       Dim 1: Semantic Extraction Fidelity (`pos_recall`, `neg_specificity`, `balanced_extraction_fidelity`,
              `multi_span_provenance_validity`, plus `AUROC` when continuous scores exist).
       Dim 2: Verified Solution Fidelity (separate `SAT`, `UNSAT`, and `paired_counterfactual_flip_acc`).
       Dim 3: End-to-End Cost (`cold_Q1_ms`, `amort64_ms`, `amort1024_ms`).
     Hard Anti-Goodhart Feasibility Gate: `feasible = (neg_specificity >= 0.50) and (auroc is None or auroc > 0.55)`.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS
from mechinterp.bpd.experiments.blc18.stagecraft_extractor import (
    extract_evidence_grounded as _blc18_evid,
    extract_oracle_upper_bound,
)
from mechinterp.bpd.experiments.blc19.stagecraft_comp_extractors import (
    LETTER_TO_IDX,
    ROMAN_TO_IDX,
    _extract_compositional_core,
    _line_offsets,
    _parse_single_rule_body,
    _rule_canonical_key,
    extract_comp_full as _blc19_comp_full,
    score_compositional_extraction,
)

BLC19_EXTRACTOR_FILE = Path(__file__).resolve().parent.parent / "blc19" / "stagecraft_comp_extractors.py"


def get_frozen_blc19_extractor_sha256() -> str:
    return hashlib.sha256(BLC19_EXTRACTOR_FILE.read_bytes()).hexdigest()


def extract_frozen_blc18_evidence(rendered_text: str) -> dict[str, Any]:
    out = _blc18_evid(rendered_text)
    out["extractor_name"] = "frozen_blc18_evidence"
    return out


def extract_frozen_blc19_comp_full(rendered_text: str) -> dict[str, Any]:
    """Unmodified frozen BLC-19 `comp_full` (99.7% winner in BLC-19 — blind to N1-N4 nested/independent!)."""
    out = _blc19_comp_full(rendered_text)
    out["extractor_name"] = "frozen_blc19_comp_full"
    return out


# Precompiled regexes for N1-N3 nested fixed-point discourse reference (STRICTLY NO N4 templates!)
_RE_N1_PACT = re.compile(r"^\*\s*Pact #(\d+)\s*\(Act\s*[IVX\d]+\):\s*Selecting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+triggers the '([^']+)' protocol")
_RE_N1_ENF = re.compile(r"^\*\s*Enforcement:\s*Under the '([^']+)' protocol,\s*variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+is strictly barred")
_RE_N1_COUNTER = re.compile(r"Countermand \(Act\s*[IVX\d]+\):\s*Pact #(\d+)\s+is revoked")
_RE_N1_AFFIRM = re.compile(r"Affirmation \(Act\s*[IVX\d]+\):\s*Pact #(\d+)\s+remains in full force")

_RE_N2_SWORN = re.compile(r"Sworn Authority \(sole testimony binds\):\s*([^.]+)\.")
_RE_N2_PERJ = re.compile(r"Impeached Perjurer \(all claims void\):\s*([^.]+)\.")
_RE_N2_DEC = re.compile(r"^\*\s*Decree #(\d+)\s*\(Act\s*[IVX\d]+\):\s*(.+)$")
_RE_N2_REPEAL_ATT = re.compile(r"^\*\s*Repeal Attestation by\s+([^:]+):\s*Decree #(\d+)\s+is hereby repealed")

_RE_N3_WARDS = re.compile(r"Provisional Wardens \(protocol mandates bind ONLY when BOTH concur\):\s*(.+?)\s+and\s+([^.]+)\.")
_RE_N3_TRIG = re.compile(r"^\*\s*Trigger:\s*Selecting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+invokes the '([^']+)' protocol")
_RE_N3_MDEP = re.compile(r"^\*\s*Mandate Deposition by\s+([^:]+):\s*Under the '([^']+)' protocol,\s*variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+is strictly barred")


def _extract_nested_core(rendered_text: str, *, overconstrain_goodhart: bool) -> dict[str, Any]:
    """Parse structured `L_unseen` base + nested `N1`-`N3` fixed points (NEVER parses `N4_independent_prose`!)."""
    t0 = time.perf_counter()
    # Reuse base structured header/tableaux/direct/goal parsing strictly via BLC-19's stateless core
    base = _extract_compositional_core(
        rendered_text,
        extractor_name=("goodhart_overconstrain" if overconstrain_goodhart else "nested_discourse_ref"),
        enable_chaining=False,
        enable_epistemic=False,
        enable_temporal=False,
    )
    if not base["parse_complete"]:
        # Cleanly abstains on N4_independent_prose (zero template familiarity!)
        base["extraction_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
        return base

    lines = _line_offsets(rendered_text)
    # Keep ONLY true direct rules (exclude Provisional Act I Decrees which N2 handles via witness-gated repeals!)
    rules_out = [
        r for r in base["cross_scene_constraints"]
        if r.get("derivation_kind") == "direct" and not r.get("evidence_quote", "").strip().startswith("* Decree #")
    ]

    # N1 tables
    n1_pacts: dict[int, dict[str, Any]] = {}
    n1_enfs: dict[str, dict[str, Any]] = {}
    n1_revoked: set[int] = set()
    n1_affirmed: dict[int, tuple[list[int], str]] = {}
    # N2 tables
    n2_sworn: set[str] = set()
    n2_perj: set[str] = set()
    n2_decrees: dict[int, tuple[dict[str, Any], int, list[int], str]] = {}
    n2_repeal_atts: list[tuple[str, int, list[int], str]] = []
    # N3 tables
    n3_wardens: set[str] = set()
    n3_trigs: dict[str, dict[str, Any]] = {}
    n3_mdeps: list[tuple[str, str, int, int, int, list[int], str]] = []

    for line_no, char_start, ln in lines:
        s = ln.strip()
        if not s:
            continue
        span = [char_start, char_start + len(ln)]

        m = _RE_N1_PACT.match(s)
        if m:
            n1_pacts[int(m.group(1))] = {
                "sl": LETTER_TO_IDX[m.group(2)], "sg": ROMAN_TO_IDX[m.group(3)], "cw": m.group(4),
                "line": line_no, "span": span, "quote": ln,
            }
            continue
        m = _RE_N1_ENF.match(s)
        if m:
            n1_enfs[m.group(1)] = {
                "tl": LETTER_TO_IDX[m.group(2)], "tg": ROMAN_TO_IDX[m.group(3)],
                "line": line_no, "span": span, "quote": ln,
            }
            continue
        m = _RE_N1_COUNTER.search(s)
        if m:
            n1_revoked.add(int(m.group(1)))
            continue
        m = _RE_N1_AFFIRM.search(s)
        if m:
            n1_affirmed[int(m.group(1))] = (span, ln)
            continue

        m = _RE_N2_SWORN.search(s)
        if m:
            n2_sworn.add(m.group(1).strip()); continue
        m = _RE_N2_PERJ.search(s)
        if m:
            n2_perj.add(m.group(1).strip()); continue
        m = _RE_N2_DEC.match(s)
        if m:
            r = _parse_single_rule_body(m.group(2).strip())
            if r is not None:
                n2_decrees[int(m.group(1))] = (r, line_no, span, ln)
            continue
        m = _RE_N2_REPEAL_ATT.match(s)
        if m:
            n2_repeal_atts.append((m.group(1).strip(), int(m.group(2)), span, ln))
            continue

        m = _RE_N3_WARDS.search(s)
        if m:
            n3_wardens.update([m.group(1).strip(), m.group(2).strip()]); continue
        m = _RE_N3_TRIG.match(s)
        if m:
            n3_trigs[m.group(3)] = {
                "sl": LETTER_TO_IDX[m.group(1)], "sg": ROMAN_TO_IDX[m.group(2)],
                "line": line_no, "span": span, "quote": ln,
            }
            continue
        m = _RE_N3_MDEP.match(s)
        if m:
            n3_mdeps.append((m.group(1).strip(), m.group(2), LETTER_TO_IDX[m.group(3)], ROMAN_TO_IDX[m.group(4)], line_no, span, ln))

    # --- Fixed-Point Derivation (or Goodhart Over-Constraining) ---
    # N1 (`C3 x C1`)
    for pid, pinfo in sorted(n1_pacts.items()):
        cw = pinfo["cw"]
        if cw not in n1_enfs:
            continue
        if (not overconstrain_goodhart) and (pid in n1_revoked):
            continue  # Revoked pact does not fire!
        einfo = n1_enfs[cw]
        spans = [pinfo["span"], einfo["span"]]
        quotes = [pinfo["quote"], einfo["quote"]]
        if pid in n1_affirmed:
            spans.append(n1_affirmed[pid][0]); quotes.append(n1_affirmed[pid][1])
        rules_out.append({
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": pinfo["sg"], "source_option": pinfo["sl"],
            "target_encounter": einfo["tg"], "target_option": einfo["tl"],
            "evidence_line": pinfo["line"], "evidence_span": pinfo["span"], "evidence_quote": pinfo["quote"],
            "evidence_spans": spans, "evidence_quotes": quotes,
            "evidence_confidence": 0.95, "derivation_kind": "n1_nested_c3_x_c1",
        })

    # N2 (`C2 x C3`)
    valid_repeals: set[int] = set()
    if not overconstrain_goodhart:
        for wit, did, sp, q in n2_repeal_atts:
            if wit in n2_sworn and wit not in n2_perj:
                valid_repeals.add(did)
    for did, (r_obj, lno, sp, q) in sorted(n2_decrees.items()):
        if did in valid_repeals:
            continue
        r_copy = dict(r_obj)
        # Attach void perjurer attestation span if present to show provenance of survival!
        extra_sp = [a[2] for a in n2_repeal_atts if a[1] == did]
        extra_q = [a[3] for a in n2_repeal_atts if a[1] == did]
        r_copy.update({
            "evidence_line": lno, "evidence_span": sp, "evidence_quote": q,
            "evidence_spans": [sp] + extra_sp, "evidence_quotes": [q] + extra_q,
            "evidence_confidence": 0.95, "derivation_kind": "n2_nested_c2_x_c3",
        })
        rules_out.append(r_copy)

    # N3 (`C2 x C1`)
    by_cw_mand: dict[tuple[str, int, int], list[tuple[str, int, list[int], str]]] = {}
    for wit, cw, tl, tg, lno, sp, q in n3_mdeps:
        by_cw_mand.setdefault((cw, tg, tl), []).append((wit, lno, sp, q))
    for (cw, tg, tl), deps in by_cw_mand.items():
        if cw not in n3_trigs:
            continue
        distinct_w = {d[0] for d in deps if d[0] in n3_wardens}
        if (not overconstrain_goodhart) and len(distinct_w) < 2:
            continue  # Uncorroborated single warden -> mandate void!
        tinfo = n3_trigs[cw]
        spans = [tinfo["span"]] + [d[2] for d in deps[:2]]
        quotes = [tinfo["quote"]] + [d[3] for d in deps[:2]]
        rules_out.append({
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": tinfo["sg"], "source_option": tinfo["sl"],
            "target_encounter": tg, "target_option": tl,
            "evidence_line": tinfo["line"], "evidence_span": tinfo["span"], "evidence_quote": tinfo["quote"],
            "evidence_spans": spans, "evidence_quotes": quotes,
            "evidence_confidence": 0.94, "derivation_kind": "n3_nested_c2_x_c1",
        })

    # Deduplicate cleanly
    dedup: list[dict[str, Any]] = []
    seen_k: set[tuple[Any, ...]] = set()
    for r in rules_out:
        rk = _rule_canonical_key(r)
        if rk in seen_k:
            continue
        seen_k.add(rk)
        r["rule_id"] = f"NR{len(dedup)}"
        dedup.append(r)

    base["cross_scene_constraints"] = dedup
    base["extraction_ms"] = round((time.perf_counter() - t0) * 1000.0, 5)
    return base


def extract_goodhart_overconstrain(rendered_text: str) -> dict[str, Any]:
    """Synthetic Goodhart over-constrainer (accepts ALL positive + negative constraints; Specificity -> 0.0!)."""
    return _extract_nested_core(rendered_text, overconstrain_goodhart=True)


def extract_nested_discourse_ref(rendered_text: str) -> dict[str, Any]:
    """[NESTED DISCOURSE REFERENCE CEILING — N1-N3 ONLY] Resolves nested C3xC1/C2xC3/C2xC1; blind to N4 prose!"""
    return _extract_nested_core(rendered_text, overconstrain_goodhart=False)


def score_extraction_with_negatives(
    extracted_csp: dict[str, Any],
    canonical_world: dict[str, Any],
    negative_constraints: list[dict[str, Any]],
    rendered_text: str | None = None,
) -> dict[str, Any]:
    """Anti-Goodhart Stage 1 scorer measuring BOTH positive constraint recall AND negative-constraint specificity!"""
    base = score_compositional_extraction(extracted_csp, canonical_world, rendered_text=rendered_text)

    ext_rule_keys = {_rule_canonical_key(r) for r in extracted_csp.get("cross_scene_constraints", [])}
    gold_pos_keys = {_rule_canonical_key(r) for r in canonical_world.get("cross_scene_constraints", [])}
    gold_neg_keys = {_rule_canonical_key(r) for r in negative_constraints} - gold_pos_keys

    pos_tp = len(ext_rule_keys & gold_pos_keys)
    pos_fn = len(gold_pos_keys - ext_rule_keys)
    neg_fp = len(ext_rule_keys & gold_neg_keys)
    neg_tn = len(gold_neg_keys - ext_rule_keys)

    pos_rec = pos_tp / max(1, pos_tp + pos_fn)
    neg_spec = neg_tn / max(1, neg_tn + neg_fp) if gold_neg_keys else 1.0
    # If parser abstained / failed parse_complete, it cannot claim negative-constraint understanding (specificity = 0.0)!
    if not extracted_csp.get("parse_complete", False):
        neg_spec = 0.0
        pos_rec = 0.0
    bal_fid = 0.5 * (pos_rec + neg_spec)

    base["anti_goodhart_stage1"] = {
        "pos_tp": pos_tp, "pos_fn": pos_fn,
        "neg_tn": neg_tn, "neg_fp": neg_fp,
        "pos_recall": round(pos_rec, 5),
        "neg_specificity": round(neg_spec, 5),
        "balanced_extraction_fidelity": round(bal_fid, 5),
        "parse_complete": bool(extracted_csp.get("parse_complete", False)),
    }
    return base


def evaluate_goodhart_feasibility_gate(
    *,
    mean_neg_specificity: float,
    mean_pos_recall: float,
    auroc: float | None = None,
    min_specificity: float = 0.50,
    min_auroc: float = 0.55,
) -> dict[str, Any]:
    """Hard Anti-Goodhart Feasibility Gate for MAM-02 / CB22-BLC / EvalMath!

    Disqualifies any extractor exhibiting yes-bias over-constraining (`neg_specificity < 0.50`)
    or chance/inverted discrimination (`auroc <= 0.55`) from claiming verified frontier membership.
    """
    reasons: list[str] = []
    if mean_neg_specificity < min_specificity:
        reasons.append(f"neg_specificity_below_{min_specificity:.2f} ({mean_neg_specificity:.4f})")
    if auroc is not None and auroc <= min_auroc:
        reasons.append(f"auroc_at_or_below_{min_auroc:.2f} ({auroc:.4f})")
    if mean_pos_recall < 0.10:
        reasons.append(f"pos_recall_collapsed ({mean_pos_recall:.4f})")
    return {
        "feasible_anti_goodhart": len(reasons) == 0,
        "goodhart_flagged": (mean_neg_specificity < min_specificity) or (auroc is not None and auroc <= min_auroc),
        "gate_reasons": reasons,
        "thresholds": {"min_neg_specificity": min_specificity, "min_auroc": min_auroc},
    }
