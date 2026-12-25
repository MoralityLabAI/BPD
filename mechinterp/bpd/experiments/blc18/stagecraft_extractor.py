#!/usr/bin/env python3
"""BLC-18 Stage 1 — Strictly Narrative-Only Constraint Extractors & Extraction P/R/F1 Scorer.

ISOLATION CONTRACT:
  All narrative extractors take ONLY `(rendered_text: str)` — NEVER `canonical_world`,
  NEVER `oracle_cert`, NEVER privileged entity tables. Every extracted cross-scene rule
  and terminal goal clause carries exact verbatim textual evidence (`evidence_line`,
  `evidence_span`, `evidence_quote`, `evidence_confidence`).

Three deterministic narrative-only extractors (+ 1 explicitly labeled upper-bound control):
  1. `extract_surface_fast(rendered_text: str)`
     Fast surface pattern parser: parses direct A0 syntax, misses interleaved margin notes,
     reversed clause phrasings, and anaphoric coreferences (FN), and fails to filter
     non-binding rumor/counterfactual lines (FP, tagged with lexical hedging confidence).
  2. `extract_paraphrase_unfiltered(rendered_text: str)`
     Resolves anaphora, reversed phrasings, and interleaved margin notes (high recall),
     but omits epistemic/rumor filtering (isolating pure FP brittleness on A2).
  3. `extract_evidence_grounded(rendered_text: str)`
     Full multi-pass evidence-grounded parser resolving anaphora, reversed clauses,
     interleaved margin notes, AND filtering non-binding/rescinded/counterfactual discourse
     markers with verbatim textual span grounding.
  4. `extract_oracle_upper_bound(canonical_world: dict)`
     [EXPLICITLY LABELED UPPER-BOUND CONTROL ONLY] Exact privileged canonical CSP.
"""
from __future__ import annotations

import copy
import re
import time
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS


LETTER_TO_IDX = {ch: i for i, ch in enumerate(OPTION_LETTERS)}

NON_BINDING_MARKERS = (
    "rumor",
    "unverified gossip",
    "no such prohibition",
    "no such rule",
    "rescinded",
    "struck out",
    "non-binding",
    "not binding",
    "counterfactual",
    "not required",
    "idle tongues",
    "idle fancy",
    "earlier rehearsal",
    "cancelled",
    "ignore this",
)

HEDGING_MARKERS = (
    "rumor",
    "gossip",
    "claim",
    "might",
    "were this",
    "earlier",
    "rescinded",
    "aside",
    "fancy",
    "idle",
    "struck",
    "draft",
)


def _line_offsets(text: str) -> list[tuple[int, int, str]]:
    """Return list of `(1-based line_no, char_start, line_str)` for verbatim span grounding."""
    out: list[tuple[int, int, str]] = []
    pos = 0
    for idx, raw_line in enumerate(text.splitlines(keepends=True), start=1):
        clean = raw_line.rstrip("\r\n")
        out.append((idx, pos, clean))
        pos += len(raw_line)
    return out


def _is_non_binding_line(line: str) -> bool:
    low = line.lower()
    return any(m in low for m in NON_BINDING_MARKERS)


def _lexical_confidence(line: str, *, is_paraphrase: bool = False) -> float:
    """Purely observable lexical confidence from the rendered text line (ZERO privileged data!)."""
    low = line.lower()
    if any(m in low for m in HEDGING_MARKERS):
        return 0.42
    return 0.86 if is_paraphrase else 0.96


def _parse_header_and_initial_state(
    lines: list[tuple[int, int, str]],
) -> dict[str, Any]:
    """Parse public playbill header, stage corridors, opening positions, props, secrets & spools."""
    world_id = "extracted_world"
    G = T = K = 0
    corridors: list[list[str]] = []
    actor_locations: dict[str, str] = {}
    prop_holders: dict[str, str] = {}
    actor_knowledge: dict[str, list[str]] = {}
    initial_spools: list[str] = []
    actors_set: set[str] = set()
    locs_set: set[str] = set()
    props_set: set[str] = set()
    secrets_set: set[str] = set()
    spools_set: set[str] = set()

    for _, _, ln in lines:
        m_hdr = re.search(r"=== STAGECRAFT [A-Z]+:\s*(\S+)\s*\(", ln)
        if m_hdr:
            world_id = m_hdr.group(1)
        m_st = re.search(r"Structure:\s*(\d+)\s*Encounters across\s*(\d+)\s*Acts \(Turns\),\s*(\d+)\s*Staging Options", ln)
        if m_st:
            G, T, K = int(m_st.group(1)), int(m_st.group(2)), int(m_st.group(3))
        elif ln.startswith("Stage Corridors:"):
            body = ln.split(":", 1)[1].strip()
            for item in body.split(","):
                if "<->" in item:
                    u, v = [x.strip() for x in item.split("<->", 1)]
                    if u and v:
                        corridors.append([u, v])
                        locs_set.add(u)
                        locs_set.add(v)
        elif ln.startswith("Opening Positions:"):
            body = ln.split(":", 1)[1].strip()
            for item in body.split(","):
                if "@" in item:
                    a, loc = [x.strip() for x in item.split("@", 1)]
                    if a and loc:
                        actor_locations[a] = loc
                        actors_set.add(a)
                        locs_set.add(loc)
        elif ln.startswith("Opening Prop Custody:"):
            body = ln.split(":", 1)[1].strip()
            for item in body.split(","):
                if "->" in item:
                    pr, h = [x.strip() for x in item.split("->", 1)]
                    if pr and h:
                        prop_holders[pr] = h
                        props_set.add(pr)
                        actors_set.add(h)
        elif ln.startswith("Opening Secrets Known:"):
            body = ln.split(":", 1)[1].strip()
            for m_k in re.finditer(r"([^,:\[\]]+?):\s*\[([^\]]*)\]", body):
                a = m_k.group(1).strip()
                secs = [s.strip() for s in m_k.group(2).split(",") if s.strip()]
                actor_knowledge[a] = secs
                actors_set.add(a)
                secrets_set.update(secs)
        elif ln.startswith("Opening Active Cues (Spools):"):
            body = ln.split(":", 1)[1].strip()
            for sp in body.split(","):
                sp = sp.strip()
                if sp:
                    initial_spools.append(sp)
                    spools_set.add(sp)

    for a in actors_set:
        actor_knowledge.setdefault(a, [])

    return {
        "world_id": world_id,
        "G": G,
        "T": T,
        "K": K,
        "corridors": corridors,
        "actor_locations": actor_locations,
        "prop_holders": prop_holders,
        "actor_knowledge": actor_knowledge,
        "initial_spools": initial_spools,
        "actors_set": actors_set,
        "locs_set": locs_set,
        "props_set": props_set,
        "secrets_set": secrets_set,
        "spools_set": spools_set,
    }


def _parse_option_line(
    line: str,
    *,
    actors_known: set[str],
    props_known: set[str],
    resolve_anaphora: bool,
) -> dict[str, Any] | None:
    """Parse one theatrical option line across all 4 styles & A0/A1/A2 phrasings."""
    s = line.strip()
    opt_idx: int | None = None
    lead = supp = loc = tag = ""

    # Pattern 1: promptbook A0 `(A) lead=...; support=...; stage=...; tag=...`
    m_pb0 = re.match(
        r"^\(([A-E])\)\s*lead=([^;]+);\s*support=([^;]+);\s*stage=([^;]+);\s*tag=([^;]+)", s
    )
    # Pattern 2: promptbook A1/A2 `(A) cast_lead=...; partner=...; wing=...; cue_motif=...`
    m_pb1 = re.match(
        r"^\(([A-E])\)\s*cast_lead=([^;]+);\s*partner=([^;]+);\s*wing=([^;]+);\s*cue_motif=([^;\.]+)", s
    )
    # Pattern 3: elizabethan `Choice A: {la} parleys with {sa} upon the {loc} (motif: {tag}).`
    m_el = re.match(
        r"^Choice\s+([A-E]):\s*(.+?)\s+parleys with\s+(.+?)\s+upon the\s+(.+?)\s*\(motif:\s*([^)]+)\)", s
    )
    # Pattern 4: noir `[A] {la} corners/meets {sa} in/inside the {loc} (beat: {tag}).`
    m_nr = re.match(
        r"^\[([A-E])\]\s*(.+?)\s+(?:corners|meets)\s+(.+?)\s+(?:in|inside) the\s+(.+?)\s*\(beat:\s*([^)]+)\)", s
    )
    # Pattern 5: comedy `Option A: {la} meets/greets {sa} ... in the {loc} (cue-tag: {tag}).`
    m_cm = re.match(
        r"^Option\s+([A-E]):\s*(.+?)\s+(?:meets|greets)\s+(.+?)\s+(?:with theatrical flourish\s+)?in the\s+(.+?)\s*\(cue-tag:\s*([^)]+)\)",
        s,
    )

    for m in (m_pb0, m_pb1, m_el, m_nr, m_cm):
        if m:
            opt_idx = LETTER_TO_IDX[m.group(1)]
            lead = m.group(2).strip()
            supp = m.group(3).strip()
            loc = m.group(4).strip()
            tag = m.group(5).strip().rstrip(".")
            break
    if opt_idx is None:
        return None

    # --- Prop used & handoff ---
    prop_used: str | None = None
    handoff_to: str | None = None

    m_p_pb = re.search(r"prop=([^;]+)->holder:([^;]+)", s)
    if m_p_pb:
        prop_used = m_p_pb.group(1).strip()
        hv = m_p_pb.group(2).strip()
        handoff_to = None if hv == "unchanged" else hv
    else:
        # Match any known prop mentioned in option text
        for pr in sorted(props_known, key=len, reverse=True):
            if pr in s:
                prop_used = pr
                break
        if prop_used is not None:
            # Explicit handoff targets
            m_h1 = re.search(r"pass it into\s+(.+?)'s keeping", s)
            m_h2 = re.search(r"secure it with\s+([^.]+)\.", s)
            m_h3 = re.search(r"slipped to\s+([^.]+)\.", s)
            m_h4 = re.search(r"changes hands gracefully to\s+([^.]+)\.", s)
            m_h5 = re.search(r"handed over to\s+([^.]+)\.", s)
            if m_h1:
                handoff_to = m_h1.group(1).strip()
            elif m_h2:
                handoff_to = m_h2.group(1).strip()
            elif m_h3:
                handoff_to = m_h3.group(1).strip()
            elif m_h4:
                handoff_to = m_h4.group(1).strip()
            elif m_h5:
                handoff_to = m_h5.group(1).strip()
            elif resolve_anaphora:
                if "passed directly to the companion" in s:
                    handoff_to = supp
                elif "kept in the lead's own hand" in s:
                    handoff_to = lead

    # --- Secret required ---
    sec_req: str | None = None
    m_sr_pb = re.search(r"req_know\([^)]+\):([^;]+)", s)
    m_sr_1 = re.search(r"must already hold counsel of '([^']+)'", s)
    m_sr_2 = re.search(r"Only plays if .+? already knows '([^']+)'", s)
    m_sr_3 = re.search(r"relies upon knowing '([^']+)'", s)
    m_sr_an = re.search(r"The lead must already be privy to '([^']+)'", s)
    if m_sr_pb:
        sec_req = m_sr_pb.group(1).strip()
    elif m_sr_1:
        sec_req = m_sr_1.group(1).strip()
    elif m_sr_2:
        sec_req = m_sr_2.group(1).strip()
    elif m_sr_3:
        sec_req = m_sr_3.group(1).strip()
    elif resolve_anaphora and m_sr_an:
        sec_req = m_sr_an.group(1).strip()

    # --- Secret revealed & discovery ---
    sec_rev: str | None = None
    sec_to: str | None = None
    is_disc = False

    m_sv_pb = re.search(r"(discover|reveal)\(([^)]+)\):([^;]+)", s)
    if m_sv_pb:
        is_disc = (m_sv_pb.group(1) == "discover")
        sec_to = m_sv_pb.group(2).strip()
        sec_rev = m_sv_pb.group(3).strip()
    else:
        m_d1 = re.search(r"By chance omen,\s*(.+?)\s+uncovers '([^']+)'", s)
        m_d2 = re.search(r"([^.]+?)\s+stumbles onto the lead '([^']+)'", s)
        m_d3 = re.search(r"A comic slip lets\s+(.+?)\s+discover '([^']+)'", s)
        m_d_an = re.search(r"By chance omen, the lead discovers '([^']+)'", s)

        m_r1 = re.search(r"whispers '([^']+)' unto ([^.]+)\.", s)
        m_r2 = re.search(r"tips off ([^.]+?) about '([^']+)'", s)
        m_r3 = re.search(r"confides '([^']+)' to ([^.]+?) behind a screen", s)
        m_r_an = re.search(r"The lead confides '([^']+)' softly to the companion", s)

        if m_d1:
            is_disc, sec_to, sec_rev = True, m_d1.group(1).strip(), m_d1.group(2).strip()
        elif m_d2:
            is_disc, sec_to, sec_rev = True, m_d2.group(1).strip(), m_d2.group(2).strip()
        elif m_d3:
            is_disc, sec_to, sec_rev = True, m_d3.group(1).strip(), m_d3.group(2).strip()
        elif resolve_anaphora and m_d_an:
            is_disc, sec_to, sec_rev = True, lead, m_d_an.group(1).strip()
        elif m_r1:
            sec_rev, sec_to = m_r1.group(1).strip(), m_r1.group(2).strip()
        elif m_r2:
            sec_to, sec_rev = m_r2.group(1).strip(), m_r2.group(2).strip()
        elif m_r3:
            sec_rev, sec_to = m_r3.group(1).strip(), m_r3.group(2).strip()
        elif resolve_anaphora and m_r_an:
            sec_rev, sec_to = m_r_an.group(1).strip(), supp

    # --- Spools ---
    req_sp: str | None = None
    forb_sp: str | None = None
    emit_sp: str | None = None

    m_rsp = re.search(r"(?:req_spool:|Requires the prior cue \[|Needs prior beat \[|Awaits cue \[|Presupposes prior cue \[)([^;\]]+)", s)
    if m_rsp:
        req_sp = m_rsp.group(1).strip()
    m_fsp = re.search(r"(?:forbid_spool:|Barred if \[|Killed if \[|Spoiled should \[|Disallowed once \[)([^;\]]+)", s)
    if m_fsp:
        forb_sp = m_fsp.group(1).strip()
    m_esp = re.search(r"(?:emit_spool:|Sounds the new act cue \[|Triggers beat \[|Sets the lively cue \[|Raises the act cue \[)([^;\]]+)", s)
    if m_esp:
        emit_sp = m_esp.group(1).strip()

    # Keep only valid actor names for sec_to / handoff_to if parsed cleanly
    if sec_to is not None and actors_known and sec_to not in actors_known:
        # Clean leading sentence noise if any
        for a in actors_known:
            if sec_to.endswith(a):
                sec_to = a
                break

    return {
        "option_index": opt_idx,
        "lead_actor": lead,
        "support_actor": supp,
        "location": loc,
        "prop_used": prop_used,
        "prop_handoff_to": handoff_to,
        "secret_required": sec_req,
        "secret_revealed": sec_rev,
        "secret_revealed_to": sec_to,
        "is_discovery": is_disc,
        "requires_spool": req_sp,
        "forbids_spool": forb_sp,
        "emits_spool": emit_sp,
        "spool_tag": tag,
    }


_P_DIRECT_RES = (
    re.compile(r"Should Scene E(\d+) enact Choice ([A-E]),\s*Scene E(\d+) may by no means enact Choice ([A-E])"),
    re.compile(r"If Beat E(\d+) goes \[([A-E])\],\s*Beat E(\d+) cannot run \[([A-E])\]"),
    re.compile(r"Staging E(\d+) as Option ([A-E]) utterly forbids E(\d+) from playing Option ([A-E])"),
    re.compile(r"FORBID \(E(\d+)=([A-E]) AND E(\d+)=([A-E])\)"),
)
_C_DIRECT_RES = (
    re.compile(r"A vow sworn under motif '([^']+)' in E(\d+) binds (.+?) to appear in E(\d+)"),
    re.compile(r"Picking beat '([^']+)' in E(\d+) locks (.+?) onto the call-sheet for E(\d+)"),
    re.compile(r"Should E(\d+) play cue-tag '([^']+)', etiquette obliges (.+?) to grace E(\d+)"),
    re.compile(r"IF E(\d+)\.tag == '([^']+)' THEN (.+?) MUST_APPEAR_IN E(\d+)"),
)
_RE_DOM = re.compile(r"\[(cast|prop|order|location|knowledge)\]")
_RE_CF_DIR = re.compile(r"IF E(\d+)\.tag == '([^']+)' THEN (.+?) FORBIDDEN_IN E(\d+)")
_RE_REV = re.compile(r"Choice ([A-E]) in Scene E(\d+) is barred whenever Choice ([A-E]) was staged in Scene E(\d+)")
_RE_PAR1 = re.compile(r"prohibits pairing E(\d+)'s option ([A-E]) together with E(\d+)'s option ([A-E])")
_RE_PAR2 = re.compile(r"Staging E(\d+) as \[([A-E])\] rules out enacting \[([A-E])\] at E(\d+)")
_RE_CB = re.compile(r"Whenever motif '([^']+)' governs E(\d+),\s*(.+?)\s+is bound to appear on stage in E(\d+)")
_RE_CF = re.compile(r"Whenever motif '([^']+)' governs E(\d+),\s*(.+?)\s+is barred from appearing in E(\d+)")


def _parse_cross_rule_line(
    line_no: int,
    char_start: int,
    line: str,
    *,
    parse_indirect: bool,
    filter_rumors: bool,
) -> dict[str, Any] | None:
    """Parse one cross-scene constraint line and attach verbatim textual evidence."""
    if filter_rumors and _is_non_binding_line(line):
        return None
    s = line.strip()
    if not s.startswith("-"):
        return None

    m_dom = _RE_DOM.search(s)
    dom = m_dom.group(1) if m_dom else "order"
    span = [char_start, char_start + len(line)]

    # Direct A0 pair_forbid patterns
    for pat in _P_DIRECT_RES:
        m = pat.search(s)
        if m:
            g1, a1, g2, a2 = int(m.group(1)), LETTER_TO_IDX[m.group(2)], int(m.group(3)), LETTER_TO_IDX[m.group(4)]
            return {
                "kind": "pair_forbid",
                "domain": dom,
                "source_encounter": g1,
                "source_option": a1,
                "target_encounter": g2,
                "target_option": a2,
                "evidence_line": line_no,
                "evidence_span": span,
                "evidence_quote": line,
                "evidence_confidence": _lexical_confidence(line, is_paraphrase=False),
            }

    # Direct A0 cast commitment patterns
    for idx_p, pat in enumerate(_C_DIRECT_RES):
        m = pat.search(s)
        if m:
            if idx_p in (0, 1):
                trig, sg, req, tg = m.group(1), int(m.group(2)), m.group(3).strip(), int(m.group(4))
            else:
                sg, trig, req, tg = int(m.group(1)), m.group(2), m.group(3).strip(), int(m.group(4))
            return {
                "kind": "cast_bind_commitment",
                "domain": "cast",
                "source_encounter": sg,
                "target_encounter": tg,
                "trigger_spool_tag": trig,
                "required_actor": req,
                "evidence_line": line_no,
                "evidence_span": span,
                "evidence_quote": line,
                "evidence_confidence": _lexical_confidence(line, is_paraphrase=False),
            }

    # Direct A0 cast_forbid_commitment pattern (promptbook / fallback across all styles)
    m_cf_dir = _RE_CF_DIR.search(s)
    if m_cf_dir:
        return {
            "kind": "cast_forbid_commitment",
            "domain": "cast",
            "source_encounter": int(m_cf_dir.group(1)),
            "target_encounter": int(m_cf_dir.group(4)),
            "trigger_spool_tag": m_cf_dir.group(2),
            "forbidden_actor": m_cf_dir.group(3).strip(),
            "evidence_line": line_no,
            "evidence_span": span,
            "evidence_quote": line,
            "evidence_confidence": _lexical_confidence(line, is_paraphrase=False),
        }

    if not parse_indirect:
        return None

    # Indirect A1/A2 reversed & paraphrased patterns
    m_rev = _RE_REV.search(s)
    if m_rev:
        tl, tg, sl, sg = LETTER_TO_IDX[m_rev.group(1)], int(m_rev.group(2)), LETTER_TO_IDX[m_rev.group(3)], int(m_rev.group(4))
        return {
            "kind": "pair_forbid",
            "domain": dom,
            "source_encounter": sg,
            "source_option": sl,
            "target_encounter": tg,
            "target_option": tl,
            "evidence_line": line_no,
            "evidence_span": span,
            "evidence_quote": line,
            "evidence_confidence": _lexical_confidence(line, is_paraphrase=True),
        }
    m_par1 = _RE_PAR1.search(s)
    if m_par1:
        sg, sl, tg, tl = int(m_par1.group(1)), LETTER_TO_IDX[m_par1.group(2)], int(m_par1.group(3)), LETTER_TO_IDX[m_par1.group(4)]
        return {
            "kind": "pair_forbid",
            "domain": dom,
            "source_encounter": sg,
            "source_option": sl,
            "target_encounter": tg,
            "target_option": tl,
            "evidence_line": line_no,
            "evidence_span": span,
            "evidence_quote": line,
            "evidence_confidence": _lexical_confidence(line, is_paraphrase=True),
        }
    m_par2 = _RE_PAR2.search(s)
    if m_par2:
        sg, sl, tl, tg = int(m_par2.group(1)), LETTER_TO_IDX[m_par2.group(2)], LETTER_TO_IDX[m_par2.group(3)], int(m_par2.group(4))
        return {
            "kind": "pair_forbid",
            "domain": dom,
            "source_encounter": sg,
            "source_option": sl,
            "target_encounter": tg,
            "target_option": tl,
            "evidence_line": line_no,
            "evidence_span": span,
            "evidence_quote": line,
            "evidence_confidence": _lexical_confidence(line, is_paraphrase=True),
        }
    m_cb = _RE_CB.search(s)
    if m_cb:
        return {
            "kind": "cast_bind_commitment",
            "domain": "cast",
            "source_encounter": int(m_cb.group(2)),
            "target_encounter": int(m_cb.group(4)),
            "trigger_spool_tag": m_cb.group(1),
            "required_actor": m_cb.group(3).strip(),
            "evidence_line": line_no,
            "evidence_span": span,
            "evidence_quote": line,
            "evidence_confidence": _lexical_confidence(line, is_paraphrase=True),
        }
    m_cf = _RE_CF.search(s)
    if m_cf:
        return {
            "kind": "cast_forbid_commitment",
            "domain": "cast",
            "source_encounter": int(m_cf.group(2)),
            "target_encounter": int(m_cf.group(4)),
            "trigger_spool_tag": m_cf.group(1),
            "forbidden_actor": m_cf.group(3).strip(),
            "evidence_line": line_no,
            "evidence_span": span,
            "evidence_quote": line,
            "evidence_confidence": _lexical_confidence(line, is_paraphrase=True),
        }
    return None


def _extract_core(
    rendered_text: str,
    *,
    extractor_name: str,
    resolve_anaphora: bool,
    scan_margin_notes: bool,
    parse_indirect: bool,
    filter_rumors: bool,
) -> dict[str, Any]:
    """Shared deterministic Stage 1 parser taking ONLY `rendered_text: str`."""
    t0 = time.perf_counter()
    lines = _line_offsets(rendered_text)
    hdr = _parse_header_and_initial_state(lines)
    G, T, K = hdr["G"], hdr["T"], hdr["K"]

    encounters_map: dict[int, dict[str, Any]] = {}
    cross_rules: list[dict[str, Any]] = []
    goal_props: dict[str, str] = {}
    goal_know: dict[str, list[str]] = {}
    goal_locs: dict[str, str] = {}
    goal_req_sp: list[str] = []
    goal_forb_sp: list[str] = []
    goal_evidence: list[dict[str, Any]] = []
    warnings: list[str] = []

    section = "header"
    cur_enc_idx: int | None = None
    in_margin_note = False

    for line_no, char_start, ln in lines:
        s = ln.strip()
        if not s:
            in_margin_note = False
            continue
        if s == "Encounters:":
            section = "encounters"
            continue
        if s == "Cross-Scene Continuity Constraints:":
            section = "rules"
            in_margin_note = False
            continue
        if s.startswith("Curtain Finale Requirements"):
            section = "goal"
            in_margin_note = False
            continue
        if s == "Backstage Continuity Margin Note:":
            in_margin_note = True
            continue

        if section == "encounters":
            if in_margin_note:
                if s.startswith("-"):
                    if scan_margin_notes:
                        r = _parse_cross_rule_line(
                            line_no, char_start, ln, parse_indirect=parse_indirect, filter_rumors=filter_rumors
                        )
                        if r is not None:
                            r["rule_id"] = f"ER{len(cross_rules)}"
                            cross_rules.append(r)
                    continue
                in_margin_note = False
            m_enc = re.match(r"^Encounter E(\d+)\s*\(Act\s*(\d+)\s*/\s*Turn\s*(\d+)\):", s)
            if m_enc:
                cur_enc_idx = int(m_enc.group(1))
                turn = int(m_enc.group(3))
                encounters_map[cur_enc_idx] = {
                    "encounter_id": f"E{cur_enc_idx}",
                    "turn": turn,
                    "spool_name": f"Act_{turn + 1}",
                    "options": [],
                }
                continue
            if cur_enc_idx is not None:
                op = _parse_option_line(
                    ln,
                    actors_known=hdr["actors_set"],
                    props_known=hdr["props_set"],
                    resolve_anaphora=resolve_anaphora,
                )
                if op is not None:
                    encounters_map[cur_enc_idx]["options"].append(op)
                    hdr["actors_set"].update([op["lead_actor"], op["support_actor"]])
                    hdr["locs_set"].add(op["location"])
                    if op["prop_used"]:
                        hdr["props_set"].add(op["prop_used"])
                    if op["secret_required"]:
                        hdr["secrets_set"].add(op["secret_required"])
                    if op["secret_revealed"]:
                        hdr["secrets_set"].add(op["secret_revealed"])
                    for sp_k in ("requires_spool", "forbids_spool", "emits_spool", "spool_tag"):
                        if op[sp_k]:
                            hdr["spools_set"].add(op[sp_k])
                else:
                    warnings.append(f"L{line_no}: unparsed option line")

        elif section == "rules":
            r = _parse_cross_rule_line(
                line_no, char_start, ln, parse_indirect=parse_indirect, filter_rumors=filter_rumors
            )
            if r is not None:
                r["rule_id"] = f"ER{len(cross_rules)}"
                cross_rules.append(r)
            elif s.startswith("-") and not (filter_rumors and _is_non_binding_line(ln)):
                warnings.append(f"L{line_no}: unparsed cross-scene rule")

        elif section == "goal":
            if not s.startswith("-"):
                continue
            if filter_rumors and _is_non_binding_line(ln):
                continue
            span = [char_start, char_start + len(ln)]
            conf = _lexical_confidence(ln, is_paraphrase=("By curtain fall" in s or "By finale" in s or "When the curtain drops" in s))
            matched_goal = False

            m_gp1 = re.search(r"Prop '([^']+)' (?:must|might) end in custody of ([^.,]+)", s)
            m_gp2 = re.search(r"By curtain fall,\s*(.+?)\s+must hold custody of Prop '([^']+)'", s)
            if m_gp1:
                pr, h = m_gp1.group(1).strip(), m_gp1.group(2).strip()
                # Notice: on noisy A2 counterfactual line, surface_fast matches `might end in custody of {h} with cue [{sp}]`!
                h = re.sub(r"\s+with cue \[.*$", "", h).strip()
                if h in hdr["actors_set"] and pr in hdr["props_set"]:
                    # Do not overwrite higher-confidence goal prop with lower-confidence rumor if already set;
                    # for naive unfiltered parser, last/first clash adds conflicting goal clause in list!
                    goal_props[pr] = h
                    goal_evidence.append({
                        "clause": f"prop:{pr}={h}", "evidence_line": line_no,
                        "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                    })
                    matched_goal = True
            elif parse_indirect and m_gp2:
                h, pr = m_gp2.group(1).strip(), m_gp2.group(2).strip()
                if h in hdr["actors_set"] and pr in hdr["props_set"]:
                    goal_props[pr] = h
                    goal_evidence.append({
                        "clause": f"prop:{pr}={h}", "evidence_line": line_no,
                        "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                    })
                    matched_goal = True

            m_gk1 = re.search(r"^-\s*(.+?)\s+must know secret '([^']+)'", s)
            m_gk2 = re.search(r"By finale,\s*(.+?)\s+is required to be privy to secret '([^']+)'", s)
            if m_gk1:
                a, sec = m_gk1.group(1).strip(), m_gk1.group(2).strip()
                goal_know.setdefault(a, []).append(sec)
                hdr["secrets_set"].add(sec)
                goal_evidence.append({
                    "clause": f"know:{a}:{sec}", "evidence_line": line_no,
                    "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                })
                matched_goal = True
            elif parse_indirect and m_gk2:
                a, sec = m_gk2.group(1).strip(), m_gk2.group(2).strip()
                goal_know.setdefault(a, []).append(sec)
                hdr["secrets_set"].add(sec)
                goal_evidence.append({
                    "clause": f"know:{a}:{sec}", "evidence_line": line_no,
                    "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                })
                matched_goal = True

            m_gl1 = re.search(r"^-\s*(.+?)\s+must finish at stage wing '([^']+)'", s)
            m_gl2 = re.search(r"When the curtain drops,\s*(.+?)\s+must stand upon stage wing '([^']+)'", s)
            if m_gl1:
                a, loc = m_gl1.group(1).strip(), m_gl1.group(2).strip()
                goal_locs[a] = loc
                hdr["locs_set"].add(loc)
                goal_evidence.append({
                    "clause": f"loc:{a}={loc}", "evidence_line": line_no,
                    "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                })
                matched_goal = True
            elif parse_indirect and m_gl2:
                a, loc = m_gl2.group(1).strip(), m_gl2.group(2).strip()
                goal_locs[a] = loc
                hdr["locs_set"].add(loc)
                goal_evidence.append({
                    "clause": f"loc:{a}={loc}", "evidence_line": line_no,
                    "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                })
                matched_goal = True

            m_gsp_f = re.search(r"Cue/spool \[([^\]]+)\] must NOT be active", s)
            m_gsp_r = re.search(r"Cue/spool \[([^\]]+)\] must be active", s)
            if m_gsp_f:
                sp = m_gsp_f.group(1).strip()
                goal_forb_sp.append(sp)
                hdr["spools_set"].add(sp)
                goal_evidence.append({
                    "clause": f"forb_spool:{sp}", "evidence_line": line_no,
                    "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                })
                matched_goal = True
            elif m_gsp_r:
                sp = m_gsp_r.group(1).strip()
                goal_req_sp.append(sp)
                hdr["spools_set"].add(sp)
                goal_evidence.append({
                    "clause": f"req_spool:{sp}", "evidence_line": line_no,
                    "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                })
                matched_goal = True

            # Naive unfiltered parser also picks up counterfactual `with cue [sp]` as a spurious required spool!
            if (not filter_rumors) and ("with cue [" in s):
                m_dec_sp = re.search(r"with cue \[([^\]]+)\]", s)
                if m_dec_sp:
                    sp = m_dec_sp.group(1).strip()
                    goal_req_sp.append(sp)
                    hdr["spools_set"].add(sp)
                    goal_evidence.append({
                        "clause": f"req_spool:{sp}", "evidence_line": line_no,
                        "evidence_span": span, "evidence_quote": ln, "evidence_confidence": conf,
                    })
                    matched_goal = True

            if not matched_goal:
                warnings.append(f"L{line_no}: unparsed finale goal line")

    # Assemble encounters list cleanly in 0..G-1 order
    encounters: list[dict[str, Any]] = []
    parse_complete = (G > 0 and T > 0 and K > 0 and len(encounters_map) == G)
    for g_i in range(G):
        enc = encounters_map.get(g_i)
        if enc is None or len(enc["options"]) != K:
            parse_complete = False
            warnings.append(f"Encounter E{g_i}: incomplete options ({0 if enc is None else len(enc['options'])}/{K})")
            continue
        enc["options"].sort(key=lambda o: int(o["option_index"]))
        encounters.append(enc)

    # Deduplicate goal lists cleanly
    goal_req_sp = sorted(set(goal_req_sp))
    goal_forb_sp = sorted(set(goal_forb_sp))
    for a in goal_know:
        goal_know[a] = sorted(set(goal_know[a]))

    extract_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema_version": "blc18.extracted_csp.v1",
        "extractor_name": extractor_name,
        "is_oracle_upper_bound": False,
        "world_id": hdr["world_id"],
        "params": {"G": G, "T": T, "K": K, "W": 0},
        "actors": sorted(hdr["actors_set"]),
        "locations": sorted(hdr["locs_set"]),
        "props": sorted(hdr["props_set"]),
        "secrets": sorted(hdr["secrets_set"]),
        "spools": sorted(hdr["spools_set"]),
        "stage_corridors": hdr["corridors"],
        "initial_state": {
            "prop_holders": hdr["prop_holders"],
            "actor_locations": hdr["actor_locations"],
            "actor_knowledge": hdr["actor_knowledge"],
            "initial_spools": hdr["initial_spools"],
        },
        "encounters": encounters,
        "cross_scene_constraints": cross_rules,
        "terminal_goal": {
            "required_prop_holders": goal_props,
            "required_actor_knowledge": goal_know,
            "required_actor_locations": goal_locs,
            "required_spools": goal_req_sp,
            "forbidden_spools": goal_forb_sp,
        },
        "goal_evidence": goal_evidence,
        "parse_complete": bool(parse_complete),
        "parse_warnings": warnings,
        "extraction_ms": round(extract_ms, 5),
    }


def extract_surface_fast(rendered_text: str) -> dict[str, Any]:
    """Imperfect surface extractor: misses anaphora, margin notes, indirect phrasings & fails to filter rumors."""
    return _extract_core(
        rendered_text,
        extractor_name="surface_fast",
        resolve_anaphora=False,
        scan_margin_notes=False,
        parse_indirect=False,
        filter_rumors=False,
    )


def extract_paraphrase_unfiltered(rendered_text: str) -> dict[str, Any]:
    """Mid-grade extractor: resolves anaphora/paraphrases/margin notes (high recall) but does NOT filter rumors (FP)."""
    return _extract_core(
        rendered_text,
        extractor_name="paraphrase_unfiltered",
        resolve_anaphora=True,
        scan_margin_notes=True,
        parse_indirect=True,
        filter_rumors=False,
    )


def extract_evidence_grounded(rendered_text: str) -> dict[str, Any]:
    """Strong evidence-grounded extractor: resolves anaphora, paraphrases, margin notes & filters non-binding rumors."""
    return _extract_core(
        rendered_text,
        extractor_name="evidence_grounded",
        resolve_anaphora=True,
        scan_margin_notes=True,
        parse_indirect=True,
        filter_rumors=True,
    )


def extract_oracle_upper_bound(canonical_world: dict[str, Any]) -> dict[str, Any]:
    """[UPPER-BOUND ORACLE CONTROL ONLY] Privileged exact canonical CSP — never allowed for non-oracle contestants."""
    w = copy.deepcopy(canonical_world)
    for r in w["cross_scene_constraints"]:
        r.setdefault("evidence_confidence", 1.0)
    w["extractor_name"] = "oracle_upper_bound"
    w["is_oracle_upper_bound"] = True
    w["parse_complete"] = True
    w["parse_warnings"] = []
    w["goal_evidence"] = []
    w["extraction_ms"] = 0.0
    return w


# ---------------------------------------------------------------------------
# Stage 3 Independent Extraction Precision / Recall / F1 & Citation Auditor
# ---------------------------------------------------------------------------


def _csp_to_atomic_sets(csp: dict[str, Any]) -> dict[str, set[tuple[Any, ...]]]:
    """Decompose a Stagecraft CSP into exact canonical constraint atoms by category for P/R/F1 scoring."""
    opt_atoms: set[tuple[Any, ...]] = set()
    for enc in csp.get("encounters", []):
        g = int(enc["encounter_id"][1:]) if str(enc["encounter_id"]).startswith("E") else -1
        t = int(enc["turn"])
        for op in enc.get("options", []):
            a = int(op["option_index"])
            opt_atoms.add(("opt_cast_loc", g, t, a, op["lead_actor"], op["support_actor"], op["location"], op["spool_tag"]))
            if op.get("prop_used") is not None:
                opt_atoms.add(("opt_prop", g, a, op["prop_used"], op.get("prop_handoff_to")))
            if op.get("secret_required") is not None:
                opt_atoms.add(("opt_sec_req", g, a, op["secret_required"]))
            if op.get("secret_revealed") is not None:
                opt_atoms.add(("opt_sec_rev", g, a, op["secret_revealed"], op.get("secret_revealed_to"), bool(op.get("is_discovery", False))))
            if op.get("requires_spool") is not None:
                opt_atoms.add(("opt_req_sp", g, a, op["requires_spool"]))
            if op.get("forbids_spool") is not None:
                opt_atoms.add(("opt_forb_sp", g, a, op["forbids_spool"]))
            if op.get("emits_spool") is not None:
                opt_atoms.add(("opt_emit_sp", g, a, op["emits_spool"]))

    rule_atoms: set[tuple[Any, ...]] = set()
    for r in csp.get("cross_scene_constraints", []):
        k = r["kind"]
        if k == "pair_forbid":
            g1, a1, g2, a2 = int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"])
            if (g1, a1) > (g2, a2):
                g1, a1, g2, a2 = g2, a2, g1, a1
            rule_atoms.add(("pair_forbid", g1, a1, g2, a2))
        elif k == "cast_bind_commitment":
            rule_atoms.add(("cast_bind", int(r["source_encounter"]), int(r["target_encounter"]), r["trigger_spool_tag"], r["required_actor"]))
        elif k == "cast_forbid_commitment":
            rule_atoms.add(("cast_forbid", int(r["source_encounter"]), int(r["target_encounter"]), r["trigger_spool_tag"], r["forbidden_actor"]))

    goal_atoms: set[tuple[Any, ...]] = set()
    goal = csp.get("terminal_goal", {})
    for p, h in goal.get("required_prop_holders", {}).items():
        goal_atoms.add(("goal_prop", p, h))
    for a, secs in goal.get("required_actor_knowledge", {}).items():
        for sec in secs:
            goal_atoms.add(("goal_know", a, sec))
    for a, loc in goal.get("required_actor_locations", {}).items():
        goal_atoms.add(("goal_loc", a, loc))
    for sp in goal.get("required_spools", []):
        goal_atoms.add(("goal_req_sp", sp))
    for sp in goal.get("forbidden_spools", []):
        goal_atoms.add(("goal_forb_sp", sp))

    return {
        "options": opt_atoms,
        "cross_rules": rule_atoms,
        "terminal_goal": goal_atoms,
        "all": opt_atoms | rule_atoms | goal_atoms,
    }


def score_extraction_against_canonical(
    extracted_csp: dict[str, Any],
    canonical_world: dict[str, Any],
    rendered_text: str | None = None,
) -> dict[str, Any]:
    """Independent Stage 3 extraction scorer: exact precision, recall, F1, FP/FN counts & verbatim span audit."""
    ext_sets = _csp_to_atomic_sets(extracted_csp)
    gold_sets = _csp_to_atomic_sets(canonical_world)

    def _prf(pred: set[Any], gold: set[Any]) -> dict[str, Any]:
        tp = len(pred & gold)
        fp = len(pred - gold)
        fn = len(gold - pred)
        prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if len(gold) == 0 else 0.0)
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        return {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(prec, 5), "recall": round(rec, 5), "f1": round(f1, 5),
        }

    # Verify verbatim evidence quotes actually appear at the cited character spans in `rendered_text`!
    ev_checked = ev_valid = 0
    if rendered_text is not None and not extracted_csp.get("is_oracle_upper_bound", False):
        for r in extracted_csp.get("cross_scene_constraints", []):
            if "evidence_span" in r and "evidence_quote" in r:
                ev_checked += 1
                s0, s1 = r["evidence_span"]
                if rendered_text[s0:s1] == r["evidence_quote"]:
                    ev_valid += 1
        for ge in extracted_csp.get("goal_evidence", []):
            if "evidence_span" in ge and "evidence_quote" in ge:
                ev_checked += 1
                s0, s1 = ge["evidence_span"]
                if rendered_text[s0:s1] == ge["evidence_quote"]:
                    ev_valid += 1

    all_m = _prf(ext_sets["all"], gold_sets["all"])
    return {
        "extractor_name": extracted_csp.get("extractor_name", "unknown"),
        "is_oracle_upper_bound": bool(extracted_csp.get("is_oracle_upper_bound", False)),
        "parse_complete": bool(extracted_csp.get("parse_complete", False)),
        "overall": all_m,
        "by_category": {
            "options": _prf(ext_sets["options"], gold_sets["options"]),
            "cross_rules": _prf(ext_sets["cross_rules"], gold_sets["cross_rules"]),
            "terminal_goal": _prf(ext_sets["terminal_goal"], gold_sets["terminal_goal"]),
        },
        "exact_csp_match": bool(all_m["fp"] == 0 and all_m["fn"] == 0 and extracted_csp.get("parse_complete", False)),
        "evidence_citations_checked": ev_checked,
        "evidence_citations_verbatim_valid": ev_valid,
        "evidence_citation_validity_rate": round(ev_valid / ev_checked, 5) if ev_checked > 0 else 1.0,
    }
