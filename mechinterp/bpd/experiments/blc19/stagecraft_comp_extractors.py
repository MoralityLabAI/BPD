#!/usr/bin/env python3
"""BLC-19 Stage 1 Extractors — Frozen BLC-18 Baselines, Stateless Lexical Parser & Compositional Ablations.

STRICT ISOLATION & ANTI-FAMILIARITY CONTRACT:
  1. `extract_frozen_blc18_surface` & `extract_frozen_blc18_evidence` invoke the EXACT UNMODIFIED
     BLC-18 extractors (`blc18/stagecraft_extractor.py`). They have ZERO knowledge of BLC-19's
     unseen linguistic constructions (`L_unseen`), 2-hop protocol chains (`C1`), witness provenance
     ledgers (`C2`), or temporal decree overrides (`C3`).
  2. `extract_stateless_lexical` understands single-sentence `L_seen`/`L_unseen` syntax WITHOUT
     any compositional reasoning primitives (no chaining, no witness corroboration, no decree
     repeal/supersession), isolating pure compositional reasoning difficulty.
  3. `extract_compositional_discourse` (+ single-primitive ablations `comp_no_chaining`,
     `comp_no_epistemic`, `comp_no_temporal`) implements explicit multi-span discourse primitives
     taking ONLY `rendered_text: str` (ZERO canonical world access!).
  4. `extract_oracle_upper_bound` is strictly labeled `is_oracle_upper_bound = True`.
"""
from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import OPTION_LETTERS
from mechinterp.bpd.experiments.blc18.stagecraft_extractor import (
    extract_evidence_grounded as _blc18_extract_evidence_grounded,
    extract_oracle_upper_bound,
    extract_surface_fast as _blc18_extract_surface_fast,
    score_extraction_against_canonical,
)
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import ROMAN_NUMERALS

LETTER_TO_IDX = {ch: i for i, ch in enumerate(OPTION_LETTERS)}
ROMAN_TO_IDX = {rm: i for i, rm in enumerate(ROMAN_NUMERALS)}

BLC18_EXTRACTOR_FILE = Path(__file__).resolve().parent.parent / "blc18" / "stagecraft_extractor.py"


def get_frozen_blc18_extractor_sha256() -> str:
    return hashlib.sha256(BLC18_EXTRACTOR_FILE.read_bytes()).hexdigest()


def extract_frozen_blc18_surface(rendered_text: str) -> dict[str, Any]:
    """Unmodified frozen BLC-18 surface extractor (zero familiarity with BLC-19 constructions)."""
    out = _blc18_extract_surface_fast(rendered_text)
    out["extractor_name"] = "frozen_blc18_surface"
    return out


def extract_frozen_blc18_evidence(rendered_text: str) -> dict[str, Any]:
    """Unmodified frozen BLC-18 evidence-grounded extractor (100% winner in BLC-18, blind to BLC-19!)."""
    out = _blc18_extract_evidence_grounded(rendered_text)
    out["extractor_name"] = "frozen_blc18_evidence"
    return out


# --- Precompiled regexes for general `L_seen` + `L_unseen` sentence & discourse parsing ---
_RE_HDR_NOVEL = re.compile(r"=== DRAMATURGICAL CHRONICLE:\s*(\S+)\s*\(")
_RE_HDR_SEEN = re.compile(r"=== STAGECRAFT [A-Z]+:\s*(\S+)\s*\(")
_RE_DIM_NOVEL = re.compile(r"Play Dimensions:\s*(\d+)\s*Tableaux spanning\s*(\d+)\s*Acts,\s*with\s*(\d+)\s*staging variants")
_RE_DIM_SEEN = re.compile(r"Structure:\s*(\d+)\s*Encounters across\s*(\d+)\s*Acts \(Turns\),\s*(\d+)\s*Staging Options")

_RE_TAB_HDR = re.compile(r"^Tableau\s+([IVX]+)\s*\(Act\s*(\d+),\s*Step\s*(\d+)\):")
_RE_ENC_HDR = re.compile(r"^Encounter\s+E(\d+)\s*\(Act\s*(\d+)\s*/\s*Turn\s*(\d+)\):")

_RE_OPT_NOVEL = re.compile(
    r"^\*\s*Staging\s*\(([A-E])\)\s*(?:—|--|-)\s*(.+?)\s+confers alongside\s+(.+?)\s+within the\s+(.+?)\s+under banner '([^']+)'\."
)
_RE_OPT_SEEN = re.compile(
    r"^Choice\s+([A-E]):\s*(.+?)\s+parleys with\s+(.+?)\s+upon the\s+(.+?)\s*\(motif:\s*([^)]+)\)"
)

# Direct single-sentence rule core patterns (`L_unseen` & `L_seen`)
_RE_RULE_NOVEL_PF1 = re.compile(
    r"Tableau\s+([IVX]+)\s+variant\s*\(([A-E])\)\s+and\s+Tableau\s+([IVX]+)\s+variant\s*\(([A-E])\)\s+cannot both be enacted"
)
_RE_RULE_NOVEL_PF2 = re.compile(
    r"Enacting variant\s*\(([A-E])\)\s+in Tableau\s+([IVX]+)\s+is incompatible with variant\s*\(([A-E])\)\s+of Tableau\s+([IVX]+)"
)
_RE_RULE_NOVEL_PF3 = re.compile(
    r"bars pairing variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+alongside variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)"
)
_RE_RULE_NOVEL_CB1 = re.compile(
    r"Whenever banner '([^']+)' governs Tableau\s+([IVX]+),\s*(.+?)\s+must not be absent from Tableau\s+([IVX]+)"
)
_RE_RULE_NOVEL_CB2 = re.compile(
    r"Should Tableau\s+([IVX]+)\s+proceed under banner '([^']+)',\s*(.+?)\s+is obliged to take the stage in Tableau\s+([IVX]+)"
)
_RE_RULE_NOVEL_CF = re.compile(
    r"Whenever banner '([^']+)' governs Tableau\s+([IVX]+),\s*(.+?)\s+is excluded from the cast of Tableau\s+([IVX]+)"
)
_RE_RULE_SEEN_PF = re.compile(
    r"Should Scene E(\d+) enact Choice ([A-E]),\s*Scene E(\d+) may by no means enact Choice ([A-E])"
)
_RE_RULE_SEEN_CB = re.compile(
    r"A vow sworn under motif '([^']+)' in E(\d+) binds (.+?) to appear in E(\d+)"
)
_RE_RULE_SEEN_CF = re.compile(
    r"IF E(\d+)\.tag == '([^']+)' THEN (.+?) FORBIDDEN_IN E(\d+)"
)

# C1 Protocol Trigger & Mandate patterns
_RE_TRIG_NOVEL_PF = re.compile(r"Selecting variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+invokes the '([^']+)' protocol")
_RE_TRIG_SEEN_PF = re.compile(r"Staging Scene E(\d+) as Choice ([A-E]) invokes the '([^']+)' protocol")
_RE_TRIG_NOVEL_TAG = re.compile(r"Whenever banner '([^']+)' governs Tableau\s+([IVX]+),\s*the company invokes the '([^']+)' protocol")
_RE_TRIG_SEEN_TAG = re.compile(r"Whenever motif '([^']+)' governs E(\d+),\s*the company invokes the '([^']+)' protocol")

_RE_MAND_NOVEL_PF = re.compile(r"Under the '([^']+)' protocol,\s*variant\s*\(([A-E])\)\s+at Tableau\s+([IVX]+)\s+is strictly barred")
_RE_MAND_SEEN_PF = re.compile(r"Under the '([^']+)' protocol,\s*Scene E(\d+) may by no means enact Choice ([A-E])")
_RE_MAND_NOVEL_CB = re.compile(r"Under the '([^']+)' protocol,\s*(.+?)\s+must not be absent from Tableau\s+([IVX]+)")
_RE_MAND_SEEN_CB = re.compile(r"Under the '([^']+)' protocol,\s*(.+?)\s+is bound to appear in E(\d+)")
_RE_MAND_NOVEL_CF = re.compile(r"Under the '([^']+)' protocol,\s*(.+?)\s+is excluded from the cast of Tableau\s+([IVX]+)")
_RE_MAND_SEEN_CF = re.compile(r"Under the '([^']+)' protocol,\s*(.+?)\s+is barred from appearing in E(\d+)")

# C2 Witness Registry & Depositions
_RE_WIT_SWORN = re.compile(r"Sworn Witness \(sole testimony binds\):\s*([^.]+)\.")
_RE_WIT_PERJ = re.compile(r"Discredited Witness \(impeached for perjury[^)]*\):\s*([^.]+)\.")
_RE_WIT_WARDS = re.compile(r"Provisional Wardens \(testimony binds ONLY when both concur\):\s*(.+?)\s+and\s+([^.]+)\.")
_RE_DEPOSITION = re.compile(r"^\*\s*Deposition by\s+([^:]+):\s*(.+)$")

# C3 Chronological Decrees & Temporal Overrides
_RE_DECREE = re.compile(r"^\*\s*Decree #(\d+)\s*\(Act\s*[IVX\d]+\):\s*(.+)$")
_RE_REPEAL = re.compile(r"Edict of Repeal \(Act\s*[IVX\d]+\):\s*Decree #(\d+)\s+is hereby revoked")
_RE_SUPERSEDE = re.compile(r"Superseding Edict \(Act\s*[IVX\d]+\):\s*Decree #(\d+)\s+is superseded;\s*in its place,\s*(.+)$")


def _line_offsets(text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    pos = 0
    for idx, raw_line in enumerate(text.splitlines(keepends=True), start=1):
        out.append((idx, pos, raw_line.rstrip("\r\n")))
        pos += len(raw_line)
    return out


def _rule_canonical_key(r: dict[str, Any]) -> tuple[Any, ...]:
    k = r["kind"]
    if k == "pair_forbid":
        g1, a1, g2, a2 = int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"])
        if (g1, a1) > (g2, a2):
            g1, a1, g2, a2 = g2, a2, g1, a1
        return ("pair_forbid", g1, a1, g2, a2)
    if k == "cast_bind_commitment":
        return ("cast_bind", int(r["source_encounter"]), int(r["target_encounter"]), r["trigger_spool_tag"], r["required_actor"])
    return ("cast_forbid", int(r["source_encounter"]), int(r["target_encounter"]), r["trigger_spool_tag"], r["forbidden_actor"])


def _parse_single_rule_body(body: str) -> dict[str, Any] | None:
    """Parse one canonical rule proposition from either `L_unseen` or `L_seen` body text."""
    m = _RE_RULE_NOVEL_PF1.search(body)
    if m:
        return {
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": ROMAN_TO_IDX[m.group(1)], "source_option": LETTER_TO_IDX[m.group(2)],
            "target_encounter": ROMAN_TO_IDX[m.group(3)], "target_option": LETTER_TO_IDX[m.group(4)],
        }
    m = _RE_RULE_NOVEL_PF2.search(body)
    if m:
        return {
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": ROMAN_TO_IDX[m.group(4)], "source_option": LETTER_TO_IDX[m.group(3)],
            "target_encounter": ROMAN_TO_IDX[m.group(2)], "target_option": LETTER_TO_IDX[m.group(1)],
        }
    m = _RE_RULE_NOVEL_PF3.search(body)
    if m:
        return {
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": ROMAN_TO_IDX[m.group(2)], "source_option": LETTER_TO_IDX[m.group(1)],
            "target_encounter": ROMAN_TO_IDX[m.group(4)], "target_option": LETTER_TO_IDX[m.group(3)],
        }
    m = _RE_RULE_NOVEL_CB1.search(body)
    if m:
        return {
            "kind": "cast_bind_commitment", "domain": "cast",
            "source_encounter": ROMAN_TO_IDX[m.group(2)], "target_encounter": ROMAN_TO_IDX[m.group(4)],
            "trigger_spool_tag": m.group(1), "required_actor": m.group(3).strip(),
        }
    m = _RE_RULE_NOVEL_CB2.search(body)
    if m:
        return {
            "kind": "cast_bind_commitment", "domain": "cast",
            "source_encounter": ROMAN_TO_IDX[m.group(1)], "target_encounter": ROMAN_TO_IDX[m.group(4)],
            "trigger_spool_tag": m.group(2), "required_actor": m.group(3).strip(),
        }
    m = _RE_RULE_NOVEL_CF.search(body)
    if m:
        return {
            "kind": "cast_forbid_commitment", "domain": "cast",
            "source_encounter": ROMAN_TO_IDX[m.group(2)], "target_encounter": ROMAN_TO_IDX[m.group(4)],
            "trigger_spool_tag": m.group(1), "forbidden_actor": m.group(3).strip(),
        }
    m = _RE_RULE_SEEN_PF.search(body)
    if m:
        return {
            "kind": "pair_forbid", "domain": "order",
            "source_encounter": int(m.group(1)), "source_option": LETTER_TO_IDX[m.group(2)],
            "target_encounter": int(m.group(3)), "target_option": LETTER_TO_IDX[m.group(4)],
        }
    m = _RE_RULE_SEEN_CB.search(body)
    if m:
        return {
            "kind": "cast_bind_commitment", "domain": "cast",
            "source_encounter": int(m.group(2)), "target_encounter": int(m.group(4)),
            "trigger_spool_tag": m.group(1), "required_actor": m.group(3).strip(),
        }
    m = _RE_RULE_SEEN_CF.search(body)
    if m:
        return {
            "kind": "cast_forbid_commitment", "domain": "cast",
            "source_encounter": int(m.group(1)), "target_encounter": int(m.group(4)),
            "trigger_spool_tag": m.group(2), "forbidden_actor": m.group(3).strip(),
        }
    return None


def _parse_option_general(line: str, props_known: set[str]) -> dict[str, Any] | None:
    """Parse one option line across both `L_unseen` and `L_seen` grammars."""
    s = line.strip()
    m_nov = _RE_OPT_NOVEL.match(s)
    m_seen = _RE_OPT_SEEN.match(s)
    if m_nov:
        opt_idx = LETTER_TO_IDX[m_nov.group(1)]
        lead, supp, loc, tag = m_nov.group(2).strip(), m_nov.group(3).strip(), m_nov.group(4).strip(), m_nov.group(5).strip()
        prop_used = handoff_to = None
        for pr in sorted(props_known, key=len, reverse=True):
            if pr in s:
                prop_used = pr
                break
        if prop_used is not None:
            if "transferring custody directly to the secondary player" in s:
                handoff_to = supp
            elif "retaining custody in the principal's keeping" in s:
                handoff_to = lead
            else:
                mh = re.search(r"transferring custody to\s+([^.]+)\.", s)
                if mh:
                    handoff_to = mh.group(1).strip()
        m_sr = re.search(r"possessing prior knowledge of '([^']+)'", s)
        sec_req = m_sr.group(1).strip() if m_sr else None
        sec_rev = sec_to = None
        is_disc = False
        m_d = re.search(r"Fortuitously,\s*(.+?)\s+brings '([^']+)' to light", s)
        m_r = re.search(r"imparts '([^']+)' privately to ([^.]+)\.", s)
        if m_d:
            is_disc, sec_to, sec_rev = True, m_d.group(1).strip(), m_d.group(2).strip()
        elif m_r:
            sec_rev, sec_to = m_r.group(1).strip(), m_r.group(2).strip()
        m_rsp = re.search(r"Contingent upon earlier signal <([^>]+)>", s)
        m_fsp = re.search(r"Precluded after signal <([^>]+)>", s)
        m_esp = re.search(r"Proclaims signal <([^>]+)>", s)
        return {
            "option_index": opt_idx, "lead_actor": lead, "support_actor": supp, "location": loc,
            "prop_used": prop_used, "prop_handoff_to": handoff_to,
            "secret_required": sec_req, "secret_revealed": sec_rev, "secret_revealed_to": sec_to,
            "is_discovery": is_disc,
            "requires_spool": m_rsp.group(1).strip() if m_rsp else None,
            "forbids_spool": m_fsp.group(1).strip() if m_fsp else None,
            "emits_spool": m_esp.group(1).strip() if m_esp else None,
            "spool_tag": tag,
        }
    if m_seen:
        opt_idx = LETTER_TO_IDX[m_seen.group(1)]
        lead, supp, loc, tag = m_seen.group(2).strip(), m_seen.group(3).strip(), m_seen.group(4).strip(), m_seen.group(5).strip()
        prop_used = handoff_to = None
        for pr in sorted(props_known, key=len, reverse=True):
            if pr in s:
                prop_used = pr
                break
        if prop_used is not None:
            mh1 = re.search(r"pass it into\s+(.+?)'s keeping", s)
            mh2 = re.search(r"secure it with\s+([^.]+)\.", s)
            if mh1:
                handoff_to = mh1.group(1).strip()
            elif mh2:
                handoff_to = mh2.group(1).strip()
        m_sr = re.search(r"must already hold counsel of '([^']+)'", s)
        sec_req = m_sr.group(1).strip() if m_sr else None
        sec_rev = sec_to = None
        is_disc = False
        m_d = re.search(r"By chance omen,\s*(.+?)\s+uncovers '([^']+)'", s)
        m_r = re.search(r"whispers '([^']+)' unto ([^.]+)\.", s)
        if m_d:
            is_disc, sec_to, sec_rev = True, m_d.group(1).strip(), m_d.group(2).strip()
        elif m_r:
            sec_rev, sec_to = m_r.group(1).strip(), m_r.group(2).strip()
        m_rsp = re.search(r"Requires the prior cue \[([^\]]+)\]", s)
        m_fsp = re.search(r"Barred if \[([^\]]+)\]", s)
        m_esp = re.search(r"Sounds the new act cue \[([^\]]+)\]", s)
        return {
            "option_index": opt_idx, "lead_actor": lead, "support_actor": supp, "location": loc,
            "prop_used": prop_used, "prop_handoff_to": handoff_to,
            "secret_required": sec_req, "secret_revealed": sec_rev, "secret_revealed_to": sec_to,
            "is_discovery": is_disc,
            "requires_spool": m_rsp.group(1).strip() if m_rsp else None,
            "forbids_spool": m_fsp.group(1).strip() if m_fsp else None,
            "emits_spool": m_esp.group(1).strip() if m_esp else None,
            "spool_tag": tag,
        }
    return None


def _extract_compositional_core(
    rendered_text: str,
    *,
    extractor_name: str,
    enable_chaining: bool,
    enable_epistemic: bool,
    enable_temporal: bool,
) -> dict[str, Any]:
    """General compositional discourse Stage 1 extractor taking ONLY `rendered_text: str`."""
    t0 = time.perf_counter()
    lines = _line_offsets(rendered_text)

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

    # Pass 1: Header & opening state (both `L_unseen` and `L_seen`)
    for _, _, ln in lines:
        m = _RE_HDR_NOVEL.search(ln) or _RE_HDR_SEEN.search(ln)
        if m:
            world_id = m.group(1)
        m_d = _RE_DIM_NOVEL.search(ln) or _RE_DIM_SEEN.search(ln)
        if m_d:
            G, T, K = int(m_d.group(1)), int(m_d.group(2)), int(m_d.group(3))
        elif ln.startswith("Stage Passages:") or ln.startswith("Stage Corridors:"):
            for item in ln.split(":", 1)[1].split(","):
                if "<->" in item:
                    u, v = [x.strip() for x in item.split("<->", 1)]
                    corridors.append([u, v])
                    locs_set.update([u, v])
        elif ln.startswith("Initial Placement:"):
            for item in ln.split(":", 1)[1].split(","):
                if " stationed at " in item:
                    a, loc = [x.strip() for x in item.split(" stationed at ", 1)]
                    actor_locations[a] = loc
                    actors_set.add(a); locs_set.add(loc)
        elif ln.startswith("Opening Positions:"):
            for item in ln.split(":", 1)[1].split(","):
                if "@" in item:
                    a, loc = [x.strip() for x in item.split("@", 1)]
                    actor_locations[a] = loc
                    actors_set.add(a); locs_set.add(loc)
        elif ln.startswith("Initial Object Custody:"):
            for item in ln.split(":", 1)[1].split(","):
                m_pr = re.search(r"'([^']+)'\s+held by\s+(.+)$", item.strip())
                if m_pr:
                    pr, h = m_pr.group(1).strip(), m_pr.group(2).strip()
                    prop_holders[pr] = h
                    props_set.add(pr); actors_set.add(h)
        elif ln.startswith("Opening Prop Custody:"):
            for item in ln.split(":", 1)[1].split(","):
                if "->" in item:
                    pr, h = [x.strip() for x in item.split("->", 1)]
                    prop_holders[pr] = h
                    props_set.add(pr); actors_set.add(h)
        elif ln.startswith("Initial Awareness:"):
            body = ln.split(":", 1)[1].strip()
            for m_k in re.finditer(r"([^,\[\]]+?)\s+knows\s*\[([^\]]*)\]", body):
                a = m_k.group(1).strip()
                secs = [x.strip() for x in m_k.group(2).split(",") if x.strip()]
                actor_knowledge[a] = secs
                actors_set.add(a); secrets_set.update(secs)
        elif ln.startswith("Opening Secrets Known:"):
            body = ln.split(":", 1)[1].strip()
            for m_k in re.finditer(r"([^,:\[\]]+?):\s*\[([^\]]*)\]", body):
                a = m_k.group(1).strip()
                secs = [x.strip() for x in m_k.group(2).split(",") if x.strip()]
                actor_knowledge[a] = secs
                actors_set.add(a); secrets_set.update(secs)
        elif ln.startswith("Initial Signals Active:"):
            for m_sp in re.finditer(r"<([^>]+)>", ln):
                sp = m_sp.group(1).strip()
                initial_spools.append(sp); spools_set.add(sp)
        elif ln.startswith("Opening Active Cues (Spools):"):
            for sp in ln.split(":", 1)[1].split(","):
                sp = sp.strip()
                if sp:
                    initial_spools.append(sp); spools_set.add(sp)

    for a in actors_set:
        actor_knowledge.setdefault(a, [])

    # Pass 2: Section-aware encounter + discourse extraction
    encounters_map: dict[int, dict[str, Any]] = {}
    direct_rules: list[dict[str, Any]] = []
    # C1 tables
    proto_triggers: dict[str, dict[str, Any]] = {}
    proto_mandates: dict[str, dict[str, Any]] = {}
    # C2 tables
    sworn_witnesses: set[str] = set()
    perj_witnesses: set[str] = set()
    provisional_wardens: set[str] = set()
    witness_reg_spans: list[tuple[list[int], str]] = []
    raw_depositions: list[tuple[str, dict[str, Any], int, list[int], str]] = []
    # C3 tables
    decree_ledger: dict[int, tuple[dict[str, Any], int, list[int], str]] = {}
    repealed_ids: dict[int, tuple[list[int], str]] = {}
    superseded_map: dict[int, tuple[dict[str, Any], int, list[int], str]] = {}
    # Goal tables
    goal_props: dict[str, str] = {}
    goal_know: dict[str, list[str]] = {}
    goal_locs: dict[str, str] = {}
    goal_req_sp: list[str] = []
    goal_forb_sp: list[str] = []
    goal_evidence: list[dict[str, Any]] = []
    warnings: list[str] = []

    section = "header"
    cur_g: int | None = None

    for line_no, char_start, ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s in ("Tableaux:", "Encounters:"):
            section = "encounters"
            continue
        if s in ("Direct Continuity Stipulations:", "Cross-Scene Continuity Constraints:"):
            section = "direct_rules"
            continue
        if s.startswith("Act Protocol Triggers"):
            section = "c1_triggers"
            continue
        if s.startswith("Protocol Enforcement Appendix"):
            section = "c1_mandates"
            continue
        if s == "Witness Provenance Registry:":
            section = "c2_registry"
            continue
        if s == "Recorded Witness Depositions:":
            section = "c2_depositions"
            continue
        if s.startswith("Chronological Stage Decrees"):
            section = "c3_decrees"
            continue
        if s.startswith("Later-Act Superseding Edicts"):
            section = "c3_amendments"
            continue
        if s.startswith("Final Curtain Conditions") or s.startswith("Curtain Finale Requirements"):
            section = "goal"
            continue

        span = [char_start, char_start + len(ln)]

        if section == "encounters":
            m_t = _RE_TAB_HDR.match(s)
            m_e = _RE_ENC_HDR.match(s)
            if m_t:
                cur_g = ROMAN_TO_IDX[m_t.group(1)]
                turn = int(m_t.group(3))
                encounters_map[cur_g] = {"encounter_id": f"E{cur_g}", "turn": turn, "spool_name": f"Act_{turn + 1}", "options": []}
                continue
            if m_e:
                cur_g = int(m_e.group(1))
                turn = int(m_e.group(3))
                encounters_map[cur_g] = {"encounter_id": f"E{cur_g}", "turn": turn, "spool_name": f"Act_{turn + 1}", "options": []}
                continue
            if cur_g is not None:
                op = _parse_option_general(ln, props_set)
                if op is not None:
                    encounters_map[cur_g]["options"].append(op)
                    actors_set.update([op["lead_actor"], op["support_actor"]])
                    locs_set.add(op["location"])
                    if op["prop_used"]:
                        props_set.add(op["prop_used"])
                    if op["secret_required"]:
                        secrets_set.add(op["secret_required"])
                    if op["secret_revealed"]:
                        secrets_set.add(op["secret_revealed"])
                    for k_sp in ("requires_spool", "forbids_spool", "emits_spool", "spool_tag"):
                        if op[k_sp]:
                            spools_set.add(op[k_sp])

        elif section == "direct_rules":
            r = _parse_single_rule_body(s)
            if r is not None:
                r.update({
                    "evidence_line": line_no,
                    "evidence_span": span,
                    "evidence_quote": ln,
                    "evidence_spans": [span],
                    "evidence_quotes": [ln],
                    "evidence_confidence": 0.96,
                    "derivation_kind": "direct",
                })
                direct_rules.append(r)

        elif section == "c1_triggers":
            m1 = _RE_TRIG_NOVEL_PF.search(s)
            m2 = _RE_TRIG_SEEN_PF.search(s)
            m3 = _RE_TRIG_NOVEL_TAG.search(s)
            m4 = _RE_TRIG_SEEN_TAG.search(s)
            if m1:
                proto_triggers[m1.group(3)] = {
                    "type": "opt", "sg": ROMAN_TO_IDX[m1.group(2)], "sl": LETTER_TO_IDX[m1.group(1)],
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m2:
                proto_triggers[m2.group(3)] = {
                    "type": "opt", "sg": int(m2.group(1)), "sl": LETTER_TO_IDX[m2.group(2)],
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m3:
                proto_triggers[m3.group(3)] = {
                    "type": "tag", "sg": ROMAN_TO_IDX[m3.group(2)], "tag": m3.group(1),
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m4:
                proto_triggers[m4.group(3)] = {
                    "type": "tag", "sg": int(m4.group(2)), "tag": m4.group(1),
                    "line": line_no, "span": span, "quote": ln,
                }

        elif section == "c1_mandates":
            m1 = _RE_MAND_NOVEL_PF.search(s)
            m2 = _RE_MAND_SEEN_PF.search(s)
            m3 = _RE_MAND_NOVEL_CB.search(s)
            m4 = _RE_MAND_SEEN_CB.search(s)
            m5 = _RE_MAND_NOVEL_CF.search(s)
            m6 = _RE_MAND_SEEN_CF.search(s)
            if m1:
                proto_mandates[m1.group(1)] = {
                    "kind": "pair_forbid", "tg": ROMAN_TO_IDX[m1.group(3)], "tl": LETTER_TO_IDX[m1.group(2)],
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m2:
                proto_mandates[m2.group(1)] = {
                    "kind": "pair_forbid", "tg": int(m2.group(2)), "tl": LETTER_TO_IDX[m2.group(3)],
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m3:
                proto_mandates[m3.group(1)] = {
                    "kind": "cast_bind_commitment", "tg": ROMAN_TO_IDX[m3.group(3)], "actor": m3.group(2).strip(),
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m4:
                proto_mandates[m4.group(1)] = {
                    "kind": "cast_bind_commitment", "tg": int(m4.group(3)), "actor": m4.group(2).strip(),
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m5:
                proto_mandates[m5.group(1)] = {
                    "kind": "cast_forbid_commitment", "tg": ROMAN_TO_IDX[m5.group(3)], "actor": m5.group(2).strip(),
                    "line": line_no, "span": span, "quote": ln,
                }
            elif m6:
                proto_mandates[m6.group(1)] = {
                    "kind": "cast_forbid_commitment", "tg": int(m6.group(3)), "actor": m6.group(2).strip(),
                    "line": line_no, "span": span, "quote": ln,
                }

        elif section == "c2_registry":
            ms = _RE_WIT_SWORN.search(s)
            mp = _RE_WIT_PERJ.search(s)
            mw = _RE_WIT_WARDS.search(s)
            if ms:
                sworn_witnesses.add(ms.group(1).strip())
                witness_reg_spans.append((span, ln))
            elif mp:
                perj_witnesses.add(mp.group(1).strip())
                witness_reg_spans.append((span, ln))
            elif mw:
                provisional_wardens.add(mw.group(1).strip())
                provisional_wardens.add(mw.group(2).strip())
                witness_reg_spans.append((span, ln))

        elif section == "c2_depositions":
            md = _RE_DEPOSITION.match(s)
            if md:
                wit, body = md.group(1).strip(), md.group(2).strip()
                r = _parse_single_rule_body(body)
                if r is not None:
                    raw_depositions.append((wit, r, line_no, span, ln))

        elif section == "c3_decrees":
            md = _RE_DECREE.match(s)
            if md:
                d_id = int(md.group(1))
                r = _parse_single_rule_body(md.group(2).strip())
                if r is not None:
                    decree_ledger[d_id] = (r, line_no, span, ln)

        elif section == "c3_amendments":
            mr = _RE_REPEAL.search(s)
            ms = _RE_SUPERSEDE.search(s)
            if mr:
                repealed_ids[int(mr.group(1))] = (span, ln)
            elif ms:
                d_id = int(ms.group(1))
                r_new = _parse_single_rule_body(ms.group(2).strip())
                if r_new is not None:
                    superseded_map[d_id] = (r_new, line_no, span, ln)

        elif section == "goal":
            m_gp1 = re.search(r"possession of '([^']+)' rests with ([^.]+)\.", s)
            m_gp2 = re.search(r"Prop '([^']+)' must end in custody of ([^.]+)\.", s)
            if m_gp1 or m_gp2:
                mg = m_gp1 or m_gp2
                pr, h = mg.group(1).strip(), mg.group(2).strip()
                goal_props[pr] = h
                goal_evidence.append({"clause": f"prop:{pr}={h}", "evidence_line": line_no, "evidence_span": span, "evidence_quote": ln, "evidence_confidence": 0.96})
                continue
            m_gk1 = re.search(r"Before the epilogue,\s*(.+?)\s+holds awareness of '([^']+)'", s)
            m_gk2 = re.search(r"^-\s*(.+?)\s+must know secret '([^']+)'", s)
            if m_gk1 or m_gk2:
                mg = m_gk1 or m_gk2
                a, sec = mg.group(1).strip(), mg.group(2).strip()
                goal_know.setdefault(a, []).append(sec)
                secrets_set.add(sec)
                goal_evidence.append({"clause": f"know:{a}:{sec}", "evidence_line": line_no, "evidence_span": span, "evidence_quote": ln, "evidence_confidence": 0.96})
                continue
            m_gl1 = re.search(r"At final curtain,\s*(.+?)\s+stands stationed inside '([^']+)'", s)
            m_gl2 = re.search(r"^-\s*(.+?)\s+must finish at stage wing '([^']+)'", s)
            if m_gl1 or m_gl2:
                mg = m_gl1 or m_gl2
                a, loc = mg.group(1).strip(), mg.group(2).strip()
                goal_locs[a] = loc
                locs_set.add(loc)
                goal_evidence.append({"clause": f"loc:{a}={loc}", "evidence_line": line_no, "evidence_span": span, "evidence_quote": ln, "evidence_confidence": 0.96})
                continue
            m_gf1 = re.search(r"Signal <([^>]+)> remains silent", s)
            m_gf2 = re.search(r"Cue/spool \[([^\]]+)\] must NOT be active", s)
            if m_gf1 or m_gf2:
                sp = (m_gf1 or m_gf2).group(1).strip()
                goal_forb_sp.append(sp); spools_set.add(sp)
                goal_evidence.append({"clause": f"forb_spool:{sp}", "evidence_line": line_no, "evidence_span": span, "evidence_quote": ln, "evidence_confidence": 0.96})
                continue
            m_gr1 = re.search(r"Signal <([^>]+)> stands active", s)
            m_gr2 = re.search(r"Cue/spool \[([^\]]+)\] must be active", s)
            if m_gr1 or m_gr2:
                sp = (m_gr1 or m_gr2).group(1).strip()
                goal_req_sp.append(sp); spools_set.add(sp)
                goal_evidence.append({"clause": f"req_spool:{sp}", "evidence_line": line_no, "evidence_span": span, "evidence_quote": ln, "evidence_confidence": 0.96})

    # --- Pass 3: Compositional Discourse Derivation ---
    final_rules: list[dict[str, Any]] = list(direct_rules)

    # C1: 2-Hop Protocol Chaining (if enabled!)
    if enable_chaining:
        for cw, trig in proto_triggers.items():
            if cw not in proto_mandates:
                continue  # Unenforced decoy trigger -> ignored!
            mand = proto_mandates[cw]
            if trig["type"] == "opt" and mand["kind"] == "pair_forbid":
                final_rules.append({
                    "kind": "pair_forbid", "domain": "order",
                    "source_encounter": trig["sg"], "source_option": trig["sl"],
                    "target_encounter": mand["tg"], "target_option": mand["tl"],
                    "evidence_line": trig["line"],
                    "evidence_span": trig["span"],
                    "evidence_quote": trig["quote"],
                    "evidence_spans": [trig["span"], mand["span"]],
                    "evidence_quotes": [trig["quote"], mand["quote"]],
                    "evidence_confidence": 0.95,
                    "derivation_kind": "c1_2hop_chain",
                })
            elif trig["type"] == "tag" and mand["kind"] == "cast_bind_commitment":
                final_rules.append({
                    "kind": "cast_bind_commitment", "domain": "cast",
                    "source_encounter": trig["sg"], "target_encounter": mand["tg"],
                    "trigger_spool_tag": trig["tag"], "required_actor": mand["actor"],
                    "evidence_line": trig["line"],
                    "evidence_span": trig["span"],
                    "evidence_quote": trig["quote"],
                    "evidence_spans": [trig["span"], mand["span"]],
                    "evidence_quotes": [trig["quote"], mand["quote"]],
                    "evidence_confidence": 0.95,
                    "derivation_kind": "c1_2hop_chain",
                })
            elif trig["type"] == "tag" and mand["kind"] == "cast_forbid_commitment":
                final_rules.append({
                    "kind": "cast_forbid_commitment", "domain": "cast",
                    "source_encounter": trig["sg"], "target_encounter": mand["tg"],
                    "trigger_spool_tag": trig["tag"], "forbidden_actor": mand["actor"],
                    "evidence_line": trig["line"],
                    "evidence_span": trig["span"],
                    "evidence_quote": trig["quote"],
                    "evidence_spans": [trig["span"], mand["span"]],
                    "evidence_quotes": [trig["quote"], mand["quote"]],
                    "evidence_confidence": 0.95,
                    "derivation_kind": "c1_2hop_chain",
                })

    # C2: Witness Provenance & Corroboration Graph
    if raw_depositions:
        if enable_epistemic:
            grouped: dict[tuple[Any, ...], list[tuple[str, dict[str, Any], int, list[int], str]]] = {}
            for item in raw_depositions:
                grouped.setdefault(_rule_canonical_key(item[1]), []).append(item)
            for key, deps in grouped.items():
                sworn_hits = [d for d in deps if d[0] in sworn_witnesses]
                if sworn_hits:
                    wit, r_obj, lno, sp, q = sworn_hits[0]
                    r_out = dict(r_obj)
                    reg_sp = [x[0] for x in witness_reg_spans[:1]]
                    reg_q = [x[1] for x in witness_reg_spans[:1]]
                    r_out.update({
                        "evidence_line": lno, "evidence_span": sp, "evidence_quote": q,
                        "evidence_spans": reg_sp + [sp], "evidence_quotes": reg_q + [q],
                        "evidence_confidence": 0.96, "derivation_kind": "c2_sworn_testimony",
                    })
                    final_rules.append(r_out)
                    continue
                ward_hits = [d for d in deps if d[0] in provisional_wardens]
                distinct_wards = {d[0] for d in ward_hits}
                if len(distinct_wards) >= 2:
                    # Corroborated by BOTH provisional wardens!
                    chosen = []
                    seen_w = set()
                    for d in ward_hits:
                        if d[0] not in seen_w:
                            seen_w.add(d[0]); chosen.append(d)
                    r_out = dict(chosen[0][1])
                    r_out.update({
                        "evidence_line": chosen[0][2], "evidence_span": chosen[0][3], "evidence_quote": chosen[0][4],
                        "evidence_spans": [d[3] for d in chosen],
                        "evidence_quotes": [d[4] for d in chosen],
                        "evidence_confidence": 0.94, "derivation_kind": "c2_corroborated_wardens",
                    })
                    final_rules.append(r_out)
                # Else: perjured or uncorroborated single warden -> rejected!
        else:
            # Stateless / non-epistemic ablation: naively admits EVERY deposition (tagging sole depositions with lower confidence)
            counts_by_key: dict[tuple[Any, ...], int] = {}
            for _, r_obj, _, _, _ in raw_depositions:
                k = _rule_canonical_key(r_obj)
                counts_by_key[k] = counts_by_key.get(k, 0) + 1
            seen_k: set[tuple[Any, ...]] = set()
            for wit, r_obj, lno, sp, q in raw_depositions:
                k = _rule_canonical_key(r_obj)
                if k in seen_k:
                    continue
                seen_k.add(k)
                r_out = dict(r_obj)
                # Note: NO lexical `[Rumor]` markers exist in C2, so naive parser cannot tell sworn from perjured!
                r_out.update({
                    "evidence_line": lno, "evidence_span": sp, "evidence_quote": q,
                    "evidence_spans": [sp], "evidence_quotes": [q],
                    "evidence_confidence": 0.92 if counts_by_key[k] >= 2 else 0.78,
                    "derivation_kind": "c2_unfiltered_deposition",
                })
                final_rules.append(r_out)

    # C3: Temporal Non-Monotonic Decree Revision
    if decree_ledger or superseded_map:
        if enable_temporal:
            for d_id in sorted(decree_ledger.keys()):
                if d_id in repealed_ids:
                    continue  # Revoked in full!
                if d_id in superseded_map:
                    r_new, lno, sp_new, q_new = superseded_map[d_id]
                    _, _, sp_old, q_old = decree_ledger[d_id]
                    r_out = dict(r_new)
                    r_out.update({
                        "evidence_line": lno, "evidence_span": sp_new, "evidence_quote": q_new,
                        "evidence_spans": [sp_old, sp_new], "evidence_quotes": [q_old, q_new],
                        "evidence_confidence": 0.96, "derivation_kind": "c3_superseded_decree",
                    })
                    final_rules.append(r_out)
                else:
                    r_old, lno, sp_old, q_old = decree_ledger[d_id]
                    r_out = dict(r_old)
                    r_out.update({
                        "evidence_line": lno, "evidence_span": sp_old, "evidence_quote": q_old,
                        "evidence_spans": [sp_old], "evidence_quotes": [q_old],
                        "evidence_confidence": 0.96, "derivation_kind": "c3_standing_decree",
                    })
                    final_rules.append(r_out)
        else:
            # Stateless / non-temporal ablation: keeps ALL Act I decrees (ignoring repeals!) + appends superseding edicts!
            for d_id, (r_old, lno, sp_old, q_old) in sorted(decree_ledger.items()):
                r_out = dict(r_old)
                r_out.update({
                    "evidence_line": lno, "evidence_span": sp_old, "evidence_quote": q_old,
                    "evidence_spans": [sp_old], "evidence_quotes": [q_old],
                    "evidence_confidence": 0.85, "derivation_kind": "c3_unrevised_decree",
                })
                final_rules.append(r_out)
            for d_id, (r_new, lno, sp_new, q_new) in sorted(superseded_map.items()):
                r_out = dict(r_new)
                r_out.update({
                    "evidence_line": lno, "evidence_span": sp_new, "evidence_quote": q_new,
                    "evidence_spans": [sp_new], "evidence_quotes": [q_new],
                    "evidence_confidence": 0.85, "derivation_kind": "c3_unrevised_amendment",
                })
                final_rules.append(r_out)

    # Deduplicate rules by canonical key while preserving order & assigning rule_id
    dedup_rules: list[dict[str, Any]] = []
    seen_rkeys: set[tuple[Any, ...]] = set()
    for r in final_rules:
        rk = _rule_canonical_key(r)
        if rk in seen_rkeys:
            continue
        seen_rkeys.add(rk)
        r["rule_id"] = f"CR{len(dedup_rules)}"
        dedup_rules.append(r)

    # Assemble encounters
    encounters: list[dict[str, Any]] = []
    parse_complete = (G > 0 and T > 0 and K > 0 and len(encounters_map) == G)
    for g_i in range(G):
        enc = encounters_map.get(g_i)
        if enc is None or len(enc["options"]) != K:
            parse_complete = False
            warnings.append(f"Encounter E{g_i} incomplete")
            continue
        enc["options"].sort(key=lambda o: int(o["option_index"]))
        encounters.append(enc)

    extract_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "schema_version": "blc19.extracted_csp.v1",
        "extractor_name": extractor_name,
        "is_oracle_upper_bound": False,
        "world_id": world_id,
        "params": {"G": G, "T": T, "K": K, "W": 0},
        "actors": sorted(actors_set),
        "locations": sorted(locs_set),
        "props": sorted(props_set),
        "secrets": sorted(secrets_set),
        "spools": sorted(spools_set),
        "stage_corridors": corridors,
        "initial_state": {
            "prop_holders": prop_holders,
            "actor_locations": actor_locations,
            "actor_knowledge": actor_knowledge,
            "initial_spools": initial_spools,
        },
        "encounters": encounters,
        "cross_scene_constraints": dedup_rules,
        "terminal_goal": {
            "required_prop_holders": goal_props,
            "required_actor_knowledge": {a: sorted(set(v)) for a, v in goal_know.items()},
            "required_actor_locations": goal_locs,
            "required_spools": sorted(set(goal_req_sp)),
            "forbidden_spools": sorted(set(goal_forb_sp)),
        },
        "goal_evidence": goal_evidence,
        "parse_complete": bool(parse_complete),
        "parse_warnings": warnings,
        "extraction_ms": round(extract_ms, 5),
    }


def extract_stateless_lexical(rendered_text: str) -> dict[str, Any]:
    """Single-sentence lexical parser (reads `L_seen`/`L_unseen` syntax, ZERO compositional reasoning!)."""
    return _extract_compositional_core(
        rendered_text,
        extractor_name="stateless_lexical",
        enable_chaining=False,
        enable_epistemic=False,
        enable_temporal=False,
    )


def extract_comp_no_chaining(rendered_text: str) -> dict[str, Any]:
    """Ablation: compositional discourse extractor WITHOUT 2-hop protocol chaining (`C1` ablated)."""
    return _extract_compositional_core(
        rendered_text,
        extractor_name="comp_no_chaining",
        enable_chaining=False,
        enable_epistemic=True,
        enable_temporal=True,
    )


def extract_comp_no_epistemic(rendered_text: str) -> dict[str, Any]:
    """Ablation: compositional discourse extractor WITHOUT witness corroboration/perjury (`C2` ablated)."""
    return _extract_compositional_core(
        rendered_text,
        extractor_name="comp_no_epistemic",
        enable_chaining=True,
        enable_epistemic=False,
        enable_temporal=True,
    )


def extract_comp_no_temporal(rendered_text: str) -> dict[str, Any]:
    """Ablation: compositional discourse extractor WITHOUT decree repeal/supersession (`C3` ablated)."""
    return _extract_compositional_core(
        rendered_text,
        extractor_name="comp_no_temporal",
        enable_chaining=True,
        enable_epistemic=True,
        enable_temporal=False,
    )


def extract_comp_full(rendered_text: str) -> dict[str, Any]:
    """Full Compositional Discourse Reference Extractor (2-hop chaining + epistemic provenance + temporal revision)."""
    return _extract_compositional_core(
        rendered_text,
        extractor_name="comp_full",
        enable_chaining=True,
        enable_epistemic=True,
        enable_temporal=True,
    )


def score_compositional_extraction(
    extracted_csp: dict[str, Any],
    canonical_world: dict[str, Any],
    rendered_text: str | None = None,
) -> dict[str, Any]:
    """Stage 3 atomic P/R/F1 + multi-span verbatim evidence-chain auditor."""
    base = score_extraction_against_canonical(extracted_csp, canonical_world, rendered_text=rendered_text)

    # Additionally audit EVERY multi-span provenance chain (`evidence_spans`, `evidence_quotes`)!
    chains_checked = chains_valid = total_spans = multi_span_rules = 0
    if rendered_text is not None and not extracted_csp.get("is_oracle_upper_bound", False):
        for r in extracted_csp.get("cross_scene_constraints", []):
            spans = r.get("evidence_spans")
            quotes = r.get("evidence_quotes")
            if spans and quotes and len(spans) == len(quotes):
                chains_checked += 1
                total_spans += len(spans)
                if len(spans) >= 2:
                    multi_span_rules += 1
                ok = all(rendered_text[s0:s1] == q for (s0, s1), q in zip(spans, quotes))
                if ok:
                    chains_valid += 1

    base["multi_span_chains_checked"] = chains_checked
    base["multi_span_chains_valid"] = chains_valid
    base["multi_span_chain_validity_rate"] = round(chains_valid / chains_checked, 5) if chains_checked > 0 else 1.0
    base["multi_span_rules_count"] = multi_span_rules
    base["mean_spans_per_rule"] = round(total_spans / chains_checked, 3) if chains_checked > 0 else 0.0
    return base
