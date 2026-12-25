#!/usr/bin/env python3
"""BLC-17 Stagecraft Multi-Style Theatrical Narrative Renderer (Zero Answer Leakage).

Renders ANY exact Stagecraft CSP world into four stylistically distinct theatrical forms:
  1. `elizabethan` — Elizabethan verse-drama playbill & stage directions
  2. `noir`        — 1940s drawing-room noir mystery case script
  3. `promptbook`  — Minimalist stage-manager technical cue sheet
  4. `comedy`      — Restoration comedy-of-manners prompt

ZERO-LEAKAGE GUARANTEE:
  Takes ONLY the public world dict (`world`). Never receives or mentions solution indices,
  `UNIQUE`/`MULTIPLE`/`UNSAT` status, planted trajectories, or internal oracle labels.
"""
from __future__ import annotations

import re
from typing import Any


STYLES = ("elizabethan", "noir", "promptbook", "comedy")
OPTION_LETTERS = ("A", "B", "C", "D", "E")

FORBIDDEN_LEAK_PATTERNS = [
    re.compile(r"\bUNSAT\b", re.IGNORECASE),
    re.compile(r"\bUNIQUE\b", re.IGNORECASE),
    re.compile(r"\bMULTIPLE\b", re.IGNORECASE),
    re.compile(r"\bplanted\b", re.IGNORECASE),
    re.compile(r"\bx_star\b", re.IGNORECASE),
    re.compile(r"\bground_truth\b", re.IGNORECASE),
    re.compile(r"\boracle_solution\b", re.IGNORECASE),
]


def _opt_letter(idx: int) -> str:
    return OPTION_LETTERS[idx]


def _render_option_line(op: dict[str, Any], style: str) -> str:
    ltr = _opt_letter(int(op["option_index"]))
    la, sa, loc = op["lead_actor"], op["support_actor"], op["location"]
    prop, handoff = op["prop_used"], op["prop_handoff_to"]
    sreq, srev, sto = op["secret_required"], op["secret_revealed"], op["secret_revealed_to"]
    is_disc = bool(op.get("is_discovery", False))
    rsp, fsp, esp, tag = op["requires_spool"], op["forbids_spool"], op["emits_spool"], op["spool_tag"]

    if style == "elizabethan":
        parts = [f"  Choice {ltr}: {la} parleys with {sa} upon the {loc} (motif: {tag})."]
        if prop is not None:
            if handoff is not None and handoff != la:
                parts.append(f"They bear the {prop} and pass it into {handoff}'s keeping.")
            elif handoff is not None:
                parts.append(f"They display the {prop} and secure it with {handoff}.")
            else:
                parts.append(f"They brandish the {prop} without relinquishing it.")
        if sreq is not None:
            parts.append(f"{la} must already hold counsel of '{sreq}'.")
        if srev is not None and sto is not None:
            if is_disc:
                parts.append(f"By chance omen, {sto} uncovers '{srev}'.")
            else:
                parts.append(f"{la} whispers '{srev}' unto {sto}.")
        if rsp is not None:
            parts.append(f"Requires the prior cue [{rsp}].")
        if fsp is not None:
            parts.append(f"Barred if [{fsp}] hath sounded.")
        if esp is not None:
            parts.append(f"Sounds the new act cue [{esp}].")
        return " ".join(parts)

    if style == "noir":
        parts = [f"  [{ltr}] {la} corners {sa} in the {loc} (beat: {tag})."]
        if prop is not None:
            if handoff is not None:
                parts.append(f"Evidence {prop} is used and slipped to {handoff}.")
            else:
                parts.append(f"Evidence {prop} is flashed on scene.")
        if sreq is not None:
            parts.append(f"Only plays if {la} already knows '{sreq}'.")
        if srev is not None and sto is not None:
            if is_disc:
                parts.append(f"{sto} stumbles onto the lead '{srev}'.")
            else:
                parts.append(f"{la} tips off {sto} about '{srev}'.")
        if rsp is not None:
            parts.append(f"Needs prior beat [{rsp}].")
        if fsp is not None:
            parts.append(f"Killed if [{fsp}] already dropped.")
        if esp is not None:
            parts.append(f"Triggers beat [{esp}].")
        return " ".join(parts)

    if style == "comedy":
        parts = [f"  Option {ltr}: {la} meets {sa} with theatrical flourish in the {loc} (cue-tag: {tag})."]
        if prop is not None:
            if handoff is not None:
                parts.append(f"The {prop} changes hands gracefully to {handoff}.")
            else:
                parts.append(f"The {prop} makes a witty appearance.")
        if sreq is not None:
            parts.append(f"{la} relies upon knowing '{sreq}'.")
        if srev is not None and sto is not None:
            if is_disc:
                parts.append(f"A comic slip lets {sto} discover '{srev}'.")
            else:
                parts.append(f"{la} confides '{srev}' to {sto} behind a screen.")
        if rsp is not None:
            parts.append(f"Awaits cue [{rsp}].")
        if fsp is not None:
            parts.append(f"Spoiled should [{fsp}] have occurred.")
        if esp is not None:
            parts.append(f"Sets the lively cue [{esp}].")
        return " ".join(parts)

    # Default: `promptbook` (compact, technical stage-manager cue sheet)
    chunks = [f"  ({ltr}) lead={la}; support={sa}; stage={loc}; tag={tag}"]
    if prop is not None:
        chunks.append(f"prop={prop}->holder:{handoff if handoff is not None else 'unchanged'}")
    if sreq is not None:
        chunks.append(f"req_know({la}):{sreq}")
    if srev is not None and sto is not None:
        chunks.append(f"{'discover' if is_disc else 'reveal'}({sto}):{srev}")
    if rsp is not None:
        chunks.append(f"req_spool:{rsp}")
    if fsp is not None:
        chunks.append(f"forbid_spool:{fsp}")
    if esp is not None:
        chunks.append(f"emit_spool:{esp}")
    return "; ".join(chunks)


def _render_cross_rule(rule: dict[str, Any], style: str) -> str:
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    dom = rule["domain"]
    if rule["kind"] == "pair_forbid":
        sl = _opt_letter(int(rule["source_option"]))
        tl = _opt_letter(int(rule["target_option"]))
        if style == "elizabethan":
            return f"  - [{dom}] Should Scene E{sg} enact Choice {sl}, Scene E{tg} may by no means enact Choice {tl}."
        if style == "noir":
            return f"  - [{dom}] If Beat E{sg} goes [{sl}], Beat E{tg} cannot run [{tl}]."
        if style == "comedy":
            return f"  - [{dom}] Staging E{sg} as Option {sl} utterly forbids E{tg} from playing Option {tl}."
        return f"  - [{dom}] FORBID (E{sg}={sl} AND E{tg}={tl})"
    if rule["kind"] == "cast_bind_commitment":
        trig, req = rule["trigger_spool_tag"], rule["required_actor"]
        if style == "elizabethan":
            return f"  - [cast] A vow sworn under motif '{trig}' in E{sg} binds {req} to appear in E{tg}."
        if style == "noir":
            return f"  - [cast] Picking beat '{trig}' in E{sg} locks {req} onto the call-sheet for E{tg}."
        if style == "comedy":
            return f"  - [cast] Should E{sg} play cue-tag '{trig}', etiquette obliges {req} to grace E{tg}."
        return f"  - [cast] IF E{sg}.tag == '{trig}' THEN {req} MUST_APPEAR_IN E{tg}"
    trig, forb = rule["trigger_spool_tag"], rule["forbidden_actor"]
    return f"  - [cast] IF E{sg}.tag == '{trig}' THEN {forb} FORBIDDEN_IN E{tg}"


def render_stagecraft_narrative(world: dict[str, Any], style: str = "elizabethan") -> str:
    """Render exact Stagecraft CSP into a self-contained theatrical playbill/script in `style`."""
    if style not in STYLES:
        raise ValueError(f"Unknown style {style!r}; expected one of {STYLES}")

    p = world["params"]
    init = world["initial_state"]
    headers = {
        "elizabethan": f"=== STAGECRAFT FOLIO: {world['world_id']} (Elizabethan Tragedy) ===",
        "noir": f"=== STAGECRAFT CASEBOOK: {world['world_id']} (Drawing-Room Noir) ===",
        "promptbook": f"=== STAGECRAFT PROMPTBOOK: {world['world_id']} (Stage Manager Sheet) ===",
        "comedy": f"=== STAGECRAFT PLAYBILL: {world['world_id']} (Comedy of Manners) ===",
    }
    lines = [
        headers[style],
        f"Structure: {p['G']} Encounters across {p['T']} Acts (Turns), {p['K']} Staging Options per Encounter.",
        "Standing Rules:",
        "  1. No actor may appear in two simultaneous encounters on the same Act/Turn.",
        "  2. No two simultaneous encounters on the same Act/Turn may occupy the same stage wing.",
        "  3. Between consecutive Acts, each appearing actor may stay put or traverse a connected stage corridor.",
        "  4. A stage prop may be used only if its current holder is in that encounter's cast, and never twice on the same Act.",
        "  5. An actor may act on or reveal a secret only if they already know it before that Act (unless marked a discovery).",
        "",
        "Stage Corridors: " + ", ".join(f"{u} <-> {v}" for u, v in world["stage_corridors"]),
        "Opening Positions: " + ", ".join(f"{a} @ {l}" for a, l in sorted(init["actor_locations"].items())),
        "Opening Prop Custody: " + ", ".join(f"{pr} -> {h}" for pr, h in sorted(init["prop_holders"].items())),
        "Opening Secrets Known: " + ", ".join(
            f"{a}: [{', '.join(secs)}]" for a, secs in sorted(init["actor_knowledge"].items()) if secs
        ),
        "Opening Active Cues (Spools): " + ", ".join(init["initial_spools"]),
        "",
        "Encounters:",
    ]
    for g_idx, enc in enumerate(world["encounters"]):
        lines.append(f"Encounter E{g_idx} (Act {int(enc['turn']) + 1} / Turn {enc['turn']}):")
        for op in enc["options"]:
            lines.append(_render_option_line(op, style))

    lines.append("")
    lines.append("Cross-Scene Continuity Constraints:")
    for rule in world["cross_scene_constraints"]:
        lines.append(_render_cross_rule(rule, style))

    goal = world["terminal_goal"]
    lines.append("")
    lines.append("Curtain Finale Requirements (must hold after final Act):")
    for pr, h in sorted(goal.get("required_prop_holders", {}).items()):
        lines.append(f"  - Prop '{pr}' must end in custody of {h}.")
    for a, secs in sorted(goal.get("required_actor_knowledge", {}).items()):
        for sec in secs:
            lines.append(f"  - {a} must know secret '{sec}'.")
    for a, loc in sorted(goal.get("required_actor_locations", {}).items()):
        lines.append(f"  - {a} must finish at stage wing '{loc}'.")
    for sp in goal.get("required_spools", []):
        lines.append(f"  - Cue/spool [{sp}] must be active.")
    for sp in goal.get("forbidden_spools", []):
        lines.append(f"  - Cue/spool [{sp}] must NOT be active.")

    return "\n".join(lines) + "\n"


def audit_narrative_zero_leakage(rendered_text: str) -> list[str]:
    """Return any forbidden answer/regime leak pattern matches (must be empty!)."""
    hits: list[str] = []
    for pat in FORBIDDEN_LEAK_PATTERNS:
        if pat.search(rendered_text):
            hits.append(pat.pattern)
    return hits
