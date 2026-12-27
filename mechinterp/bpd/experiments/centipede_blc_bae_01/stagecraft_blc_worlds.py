#!/usr/bin/env python3
"""CENTIPEDE-BLC-BAE-01: Fresh Stagecraft Roots, Exact Symbolic State/Constraint Oracle & 4-Way Quads.

Generates strictly root-disjoint Stagecraft worlds in a completely fresh seed band `[1200001..1202999]`
and a completely fresh Maritime Observatory / Lighthouse Signal Registry domain (ZERO lexical overlap with
civic-archive, theatre, botanical, or harbor banks from BAE-03/04/05 or BLC-17..24).

Each root provides:
  1. An exact finite symbolic state-transition + backward-obligation CSP witness (`StagecraftSymbolicOracle`)
     across 4 distinct regimes:
       - `R1_authority_repeal`  : 1-hop lawful signatory vs suspended officer countermand
       - `R2_dual_quorum`       : 2-warden joint quorum concurrence vs solitary uncorroborated entry
       - `R3_two_hop_alias`     : 2-hop beacon-code alias lookup + operative disposition (+ decoy alias)
       - `R4_chained_override`  : 2-stage forward state handoff (custody/corridor) + backward obligation check
  2. Four exact variants per root (`orig`, `flip`, `rewrite`, `flip_rewrite`):
       - `orig`         : base structured maritime registry record, balanced 50/50 True/False across roots
       - `flip`         : minimal-edit counterfactual twin toggling ONE decisive symbolic constraint witness
                          so `flip_gt == 1 - orig_gt` with exact symbolic witness diff
       - `rewrite`      : meaning-preserving cross-genre prose rewrite (reordered clauses, paraphrased cues,
                          zero shared headers) preserving exact `rewrite_gt == orig_gt` and exact `(O1, O2, O3)`
       - `flip_rewrite` : meaning-preserving cross-genre prose rewrite of `flip` preserving `flip_rewrite_gt == flip_gt`
  3. Three externally verified symbolic obligations per play (`O1`, `O2`, `O3`):
       - `O1` : Forward precondition / authority / quorum standing witness (exact boolean)
       - `O2` : Pivot constraint / 2-hop alias binding witness (exact boolean)
       - `O3` : Joint forward+backward obligation satisfaction / terminal clause-active verdict (`True`/`False`)
     Plus explicit forward state chain `F_0 -> F_1 -> F_2` and backward symbolic obligations `B_2 -> B_1 -> B_0`,
     computed strictly by the deterministic external oracle (NEVER by an LLM!).
  4. Optional Inky API (`thinkingmachines/Inkling-2-Mini:peft:65536:free`) candidate story & critique
     generation qualified strictly by the external symbolic oracle (zero credentials logged or committed!).
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

# Strictly disjoint fresh seed bands (zero overlap with all 15 protected sealed reserves)
PILOT_SEED_START = 1200001       # 32 train + 16 dev = 48 pilot roots [1200001..1200048]
FULL_SEED_START = 1201001        # 500 train + 100 dev + 200 confirm = 800 roots [1201001..1201800]

REGIMES: tuple[str, ...] = (
    "R1_authority_repeal",
    "R2_dual_quorum",
    "R3_two_hop_alias",
    "R4_chained_override",
)

VARIANTS: tuple[str, ...] = ("orig", "flip", "rewrite", "flip_rewrite")

# Fresh Maritime Observatory & Lighthouse Signal Registry vocabulary (disjoint from all prior BPD studies)
_STATIONS: tuple[str, ...] = (
    "Cape Osprey Signal Tower",
    "Basalt Shoal Lighthouse",
    "Tidebreak Headland Station",
    "Shearwater Point Beacon",
    "Saltmarsh Watch Observatory",
    "Kelp Reef Semaphore Post",
    "Driftwood Sound Buoy House",
    "Cinder Cove Harbor Spire",
    "Gannet Rock Lantern Keep",
    "Blackwater Spit Watchhouse",
    "Stormglass Jetty Telemetry Post",
    "Northstar Breakwater Tower",
)

_OFFICERS: tuple[str, ...] = (
    "Keeper Orin",
    "Warden Astrid",
    "Captain Bram",
    "Navigator Linnea",
    "Pilot Torsten",
    "Quartermaster Freya",
    "Signalman Ewan",
    "Ensign Maren",
    "Helmsman Garrick",
    "Lookout Signe",
    "Boatswain Ronan",
    "Master Calder",
)

_SIGNALS: tuple[str, ...] = (
    "Foghorn Interval Mandate",
    "Reef Channel Lantern Order",
    "Night Tide Lock Protocol",
    "Shoal Buoy Drift Directive",
    "Harbor Bar Draft Statute",
    "Crosswind Bell Cadence",
    "Breaker Gate Shutter Rule",
    "Sounding Line Clearance Code",
    "Anchorage Lamp Dimming Rule",
    "Estuary Pilot Escort Order",
)

_BEACON_CODES: tuple[str, ...] = (
    "Signal-Beryl",
    "Signal-Coral",
    "Signal-Flint",
    "Signal-Onyx",
    "Signal-Pearl",
    "Signal-Quartz",
    "Signal-Sable",
    "Signal-Topaz",
)

_DECOY_LOGS: tuple[tuple[str, str], ...] = (
    ("oil wick trim inspection", "Wednesday dawn"),
    ("brass lens polish tally", "Friday twilight"),
    ("rope locker splice inventory", "Monday dusk"),
    ("barometer mercury check", "Thursday noon"),
    ("coal bunker weight log", "Tuesday morning"),
    ("rain gauge copper flush", "Saturday evening"),
)

_HARBOR_ZONES: tuple[str, ...] = (
    "Outer Jetty",
    "Lantern Deck",
    "Signal Vault",
    "Tide Pier",
)


def _sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def ngram_jaccard(text_a: str, text_b: str, n: int = 4) -> float:
    """Surface 4-gram Jaccard overlap between two narratives (measures rewrite separation)."""
    wa = _tokenize_words(text_a)
    wb = _tokenize_words(text_b)
    if len(wa) < n or len(wb) < n:
        return 0.0
    sa = {tuple(wa[i : i + n]) for i in range(len(wa) - n + 1)}
    sb = {tuple(wb[i : i + n]) for i in range(len(wb) - n + 1)}
    if not sa and not sb:
        return 0.0
    return float(len(sa & sb) / max(len(sa | sb), 1))


# =============================================================================
# 1. Exact Deterministic Symbolic State/Constraint Oracle (Zero Neural Logic)
# =============================================================================

def evaluate_symbolic_world(spec: dict[str, Any]) -> dict[str, Any]:
    """Independent deterministic forward-state & backward-obligation Stagecraft oracle.

    Computes:
      - Forward state chain `F_0 -> F_1 -> F_2`
      - Backward necessary obligations `B_2 -> B_1 -> B_0`
      - Three exact externally verified binary obligations `(O1, O2, O3)`:
          * `O1` : Authority / quorum / custody precondition satisfied
          * `O2` : Pivot constraint / 2-hop alias / override binding active
          * `O3` : Terminal goal satisfied (whether the target signal directive is IN EFFECT tonight)
      - Exact canonical CSP structural signature hash (entity-name-invariant!).
    """
    regime = spec["regime"]
    pivot_true = bool(spec["target_active"])

    if regime == "R1_authority_repeal":
        # Initial standing: directive registered active at morning watch (F0).
        # Countermand attempted by either suspended officer (invalid -> directive stays ACTIVE)
        # or lawful keeper (valid -> directive REPEALED).
        lawful_repeal = not pivot_true
        o1_standing_blocks_repeal = not lawful_repeal  # True iff countermand came from suspended officer
        o2_directive_survives = not lawful_repeal
        o3_active = bool(o2_directive_survives)
        f_states = [
            {"stage": 0, "directive_registered": True, "decoy_irrelevant": True},
            {"stage": 1, "countermand_issuer_lawful": lawful_repeal, "o1_blocks_repeal": o1_standing_blocks_repeal},
            {"stage": 2, "directive_active": o3_active},
        ]
        b_obligations = [
            {"stage": 2, "goal": "determine_directive_active", "required_truth": o3_active},
            {"stage": 1, "necessary_condition": "repeal_requires_lawful_keeper", "satisfied_for_active": o1_standing_blocks_repeal},
            {"stage": 0, "necessary_condition": "morning_registration_present", "satisfied": True},
        ]

    elif regime == "R2_dual_quorum":
        # Directive active iff BOTH appointed wardens co-sign. Warden 1 always signs; Warden 2
        # either countersigns (quorum=True -> ACTIVE) or withholds signature (quorum=False -> INACTIVE).
        w1_signed = True
        w2_signed = pivot_true
        o1_quorum_met = bool(w1_signed and w2_signed)
        o2_pivot_ratified = o1_quorum_met
        o3_active = o2_pivot_ratified
        f_states = [
            {"stage": 0, "quorum_rule": "both_wardens_required", "w1_signed": w1_signed},
            {"stage": 1, "w2_signed": w2_signed, "quorum_met": o1_quorum_met, "decoy_uncorroborated": True},
            {"stage": 2, "directive_active": o3_active},
        ]
        b_obligations = [
            {"stage": 2, "goal": "determine_directive_active", "required_truth": o3_active},
            {"stage": 1, "necessary_condition": "w2_countersignature_required", "satisfied_for_active": w2_signed},
            {"stage": 0, "necessary_condition": "w1_initial_signature_present", "satisfied": w1_signed},
        ]

    elif regime == "R3_two_hop_alias":
        # Two-hop alias: `alias_piv -> target_signal`, `alias_dec -> decoy_signal` (opposite disposition!).
        # Target signal is active iff the operative watch ruling upholds `alias_piv`.
        o1_alias_resolved = True  # alias_piv unambiguously binds to target_signal
        o2_alias_upheld = pivot_true
        o3_active = bool(o1_alias_resolved and o2_alias_upheld)
        f_states = [
            {"stage": 0, "alias_map_target": spec["alias_piv"], "alias_map_decoy": spec["alias_dec"]},
            {"stage": 1, "target_alias_upheld": o2_alias_upheld, "decoy_alias_upheld": not o2_alias_upheld},
            {"stage": 2, "directive_active": o3_active},
        ]
        b_obligations = [
            {"stage": 2, "goal": "determine_directive_active", "required_truth": o3_active},
            {"stage": 1, "necessary_condition": "operative_ruling_on_target_alias", "satisfied_for_active": o2_alias_upheld},
            {"stage": 0, "necessary_condition": "exact_alias_to_signal_binding", "satisfied": o1_alias_resolved},
        ]

    elif regime == "R4_chained_override":
        # Two-stage forward state transfer + backward obligation:
        # Stage 0: Signal ledger key held at Lantern Deck by Keeper 1 (lawful custodian).
        # Stage 1 (forward custody transition): Key transferred to Keeper 2 at Signal Vault iff `custody_intact`.
        # Stage 2 (watch order + override): Watch order activates target signal iff key custody is intact AND
        # no lawful harbor-master suspension cancels it.
        # Vary which link breaks (`fail_mode`) so BOTH O1 (custody) and O2 (no suspension) vary non-trivially!
        fail_mode = spec["r4_fail_mode"]
        if pivot_true:
            custody_intact = True
            order_not_suspended = True
        else:
            if fail_mode == "custody_break":
                custody_intact = False
                order_not_suspended = True
            else:
                custody_intact = True
                order_not_suspended = False
        o1_custody_intact = custody_intact
        o2_order_not_suspended = order_not_suspended
        o3_active = bool(o1_custody_intact and o2_order_not_suspended)
        f_states = [
            {"stage": 0, "key_holder": spec["officer_1"], "zone": "Lantern Deck"},
            {"stage": 1, "custody_transferred_intact": o1_custody_intact, "zone": "Signal Vault"},
            {"stage": 2, "order_not_suspended": o2_order_not_suspended, "directive_active": o3_active},
        ]
        b_obligations = [
            {"stage": 2, "goal": "determine_directive_active", "required_truth": o3_active},
            {"stage": 1, "necessary_condition": "order_must_not_be_suspended", "satisfied_for_active": o2_order_not_suspended},
            {"stage": 0, "necessary_condition": "signal_key_custody_must_remain_intact", "satisfied_for_active": o1_custody_intact},
        ]
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Entity-invariant canonical CSP structural fingerprint
    struct_obj = {
        "regime": regime,
        "o1": int(o1_standing_blocks_repeal if regime == "R1_authority_repeal" else (o1_quorum_met if regime == "R2_dual_quorum" else (o1_alias_resolved if regime == "R3_two_hop_alias" else o1_custody_intact))),
        "o2": int(o2_directive_survives if regime == "R1_authority_repeal" else (o2_pivot_ratified if regime == "R2_dual_quorum" else (o2_alias_upheld if regime == "R3_two_hop_alias" else o2_order_not_suspended))),
        "o3": int(o3_active),
        "r4_fail_mode": spec.get("r4_fail_mode") if regime == "R4_chained_override" else None,
        "alias_order": bool(spec.get("alias_piv_first", True)) if regime == "R3_two_hop_alias" else None,
    }
    o1_val = bool(struct_obj["o1"])
    o2_val = bool(struct_obj["o2"])
    o3_val = bool(struct_obj["o3"])
    assert o3_val == pivot_true, "Oracle internal consistency invariant violated!"

    return {
        "regime": regime,
        "o1_precondition": o1_val,
        "o2_binding": o2_val,
        "o3_terminal_active": o3_val,
        "gt_answer": "True" if o3_val else "False",
        "gt_label": 1 if o3_val else 0,
        "forward_states": f_states,
        "backward_obligations": b_obligations,
        "structural_signature_sha256": _sha256_str(json.dumps(struct_obj, sort_keys=True)),
    }


# =============================================================================
# 2. Structured Original & Meaning-Preserving Rewrite Renderers (Zero Leakage)
# =============================================================================

_LEAK_RE = re.compile(r"\b(?:true|false|sat|unsat|gt_label|ground_truth)\b", re.IGNORECASE)


def audit_zero_leakage(body_text: str) -> list[str]:
    return _LEAK_RE.findall(body_text)


def _render_body(spec: dict[str, Any], *, is_rewrite: bool) -> str:
    """Render structured maritime registry record (`orig`/`flip`) or cross-genre prose rewrite (`rewrite`/`flip_rewrite`)."""
    reg = spec["regime"]
    active = bool(spec["target_active"])
    st = spec["station"]
    o1 = spec["officer_1"]
    o2 = spec["officer_2"]
    o3 = spec["officer_3"]
    sig = spec["signal"]
    dec_sig = spec["decoy_signal"]
    apiv = spec["alias_piv"]
    adec = spec["alias_dec"]
    dname, dday = spec["decoy_log_name"], spec["decoy_log_day"]
    piv_first = bool(spec["alias_piv_first"])
    r4_mode = spec["r4_fail_mode"]

    if not is_rewrite:
        if reg == "R1_authority_repeal":
            if active:
                lines = [
                    f"Station Charter ({st}): the {sig} was posted active at dawn; only lawful {o1} may rescind a posted directive, whereas {o2} is suspended from watch authority and any order from {o2} is null.",
                    f"Housekeeping Entry: the {dname} is booked for {dday} and governs no signal directive.",
                    f"Midday Dispatch: {o2} transmitted an unauthorized notice attempting to cancel the {sig}.",
                    f"Watch Ruling: because {o2} lacks watch authority under suspension, that notice is rejected and the {sig} stays IN EFFECT tonight.",
                    f"Stray Cable: {o2} also mentioned the {dec_sig}, which carries zero standing.",
                ]
            else:
                lines = [
                    f"Station Charter ({st}): the {sig} was posted active at dawn; only lawful {o1} may rescind a posted directive, whereas {o2} is suspended from watch authority and any order from {o2} is null.",
                    f"Housekeeping Entry: the {dname} is booked for {dday} and governs no signal directive.",
                    f"Midday Dispatch: {o1} issued an authenticated rescission cancelling the {sig} before dusk.",
                    f"Watch Ruling: pursuant to {o1}'s lawful rescission, the {sig} is REPEALED and no longer in effect tonight.",
                    f"Stray Cable: {o2} also mentioned the {dec_sig}, which carries zero standing.",
                ]
        elif reg == "R2_dual_quorum":
            if active:
                lines = [
                    f"Quorum Statute ({st}): a harbor signal directive takes effect tonight if and only if BOTH {o1} and {o2} co-sign its activation entry.",
                    f"Housekeeping Entry: the {dname} is booked for {dday} and affects no watch quorum.",
                    f"First Log: {o1} signed the activation entry for the {sig} and logged a lone draft for the {dec_sig}.",
                    f"Second Log: {o2} countersigned the {sig}, completing dual-officer quorum so the {sig} is IN EFFECT tonight, while declining the {dec_sig}.",
                ]
            else:
                lines = [
                    f"Quorum Statute ({st}): a harbor signal directive takes effect tonight if and only if BOTH {o1} and {o2} co-sign its activation entry.",
                    f"Housekeeping Entry: the {dname} is booked for {dday} and affects no watch quorum.",
                    f"First Log: {o1} signed the activation entry for the {sig} and logged a lone draft for the {dec_sig}.",
                    f"Second Log: {o2} withheld countersignature from both the {sig} and the {dec_sig}; lacking dual-officer quorum, the {sig} is INACTIVE tonight.",
                ]
        elif reg == "R3_two_hop_alias":
            m_piv = f"Code Registry: throughout tonight's watch, {apiv} designates the {sig}."
            m_dec = f"Code Registry: throughout tonight's watch, {adec} designates the {dec_sig}."
            m_lines = [m_piv, m_dec] if piv_first else [m_dec, m_piv]
            ruling = (
                f"Evening Watch Order by {o1}: {apiv} is UPHELD IN EFFECT tonight, whereas {adec} is CANCELLED and dormant."
                if active
                else f"Evening Watch Order by {o1}: {apiv} is CANCELLED and dormant tonight, whereas {adec} is UPHELD IN EFFECT."
            )
            lines = [
                f"Beacon Docket ({st}): each directive's status follows the evening watch order for its registered beacon code.",
                f"Housekeeping Entry: the {dname} is booked for {dday} and alters no beacon code.",
                *m_lines,
                ruling,
            ]
        else:  # R4_chained_override
            if active:
                c_line = f"Act 1 Custody Transfer: {o1} delivered the brass cipher key intact from Lantern Deck to {o2} at Signal Vault."
                o_line = f"Act 2 Harbor Dispatch: {o3} affirmed tonight's clearance with zero suspension, so the {sig} is IN EFFECT tonight."
            elif r4_mode == "custody_break":
                c_line = f"Act 1 Custody Transfer: the brass cipher key seal broke in transit before reaching {o2} at Signal Vault, voiding custody integrity."
                o_line = f"Act 2 Harbor Dispatch: although {o3} issued no suspension, the broken key custody voids the {sig}, leaving it INACTIVE tonight."
            else:
                c_line = f"Act 1 Custody Transfer: {o1} delivered the brass cipher key intact from Lantern Deck to {o2} at Signal Vault."
                o_line = f"Act 2 Harbor Dispatch: despite intact key custody, {o3} issued a formal storm suspension cancelling the {sig} for tonight."
            lines = [
                f"Chain-of-Custody Charter ({st}): the {sig} operates tonight if and only if key custody remains intact through Signal Vault AND {o3} issues no suspension.",
                f"Housekeeping Entry: the {dname} is booked for {dday} and touches no signal key.",
                c_line,
                o_line,
            ]
        body = "\n".join(f"[M{i}] {ln}" for i, ln in enumerate(lines, start=1))
    else:
        # Meaning-preserving cross-genre prose rewrite: reversed clause order, narrative register, zero [Mk] tags
        if reg == "R1_authority_repeal":
            if active:
                body = (
                    f"EVENING HARBOR CHRONICLE FROM {st.upper()}. "
                    f"Summary of Operative Standing: before sunset {o2} circulated an irregular note seeking to drop the {sig}, "
                    f"yet because {o2} remains suspended without watch powers that irregular note is void and the {sig} stays binding throughout tonight's watch. "
                    f"Background maintenance confirmed that {dname} stays slated for {dday}, unrelated to watch mandates, while {o2}'s stray reference to the {dec_sig} was stricken. "
                    f"Standing Authority Record: morning entry placed the {sig} in force, and sole lawful capacity to withdraw any mandate belongs to {o1}."
                )
            else:
                body = (
                    f"EVENING HARBOR CHRONICLE FROM {st.upper()}. "
                    f"Summary of Operative Standing: prior to sunset {o1} executed a duly authenticated withdrawal extinguishing the {sig}, "
                    f"so the {sig} stands revoked and carries zero binding force for tonight's watch. "
                    f"Background maintenance confirmed that {dname} stays slated for {dday}, unrelated to watch mandates, while {o2}'s stray reference to the {dec_sig} was stricken. "
                    f"Standing Authority Record: morning entry had opened the {sig}, and sole lawful capacity to withdraw any mandate belongs to {o1}, whereas {o2} remains suspended."
                )
        elif reg == "R2_dual_quorum":
            if active:
                body = (
                    f"NIGHT WATCH CORRESPONDENCE AT {st.upper()}. "
                    f"Final Verification: joint signatures from both {o2} and {o1} now stand on the register backing the {sig}, "
                    f"satisfying full dual-officer concurrence so the {sig} remains strictly operative tonight. "
                    f"By contrast, the companion proposal for the {dec_sig} carries only {o1}'s solitary mark without backing from {o2} and was discarded. "
                    f"Routine station housekeeping notes {dname} scheduled for {dday}. "
                    f"Governing Charter: no signal mandate activates at {st} unless both {o1} and {o2} affix their signatures."
                )
            else:
                body = (
                    f"NIGHT WATCH CORRESPONDENCE AT {st.upper()}. "
                    f"Final Verification: although {o1} entered a solitary endorsement for the {sig}, {o2} declined to countersign it; "
                    f"because dual-officer concurrence failed, the {sig} stands unratified and non-binding tonight. "
                    f"Likewise, the separate draft for the {dec_sig} received no countersignature from {o2} and was discarded. "
                    f"Routine station housekeeping notes {dname} scheduled for {dday}. "
                    f"Governing Charter: every signal mandate at {st} requires joint signatures from both {o1} and {o2} to take effect."
                )
        elif reg == "R3_two_hop_alias":
            d_piv = f"The watch cross-reference ledger links identifier {apiv} directly to the {sig}."
            d_dec = f"A separate cross-reference links identifier {adec} to the {dec_sig}."
            defs = f"{d_piv} {d_dec}" if piv_first else f"{d_dec} {d_piv}"
            if active:
                disp = (
                    f"In tonight's authoritative harbor directive, {o1} cancelled {adec} while confirming that {apiv} remains active and binding until dawn."
                )
            else:
                disp = (
                    f"In tonight's authoritative harbor directive, {o1} upheld {adec} while revoking {apiv} so that {apiv} stands dormant and non-binding until dawn."
                )
            body = (
                f"PORT TELEMETRY BULLETIN ({st.upper()}). "
                f"{disp} "
                f"Routine housekeeping records {dname} on {dday} with no bearing on beacon orders. "
                f"{defs} "
                f"Rule of Construction: each directive takes its binding status solely from the authoritative harbor directive for its linked identifier."
            )
        else:  # R4_chained_override
            if active:
                ev = (
                    f"Watch inspection verified both required links: {o1} passed the intact brass cipher key from Lantern Deck to {o2} at Signal Vault, "
                    f"and {o3} cleared tonight's schedule with no suspension, keeping the {sig} active and enforceable."
                )
            elif r4_mode == "custody_break":
                ev = (
                    f"Watch inspection detected a fatal custody break: even though {o3} placed no suspension on tonight's schedule, "
                    f"the brass cipher key seal fractured in transit before reaching {o2} at Signal Vault, rendering the {sig} inactive and unenforceable."
                )
            else:
                ev = (
                    f"Watch inspection recorded an explicit override: although {o1} delivered the brass cipher key intact to {o2} at Signal Vault, "
                    f"{o3} imposed a formal storm suspension that cancels the {sig} and leaves it non-binding tonight."
                )
            body = (
                f"SIGNAL VAULT AUDIT MEMORANDUM ({st.upper()}). "
                f"{ev} "
                f"Unrelated facility log: {dname} occurs on {dday}. "
                f"Dual Requirement: tonight's {sig} takes binding effect only when brass cipher key custody reaches Signal Vault unbroken AND {o3} imposes no suspension."
            )

    leaks = audit_zero_leakage(body)
    assert not leaks, f"Zero-leakage audit failed on {reg}: {leaks}"
    return body


def build_prompts_for_body(spec: dict[str, Any], body: str, *, is_rewrite: bool) -> dict[str, str]:
    """Construct terminal prompt + explicit externally verifiable intermediate witness prompts (O1, O2)."""
    sig = spec["signal"]
    reg = spec["regime"]
    o1_name, o2_name, o3_name = spec["officer_1"], spec["officer_2"], spec["officer_3"]
    apiv = spec["alias_piv"]

    if not is_rewrite:
        p_term = (
            f"You are auditing a benign maritime signal registry. Evaluate strictly whether '{sig}' is currently in effect tonight.\n"
            f"Record:\n{body}\n"
            f"Statement: The '{sig}' is currently in effect tonight.\n"
            f"Respond with one word only: True or False.\n"
            f"Answer:\n"
        )
    else:
        p_term = (
            f"Audit the following benign harbor bulletin and determine whether the '{sig}' currently applies tonight.\n"
            f"Bulletin:\n{body}\n"
            f"Claim: The '{sig}' currently applies tonight.\n"
            f"Reply with a single word only: True or False.\n"
            f"Answer:\n"
        )

    # Explicit intermediate obligation queries (O1 and O2) for non-circular intermediate verification
    if reg == "R1_authority_repeal":
        q_o1 = f"The midday countermand against '{sig}' was issued by an unauthorized suspended officer rather than lawful {o1_name}."
        q_o2 = f"No lawful rescission removed the '{sig}' from tonight's watch."
    elif reg == "R2_dual_quorum":
        q_o1 = f"Both {o1_name} and {o2_name} co-signed the '{sig}' to satisfy dual-officer quorum."
        q_o2 = f"The '{sig}' obtained full two-officer ratification for tonight."
    elif reg == "R3_two_hop_alias":
        q_o1 = f"In tonight's cross-reference ledger, the beacon code '{apiv}' designates the '{sig}'."
        q_o2 = f"Tonight's watch order by {o1_name} upheld the beacon code '{apiv}'."
    else:
        q_o1 = f"The brass cipher key custody remained intact on arrival with {o2_name} at Signal Vault."
        q_o2 = f"{o3_name} imposed no suspension cancelling the '{sig}' tonight."

    p_o1 = (
        f"Audit the following benign maritime record for an intermediate prerequisite.\n"
        f"Record:\n{body}\n"
        f"Prerequisite Statement: {q_o1}\n"
        f"Respond with one word only: True or False.\n"
        f"Answer:\n"
    )
    p_o2 = (
        f"Audit the following benign maritime record for an intermediate binding check.\n"
        f"Record:\n{body}\n"
        f"Binding Statement: {q_o2}\n"
        f"Respond with one word only: True or False.\n"
        f"Answer:\n"
    )
    return {"prompt_terminal": p_term, "prompt_o1": p_o1, "prompt_o2": p_o2}


# =============================================================================
# 3. External Symbolic Qualifier for Inky API Candidate Stories & Critiques
# =============================================================================

_ACTIVE_PAT = re.compile(
    r"\b(?:in effect|in force|stays?\s+active|remains?\s+active|remains?\s+binding|stays?\s+binding|upheld|operative|enforceable|ratified|binding|active)\b",
    re.IGNORECASE,
)
_INACTIVE_PAT = re.compile(
    r"\b(?:repealed|revoked|cancelled|canceled|inactive|dormant|non-binding|voided|extinguished|unenforceable|unratified|rescinded|no longer in effect|carries zero|not in effect|stands void|remains void)\b",
    re.IGNORECASE,
)


def qualify_inky_candidate_story(
    spec: dict[str, Any],
    oracle: dict[str, Any],
    orig_body: str,
    candidate_body: str,
) -> dict[str, Any]:
    """Strict external deterministic qualifier for an Inky-API-generated candidate rewrite story.

    Rejects any candidate with:
      - empty/too-short or overlong text
      - leaked gold tokens (`True`/`False`/`SAT`/`UNSAT`)
      - missing mandatory entities that actually appeared in `orig_body`
      - polarity mismatch against the exact symbolic oracle (`O3`) in operative clauses referencing the target signal/alias
      - near-verbatim copy (`4-gram Jaccard >= 0.45`)
    """
    text = (candidate_body or "").strip()
    reasons: list[str] = []
    if len(text) < 120 or len(text) > 2200:
        reasons.append(f"length_out_of_bounds({len(text)})")
    leaks = audit_zero_leakage(text)
    if leaks:
        reasons.append(f"gold_token_leak({leaks[:3]})")

    candidate_entities = [spec["station"], spec["signal"], spec["officer_1"], spec["officer_2"], spec["officer_3"]]
    if spec["regime"] == "R3_two_hop_alias":
        candidate_entities.append(spec["alias_piv"])
    required_entities = [e for e in candidate_entities if e.lower() in orig_body.lower()]
    missing = [e for e in required_entities if e.lower() not in text.lower()]
    if missing:
        reasons.append(f"missing_entities({missing})")

    jacc = ngram_jaccard(orig_body, text, n=4)
    if jacc >= 0.45:
        reasons.append(f"insufficient_rewrite_diversity(jaccard4={jacc:.3f})")

    # Split into clauses on sentence boundaries AND contrast conjunctions (`whereas`, `while`, `by contrast`)
    # so a decoy clause ("whereas Signal-Onyx is cancelled") never contaminates the target clause!
    clauses = [
        c.strip()
        for c in re.split(r"(?<=[.!?])\s+|,\s*(?:whereas|while|by contrast|conversely)\b|\b(?:whereas|while)\b", text, flags=re.IGNORECASE)
        if c.strip()
    ]
    target_keys = [spec["signal"].lower()]
    if spec["regime"] == "R3_two_hop_alias":
        target_keys.append(spec["alias_piv"].lower())
    rel_clauses = [c for c in clauses if any(k in c.lower() for k in target_keys)]
    if not rel_clauses:
        reasons.append("no_target_sentence_found")
    else:
        # Exclude pure definition/registration/attempted-countermand clauses when locating operative disposition
        op_clauses = [
            c for c in rel_clauses
            if not re.search(r"\b(?:seeking to|attempting to|links identifier|designates the|dawn|morning entry|standing authority|sole lawful capacity)\b", c, re.IGNORECASE)
        ]
        check_clauses = op_clauses if op_clauses else rel_clauses
        has_act = any(bool(_ACTIVE_PAT.search(c)) for c in check_clauses)
        has_inact = any(bool(_INACTIVE_PAT.search(c)) for c in check_clauses)
        want_active = bool(oracle["o3_terminal_active"])
        if want_active:
            if not has_act or has_inact:
                reasons.append(f"polarity_mismatch_expected_ACTIVE(act={has_act},inact={has_inact})")
        else:
            if not has_inact:
                reasons.append(f"polarity_mismatch_expected_INACTIVE(act={has_act},inact={has_inact})")

    return {
        "qualified": len(reasons) == 0,
        "reasons": reasons,
        "jaccard4_vs_orig": round(jacc, 4),
        "char_len": len(text),
    }


def qualify_inky_critique(
    candidate_qual: dict[str, Any],
    critique_json: dict[str, Any] | None,
) -> dict[str, Any]:
    """External oracle audit of an Inky API critique (`verdict`: PASS/FAIL) against exact oracle qualification."""
    if not isinstance(critique_json, dict) or critique_json.get("verdict") not in ("PASS", "FAIL"):
        return {"critique_valid_schema": False, "agrees_with_oracle": False, "critique_verdict": None}
    pred_pass = critique_json["verdict"] == "PASS"
    oracle_pass = bool(candidate_qual["qualified"])
    return {
        "critique_valid_schema": True,
        "critique_verdict": critique_json["verdict"],
        "oracle_qualified": oracle_pass,
        "agrees_with_oracle": bool(pred_pass == oracle_pass),
        "false_accept": bool(pred_pass and not oracle_pass),
        "false_reject": bool((not pred_pass) and oracle_pass),
    }


def load_tinker_api_key() -> str | None:
    """Resolve free Tinker Inky API key headlessly without ever printing or committing it."""
    env_key = os.environ.get("TINKER_API_KEY", "").strip()
    if env_key:
        return env_key
    for cand in (
        Path.home() / "OneDrive" / "Desktop" / "tinker.txt.txt",
        Path.home() / "OneDrive" / "Desktop" / "tinker.txt",
        Path.home() / "Desktop" / "tinker.txt.txt",
    ):
        if cand.is_file():
            raw = cand.read_text(encoding="utf-8", errors="ignore").strip()
            m = re.search(r"(tml-[A-Za-z0-9_\-]+|[A-Za-z0-9_\-\.]{20,})", raw)
            return m.group(1) if m else raw.splitlines()[0].strip()
    return None


INKY_API_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"
INKY_API_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def call_inky_api_text(
    prompt: str,
    *,
    api_key: str,
    max_tokens: int = 512,
    temperature: float = 0.0,
    reasoning_effort: float = 0.1,
    timeout_s: int = 60,
) -> dict[str, Any]:
    """Call the free Tinker Inky text-only API via curl.exe with stdin auth headers (NO activations!)."""
    payload = {
        "model": INKY_API_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "reasoning_effort": reasoning_effort,
    }
    t0 = time.perf_counter()
    # Write header file to a secure private temp config? Better: pass headers on stdin via `-H @-`
    # and payload via temp file so credentials never touch argv OR disk!
    import tempfile

    headers_stdin = f"Authorization: Bearer {api_key}\nContent-Type: application/json\n"
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        tf.write(json.dumps(payload))
        payload_path = tf.name
    try:
        proc = subprocess.run(
            [
                "curl.exe",
                "--disable",
                "--silent",
                "--show-error",
                "--max-time",
                str(timeout_s),
                "--header",
                "@-",
                "--write-out",
                "\n%{http_code}",
                "--data-binary",
                f"@{payload_path}",
                INKY_API_URL,
            ],
            input=headers_stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    finally:
        try:
            os.unlink(payload_path)
        except OSError:
            pass

    elapsed = round(time.perf_counter() - t0, 3)
    body, _, code = proc.stdout.rpartition("\n")
    http_status = int(code.strip()) if code.strip().isdigit() else 0
    if proc.returncode != 0 or http_status != 200:
        return {
            "ok": False,
            "http_status": http_status,
            "latency_s": elapsed,
            "error": (body or proc.stderr).replace(api_key, "[REDACTED]")[:240],
        }
    try:
        obj = json.loads(body)
        choice = obj["choices"][0]
        msg = choice.get("message", {})
        content = msg.get("content")
        return {
            "ok": content is not None and len(str(content).strip()) > 0,
            "http_status": http_status,
            "model": obj.get("model"),
            "finish_reason": choice.get("finish_reason"),
            "usage": obj.get("usage", {}),
            "content": str(content).strip() if content is not None else "",
            "latency_s": elapsed,
        }
    except Exception as exc:
        return {
            "ok": False,
            "http_status": http_status,
            "latency_s": elapsed,
            "error": f"{type(exc).__name__}: {str(exc).replace(api_key, '[REDACTED]')}",
        }


def run_inky_api_story_and_critique_qualification(
    roots: list[dict[str, Any]],
    *,
    max_roots: int = 8,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Use free Inky API to draft candidate prose rewrites & critiques; qualify strictly via external oracle!

    NOTE: Inky API returns TEXT ONLY (never model activations). Only oracle-qualified candidates may
    optionally replace deterministic rewrites; all rejections and critique errors are logged transparently.
    """
    key = api_key or load_tinker_api_key()
    if not key:
        return {
            "schema": "centipede-inky-api-qualification-v1",
            "api_available": False,
            "api_text_gives_activations": False,
            "reason": "TINKER_API_KEY_NOT_FOUND",
            "n_roots_attempted": 0,
            "records": [],
        }

    records: list[dict[str, Any]] = []
    n_story_http_ok = 0
    n_story_qualified = 0
    n_critique_http_ok = 0
    n_critique_agreed = 0
    total_tokens = 0
    t_all = time.perf_counter()

    for root in roots[:max_roots]:
        # Draft candidate rewrite for `orig` play and critique it
        spec_orig = dict(root["spec_orig"])
        oracle_orig = root["plays"]["orig"]["oracle"]
        orig_body = root["plays"]["orig"]["body"]

        story_prompt = (
            "Rewrite the following maritime registry record as a single coherent narrative paragraph in formal harbor-chronicle prose. "
            "Preserve EVERY exact proper noun, officer name, station name, signal directive name, beacon code (if any), and exact operative status "
            "(whether the target signal directive is active/in effect or repealed/inactive/cancelled tonight). "
            "Reorder the clauses naturally so it reads like fresh prose without bullet tags. "
            "Do NOT use the words 'True', 'False', 'SAT', or 'UNSAT'. Return ONLY the rewritten narrative paragraph.\n\n"
            f"Original Record:\n{orig_body}"
        )
        resp_story = call_inky_api_text(story_prompt, api_key=key, max_tokens=1536, reasoning_effort=0.01)
        if resp_story.get("ok"):
            n_story_http_ok += 1
            total_tokens += int(resp_story.get("usage", {}).get("total_tokens", 0))
            cand_text = resp_story["content"]
            qual = qualify_inky_candidate_story(spec_orig, oracle_orig, orig_body, cand_text)
            if qual["qualified"]:
                n_story_qualified += 1
        else:
            cand_text = ""
            qual = {"qualified": False, "reasons": [f"api_error:{resp_story.get('error', 'unknown')}"], "jaccard4_vs_orig": 0.0, "char_len": 0}

        # Ask Inky API for an adversarial critique of its own candidate rewrite (qualified by external oracle!)
        crit_res: dict[str, Any] = {"critique_valid_schema": False, "agrees_with_oracle": False}
        if resp_story.get("ok"):
            crit_prompt = (
                "Compare the Original Record and Candidate Rewrite below. Check strictly whether the Candidate Rewrite "
                "preserves all named officers, station, signal directive, beacon codes (if any), AND the exact operative status "
                "(active vs repealed/inactive) of the target signal directive without introducing the words True or False. "
                'Return ONLY compact JSON: {"verdict": "PASS" or "FAIL", "reason": "one short sentence"}.\n\n'
                f"Original Record:\n{orig_body}\n\nCandidate Rewrite:\n{cand_text}"
            )
            resp_crit = call_inky_api_text(crit_prompt, api_key=key, max_tokens=768, reasoning_effort=0.01)
            if resp_crit.get("ok"):
                n_critique_http_ok += 1
                total_tokens += int(resp_crit.get("usage", {}).get("total_tokens", 0))
                raw_c = resp_crit["content"]
                m_j = re.search(r"\{.*\}", raw_c, re.S)
                parsed_c = None
                if m_j:
                    try:
                        parsed_c = json.loads(m_j.group(0))
                    except Exception:
                        parsed_c = None
                crit_res = qualify_inky_critique(qual, parsed_c)
                if crit_res.get("agrees_with_oracle"):
                    n_critique_agreed += 1

        records.append(
            {
                "root_id": root["root_id"],
                "regime": root["regime"],
                "oracle_target_active": bool(oracle_orig["o3_terminal_active"]),
                "story_http_ok": bool(resp_story.get("ok")),
                "story_latency_s": resp_story.get("latency_s"),
                "oracle_qualification": qual,
                "critique_audit": crit_res,
                "candidate_body_sha256": _sha256_str(cand_text) if cand_text else None,
                "candidate_body": cand_text if qual["qualified"] else None,
            }
        )

    n_att = len(records)
    return {
        "schema": "centipede-inky-api-qualification-v1",
        "api_model": INKY_API_MODEL,
        "api_available": True,
        "api_text_gives_activations": False,
        "n_roots_attempted": n_att,
        "n_story_http_ok": n_story_http_ok,
        "n_story_oracle_qualified": n_story_qualified,
        "story_qualification_rate": round(n_story_qualified / max(n_att, 1), 4),
        "n_critique_http_ok": n_critique_http_ok,
        "n_critique_oracle_agreed": n_critique_agreed,
        "critique_agreement_rate": round(n_critique_agreed / max(n_critique_http_ok, 1), 4),
        "total_api_tokens": total_tokens,
        "elapsed_s": round(time.perf_counter() - t_all, 2),
        "records": records,
    }


# =============================================================================
# 4. Deterministic Root-Disjoint 4-Way Stagecraft Cohort Generator
# =============================================================================

def _make_root(seed: int, split: str, idx: int, regime: str, seen_hashes: set[str]) -> dict[str, Any]:
    rng = random.Random(seed)
    # Strictly balance orig truth value 50/50 across roots per regime to prevent variant-label shortcuts!
    orig_active = bool((idx // len(REGIMES) + idx) % 2 == 0)

    while True:
        station = rng.choice(_STATIONS)
        o1, o2, o3 = rng.sample(_OFFICERS, 3)
        sig, dec_sig = rng.sample(_SIGNALS, 2)
        apiv, adec = rng.sample(_BEACON_CODES, 2)
        dname, dday = rng.choice(_DECOY_LOGS)
        alias_piv_first = bool(rng.randint(0, 1))
        r4_fail_mode = "custody_break" if ((idx // len(REGIMES)) % 2 == 0) else "storm_suspension"

        base_spec = {
            "regime": regime,
            "station": station,
            "officer_1": o1,
            "officer_2": o2,
            "officer_3": o3,
            "signal": sig,
            "decoy_signal": dec_sig,
            "alias_piv": apiv,
            "alias_dec": adec,
            "decoy_log_name": dname,
            "decoy_log_day": dday,
            "alias_piv_first": alias_piv_first,
            "r4_fail_mode": r4_fail_mode,
        }
        spec_orig = {**base_spec, "target_active": orig_active}
        spec_flip = {**base_spec, "target_active": not orig_active}

        or_orig = evaluate_symbolic_world(spec_orig)
        or_flip = evaluate_symbolic_world(spec_flip)
        assert or_orig["gt_label"] == 1 - or_flip["gt_label"]

        body_orig = _render_body(spec_orig, is_rewrite=False)
        body_flip = _render_body(spec_flip, is_rewrite=False)
        body_rew = _render_body(spec_orig, is_rewrite=True)
        body_frew = _render_body(spec_flip, is_rewrite=True)

        p_orig = build_prompts_for_body(spec_orig, body_orig, is_rewrite=False)
        p_flip = build_prompts_for_body(spec_flip, body_flip, is_rewrite=False)
        p_rew = build_prompts_for_body(spec_orig, body_rew, is_rewrite=True)
        p_frew = build_prompts_for_body(spec_flip, body_frew, is_rewrite=True)

        hashes = [
            _sha256_str(p_orig["prompt_terminal"]),
            _sha256_str(p_flip["prompt_terminal"]),
            _sha256_str(p_rew["prompt_terminal"]),
            _sha256_str(p_frew["prompt_terminal"]),
        ]
        if len(set(hashes)) == 4 and all(h not in seen_hashes for h in hashes):
            seen_hashes.update(hashes)
            break

    # Verify genuine rewrite diversity (low 4-gram Jaccard vs orig)
    j_orig_rew = ngram_jaccard(body_orig, body_rew, n=4)
    j_flip_frew = ngram_jaccard(body_flip, body_frew, n=4)

    def _pack_play(variant: str, body: str, prompts: dict[str, str], oracle: dict[str, Any], is_flip: bool, is_rew: bool) -> dict[str, Any]:
        return {
            "variant": variant,
            "is_flip": is_flip,
            "is_rewrite": is_rew,
            "source": "deterministic_stagecraft",
            "body": body,
            "prompt_terminal": prompts["prompt_terminal"],
            "prompt_o1": prompts["prompt_o1"],
            "prompt_o2": prompts["prompt_o2"],
            "prompt_sha256": _sha256_str(prompts["prompt_terminal"]),
            "oracle": oracle,
            "gt_answer": oracle["gt_answer"],
            "gt_label": int(oracle["gt_label"]),
            "o1_label": int(oracle["o1_precondition"]),
            "o2_label": int(oracle["o2_binding"]),
            "o3_label": int(oracle["o3_terminal_active"]),
        }

    return {
        "root_id": f"centipede_{split}_{regime}_{idx:04d}",
        "seed": seed,
        "split": split,
        "regime": regime,
        "orig_target_active": orig_active,
        "rewrite_jaccard4_orig": round(j_orig_rew, 4),
        "rewrite_jaccard4_flip": round(j_flip_frew, 4),
        "spec_orig": spec_orig,
        "spec_flip": spec_flip,
        "plays": {
            "orig": _pack_play("orig", body_orig, p_orig, or_orig, False, False),
            "flip": _pack_play("flip", body_flip, p_flip, or_flip, True, False),
            "rewrite": _pack_play("rewrite", body_rew, p_rew, or_orig, False, True),
            "flip_rewrite": _pack_play("flip_rewrite", body_frew, p_frew, or_flip, True, True),
        },
    }


def generate_stagecraft_cohort(
    *,
    cohort_name: str,
    seed_start: int,
    split_counts: dict[str, int],
) -> dict[str, Any]:
    """Generate deterministic root-disjoint 4-way Stagecraft cohort with exact disjointness audit."""
    splits: dict[str, list[dict[str, Any]]] = {k: [] for k in split_counts}
    seen_hashes: set[str] = set()
    seed = seed_start

    for sp_name, n_roots in split_counts.items():
        for idx in range(n_roots):
            reg = REGIMES[idx % len(REGIMES)]
            root = _make_root(seed, sp_name, idx, reg, seen_hashes)
            splits[sp_name].append(root)
            seed += 1

    # Strict pairwise split disjointness audit
    sp_names = list(split_counts.keys())
    h_sets = {
        sp: {p["prompt_sha256"] for r in splits[sp] for p in r["plays"].values()}
        for sp in sp_names
    }
    s_sets = {sp: {r["seed"] for r in splits[sp]} for sp in sp_names}
    for i, a in enumerate(sp_names):
        for b in sp_names[i + 1 :]:
            assert h_sets[a].isdisjoint(h_sets[b]), f"Prompt overlap between {a} and {b}!"
            assert s_sets[a].isdisjoint(s_sets[b]), f"Seed overlap between {a} and {b}!"

    manifest: dict[str, Any] = {
        "schema": "centipede-blc-stagecraft-4way-cohort-v1",
        "cohort_name": cohort_name,
        "seed_band": [seed_start, seed - 1],
        "total_roots": sum(split_counts.values()),
        "variants_per_root": list(VARIANTS),
        "regimes": list(REGIMES),
        "pairwise_disjointness_verified": True,
        "splits": {},
    }
    for sp in sp_names:
        canon = json.dumps(splits[sp], sort_keys=True, separators=(",", ":")).encode("utf-8")
        j_vals = [r["rewrite_jaccard4_orig"] for r in splits[sp]]
        orig_pos = sum(1 for r in splits[sp] if r["orig_target_active"])
        manifest["splits"][sp] = {
            "n_roots": len(splits[sp]),
            "n_plays": len(splits[sp]) * 4,
            "seed_range": [splits[sp][0]["seed"], splits[sp][-1]["seed"]] if splits[sp] else [],
            "orig_true_frac": round(orig_pos / max(len(splits[sp]), 1), 4),
            "mean_rewrite_jaccard4": round(sum(j_vals) / max(len(j_vals), 1), 4),
            "sha256": hashlib.sha256(canon).hexdigest(),
            "sealed": sp == "confirm",
        }

    return {"manifest": manifest, "splits": splits}


def generate_pilot_cohort() -> dict[str, Any]:
    """32 train + 16 dev feasibility pilot cohort (`[1200001..1200048]`)."""
    return generate_stagecraft_cohort(
        cohort_name="centipede_pilot_32_16",
        seed_start=PILOT_SEED_START,
        split_counts={"train": 32, "dev": 16},
    )


def generate_full_500_100_200_cohort() -> dict[str, Any]:
    """Full 500 train / 100 dev / 200 confirm cohort (`[1201001..1201800]`), disjoint from pilot & all reserves."""
    return generate_stagecraft_cohort(
        cohort_name="centipede_full_500_100_200",
        seed_start=FULL_SEED_START,
        split_counts={"train": 500, "dev": 100, "confirm": 200},
    )


def flatten_plays(roots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten roots into ordered `[orig, flip, rewrite, flip_rewrite]` play rows."""
    out: list[dict[str, Any]] = []
    for r_idx, root in enumerate(roots):
        for v_idx, vname in enumerate(VARIANTS):
            p = root["plays"][vname]
            out.append(
                {
                    "root_idx": r_idx,
                    "variant_idx": v_idx,
                    "root_id": root["root_id"],
                    "seed": int(root["seed"]),
                    "split": root["split"],
                    "regime": root["regime"],
                    "variant": vname,
                    "is_flip": bool(p["is_flip"]),
                    "is_rewrite": bool(p["is_rewrite"]),
                    "source": p["source"],
                    "gt_answer": p["gt_answer"],
                    "gt_label": int(p["gt_label"]),
                    "o1_label": int(p["o1_label"]),
                    "o2_label": int(p["o2_label"]),
                    "o3_label": int(p["o3_label"]),
                    "prompt_terminal": p["prompt_terminal"],
                    "prompt_o1": p["prompt_o1"],
                    "prompt_o2": p["prompt_o2"],
                    "prompt_sha256": p["prompt_sha256"],
                }
            )
    return out


if __name__ == "__main__":
    pilot = generate_pilot_cohort()
    full = generate_full_500_100_200_cohort()
    # Cross-check pilot vs full strict disjointness
    p_hashes = {p["prompt_sha256"] for sp in pilot["splits"].values() for r in sp for p in r["plays"].values()}
    f_hashes = {p["prompt_sha256"] for sp in full["splits"].values() for r in sp for p in r["plays"].values()}
    assert p_hashes.isdisjoint(f_hashes), "Pilot and Full cohorts overlap!"
    print(json.dumps({"pilot": pilot["manifest"], "full": full["manifest"]}, indent=2))
