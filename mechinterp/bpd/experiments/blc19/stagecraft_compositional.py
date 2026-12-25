#!/usr/bin/env python3
"""BLC-19 Compositional Narrative Stagecraft Renderer (`C0`–`C4`, `L_seen` vs `L_unseen`).

Moves Stagecraft decisively beyond template-familiar extraction by making **discovering the
latent CSP itself a multi-sentence compositional reasoning problem** while preserving exact
finite-CSP ground truth (`UNIQUE`, `MULTIPLE`, `UNSAT`) and zero answer leakage.

Five orthogonal compositional extraction regimes:
  - `C0_direct_novel`           — Unseen literary/dramaturgical syntax (`L_unseen`: Roman tableaux,
                                  litotes/double-negation, passive bars, novel option & finale grammar)
                                  strictly unseen by frozen BLC-18 deterministic parsers.
  - `C1_indirect_obligation`    — 2-hop compositional chaining: binding rules are split across two
                                  non-adjacent sentences linked via Dramatic Protocol codewords, plus
                                  untriggered/unenforced decoy protocols.
  - `C2_contradictory_testimony`— Witness provenance & corroboration graph (Sworn sole witness,
                                  Impeached perjurer, and Two Corroborating Wardens who bind ONLY
                                  when BOTH concur). ZERO `[Rumor]` / lexical hedging tags!
  - `C3_temporal_exception`     — Non-monotonic chronological decrees with later-act repeals,
                                  retroactive nullifications, and superseding replacement edicts.
  - `C4_full_compositional`     — Joint composition of `L_unseen` + `C1` + `C2` + `C3` in one play!

ZERO-LEAKAGE GUARANTEE:
  Takes ONLY public `world` fields (never oracle certificates, never `UNIQUE`/`MULTIPLE`/`UNSAT`,
  never planted solutions). Audited by `audit_narrative_zero_leakage`.
"""
from __future__ import annotations

import random
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (
    OPTION_LETTERS,
    audit_narrative_zero_leakage,
)

COMPOSITION_REGIMES = (
    "C0_direct_novel",
    "C1_indirect_obligation",
    "C2_contradictory_testimony",
    "C3_temporal_exception",
    "C4_full_compositional",
)
LINGUISTIC_FAMILIES = ("L_seen", "L_unseen")

ROMAN_NUMERALS = (
    "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII",
)

PROTOCOL_CODEWORDS = (
    "Velvet Seal", "Iron Charter", "Salt Covenant", "Lantern Compact",
    "Ash Mandate", "Silver Concord", "Crimson Writ", "Obsidian Vow",
    "Belfry Accord", "Marble Statute", "Amber Pact", "Vesper Ordinance",
    "Cloister Bylaw", "Gilded Canon", "Shadow Rubric", "Crown Edict",
)

WITNESS_BANKS = {
    "elizabethan": ("Archivist Thorne", "Sexton Mallow", "Warden Blythe", "Warden Quince"),
    "noir": ("Stenographer Hale", "Informant Vane", "Sergeant Cole", "Sergeant Knox"),
    "promptbook": ("Clerk_Prime", "Caller_False", "Monitor_One", "Monitor_Two"),
    "comedy": ("Notary Quill", "Gossip Fribble", "Usher Pipp", "Usher Sprigg"),
}


def idx_to_roman(idx: int) -> str:
    return ROMAN_NUMERALS[idx]


def _render_rule_core_novel(rule: dict[str, Any], rng: random.Random) -> str:
    """Render a canonical cross-scene constraint in strictly held-out `L_unseen` dramaturgical syntax."""
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    sr, tr = idx_to_roman(sg), idx_to_roman(tg)
    if rule["kind"] == "pair_forbid":
        sl = OPTION_LETTERS[int(rule["source_option"])]
        tl = OPTION_LETTERS[int(rule["target_option"])]
        v = rng.randrange(3)
        if v == 0:
            return f"Tableau {sr} variant ({sl}) and Tableau {tr} variant ({tl}) cannot both be enacted in the same performance."
        if v == 1:
            return f"Enacting variant ({tl}) in Tableau {tr} is incompatible with variant ({sl}) of Tableau {sr}."
        return f"Performance ledger bars pairing variant ({sl}) at Tableau {sr} alongside variant ({tl}) at Tableau {tr}."
    if rule["kind"] == "cast_bind_commitment":
        trig, req = rule["trigger_spool_tag"], rule["required_actor"]
        v = rng.randrange(2)
        if v == 0:
            return f"Whenever banner '{trig}' governs Tableau {sr}, {req} must not be absent from Tableau {tr}."
        return f"Should Tableau {sr} proceed under banner '{trig}', {req} is obliged to take the stage in Tableau {tr}."
    trig, forb = rule["trigger_spool_tag"], rule["forbidden_actor"]
    return f"Whenever banner '{trig}' governs Tableau {sr}, {forb} is excluded from the cast of Tableau {tr}."


def _render_rule_core_seen(rule: dict[str, Any]) -> str:
    """Render canonical cross-scene constraint in familiar `L_seen` phrasing (no leading bullet)."""
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    if rule["kind"] == "pair_forbid":
        sl = OPTION_LETTERS[int(rule["source_option"])]
        tl = OPTION_LETTERS[int(rule["target_option"])]
        return f"Should Scene E{sg} enact Choice {sl}, Scene E{tg} may by no means enact Choice {tl}."
    if rule["kind"] == "cast_bind_commitment":
        return f"A vow sworn under motif '{rule['trigger_spool_tag']}' in E{sg} binds {rule['required_actor']} to appear in E{tg}."
    return f"IF E{sg}.tag == '{rule['trigger_spool_tag']}' THEN {rule['forbidden_actor']} FORBIDDEN_IN E{tg}"


def _make_decoy_pair_forbid(world: dict[str, Any], existing_pairs: set[tuple[int, int, int, int]], rng: random.Random) -> dict[str, Any]:
    """Generate a plausible non-binding decoy pair_forbid using strictly public world dimensions (G, K)."""
    G = int(world["params"]["G"])
    K = int(world["params"]["K"])
    for _ in range(40):
        g1 = rng.randrange(0, max(1, G - 1))
        g2 = rng.randrange(g1 + 1, G)
        a1 = rng.randrange(K)
        a2 = rng.randrange(K)
        key = (g1, a1, g2, a2)
        if key not in existing_pairs:
            existing_pairs.add(key)
            return {
                "kind": "pair_forbid",
                "domain": "order",
                "source_encounter": g1,
                "source_option": a1,
                "target_encounter": g2,
                "target_option": a2,
            }
    return {
        "kind": "pair_forbid", "domain": "order",
        "source_encounter": 0, "source_option": 0,
        "target_encounter": G - 1, "target_option": K - 1,
    }


def _render_option_novel(op: dict[str, Any], rng: random.Random) -> str:
    """Render one encounter option in strictly held-out `L_unseen` syntax (0% regex overlap with BLC-18!)."""
    ltr = OPTION_LETTERS[int(op["option_index"])]
    la, sa, loc = op["lead_actor"], op["support_actor"], op["location"]
    prop, handoff = op["prop_used"], op["prop_handoff_to"]
    sreq, srev, sto = op["secret_required"], op["secret_revealed"], op["secret_revealed_to"]
    is_disc = bool(op.get("is_discovery", False))
    rsp, fsp, esp, tag = op["requires_spool"], op["forbids_spool"], op["emits_spool"], op["spool_tag"]

    parts = [f"  * Staging ({ltr}) — {la} confers alongside {sa} within the {loc} under banner '{tag}'."]
    if prop is not None:
        if handoff is None:
            parts.append(f"Displays the {prop} while custody remains unaltered.")
        elif rng.random() < 0.5 and handoff == sa:
            parts.append(f"Carries the {prop}, transferring custody directly to the secondary player.")
        elif rng.random() < 0.5 and handoff == la:
            parts.append(f"Carries the {prop}, retaining custody in the principal's keeping.")
        else:
            parts.append(f"Carries the {prop}, transferring custody to {handoff}.")
    if sreq is not None:
        parts.append(f"Premised on {la} possessing prior knowledge of '{sreq}'.")
    if srev is not None and sto is not None:
        if is_disc:
            parts.append(f"Fortuitously, {sto} brings '{srev}' to light.")
        else:
            parts.append(f"{la} imparts '{srev}' privately to {sto}.")
    if rsp is not None:
        parts.append(f"Contingent upon earlier signal <{rsp}>.")
    if fsp is not None:
        parts.append(f"Precluded after signal <{fsp}>.")
    if esp is not None:
        parts.append(f"Proclaims signal <{esp}>.")
    return " ".join(parts)


def _render_option_seen(op: dict[str, Any]) -> str:
    """Familiar BLC-17 elizabethan option line (for `L_seen` compositional isolation)."""
    ltr = OPTION_LETTERS[int(op["option_index"])]
    la, sa, loc = op["lead_actor"], op["support_actor"], op["location"]
    prop, handoff = op["prop_used"], op["prop_handoff_to"]
    sreq, srev, sto = op["secret_required"], op["secret_revealed"], op["secret_revealed_to"]
    is_disc = bool(op.get("is_discovery", False))
    rsp, fsp, esp, tag = op["requires_spool"], op["forbids_spool"], op["emits_spool"], op["spool_tag"]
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


def _render_indirect_protocol_pair(
    rule: dict[str, Any],
    codeword: str,
    *,
    novel: bool,
) -> tuple[str, str]:
    """Split ONE canonical cross-scene constraint into TWO separated compositional sentences linked by `codeword`."""
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    sr, tr = idx_to_roman(sg), idx_to_roman(tg)
    if rule["kind"] == "pair_forbid":
        sl = OPTION_LETTERS[int(rule["source_option"])]
        tl = OPTION_LETTERS[int(rule["target_option"])]
        if novel:
            p1 = f"  * Pact Trigger: Selecting variant ({sl}) at Tableau {sr} invokes the '{codeword}' protocol."
            p2 = f"  * Protocol Mandate: Under the '{codeword}' protocol, variant ({tl}) at Tableau {tr} is strictly barred."
        else:
            p1 = f"  - Pact Trigger: Staging Scene E{sg} as Choice {sl} invokes the '{codeword}' protocol."
            p2 = f"  - Protocol Mandate: Under the '{codeword}' protocol, Scene E{tg} may by no means enact Choice {tl}."
        return p1, p2
    if rule["kind"] == "cast_bind_commitment":
        trig, req = rule["trigger_spool_tag"], rule["required_actor"]
        if novel:
            p1 = f"  * Pact Trigger: Whenever banner '{trig}' governs Tableau {sr}, the company invokes the '{codeword}' protocol."
            p2 = f"  * Protocol Mandate: Under the '{codeword}' protocol, {req} must not be absent from Tableau {tr}."
        else:
            p1 = f"  - Pact Trigger: Whenever motif '{trig}' governs E{sg}, the company invokes the '{codeword}' protocol."
            p2 = f"  - Protocol Mandate: Under the '{codeword}' protocol, {req} is bound to appear in E{tg}."
        return p1, p2
    trig, forb = rule["trigger_spool_tag"], rule["forbidden_actor"]
    if novel:
        p1 = f"  * Pact Trigger: Whenever banner '{trig}' governs Tableau {sr}, the company invokes the '{codeword}' protocol."
        p2 = f"  * Protocol Mandate: Under the '{codeword}' protocol, {forb} is excluded from the cast of Tableau {tr}."
    else:
        p1 = f"  - Pact Trigger: Whenever motif '{trig}' governs E{sg}, the company invokes the '{codeword}' protocol."
        p2 = f"  - Protocol Mandate: Under the '{codeword}' protocol, {forb} is barred from appearing in E{tg}."
    return p1, p2


def render_stagecraft_compositional(
    world: dict[str, Any],
    *,
    composition_regime: str = "C4_full_compositional",
    linguistic_family: str = "L_unseen",
    style: str = "elizabethan",
    seed: int = 19001,
) -> tuple[str, dict[str, Any]]:
    """Render certified Stagecraft CSP into a compositional theatrical script + public structural metadata.

    Returns `(rendered_text, render_meta)` where `render_meta` contains ONLY public non-answer telemetry
    (counts of indirect chains, witness depositions, repealed decrees, decoy counts — ZERO oracle data).
    """
    if composition_regime not in COMPOSITION_REGIMES:
        raise ValueError(f"Unknown composition_regime {composition_regime!r}")
    if linguistic_family not in LINGUISTIC_FAMILIES:
        raise ValueError(f"Unknown linguistic_family {linguistic_family!r}")

    novel = (linguistic_family == "L_unseen")
    rng = random.Random(seed)
    p = world["params"]
    init = world["initial_state"]
    G, T, K = int(p["G"]), int(p["T"]), int(p["K"])

    # Build public existing pair set so decoys never collide with true canonical pair_forbid rules
    existing_pairs: set[tuple[int, int, int, int]] = set()
    for r in world["cross_scene_constraints"]:
        if r["kind"] == "pair_forbid":
            existing_pairs.add((
                int(r["source_encounter"]), int(r["source_option"]),
                int(r["target_encounter"]), int(r["target_option"]),
            ))

    # --- Header & Opening State ---
    if novel:
        lines = [
            f"=== DRAMATURGICAL CHRONICLE: {world['world_id']} ({style.title()} Edition) ===",
            f"Play Dimensions: {G} Tableaux spanning {T} Acts, with {K} staging variants per Tableau.",
            "Standing Stagecraft Laws:",
            "  1. No performer may appear in two simultaneous Tableaux within the same Act.",
            "  2. No two simultaneous Tableaux within the same Act may occupy the same chamber.",
            "  3. Between consecutive Acts, each appearing performer stays put or crosses an adjacent passage.",
            "  4. An object may be used only if its custodian is cast in that Tableau, and never twice in one Act.",
            "  5. A performer may rely upon or impart a secret only if already aware of it beforehand (unless fortuitously brought to light).",
            "",
            "Stage Passages: " + ", ".join(f"{u} <-> {v}" for u, v in world["stage_corridors"]),
            "Initial Placement: " + ", ".join(f"{a} stationed at {l}" for a, l in sorted(init["actor_locations"].items())),
            "Initial Object Custody: " + ", ".join(f"'{pr}' held by {h}" for pr, h in sorted(init["prop_holders"].items())),
            "Initial Awareness: " + ", ".join(
                f"{a} knows [{', '.join(secs)}]" for a, secs in sorted(init["actor_knowledge"].items()) if secs
            ),
            "Initial Signals Active: " + ", ".join(f"<{sp}>" for sp in init["initial_spools"]),
            "",
            "Tableaux:",
        ]
        for g_idx, enc in enumerate(world["encounters"]):
            lines.append(f"Tableau {idx_to_roman(g_idx)} (Act {int(enc['turn']) + 1}, Step {enc['turn']}):")
            for op in enc["options"]:
                lines.append(_render_option_novel(op, rng))
    else:
        lines = [
            f"=== STAGECRAFT FOLIO: {world['world_id']} (Compositional Script) ===",
            f"Structure: {G} Encounters across {T} Acts (Turns), {K} Staging Options per Encounter.",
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
                lines.append(_render_option_seen(op))

    # --- Partition Canonical Cross-Scene Rules According to `composition_regime` ---
    all_rules = list(world["cross_scene_constraints"])
    rng.shuffle(all_rules)

    direct_rules: list[dict[str, Any]] = []
    indirect_rules: list[dict[str, Any]] = []
    testimony_rules: list[dict[str, Any]] = []
    temporal_rules: list[dict[str, Any]] = []

    if composition_regime == "C0_direct_novel":
        direct_rules = all_rules
    elif composition_regime == "C1_indirect_obligation":
        split_n = max(1, (2 * len(all_rules)) // 3)
        indirect_rules = all_rules[:split_n]
        direct_rules = all_rules[split_n:]
    elif composition_regime == "C2_contradictory_testimony":
        testimony_rules = all_rules
    elif composition_regime == "C3_temporal_exception":
        temporal_rules = all_rules
    else:  # C4_full_compositional: split all canonical rules across C1 + C2 + C3!
        for idx, r in enumerate(all_rules):
            if idx % 3 == 0:
                indirect_rules.append(r)
            elif idx % 3 == 1:
                testimony_rules.append(r)
            else:
                temporal_rules.append(r)

    meta = {
        "composition_regime": composition_regime,
        "linguistic_family": linguistic_family,
        "n_direct_rules": len(direct_rules),
        "n_indirect_2hop_chains": len(indirect_rules),
        "n_testimony_true_rules": len(testimony_rules),
        "n_temporal_true_rules": len(temporal_rules),
        "n_decoy_protocols": 0,
        "n_decoy_testimony_rules": 0,
        "n_decoy_repealed_decrees": 0,
    }

    # --- Section A: Direct Rules (if any) ---
    if direct_rules:
        lines.append("")
        lines.append("Direct Continuity Stipulations:" if novel else "Cross-Scene Continuity Constraints:")
        for r in direct_rules:
            if novel:
                lines.append("  * " + _render_rule_core_novel(r, rng))
            else:
                lines.append("  - " + _render_rule_core_seen(r))

    # --- Section B: C1 Indirect 2-Hop Protocol Obligations ---
    if indirect_rules:
        codewords = list(PROTOCOL_CODEWORDS)
        rng.shuffle(codewords)
        triggers: list[str] = []
        mandates: list[str] = []
        for idx, r in enumerate(indirect_rules):
            cw = codewords[idx % len(codewords)]
            p1, p2 = _render_indirect_protocol_pair(r, cw, novel=novel)
            triggers.append(p1)
            mandates.append(p2)
        # Add 1 untriggered decoy mandate + 1 unenforced decoy trigger (tests genuine 2-hop join!)
        cw_untrig = codewords[(len(indirect_rules)) % len(codewords)]
        cw_unenf = codewords[(len(indirect_rules) + 1) % len(codewords)]
        dec_r1 = _make_decoy_pair_forbid(world, existing_pairs, rng)
        dec_r2 = _make_decoy_pair_forbid(world, existing_pairs, rng)
        _, dec_mandate = _render_indirect_protocol_pair(dec_r1, cw_untrig, novel=novel)
        dec_trigger, _ = _render_indirect_protocol_pair(dec_r2, cw_unenf, novel=novel)
        mandates.append(dec_mandate)
        triggers.append(dec_trigger)
        meta["n_decoy_protocols"] = 2

        rng.shuffle(triggers)
        rng.shuffle(mandates)
        lines.append("")
        lines.append("Act Protocol Triggers (Chained Premises — Part I):")
        lines.extend(triggers)
        lines.append("")
        lines.append("Protocol Enforcement Appendix (Chained Consequences — Part II):")
        lines.extend(mandates)

    # --- Section C: C2 Contradictory Testimony & Witness Corroboration (ZERO `[Rumor]` tags!) ---
    if testimony_rules:
        sworn_w, perj_w, ward1_w, ward2_w = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])
        lines.append("")
        lines.append("Witness Provenance Registry:")
        lines.append(f"  * Sworn Witness (sole testimony binds): {sworn_w}.")
        lines.append(f"  * Discredited Witness (impeached for perjury — all testimony void): {perj_w}.")
        lines.append(f"  * Provisional Wardens (testimony binds ONLY when both concur): {ward1_w} and {ward2_w}.")

        depositions: list[str] = []
        for idx, r in enumerate(testimony_rules):
            body = _render_rule_core_novel(r, rng) if novel else _render_rule_core_seen(r)
            if idx % 2 == 0:
                depositions.append(f"  * Deposition by {sworn_w}: {body}")
            else:
                # Corroborated by BOTH provisional wardens in two separated depositions!
                depositions.append(f"  * Deposition by {ward1_w}: {body}")
                depositions.append(f"  * Deposition by {ward2_w}: {body}")

        # Add 2 false decoy depositions: 1 from impeached perjurer + 1 uncorroborated single warden!
        dec_perj = _make_decoy_pair_forbid(world, existing_pairs, rng)
        dec_uncor = _make_decoy_pair_forbid(world, existing_pairs, rng)
        body_perj = _render_rule_core_novel(dec_perj, rng) if novel else _render_rule_core_seen(dec_perj)
        body_uncor = _render_rule_core_novel(dec_uncor, rng) if novel else _render_rule_core_seen(dec_uncor)
        depositions.append(f"  * Deposition by {perj_w}: {body_perj}")
        sole_warden = rng.choice([ward1_w, ward2_w])
        depositions.append(f"  * Deposition by {sole_warden}: {body_uncor}")
        meta["n_decoy_testimony_rules"] = 2

        rng.shuffle(depositions)
        lines.append("")
        lines.append("Recorded Witness Depositions:")
        lines.extend(depositions)

    # --- Section D: C3 Temporal Exceptions, Repeals & Superseding Decrees ---
    if temporal_rules:
        decree_lines: list[str] = []
        amendment_lines: list[str] = []
        decree_id = 1

        # Pick up to 2 true rules to arrive via superseding replacement of an earlier faulty decree,
        # keep remaining true rules as active decrees, plus 1 purely repealed false decoy decree!
        n_replace = min(2, max(1, len(temporal_rules) // 2))
        replaced_true = temporal_rules[:n_replace]
        standing_true = temporal_rules[n_replace:]

        for r in standing_true:
            body = _render_rule_core_novel(r, rng) if novel else _render_rule_core_seen(r)
            decree_lines.append(f"  * Decree #{decree_id} (Act I): {body}")
            decree_id += 1

        for r_true in replaced_true:
            dec_old = _make_decoy_pair_forbid(world, existing_pairs, rng)
            old_body = _render_rule_core_novel(dec_old, rng) if novel else _render_rule_core_seen(dec_old)
            new_body = _render_rule_core_novel(r_true, rng) if novel else _render_rule_core_seen(r_true)
            decree_lines.append(f"  * Decree #{decree_id} (Act I): {old_body}")
            amendment_lines.append(
                f"  * Superseding Edict (Act {max(2, T - 1)}): Decree #{decree_id} is superseded; in its place, {new_body}"
            )
            decree_id += 1
            meta["n_decoy_repealed_decrees"] += 1

        # Purely revoked false decree (repealed without replacement)
        dec_rev = _make_decoy_pair_forbid(world, existing_pairs, rng)
        rev_body = _render_rule_core_novel(dec_rev, rng) if novel else _render_rule_core_seen(dec_rev)
        decree_lines.append(f"  * Decree #{decree_id} (Act I): {rev_body}")
        amendment_lines.append(
            f"  * Edict of Repeal (Act {max(2, T)}): Decree #{decree_id} is hereby revoked in full and ceases to bind."
        )
        meta["n_decoy_repealed_decrees"] += 1

        rng.shuffle(decree_lines)
        rng.shuffle(amendment_lines)
        lines.append("")
        lines.append("Chronological Stage Decrees (Act I Proclamation):")
        lines.extend(decree_lines)
        lines.append("")
        lines.append("Later-Act Superseding Edicts & Temporal Repeals:")
        lines.extend(amendment_lines)

    # --- Section E: Terminal Climax / Curtain Finale Requirements ---
    goal = world["terminal_goal"]
    lines.append("")
    if novel:
        lines.append("Final Curtain Conditions (must hold after the final Act):")
        for pr, h in sorted(goal.get("required_prop_holders", {}).items()):
            lines.append(f"  * Closing Inventory: At final curtain, possession of '{pr}' rests with {h}.")
        for a, secs in sorted(goal.get("required_actor_knowledge", {}).items()):
            for sec in secs:
                lines.append(f"  * Closing Knowledge: Before the epilogue, {a} holds awareness of '{sec}'.")
        for a, loc in sorted(goal.get("required_actor_locations", {}).items()):
            lines.append(f"  * Closing Blocking: At final curtain, {a} stands stationed inside '{loc}'.")
        for sp in goal.get("required_spools", []):
            lines.append(f"  * Closing Signal: Signal <{sp}> stands active at curtain.")
        for sp in goal.get("forbidden_spools", []):
            lines.append(f"  * Closing Signal: Signal <{sp}> remains silent (inactive) at curtain.")
    else:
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

    txt = "\n".join(lines) + "\n"
    assert audit_narrative_zero_leakage(txt) == [], "Answer leakage detected in render_stagecraft_compositional!"
    return txt, meta
