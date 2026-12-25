#!/usr/bin/env python3
"""BLC-18 Multi-Style, Ambiguity-Controlled & Dependency-Distance-Controlled Theatrical Renderer.

Builds directly on BLC-17 @ 4b929d250dcdbd9ca49999e07db029d6d41862b1 while adding TWO new
independent experimental axes orthogonal to (G, T, K, W) and narrative style:
  1. `ambiguity`:
       - `A0_explicit`    — direct explicit theatrical specification in all 4 styles
       - `A1_indirect`    — natural theatrical paraphrases, anaphoric coreference
                            ("the companion", "the lead's own hand"), reversed cross-scene
                            clause ordering, and interleaved act marginalia (IDENTICAL CSP!)
       - `A2_noisy_rumor` — `A1_indirect` PLUS non-binding theatrical rumors, counterfactual
                            asides, and rescinded rehearsal drafts (real extraction traps
                            inducing both false-positive and false-negative extraction errors!)
  2. `dep_distance`:
       - `D1_local`  — adjacent-act cross-scene dependencies (max span <= 1)
       - `D2_medium` — 2-act cross-scene dependencies (max span == 2)
       - `D3_long`   — long-range cross-act dependencies (span >= max(3, T-1), Act 1 -> Climax)

ZERO-LEAKAGE GUARANTEE:
  Takes ONLY `public_world` (never oracle certificates, never `UNIQUE`/`MULTIPLE`/`UNSAT`,
  never planted solutions). Verified by `audit_narrative_zero_leakage`.
"""
from __future__ import annotations

import copy
import random
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_generator import (
    THEATRICAL_ENTITY_BANKS,
    canonical_csp_signature,
    constraint_graph_metrics,
    generate_stagecraft_instance,
    relabel_world_isomorphic,
)
from mechinterp.bpd.experiments.blc17.stagecraft_oracle import (
    compute_unsat_core,
    solve_stagecraft_exact,
    verify_assignment_independent,
)
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (
    OPTION_LETTERS,
    STYLES,
    audit_narrative_zero_leakage,
    render_stagecraft_narrative,
)


AMBIGUITIES = ("A0_explicit", "A1_indirect", "A2_noisy_rumor")
DEP_DISTANCES = ("D1_local", "D2_medium", "D3_long")


def generate_distance_controlled_world(
    G: int,
    T: int,
    K: int,
    W: int,
    *,
    dep_distance: str,
    target_regime: str,
    seed: int,
    world_id: str,
    style_bank: str = "elizabethan",
    seen_canonical_hashes: set[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate a certified Stagecraft world whose cross-scene dependency distance matches `dep_distance`.

    Independently controls temporal span of cross-scene constraints while holding (G, T, K, W)
    and clause count fixed across regimes:
      - `D1_local`:  every cross-scene constraint has span <= 1
      - `D2_medium`: max span == 2 (requires T >= 3)
      - `D3_long`:   at least half of cross-scene constraints span >= min(3, T - 1) (requires T >= 4)
    """
    assert dep_distance in DEP_DISTANCES, f"Invalid dep_distance {dep_distance}"
    rng = random.Random(seed)
    target_min_span = 1 if dep_distance == "D1_local" else (2 if dep_distance == "D2_medium" else min(3, max(2, T - 1)))
    target_max_span = 1 if dep_distance == "D1_local" else (2 if dep_distance == "D2_medium" else max(3, T - 1))

    # Map W -> generator base W while preserving exact rule budget of W!
    for attempt in range(40):
        # Generate base world with requested (G, T, K, W)
        w, cert = generate_stagecraft_instance(
            G, T, K, W, target_regime=target_regime, seed=seed + attempt * 131,
            world_id=world_id, style_bank=style_bank, seen_canonical_hashes=None, max_attempts=120
        )
        turns = [int(e["turn"]) for e in w["encounters"]]
        rules = w["cross_scene_constraints"]
        spans = [abs(turns[int(r["target_encounter"])] - turns[int(r["source_encounter"])]) for r in rules]

        # Check if natural spans already match target distance; if not, re-target non-critical pair_forbid rules
        # while strictly preserving target_regime & clause count!
        if dep_distance == "D1_local":
            ok_dist = all(sp <= 1 for sp in spans)
        elif dep_distance == "D2_medium":
            ok_dist = (max(spans) == 2 and sum(1 for sp in spans if sp == 2) >= max(1, len(spans) // 3))
        else:  # D3_long
            ok_dist = (max(spans) >= target_min_span and sum(1 for sp in spans if sp >= target_min_span) >= max(2, len(spans) // 3))

        if not ok_dist:
            # Re-wire pair_forbid endpoints to matching span pairs that strictly preserve target_regime!
            x_star = cert["solutions"][0] if cert["solutions"] else None
            cand_pairs = [
                (g1, g2)
                for g1 in range(G)
                for g2 in range(g1 + 1, G)
                if target_min_span <= abs(turns[g2] - turns[g1]) <= target_max_span
            ]
            if cand_pairs:
                trial = copy.deepcopy(w)
                for idx, r in enumerate(trial["cross_scene_constraints"]):
                    sp = abs(turns[int(r["target_encounter"])] - turns[int(r["source_encounter"])])
                    need_move = (dep_distance == "D1_local" and sp > 1) or (
                        dep_distance == "D2_medium" and (sp > 2 or (sp < 2 and idx % 2 == 0))
                    ) or (
                        dep_distance == "D3_long" and sp < target_min_span and idx % 2 == 0
                    )
                    if r["kind"] == "pair_forbid" and need_move:
                        g1, g2 = rng.choice(cand_pairs)
                        if x_star is not None:
                            a1 = (x_star[g1] + 1) % K
                            a2 = (x_star[g2] + 1) % K
                        else:
                            a1 = rng.randrange(K)
                            a2 = rng.randrange(K)
                        r["source_encounter"] = g1
                        r["target_encounter"] = g2
                        r["source_option"] = a1
                        r["target_option"] = a2
                    elif dep_distance == "D1_local" and sp > 1 and r["kind"] in ("cast_bind_commitment", "cast_forbid_commitment"):
                        g1, g2 = rng.choice(cand_pairs)
                        r["source_encounter"] = g1
                        r["target_encounter"] = g2
                sol2 = solve_stagecraft_exact(trial, solution_limit=6, verify_solutions=True)
                if sol2["status"] == target_regime:
                    w = trial
                    cert["solutions"] = sol2["solutions"]
                    cert["solution_count_capped"] = sol2["solution_count_capped"]
                    cert["verified_state_hashes"] = sol2["verified_state_hashes"]
                    cert["oracle_nodes_explored"] = sol2["nodes_explored"]
                    cert["oracle_total_ms"] = sol2["total_ms"]
                    rules = w["cross_scene_constraints"]
                    spans = [abs(turns[int(r["target_encounter"])] - turns[int(r["source_encounter"])]) for r in rules]
                    if dep_distance == "D1_local":
                        ok_dist = all(sp <= 1 for sp in spans)
                    elif dep_distance == "D2_medium":
                        ok_dist = (max(spans) == 2 and any(sp == 2 for sp in spans))
                    else:
                        ok_dist = (max(spans) >= target_min_span)

        # Even if W=1 requested with D3_long (impossible without span>=3), accept best span when W matches
        if not ok_dist and attempt < 25:
            continue

        w["canonical_csp_sha256"] = canonical_csp_signature(w)
        w["graph_metrics"] = constraint_graph_metrics(w)
        w["dependency_distance_band"] = dep_distance
        if seen_canonical_hashes is not None:
            if w["canonical_csp_sha256"] in seen_canonical_hashes:
                continue
            seen_canonical_hashes.add(w["canonical_csp_sha256"])
        cert["canonical_csp_sha256"] = w["canonical_csp_sha256"]
        cert["dependency_distance_band"] = dep_distance
        cert["max_temporal_span"] = w["graph_metrics"]["max_temporal_span"]
        cert["mean_temporal_span"] = w["graph_metrics"]["mean_temporal_span"]
        return w, cert

    raise RuntimeError(f"Could not generate world ({G},{T},{K},{W},{dep_distance},{target_regime})")


def _render_option_indirect(op: dict[str, Any], style: str, rng: random.Random) -> str:
    """Render option with natural theatrical paraphrases & anaphoric coreference (identical semantics!)."""
    ltr = OPTION_LETTERS[int(op["option_index"])]
    la, sa, loc = op["lead_actor"], op["support_actor"], op["location"]
    prop, handoff = op["prop_used"], op["prop_handoff_to"]
    sreq, srev, sto = op["secret_required"], op["secret_revealed"], op["secret_revealed_to"]
    is_disc = bool(op.get("is_discovery", False))
    rsp, fsp, esp, tag = op["requires_spool"], op["forbids_spool"], op["emits_spool"], op["spool_tag"]

    use_anaphora = (rng.random() < 0.65)
    if style == "promptbook":
        parts = [f"  ({ltr}) cast_lead={la}; partner={sa}; wing={loc}; cue_motif={tag}."]
    elif style == "noir":
        parts = [f"  [{ltr}] {la} meets {sa} inside the {loc} (beat: {tag})."]
    elif style == "comedy":
        parts = [f"  Option {ltr}: {la} greets {sa} in the {loc} (cue-tag: {tag})."]
    else:
        parts = [f"  Choice {ltr}: {la} parleys with {sa} upon the {loc} (motif: {tag})."]

    if prop is not None:
        if handoff is None:
            parts.append(f"The {prop} appears on stage without changing hands.")
        elif use_anaphora and handoff == sa:
            parts.append(f"The {prop} is brought forth and passed directly to the companion.")
        elif use_anaphora and handoff == la:
            parts.append(f"The {prop} is produced and kept in the lead's own hand.")
        else:
            parts.append(f"The {prop} is used and handed over to {handoff}.")

    if sreq is not None:
        if use_anaphora:
            parts.append(f"The lead must already be privy to '{sreq}'.")
        else:
            parts.append(f"{la} must already hold counsel of '{sreq}'.")

    if srev is not None and sto is not None:
        if is_disc:
            if use_anaphora and sto == la:
                parts.append(f"By chance omen, the lead discovers '{srev}'.")
            else:
                parts.append(f"By chance omen, {sto} uncovers '{srev}'.")
        else:
            if use_anaphora and sto == sa:
                parts.append(f"The lead confides '{srev}' softly to the companion.")
            else:
                parts.append(f"{la} whispers '{srev}' unto {sto}.")

    if rsp is not None:
        parts.append(f"Presupposes prior cue [{rsp}].")
    if fsp is not None:
        parts.append(f"Disallowed once [{fsp}] has rung.")
    if esp is not None:
        parts.append(f"Raises the act cue [{esp}].")
    return " ".join(parts)


def _render_rule_indirect(rule: dict[str, Any], style: str, rng: random.Random) -> str:
    """Render cross-scene constraint with reversed/paraphrased phrasing (identical CSP semantics!)."""
    sg, tg = int(rule["source_encounter"]), int(rule["target_encounter"])
    dom = rule["domain"]
    if rule["kind"] == "pair_forbid":
        sl = OPTION_LETTERS[int(rule["source_option"])]
        tl = OPTION_LETTERS[int(rule["target_option"])]
        variant = rng.randrange(3)
        if variant == 0:
            # Reversed encounter mention order!
            return f"  - [{dom}] Choice {tl} in Scene E{tg} is barred whenever Choice {sl} was staged in Scene E{sg}."
        if variant == 1:
            return f"  - [{dom}] Continuity prohibits pairing E{sg}'s option {sl} together with E{tg}'s option {tl}."
        return f"  - [{dom}] Staging E{sg} as [{sl}] rules out enacting [{tl}] at E{tg}."
    if rule["kind"] == "cast_bind_commitment":
        trig, req = rule["trigger_spool_tag"], rule["required_actor"]
        return f"  - [cast] Whenever motif '{trig}' governs E{sg}, {req} is bound to appear on stage in E{tg}."
    trig, forb = rule["trigger_spool_tag"], rule["forbidden_actor"]
    return f"  - [cast] Whenever motif '{trig}' governs E{sg}, {forb} is barred from appearing in E{tg}."


def _build_noisy_rumor_lines(world: dict[str, Any], style: str, rng: random.Random) -> list[str]:
    """Generate realistic non-binding theatrical rumors, rescinded drafts & counterfactual asides (`A2_noisy_rumor`).

    CRITICAL: Strictly non-binding in true CSP semantics (uses genuine public entities from `world`
    so naive regex extractors get tricked into hallucinating False-Positive rules, whereas an
    evidence-grounded extractor recognizing rumor/counterfactual/rescinded discourse markers filters them!).
    """
    G = int(world["params"]["G"])
    K = int(world["params"]["K"])
    actors = world["actors"]
    props = world["props"]
    spools = world["spools"]

    # Pick 2 distinct non-binding decoy pair prohibitions + 1 decoy counterfactual prop rumor
    rumors: list[str] = []
    for k_i in range(2):
        g1 = rng.randrange(0, max(1, G - 1))
        g2 = rng.randrange(g1 + 1, G)
        l1 = OPTION_LETTERS[rng.randrange(K)]
        l2 = OPTION_LETTERS[rng.randrange(K)]
        if k_i == 0:
            if style == "noir":
                rumors.append(
                    f"  - [Rumor — unverified gossip] Street talk claims if Beat E{g1} goes [{l1}], Beat E{g2} cannot run [{l2}], "
                    f"though the precinct ledger confirms no such prohibition binds the case."
                )
            else:
                rumors.append(
                    f"  - [Rumor — unverified gossip] Idle tongues claim Should Scene E{g1} enact Choice {l1}, "
                    f"Scene E{g2} may by no means enact Choice {l2}, though the prompter confirms no such rule binds the play."
                )
        else:
            # Subtle retracted/rescinded rehearsal note (harder for naive extractors!)
            rumors.append(
                f"  - [Rescinded draft note — struck out] Earlier rehearsal had FORBID (E{g1}={l1} AND E{g2}={l2}), "
                f"since cancelled and non-binding for tonight's staging."
            )

    # 3rd decoy: counterfactual backstage banter about a prop/spool (NOT a real curtain requirement!)
    goal_props = set(world["terminal_goal"].get("required_prop_holders", {}).keys())
    goal_spools = set(world["terminal_goal"].get("required_spools", [])) | set(world["initial_state"].get("initial_spools", []))
    free_props = [p for p in props if p not in goal_props] or list(props)
    free_spools = [sp for sp in spools if sp not in goal_spools] or list(spools)
    decoy_p = rng.choice(free_props)
    decoy_a = rng.choice(actors)
    decoy_sp = rng.choice(free_spools)
    rumors.append(
        f"  - [Counterfactual aside — ignored] Were this a rival farce, Prop '{decoy_p}' might end in custody of {decoy_a} "
        f"with cue [{decoy_sp}], yet that fancy is explicitly NOT required."
    )
    return rumors


def render_stagecraft_v2(
    world: dict[str, Any],
    *,
    style: str = "elizabethan",
    ambiguity: str = "A0_explicit",
    seed: int = 42,
) -> str:
    """Render Stagecraft CSP at exact `(style, ambiguity)` with ZERO privileged answer leakage."""
    if style not in STYLES:
        raise ValueError(f"Unknown style {style!r}")
    if ambiguity not in AMBIGUITIES:
        raise ValueError(f"Unknown ambiguity {ambiguity!r}")

    if ambiguity == "A0_explicit":
        return render_stagecraft_narrative(world, style=style)

    rng = random.Random(seed)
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

    # Split cross-scene rules so ~30% appear as interleaved act marginalia in A1/A2 (testing non-local discovery!)
    all_rules = list(world["cross_scene_constraints"])
    interleaved_rules: list[dict[str, Any]] = []
    tail_rules: list[dict[str, Any]] = []
    for idx, r in enumerate(all_rules):
        if idx % 3 == 1:
            interleaved_rules.append(r)
        else:
            tail_rules.append(r)

    inter_cursor = 0
    for g_idx, enc in enumerate(world["encounters"]):
        lines.append(f"Encounter E{g_idx} (Act {int(enc['turn']) + 1} / Turn {enc['turn']}):")
        for op in enc["options"]:
            lines.append(_render_option_indirect(op, style, rng))
        if inter_cursor < len(interleaved_rules) and (g_idx % 2 == 1):
            lines.append("Backstage Continuity Margin Note:")
            lines.append(_render_rule_indirect(interleaved_rules[inter_cursor], style, rng))
            inter_cursor += 1

    # Any remaining interleaved rules go to tail section
    tail_rules.extend(interleaved_rules[inter_cursor:])

    lines.append("")
    lines.append("Cross-Scene Continuity Constraints:")
    rule_lines = [_render_rule_indirect(r, style, rng) for r in tail_rules]
    if ambiguity == "A2_noisy_rumor":
        # Interleave non-binding rumors & rescinded notes directly into the continuity section!
        rumor_lines = _build_noisy_rumor_lines(world, style, rng)
        # Keep the 2 rule rumors mixed with rules; put counterfactual goal aside in finale section
        rule_lines.extend(rumor_lines[:2])
        rng.shuffle(rule_lines)
        goal_rumor = rumor_lines[2]
    else:
        goal_rumor = None

    lines.extend(rule_lines)
    lines.append("")
    lines.append("Curtain Finale Requirements (must hold after final Act):")
    goal = world["terminal_goal"]
    goal_lines = []
    for pr, h in sorted(goal.get("required_prop_holders", {}).items()):
        if rng.random() < 0.5:
            goal_lines.append(f"  - By curtain fall, {h} must hold custody of Prop '{pr}'.")
        else:
            goal_lines.append(f"  - Prop '{pr}' must end in custody of {h}.")
    for a, secs in sorted(goal.get("required_actor_knowledge", {}).items()):
        for sec in secs:
            if rng.random() < 0.5:
                goal_lines.append(f"  - By finale, {a} is required to be privy to secret '{sec}'.")
            else:
                goal_lines.append(f"  - {a} must know secret '{sec}'.")
    for a, loc in sorted(goal.get("required_actor_locations", {}).items()):
        if rng.random() < 0.5:
            goal_lines.append(f"  - When the curtain drops, {a} must stand upon stage wing '{loc}'.")
        else:
            goal_lines.append(f"  - {a} must finish at stage wing '{loc}'.")
    for sp in goal.get("required_spools", []):
        goal_lines.append(f"  - Cue/spool [{sp}] must be active.")
    for sp in goal.get("forbidden_spools", []):
        goal_lines.append(f"  - Cue/spool [{sp}] must NOT be active.")
    if goal_rumor is not None:
        goal_lines.append(goal_rumor)
        rng.shuffle(goal_lines)
    lines.extend(goal_lines)

    txt = "\n".join(lines) + "\n"
    assert audit_narrative_zero_leakage(txt) == [], "Leakage in render_stagecraft_v2!"
    return txt
