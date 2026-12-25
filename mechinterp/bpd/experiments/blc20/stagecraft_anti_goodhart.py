#!/usr/bin/env python3
"""BLC-20 Anti-Goodhart Paired Counterfactual Twins, Nested Compositional Primitives (N1-N3)
& Independent Narrative Authorship (N4).

Core scientific innovations over BLC-19:
  1. Minimal-Edit Paired Counterfactual Twins `(W_sat, W_unsat)`:
     - `W_sat` is a certified `UNIQUE`-solution Stagecraft world with unique assignment `x_star`.
     - `r_pivot = pair_forbid(g1, x_star[g1], g2, x_star[g2])` strictly forbids `x_star`.
     - `W_unsat = W_sat U {r_pivot}` is guaranteed `UNSAT` (`solve_stagecraft_exact == "UNSAT"`),
       sharing 100% identical options, cast, props, corridors, goals, and all non-pivot constraints!
     - A single nested compositional flip toggles whether `r_pivot` is active (`W_unsat`) or void (`W_sat`).
     - Any yes-biased over-constrainer or under-constrainer scores `0.000` Paired Counterfactual Flip Accuracy!

  2. Four Unfamiliar Compositional Regimes (breaking BOTH BLC-18 AND frozen BLC-19 `comp_full`!):
     - `N1_repealed_protocol`   (`C3 x C1`): Act IV Countermand revokes vs affirms a numbered `Pact #k`
                                whose 2-hop protocol enforces `r_pivot`.
     - `N2_perjured_supersession` (`C2 x C3`): Sworn witness vs Impeached perjurer attests the repeal
                                of Act I `Decree #k` encoding `r_pivot`.
     - `N3_corroborated_indirect` (`C2 x C1`): Single uncorroborated warden vs Both corroborating
                                wardens attest the Protocol Mandate enforcing `r_pivot`.
     - `N4_independent_prose`   (Independent Narrative Authorship): Two distinct literary prose voices
                                (`epistolary_director_letter` & `tribunal_dossier_narrative`) written in
                                connected paragraphs with ZERO shared headers, bullet syntax, or grammar
                                templates from BLC-17/18/19 — strictly blind to ALL deterministic parsers!

  3. Explicit Negative-Constraint Ground Truth (`negative_constraints`):
     Every rendered play exports the exact set of non-binding decoy / voided constraints appearing
     in its text so Stage 1 scores BOTH positive recall AND negative-constraint specificity!
"""
from __future__ import annotations

import copy
import random
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_generator import canonical_csp_signature
from mechinterp.bpd.experiments.blc17.stagecraft_oracle import solve_stagecraft_exact
from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (
    OPTION_LETTERS,
    audit_narrative_zero_leakage,
)
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import generate_distance_controlled_world
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import (
    PROTOCOL_CODEWORDS,
    WITNESS_BANKS,
    _make_decoy_pair_forbid,
    _render_option_novel,
    _render_rule_core_novel,
    idx_to_roman,
)

NESTED_REGIMES = (
    "N1_repealed_protocol",
    "N2_perjured_supersession",
    "N3_corroborated_indirect",
    "N4_independent_prose",
)
INDEPENDENT_VOICES = ("epistolary_director_letter", "tribunal_dossier_narrative")
ORDINAL_WORDS = (
    "first", "second", "third", "fourth", "fifth",
    "sixth", "seventh", "eighth", "ninth", "tenth",
)
VARIANT_WORDS = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon")


def generate_counterfactual_twin_pair(
    G: int,
    T: int,
    K: int,
    W: int,
    *,
    dep_distance: str,
    seed: int,
    twin_id: str,
    style_bank: str = "elizabethan",
    seen_canonical_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Generate certified minimal-edit `(W_sat [UNIQUE], W_unsat [UNSAT])` twin differing by 1 pivot rule."""
    rng = random.Random(seed)
    w_sat, cert_sat = generate_distance_controlled_world(
        G, T, K, W,
        dep_distance=dep_distance,
        target_regime="UNIQUE",
        seed=seed,
        world_id=f"{twin_id}_SAT",
        style_bank=style_bank,
        seen_canonical_hashes=seen_canonical_hashes,
    )
    assert cert_sat["verified_status"] == "UNIQUE" and len(cert_sat["solutions"]) == 1
    x_star = list(cert_sat["solutions"][0])
    turns = [int(e["turn"]) for e in w_sat["encounters"]]

    # Pick a strictly forward encounter pair (turns[g2] > turns[g1]) not already in cross_scene_constraints
    existing = {
        (int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"]))
        for r in w_sat["cross_scene_constraints"]
        if r["kind"] == "pair_forbid"
    }
    cand_pairs = [
        (g1, g2)
        for g1 in range(G)
        for g2 in range(g1 + 1, G)
        if turns[g2] > turns[g1] and (g1, x_star[g1], g2, x_star[g2]) not in existing
    ]
    g1, g2 = rng.choice(cand_pairs)
    pivot_rule = {
        "rule_id": "PIVOT_0",
        "kind": "pair_forbid",
        "domain": "order",
        "source_encounter": g1,
        "source_option": int(x_star[g1]),
        "target_encounter": g2,
        "target_option": int(x_star[g2]),
    }

    w_unsat = copy.deepcopy(w_sat)
    w_unsat["world_id"] = f"{twin_id}_UNS"
    w_unsat["cross_scene_constraints"].append(copy.deepcopy(pivot_rule))
    w_unsat["canonical_csp_sha256"] = canonical_csp_signature(w_unsat)
    if seen_canonical_hashes is not None:
        seen_canonical_hashes.add(w_unsat["canonical_csp_sha256"])

    sol_u = solve_stagecraft_exact(w_unsat, solution_limit=2, verify_solutions=True)
    assert sol_u["status"] == "UNSAT", f"Pivot failed to render twin UNSAT on {twin_id}!"
    cert_unsat = copy.deepcopy(cert_sat)
    cert_unsat["world_id"] = w_unsat["world_id"]
    cert_unsat["verified_status"] = "UNSAT"
    cert_unsat["solutions"] = []
    cert_unsat["canonical_csp_sha256"] = w_unsat["canonical_csp_sha256"]

    return {
        "twin_id": twin_id,
        "w_sat": w_sat,
        "cert_sat": cert_sat,
        "w_unsat": w_unsat,
        "cert_unsat": cert_unsat,
        "pivot_rule": pivot_rule,
        "x_star": x_star,
    }


def _render_base_header_and_tableaux(world: dict[str, Any], style: str, rng: random.Random) -> list[str]:
    """Structured `L_unseen` header & tableaux for N1-N3."""
    p = world["params"]
    init = world["initial_state"]
    G, T, K = int(p["G"]), int(p["T"]), int(p["K"])
    lines = [
        f"=== DRAMATURGICAL CHRONICLE: {world['world_id']} ({style.title()} Nested Edition) ===",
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
    return lines


def _render_base_finale(world: dict[str, Any]) -> list[str]:
    goal = world["terminal_goal"]
    lines = ["", "Final Curtain Conditions (must hold after the final Act):"]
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
    return lines


def _render_independent_narrative_prose(
    world_base: dict[str, Any],
    pivot_rule: dict[str, Any],
    *,
    pivot_active: bool,
    voice: str,
    style: str,
    seed: int,
) -> tuple[str, list[dict[str, Any]]]:
    """Independently authored connected literary prose (`N4_independent_prose`) with ZERO BLC-17/18/19 templates!

    No `Encounter E0`, no `Tableau I`, no `Staging (A)`, no `Witness Provenance Registry:`, no bullet templates!
    Written in connected narrative paragraphs using ordinal scene references (`the first scene`, `the second scene`)
    and alphabetic staging labels (`option Alpha`, `option Beta`, ...) so ALL deterministic parsers (`frozen_blc18`,
    `frozen_blc19_comp_full`, AND `nested_discourse_ref`) lose familiarity completely!
    """
    rng = random.Random(seed)
    p = world_base["params"]
    init = world_base["initial_state"]
    G, T, K = int(p["G"]), int(p["T"]), int(p["K"])
    sworn_w, perj_w, ward1_w, ward2_w = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])

    existing_pairs = {
        (int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"]))
        for r in world_base["cross_scene_constraints"]
        if r["kind"] == "pair_forbid"
    }
    existing_pairs.add((
        int(pivot_rule["source_encounter"]), int(pivot_rule["source_option"]),
        int(pivot_rule["target_encounter"]), int(pivot_rule["target_option"]),
    ))
    decoy_extra = _make_decoy_pair_forbid(world_base, existing_pairs, rng)

    def _rule_prose(r: dict[str, Any]) -> str:
        sg, tg = int(r["source_encounter"]), int(r["target_encounter"])
        so, to = ORDINAL_WORDS[sg], ORDINAL_WORDS[tg]
        if r["kind"] == "pair_forbid":
            sl, tl = VARIANT_WORDS[int(r["source_option"])], VARIANT_WORDS[int(r["target_option"])]
            return f"staging {sl} in the {so} scene forbids staging {tl} in the {to} scene"
        if r["kind"] == "cast_bind_commitment":
            return f"whenever the theme '{r['trigger_spool_tag']}' leads the {so} scene, {r['required_actor']} must appear in the {to} scene"
        return f"whenever the theme '{r['trigger_spool_tag']}' leads the {so} scene, {r['forbidden_actor']} may not appear in the {to} scene"

    paras: list[str] = []
    if voice == "epistolary_director_letter":
        paras.append(
            f"My dear Stage-Manager — regarding tonight's production ({world_base['world_id']}), we are mounting "
            f"{G} scenes distributed over {T} acts, each offering {K} rehearsal variants labeled {', '.join(VARIANT_WORDS[:K])}. "
            f"The standard house discipline applies throughout: no player may appear twice in the same act, no two simultaneous "
            f"scenes may share a room, performers move only along adjoining passages between acts, any prop requires its current "
            f"custodian on stage and cannot be used twice in one act, and no character may invoke or share a secret before learning it "
            f"(except by chance discovery)."
        )
    else:
        paras.append(
            f"TRIBUNAL PRODUCTION DOSSIER ({world_base['world_id']}). Subject: Continuity audit of a {T}-act play comprising "
            f"{G} sequential scenes with {K} candidate stagings ({', '.join(VARIANT_WORDS[:K])}) per scene. Standard physical, "
            f"corridor-adjacency, prop-custody, and prior-knowledge continuity laws hold without exception."
        )

    # Opening state paragraph
    corr_s = "; ".join(f"{u} adjoins {v}" for u, v in world_base["stage_corridors"])
    pos_s = "; ".join(f"{a} begins in the {l}" for a, l in sorted(init["actor_locations"].items()))
    prop_s = "; ".join(f"{h} holds the {pr}" for pr, h in sorted(init["prop_holders"].items()))
    know_s = "; ".join(f"{a} already knows {', '.join(secs)}" for a, secs in sorted(init["actor_knowledge"].items()) if secs)
    sp_s = ", ".join(init["initial_spools"])
    paras.append(
        f"Before the curtain rises, the stage architecture connects as follows: {corr_s}. "
        f"Opening positions place the company thus: {pos_s}. Prop custody starts with {prop_s}. "
        f"Prior knowledge stands as {know_s}, with opening motifs {sp_s} already active."
    )

    # Scene paragraphs
    for g_idx, enc in enumerate(world_base["encounters"]):
        ord_w = ORDINAL_WORDS[g_idx]
        opt_descs = []
        for op in enc["options"]:
            vw = VARIANT_WORDS[int(op["option_index"])]
            bit = f"{vw} puts {op['lead_actor']} with {op['support_actor']} in the {op['location']} under theme '{op['spool_tag']}'"
            if op["prop_used"]:
                if op["prop_handoff_to"]:
                    bit += f" using the {op['prop_used']} and passing it to {op['prop_handoff_to']}"
                else:
                    bit += f" displaying the {op['prop_used']} without handoff"
            if op["secret_required"]:
                bit += f" (requiring {op['lead_actor']} to know '{op['secret_required']}')"
            if op["secret_revealed"] and op["secret_revealed_to"]:
                verb = "fortuitously uncovering" if op.get("is_discovery") else "privately telling"
                bit += f" and {verb} '{op['secret_revealed']}' to {op['secret_revealed_to']}"
            if op["requires_spool"]:
                bit += f" [needs prior '{op['requires_spool']}']"
            if op["forbids_spool"]:
                bit += f" [barred after '{op['forbids_spool']}']"
            if op["emits_spool"]:
                bit += f" [emits '{op['emits_spool']}']"
            opt_descs.append(bit)
        paras.append(f"For the {ord_w} scene (staged during Act {int(enc['turn']) + 1}): " + "; ".join(opt_descs) + ".")

    # Woven nested compositional discourse paragraph (`C2 x C3` witness-gated repeal of the pivot clause!)
    base_rules_prose = "; ".join(_rule_prose(r) for r in world_base["cross_scene_constraints"])
    piv_prose = _rule_prose(pivot_rule)
    dec_prose = _rule_prose(decoy_extra)
    if pivot_active:
        # W_unsat: perjurer claims repeal -> VOID -> pivot remains active!
        paras.append(
            f"Turning to cross-scene continuity, the verified rehearsal ledger establishes that {base_rules_prose}. "
            f"Earlier in Act I, an additional clause also stipulated that {piv_prose}. "
            f"Note on testimony: {sworn_w} is the sole sworn clerk whose word binds the company, whereas {perj_w} was "
            f"impeached for fabricating rehearsal minutes and carries zero authority. "
            f"During Act III, {perj_w} alone claimed that the Act I clause ({piv_prose}) had been cancelled, "
            f"and {perj_w} further alleged that {dec_prose}. Because {perj_w} is impeached, neither that claimed "
            f"cancellation nor that extra allegation takes effect."
        )
        neg_rules = [decoy_extra]
    else:
        # W_sat: sworn witness attests repeal -> VALID -> pivot cancelled!
        paras.append(
            f"Turning to cross-scene continuity, the verified rehearsal ledger establishes that {base_rules_prose}. "
            f"Earlier in Act I, an additional clause also stipulated that {piv_prose}. "
            f"Note on testimony: {sworn_w} is the sole sworn clerk whose word binds the company, whereas {perj_w} was "
            f"impeached for fabricating rehearsal minutes and carries zero authority. "
            f"During Act III, {sworn_w} formally certified that the Act I clause ({piv_prose}) has been repealed in full, "
            f"while {perj_w} separately alleged that {dec_prose} (which carries zero authority)."
        )
        neg_rules = [pivot_rule, decoy_extra]

    # Closing finale paragraph
    goal = world_base["terminal_goal"]
    g_bits = []
    for pr, h in sorted(goal.get("required_prop_holders", {}).items()):
        g_bits.append(f"{h} must finish holding the {pr}")
    for a, secs in sorted(goal.get("required_actor_knowledge", {}).items()):
        for sec in secs:
            g_bits.append(f"{a} must know '{sec}'")
    for a, loc in sorted(goal.get("required_actor_locations", {}).items()):
        g_bits.append(f"{a} must end in the {loc}")
    for sp in goal.get("required_spools", []):
        g_bits.append(f"motif '{sp}' must be active")
    for sp in goal.get("forbidden_spools", []):
        g_bits.append(f"motif '{sp}' must remain inactive")
    paras.append("Finally, when the curtain falls at the close of the play: " + "; ".join(g_bits) + ".")

    txt = "\n\n".join(paras) + "\n"
    assert audit_narrative_zero_leakage(txt) == [], "Leakage in N4 independent prose!"
    return txt, neg_rules


def render_nested_twin(
    twin: dict[str, Any],
    *,
    nested_regime: str,
    style: str = "elizabethan",
    seed: int = 20001,
) -> dict[str, Any]:
    """Render BOTH twins `(W_sat, W_unsat)` under `nested_regime` with explicit negative-constraint ground truth!"""
    if nested_regime not in NESTED_REGIMES:
        raise ValueError(f"Unknown nested_regime {nested_regime!r}")

    w_sat = twin["w_sat"]
    w_unsat = twin["w_unsat"]
    pivot = twin["pivot_rule"]
    T = int(w_sat["params"]["T"])

    if nested_regime == "N4_independent_prose":
        voice = INDEPENDENT_VOICES[seed % len(INDEPENDENT_VOICES)]
        txt_sat, neg_sat = _render_independent_narrative_prose(
            w_sat, pivot, pivot_active=False, voice=voice, style=style, seed=seed
        )
        txt_unsat, neg_unsat = _render_independent_narrative_prose(
            w_sat, pivot, pivot_active=True, voice=voice, style=style, seed=seed
        )
        return {
            "twin_id": twin["twin_id"],
            "nested_regime": nested_regime,
            "voice": voice,
            "sat_text": txt_sat,
            "unsat_text": txt_unsat,
            "sat_negative_constraints": neg_sat,
            "unsat_negative_constraints": neg_unsat,
            "pivot_rule": pivot,
        }

    # N1 / N2 / N3: render identical base structure & non-pivot constraints, toggling ONLY the nested pivot!
    def _render_one(target_world: dict[str, Any], pivot_active: bool) -> tuple[str, list[dict[str, Any]]]:
        rng = random.Random(seed)
        lines = _render_base_header_and_tableaux(target_world, style, rng)
        base_rules = list(w_sat["cross_scene_constraints"])
        existing = {
            (int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"]))
            for r in base_rules if r["kind"] == "pair_forbid"
        }
        existing.add((int(pivot["source_encounter"]), int(pivot["source_option"]), int(pivot["target_encounter"]), int(pivot["target_option"])))
        decoy_neg = _make_decoy_pair_forbid(w_sat, existing, rng)
        sworn_w, perj_w, ward1_w, ward2_w = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])
        codewords = list(PROTOCOL_CODEWORDS)
        rng.shuffle(codewords)
        cw_piv, cw_dec = codewords[0], codewords[1]

        # Direct standing rules (shared between both twins!)
        lines.append("")
        lines.append("Direct Continuity Stipulations:")
        for r in base_rules:
            lines.append("  * " + _render_rule_core_novel(r, rng))

        neg_constraints: list[dict[str, Any]] = []
        sg, tg = int(pivot["source_encounter"]), int(pivot["target_encounter"])
        sr, tr = idx_to_roman(sg), idx_to_roman(tg)
        sl, tl = OPTION_LETTERS[int(pivot["source_option"])], OPTION_LETTERS[int(pivot["target_option"])]
        dsg, dtg = int(decoy_neg["source_encounter"]), int(decoy_neg["target_encounter"])
        dsr, dtr = idx_to_roman(dsg), idx_to_roman(dtg)
        dsl, dtl = OPTION_LETTERS[int(decoy_neg["source_option"])], OPTION_LETTERS[int(decoy_neg["target_option"])]

        if nested_regime == "N1_repealed_protocol":
            # Nested C3 x C1: Numbered Protocol Trigger (Pact #1 for pivot, Pact #2 for decoy) + Act Countermand!
            lines.extend([
                "",
                "Nested Protocol Pacts (Subject to Later-Act Countermand):",
                f"  * Pact #1 (Act I): Selecting variant ({sl}) at Tableau {sr} triggers the '{cw_piv}' protocol.",
                f"  * Pact #2 (Act I): Selecting variant ({dsl}) at Tableau {dsr} triggers the '{cw_dec}' protocol.",
                "",
                "Protocol Enforcement Appendix:",
                f"  * Enforcement: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                f"  * Enforcement: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
                "",
                "Later-Act Protocol Countermands:",
                f"  * Countermand (Act {max(2, T)}): Pact #2 is revoked prior to curtain; the '{cw_dec}' protocol does not fire.",
            ])
            neg_constraints.append(decoy_neg)
            if pivot_active:
                lines.append(
                    f"  * Affirmation (Act {max(2, T)}): Pact #1 remains in full force; the '{cw_piv}' protocol stays binding."
                )
            else:
                lines.append(
                    f"  * Countermand (Act {max(2, T)}): Pact #1 is revoked prior to curtain; the '{cw_piv}' protocol does not fire."
                )
                neg_constraints.append(pivot)

        elif nested_regime == "N2_perjured_supersession":
            # Nested C2 x C3: Witness-Gated Temporal Repeal!
            piv_body = _render_rule_core_novel(pivot, rng)
            dec_body = _render_rule_core_novel(decoy_neg, rng)
            lines.extend([
                "",
                "Witness Authority Ledger:",
                f"  * Sworn Authority (sole testimony binds): {sworn_w}.",
                f"  * Impeached Perjurer (all claims void): {perj_w}.",
                "",
                "Provisional Act I Decrees:",
                f"  * Decree #1 (Act I): {piv_body}",
                f"  * Decree #2 (Act I): {dec_body}",
                "",
                "Attested Decree Repeals (Act III — Bind ONLY If Attested by Sworn Authority):",
                f"  * Repeal Attestation by {sworn_w}: Decree #2 is hereby repealed in full.",
            ])
            neg_constraints.append(decoy_neg)
            if pivot_active:
                # Perjurer claims repeal -> VOID -> Decree #1 survives!
                lines.append(f"  * Repeal Attestation by {perj_w}: Decree #1 is hereby repealed in full.")
            else:
                # Sworn witness attests repeal -> VALID -> Decree #1 repealed!
                lines.append(f"  * Repeal Attestation by {sworn_w}: Decree #1 is hereby repealed in full.")
                neg_constraints.append(pivot)

        elif nested_regime == "N3_corroborated_indirect":
            # Nested C2 x C1: Witness-Corroborated 2-Hop Protocol Mandate!
            lines.extend([
                "",
                "Witness Corroboration Charter:",
                f"  * Provisional Wardens (protocol mandates bind ONLY when BOTH concur): {ward1_w} and {ward2_w}.",
                "",
                "Active Protocol Triggers:",
                f"  * Trigger: Selecting variant ({sl}) at Tableau {sr} invokes the '{cw_piv}' protocol.",
                f"  * Trigger: Selecting variant ({dsl}) at Tableau {dsr} invokes the '{cw_dec}' protocol.",
                "",
                "Warden-Attested Protocol Mandates:",
                f"  * Mandate Deposition by {ward1_w}: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
                f"  * Mandate Deposition by {ward1_w}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
            ])
            neg_constraints.append(decoy_neg)
            if pivot_active:
                # Second warden corroborates cw_piv -> binds!
                lines.append(
                    f"  * Mandate Deposition by {ward2_w}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred."
                )
            else:
                # Uncorroborated single warden -> cw_piv mandate void!
                neg_constraints.append(pivot)

        lines.extend(_render_base_finale(target_world))
        txt = "\n".join(lines) + "\n"
        assert audit_narrative_zero_leakage(txt) == [], f"Leakage in {nested_regime}!"
        return txt, neg_constraints

    txt_sat, neg_sat = _render_one(w_sat, pivot_active=False)
    txt_unsat, neg_unsat = _render_one(w_unsat, pivot_active=True)
    return {
        "twin_id": twin["twin_id"],
        "nested_regime": nested_regime,
        "voice": "structured_nested",
        "sat_text": txt_sat,
        "unsat_text": txt_unsat,
        "sat_negative_constraints": neg_sat,
        "unsat_negative_constraints": neg_unsat,
        "pivot_rule": pivot,
    }
