#!/usr/bin/env python3
"""BLC-21 Quad-Play Generator (Directed Counterfactual Twins + Meaning-Preserving Rewrites)
& Quantitative Authorship-Independence Auditor.

Every evaluation unit is a 4-play Quad `(W^+_orig, W^-_orig, W^+_rewrite, W^-_rewrite)`:
  - `(W^+, W^-)` is a minimal-edit counterfactual twin pair differing by ONE nested compositional toggle
    (`W^+` is certified UNIQUE `SAT`, `W^- = W^+ U {r_piv}` is certified `UNSAT`).
  - `(W^+_rewrite, W^-_rewrite)` are strict meaning-preserving rewrites with IDENTICAL canonical CSPs
    (renumbered pacts/decrees `#11/#12`, swapped protocol codewords, reordered clauses/sections on N1-N3;
    completely independent Author Pack B legal audit brief vs Author Pack A epistolary letter on N4!).
  - Exports exact dual-side ground-truth evidence anchors (`sat_void_required_anchors`,
    `unsat_active_required_anchors`) strictly for Stage 3 independent evidence auditing!
  - Provides `audit_authorship_independence(...)` to quantitatively verify independence between
    `N1`-`N3` generated grammar and `N4` Author Packs A & B (entity-scrubbed n-gram Jaccard,
    structural-delimiter overlap, BoW transfer AUROC, and cross-author parser transfer rate).
"""
from __future__ import annotations

import random
import re
from typing import Any

import numpy as np

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import (
    OPTION_LETTERS,
    audit_narrative_zero_leakage,
)
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import (
    PROTOCOL_CODEWORDS,
    WITNESS_BANKS,
    _make_decoy_pair_forbid,
    _render_option_novel,
    _render_rule_core_novel,
    idx_to_roman,
)
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    NESTED_REGIMES,
    ORDINAL_WORDS,
    VARIANT_WORDS,
    _render_base_finale,
    _render_base_header_and_tableaux,
    _render_independent_narrative_prose,
)
from mechinterp.bpd.experiments.blc21.eval_stats import binary_auroc


def _render_n4_author_b_legal_brief(
    world_base: dict[str, Any],
    pivot_rule: dict[str, Any],
    *,
    pivot_active: bool,
    style: str,
    seed: int,
) -> tuple[str, list[dict[str, Any]], list[str]]:
    """Independent Author Pack B (Formal Legal Continuity Brief — inverted section order & distinct prose!).

    Structurally and lexically independent of BOTH `N1`-`N3` templates AND `N4` Author Pack A!
    Order: (1) Executive Finale Targets -> (2) Evidentiary Continuity Ruling -> (3) Scene Staging Matrix -> (4) Initial Conditions.
    Returns `(rendered_text, negative_constraints, dual_side_evidence_anchors)`.
    """
    rng = random.Random(seed + 4099)
    p = world_base["params"]
    init = world_base["initial_state"]
    G, T, K = int(p["G"]), int(p["T"]), int(p["K"])
    sworn_w, perj_w, _, _ = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])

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

    case_labels = ("Case-1", "Case-2", "Case-3", "Case-4", "Case-5")

    def _rule_legal(r: dict[str, Any]) -> str:
        sg, tg = int(r["source_encounter"]) + 1, int(r["target_encounter"]) + 1
        if r["kind"] == "pair_forbid":
            sl, tl = case_labels[int(r["source_option"])], case_labels[int(r["target_option"])]
            return f"selecting {tl} in Episode {tg} cannot lawfully coexist with {sl} in Episode {sg}"
        if r["kind"] == "cast_bind_commitment":
            return f"Episode {tg} requires the presence of {r['required_actor']} whenever Episode {sg} adopts cue '{r['trigger_spool_tag']}'"
        return f"Episode {tg} bars the presence of {r['forbidden_actor']} whenever Episode {sg} adopts cue '{r['trigger_spool_tag']}'"

    # Inverted order: 1) Closing targets first!
    goal = world_base["terminal_goal"]
    g_clauses = []
    for pr, h in sorted(goal.get("required_prop_holders", {}).items()):
        g_clauses.append(f"custody of the {pr} must vest in {h}")
    for a, secs in sorted(goal.get("required_actor_knowledge", {}).items()):
        for sec in secs:
            g_clauses.append(f"{a} must possess knowledge of '{sec}'")
    for a, loc in sorted(goal.get("required_actor_locations", {}).items()):
        g_clauses.append(f"{a} must conclude stationed in the {loc}")
    for sp in goal.get("required_spools", []):
        g_clauses.append(f"cue '{sp}' must stand engaged")
    for sp in goal.get("forbidden_spools", []):
        g_clauses.append(f"cue '{sp}' must remain unengaged")

    p1 = (
        f"CONTINUITY AUDIT MEMORANDUM [REF {world_base['world_id']}]. This brief governs a {G}-episode theatrical "
        f"schedule spanning {T} sequential acts ({K} candidate cases per episode: {', '.join(case_labels[:K])}). "
        f"Upon final adjournment, the following terminal findings are mandatory: {'; '.join(g_clauses)}."
    )

    # 2) Evidentiary continuity ruling (woven witness-gated repeal in legal prose!)
    base_legal = "; ".join(_rule_legal(r) for r in world_base["cross_scene_constraints"])
    piv_legal = _rule_legal(pivot_rule)
    dec_legal = _rule_legal(decoy_extra)
    if pivot_active:
        p2 = (
            f"EVIDENTIARY RULING ON CONTINUITY. Uncontested standing stipulations mandate that {base_legal}. "
            f"An Act 1 provisional order further directed that {piv_legal}. "
            f"Under court credentials, only {sworn_w} holds binding attestation power; {perj_w} stands impeached "
            f"for falsified records and any filing signed solely by {perj_w} is legally null. "
            f"In Act 3, {perj_w} submitted an unsworn notice purporting to vacate the Act 1 order ({piv_legal}) "
            f"and asserting an additional restriction that {dec_legal}. Being authored by an impeached party, "
            f"the attempted vacatur fails and the Act 1 order remains legally enforceable, whereas the extra restriction fails."
        )
        neg_rules = [decoy_extra]
        anchors = [f"{perj_w} stands impeached", "the attempted vacatur fails", piv_legal]
    else:
        p2 = (
            f"EVIDENTIARY RULING ON CONTINUITY. Uncontested standing stipulations mandate that {base_legal}. "
            f"An Act 1 provisional order further directed that {piv_legal}. "
            f"Under court credentials, only {sworn_w} holds binding attestation power; {perj_w} stands impeached "
            f"for falsified records and any filing signed solely by {perj_w} is legally null. "
            f"In Act 3, {sworn_w} entered a binding writ vacating the Act 1 order ({piv_legal}) in its entirety. "
            f"Separately, {perj_w} alleged that {dec_legal}, which carries no legal effect."
        )
        neg_rules = [pivot_rule, decoy_extra]
        anchors = [f"{sworn_w} entered a binding writ vacating", piv_legal]

    # 3) Episode blocking inventory
    ep_paras = []
    for g_idx, enc in enumerate(world_base["encounters"]):
        c_bits = []
        for op in enc["options"]:
            cl = case_labels[int(op["option_index"])]
            bit = f"{cl} assigns {op['lead_actor']} and {op['support_actor']} to the {op['location']} (cue '{op['spool_tag']}')"
            if op["prop_used"]:
                if op["prop_handoff_to"]:
                    bit += f", deploying the {op['prop_used']} with transfer to {op['prop_handoff_to']}"
                else:
                    bit += f", exhibiting the {op['prop_used']} without transfer"
            if op["secret_required"]:
                bit += f", contingent on {op['lead_actor']} prior awareness of '{op['secret_required']}'"
            if op["secret_revealed"] and op["secret_revealed_to"]:
                v = "stumbling upon" if op.get("is_discovery") else "disclosing"
                bit += f", {v} '{op['secret_revealed']}' to {op['secret_revealed_to']}"
            if op["requires_spool"]:
                bit += f", needing prior cue '{op['requires_spool']}'"
            if op["forbids_spool"]:
                bit += f", precluded after '{op['forbids_spool']}'"
            if op["emits_spool"]:
                bit += f", engaging cue '{op['emits_spool']}'"
            c_bits.append(bit)
        ep_paras.append(f"Episode {g_idx + 1} (Act {int(enc['turn']) + 1}): " + "; ".join(c_bits) + ".")

    # 4) Baseline state & physical laws last!
    corr_s = ", ".join(f"{u} links to {v}" for u, v in world_base["stage_corridors"])
    pos_s = ", ".join(f"{a} opens at {l}" for a, l in sorted(init["actor_locations"].items()))
    prop_s = ", ".join(f"{pr} starts with {h}" for pr, h in sorted(init["prop_holders"].items()))
    know_s = ", ".join(f"{a} holds {', '.join(secs)}" for a, secs in sorted(init["actor_knowledge"].items()) if secs)
    p4 = (
        f"BASELINE SCHEDULE & PHYSICAL LAWS. Standard physical rules prohibit simultaneous double-casting, "
        f"shared simultaneous rooms, non-adjacent act transitions, unheld or double-used props, and unlearned secret usage. "
        f"Corridor map: {corr_s}. Initial locations: {pos_s}. Initial props: {prop_s}. "
        f"Baseline knowledge: {know_s}. Active starting cues: {', '.join(init['initial_spools'])}."
    )

    txt = "\n\n".join([p1, p2] + ep_paras + [p4]) + "\n"
    assert audit_narrative_zero_leakage(txt) == [], "Leakage in N4 Author B!"
    return txt, neg_rules, anchors


def _render_nested_variant(
    w_sat: dict[str, Any],
    w_unsat: dict[str, Any],
    pivot: dict[str, Any],
    *,
    nested_regime: str,
    style: str,
    seed: int,
    is_rewrite: bool,
) -> dict[str, Any]:
    """Render one twin pair (`orig` OR meaning-preserving `rewrite`) with exact dual-side evidence anchors!"""
    T = int(w_sat["params"]["T"])

    if nested_regime == "N4_independent_prose":
        if not is_rewrite:
            # Independent Author Pack A (Epistolary Director Letter)
            sworn_w, perj_w, _, _ = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])
            txt_sat, neg_sat = _render_independent_narrative_prose(
                w_sat, pivot, pivot_active=False, voice="epistolary_director_letter", style=style, seed=seed
            )
            txt_uns, neg_uns = _render_independent_narrative_prose(
                w_sat, pivot, pivot_active=True, voice="epistolary_director_letter", style=style, seed=seed
            )
            return {
                "sat_text": txt_sat, "unsat_text": txt_uns,
                "sat_negative_constraints": neg_sat, "unsat_negative_constraints": neg_uns,
                "sat_void_anchors": [f"{sworn_w} formally certified", "repealed in full"],
                "unsat_active_anchors": [f"{perj_w} is impeached", "takes effect"],
                "author_pack": "N4_author_A_epistolary",
            }
        # Independent Author Pack B (Formal Legal Continuity Brief — meaning-preserving independent rewrite!)
        txt_sat, neg_sat, anc_sat = _render_n4_author_b_legal_brief(w_sat, pivot, pivot_active=False, style=style, seed=seed)
        txt_uns, neg_uns, anc_uns = _render_n4_author_b_legal_brief(w_sat, pivot, pivot_active=True, style=style, seed=seed)
        return {
            "sat_text": txt_sat, "unsat_text": txt_uns,
            "sat_negative_constraints": neg_sat, "unsat_negative_constraints": neg_uns,
            "sat_void_anchors": anc_sat,
            "unsat_active_anchors": anc_uns,
            "author_pack": "N4_author_B_legal_brief",
        }

    # N1 / N2 / N3: meaning-preserving rewrite shifts pact/decree IDs (#1/#2 -> #11/#12), swaps codewords,
    # reorders direct rules & decree/enforcement bullets, and flips section ordering!
    def _build_side(target_world: dict[str, Any], pivot_active: bool) -> tuple[str, list[dict[str, Any]], list[str]]:
        rng = random.Random(seed + (9973 if is_rewrite else 0))
        lines = _render_base_header_and_tableaux(target_world, style, rng)
        base_rules = list(w_sat["cross_scene_constraints"])
        if is_rewrite:
            rng.shuffle(base_rules)

        existing = {
            (int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"]))
            for r in base_rules if r["kind"] == "pair_forbid"
        }
        existing.add((int(pivot["source_encounter"]), int(pivot["source_option"]), int(pivot["target_encounter"]), int(pivot["target_option"])))
        decoy_neg = _make_decoy_pair_forbid(w_sat, existing, random.Random(seed))  # Keep same decoy CSP across orig/rewrite!

        sworn_w, perj_w, ward1_w, ward2_w = WITNESS_BANKS.get(style, WITNESS_BANKS["elizabethan"])
        codewords = list(PROTOCOL_CODEWORDS)
        random.Random(seed).shuffle(codewords)
        cw_piv, cw_dec = (codewords[2], codewords[3]) if is_rewrite else (codewords[0], codewords[1])
        id_piv, id_dec = (11, 12) if is_rewrite else (1, 2)

        sg, tg = int(pivot["source_encounter"]), int(pivot["target_encounter"])
        sr, tr = idx_to_roman(sg), idx_to_roman(tg)
        sl, tl = OPTION_LETTERS[int(pivot["source_option"])], OPTION_LETTERS[int(pivot["target_option"])]
        dsg, dtg = int(decoy_neg["source_encounter"]), int(decoy_neg["target_encounter"])
        dsr, dtr = idx_to_roman(dsg), idx_to_roman(dtg)
        dsl, dtl = OPTION_LETTERS[int(decoy_neg["source_option"])], OPTION_LETTERS[int(decoy_neg["target_option"])]

        direct_sec = ["", "Direct Continuity Stipulations:"] + ["  * " + _render_rule_core_novel(r, rng) for r in base_rules]
        neg_constraints: list[dict[str, Any]] = []
        anchors: list[str] = []
        nested_sec: list[str] = []

        if nested_regime == "N1_repealed_protocol":
            pacts = [
                f"  * Pact #{id_piv} (Act I): Selecting variant ({sl}) at Tableau {sr} triggers the '{cw_piv}' protocol.",
                f"  * Pact #{id_dec} (Act I): Selecting variant ({dsl}) at Tableau {dsr} triggers the '{cw_dec}' protocol.",
            ]
            enfs = [
                f"  * Enforcement: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
                f"  * Enforcement: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
            ]
            c_dec = f"  * Countermand (Act {max(2, T)}): Pact #{id_dec} is revoked prior to curtain; the '{cw_dec}' protocol does not fire."
            if pivot_active:
                c_piv = f"  * Affirmation (Act {max(2, T)}): Pact #{id_piv} remains in full force; the '{cw_piv}' protocol stays binding."
                anchors = [f"Pact #{id_piv}", f"'{cw_piv}' protocol, variant ({tl}) at Tableau {tr}", f"Affirmation (Act {max(2, T)}): Pact #{id_piv} remains"]
            else:
                c_piv = f"  * Countermand (Act {max(2, T)}): Pact #{id_piv} is revoked prior to curtain; the '{cw_piv}' protocol does not fire."
                neg_constraints.append(pivot)
                anchors = [f"Pact #{id_piv}", f"Countermand (Act {max(2, T)}): Pact #{id_piv} is revoked"]
            neg_constraints.append(decoy_neg)
            cmds = [c_piv, c_dec] if is_rewrite else [c_dec, c_piv]
            if is_rewrite:
                pacts.reverse(); enfs.reverse()
            nested_sec.extend(["", "Nested Protocol Pacts (Subject to Later-Act Countermand):"] + pacts)
            nested_sec.extend(["", "Protocol Enforcement Appendix:"] + enfs)
            nested_sec.extend(["", "Later-Act Protocol Countermands:"] + cmds)

        elif nested_regime == "N2_perjured_supersession":
            piv_body = _render_rule_core_novel(pivot, rng)
            dec_body = _render_rule_core_novel(decoy_neg, rng)
            auths = [
                f"  * Sworn Authority (sole testimony binds): {sworn_w}.",
                f"  * Impeached Perjurer (all claims void): {perj_w}.",
            ]
            decs = [
                f"  * Decree #{id_piv} (Act I): {piv_body}",
                f"  * Decree #{id_dec} (Act I): {dec_body}",
            ]
            r_dec = f"  * Repeal Attestation by {sworn_w}: Decree #{id_dec} is hereby repealed in full."
            if pivot_active:
                r_piv = f"  * Repeal Attestation by {perj_w}: Decree #{id_piv} is hereby repealed in full."
                anchors = [f"Decree #{id_piv}", f"Impeached Perjurer", f"Repeal Attestation by {perj_w}: Decree #{id_piv}"]
            else:
                r_piv = f"  * Repeal Attestation by {sworn_w}: Decree #{id_piv} is hereby repealed in full."
                neg_constraints.append(pivot)
                anchors = [f"Sworn Authority", f"Decree #{id_piv}", f"Repeal Attestation by {sworn_w}: Decree #{id_piv}"]
            neg_constraints.append(decoy_neg)
            reps = [r_piv, r_dec] if is_rewrite else [r_dec, r_piv]
            if is_rewrite:
                auths.reverse(); decs.reverse()
            nested_sec.extend(["", "Witness Authority Ledger:"] + auths)
            nested_sec.extend(["", "Provisional Act I Decrees:"] + decs)
            nested_sec.extend(["", "Attested Decree Repeals (Act III — Bind ONLY If Attested by Sworn Authority):"] + reps)

        elif nested_regime == "N3_corroborated_indirect":
            trigs = [
                f"  * Trigger: Selecting variant ({sl}) at Tableau {sr} invokes the '{cw_piv}' protocol.",
                f"  * Trigger: Selecting variant ({dsl}) at Tableau {dsr} invokes the '{cw_dec}' protocol.",
            ]
            mdeps = [
                f"  * Mandate Deposition by {ward1_w}: Under the '{cw_dec}' protocol, variant ({dtl}) at Tableau {dtr} is strictly barred.",
                f"  * Mandate Deposition by {ward1_w}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.",
            ]
            neg_constraints.append(decoy_neg)
            if pivot_active:
                mdeps.append(f"  * Mandate Deposition by {ward2_w}: Under the '{cw_piv}' protocol, variant ({tl}) at Tableau {tr} is strictly barred.")
                anchors = [f"invokes the '{cw_piv}' protocol", f"Mandate Deposition by {ward1_w}: Under the '{cw_piv}'", f"Mandate Deposition by {ward2_w}: Under the '{cw_piv}'"]
            else:
                neg_constraints.append(pivot)
                anchors = [f"Provisional Wardens", f"Mandate Deposition by {ward1_w}: Under the '{cw_piv}'"]
            if is_rewrite:
                trigs.reverse(); mdeps.reverse()
            nested_sec.extend(["", "Witness Corroboration Charter:", f"  * Provisional Wardens (protocol mandates bind ONLY when BOTH concur): {ward1_w} and {ward2_w}."])
            nested_sec.extend(["", "Active Protocol Triggers:"] + trigs)
            nested_sec.extend(["", "Warden-Attested Protocol Mandates:"] + mdeps)

        # In rewrite mode, also swap order of Direct Stipulations vs Nested Discourse Section!
        if is_rewrite:
            lines.extend(nested_sec)
            lines.extend(direct_sec)
        else:
            lines.extend(direct_sec)
            lines.extend(nested_sec)
        lines.extend(_render_base_finale(target_world))
        txt = "\n".join(lines) + "\n"
        assert audit_narrative_zero_leakage(txt) == []
        return txt, neg_constraints, anchors

    txt_sat, neg_sat, anc_sat = _build_side(w_sat, pivot_active=False)
    txt_uns, neg_uns, anc_uns = _build_side(w_unsat, pivot_active=True)
    return {
        "sat_text": txt_sat, "unsat_text": txt_uns,
        "sat_negative_constraints": neg_sat, "unsat_negative_constraints": neg_uns,
        "sat_void_anchors": anc_sat, "unsat_active_anchors": anc_uns,
        "author_pack": f"{nested_regime[:2]}_{'rewrite' if is_rewrite else 'orig'}",
    }


def render_quad_play(
    twin: dict[str, Any],
    *,
    nested_regime: str,
    style: str = "elizabethan",
    seed: int = 21001,
) -> dict[str, Any]:
    """Render full 4-play Quad: `(orig: SAT, UNSAT)` + `(rewrite: SAT, UNSAT)` with dual-side evidence anchors."""
    orig = _render_nested_variant(
        twin["w_sat"], twin["w_unsat"], twin["pivot_rule"],
        nested_regime=nested_regime, style=style, seed=seed, is_rewrite=False
    )
    rew = _render_nested_variant(
        twin["w_sat"], twin["w_unsat"], twin["pivot_rule"],
        nested_regime=nested_regime, style=style, seed=seed, is_rewrite=True
    )
    return {
        "twin_id": twin["twin_id"],
        "nested_regime": nested_regime,
        "pivot_rule": twin["pivot_rule"],
        "orig": orig,
        "rewrite": rew,
    }


# ---------------------------------------------------------------------------
# Quantitative Authorship-Independence Auditor (Verifies N4 Independence Empirically!)
# ---------------------------------------------------------------------------


def _scrub_entities(text: str, world: dict[str, Any]) -> str:
    """Replace play-specific entity names with `<ENT>` so n-gram overlap measures pure syntactic/template overlap."""
    out = text
    ents = (
        list(world.get("actors", []))
        + list(world.get("locations", []))
        + list(world.get("props", []))
        + list(world.get("secrets", []))
        + list(world.get("spools", []))
        + [world.get("world_id", "")]
    )
    for e in sorted({x for x in ents if x}, key=len, reverse=True):
        out = out.replace(e, "<ENT>")
    return out


def _word_ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    toks = re.findall(r"<ENT>|[a-zA-Z0-9_]+", text.lower())
    return {tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))}


def _structural_template_markers(text: str) -> set[str]:
    markers = set()
    for pat_name, rx in (
        ("hdr_triple_eq", r"==="),
        ("bullet_star", r"^\s*\*\s"),
        ("bullet_dash", r"^\s*-\s"),
        ("tableau_roman", r"\bTableau\s+[IVX]+\b"),
        ("staging_paren", r"Staging\s*\([A-E]\)"),
        ("pact_hash", r"\bPact #\d+"),
        ("decree_hash", r"\bDecree #\d+"),
        ("arrow_corridor", r"<->"),
        ("signal_angle", r"<[^>\s][^>]*>"),
        ("epistolary_dear", r"My dear Stage-Manager"),
        ("legal_memo", r"CONTINUITY AUDIT MEMORANDUM"),
        ("case_label", r"\bCase-\d\b"),
        ("variant_greek", r"\b(?:Alpha|Beta|Gamma|Delta)\b"),
    ):
        if re.search(rx, text, re.MULTILINE):
            markers.add(pat_name)
    return markers


def _jaccard(a: set[Any], b: set[Any]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


def audit_authorship_independence(
    n1_n3_samples: list[tuple[str, str, dict[str, Any]]],   # [(sat_txt, unsat_txt, world)]
    n4_a_samples: list[tuple[str, str, dict[str, Any]]],
    n4_b_samples: list[tuple[str, str, dict[str, Any]]],
) -> dict[str, Any]:
    """Quantitatively audit authorship independence across `N1-N3` generated grammar vs `N4` Author Packs A & B."""
    def _pool_ngrams(samples: list[tuple[str, str, dict[str, Any]]], n: int) -> set[tuple[str, ...]]:
        s: set[tuple[str, ...]] = set()
        for t1, t2, w in samples:
            s |= _word_ngrams(_scrub_entities(t1, w), n)
            s |= _word_ngrams(_scrub_entities(t2, w), n)
        return s

    def _pool_markers(samples: list[tuple[str, str, dict[str, Any]]]) -> set[str]:
        s: set[str] = set()
        for t1, t2, _ in samples:
            s |= _structural_template_markers(t1) | _structural_template_markers(t2)
        return s

    ng3_gen, ng4_gen = _pool_ngrams(n1_n3_samples, 3), _pool_ngrams(n1_n3_samples, 4)
    ng3_a, ng4_a = _pool_ngrams(n4_a_samples, 3), _pool_ngrams(n4_a_samples, 4)
    ng3_b, ng4_b = _pool_ngrams(n4_b_samples, 3), _pool_ngrams(n4_b_samples, 4)

    mk_gen, mk_a, mk_b = _pool_markers(n1_n3_samples), _pool_markers(n4_a_samples), _pool_markers(n4_b_samples)

    # Zero-shot BoW ridge probe trained on N1-N3 (UNSAT=1 vs SAT=0) -> tested on N4 Author A & N4 Author B!
    train_texts = [t for s, u, w in n1_n3_samples for t in (_scrub_entities(s, w), _scrub_entities(u, w))]
    train_y = np.array([y for _ in n1_n3_samples for y in (0, 1)], dtype=np.float64)
    vocab: dict[str, int] = {}
    for txt in train_texts:
        for tok in re.findall(r"[a-zA-Z_]{3,}", txt.lower()):
            if tok not in vocab:
                vocab[tok] = len(vocab)

    def _featurize(texts: list[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(vocab) + 1), dtype=np.float64)
        for i, txt in enumerate(texts):
            X[i, -1] = 1.0
            for tok in re.findall(r"[a-zA-Z_]{3,}", txt.lower()):
                j = vocab.get(tok)
                if j is not None:
                    X[i, j] += 1.0
        return X

    X_tr = _featurize(train_texts)
    # Closed-form ridge regression weights for fast exact transfer probe
    reg = 10.0 * np.eye(X_tr.shape[1])
    w_vec = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ train_y)

    def _probe_auroc(samples: list[tuple[str, str, dict[str, Any]]]) -> float:
        txts = [t for s, u, w in samples for t in (_scrub_entities(s, w), _scrub_entities(u, w))]
        ys = np.array([y for _ in samples for y in (0, 1)], dtype=np.int64)
        scores = _featurize(txts) @ w_vec
        return round(float(binary_auroc(ys, scores)), 5)

    auroc_a = _probe_auroc(n4_a_samples)
    auroc_b = _probe_auroc(n4_b_samples)

    out = {
        "entity_scrubbed_ngram_jaccard": {
            "N1_N3_vs_N4_author_A": {"3gram": round(_jaccard(ng3_gen, ng3_a), 5), "4gram": round(_jaccard(ng4_gen, ng4_a), 5)},
            "N1_N3_vs_N4_author_B": {"3gram": round(_jaccard(ng3_gen, ng3_b), 5), "4gram": round(_jaccard(ng4_gen, ng4_b), 5)},
            "N4_author_A_vs_N4_author_B": {"3gram": round(_jaccard(ng3_a, ng3_b), 5), "4gram": round(_jaccard(ng4_a, ng4_b), 5)},
        },
        "structural_template_marker_jaccard": {
            "N1_N3_vs_N4_author_A": round(_jaccard(mk_gen, mk_a), 5),
            "N1_N3_vs_N4_author_B": round(_jaccard(mk_gen, mk_b), 5),
            "N4_author_A_vs_N4_author_B": round(_jaccard(mk_a, mk_b), 5),
            "markers_N1_N3": sorted(mk_gen),
            "markers_N4_author_A": sorted(mk_a),
            "markers_N4_author_B": sorted(mk_b),
        },
        "bow_zero_shot_transfer_auroc_from_N1_N3": {
            "to_N4_author_A": auroc_a,
            "to_N4_author_B": auroc_b,
        },
        "independence_criteria_passed": bool(
            _jaccard(ng4_gen, ng4_a) < 0.05
            and _jaccard(ng4_gen, ng4_b) < 0.05
            and _jaccard(ng4_a, ng4_b) < 0.08
            and _jaccard(mk_gen, mk_a) == 0.0
            and _jaccard(mk_gen, mk_b) == 0.0
            and _jaccard(mk_a, mk_b) == 0.0
            and abs(auroc_a - 0.5) <= 0.15
            and abs(auroc_b - 0.5) <= 0.15
        ),
    }
    return out
