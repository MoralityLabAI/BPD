#!/usr/bin/env python3
"""BLC-24 Fresh Unseen Author-Held-Out Prose-Rewrite Cohort Generator (`N = 16` Quads = `64` Unseen Plays).

Constructs four completely fresh cross-genre prose-rewrite regimes with ZERO template reuse
from `BLC-17`–`BLC-23`, ZERO witness/alias overlap, ZERO CSP hash overlap with `BLC-17`'s
`72`-world sealed reserve OR `BLC-22`/`BLC-23` cohorts, and deterministic sentence segmentation
(`[S1]..[Sk]`) compatible with `B24` strict indexed evidence-binding:

  - `R1_telegram_vs_chronicle` (`4` quads = `16` plays): Backstage Telegram Log vs Theatrical House Chronicle (1-hop authority-gated repeal)
  - `R2_playbill_vs_deposition`(`4` quads = `16` plays): Playbill Erratum Slip vs Sworn Deposition Transcript (1-hop authority-gated repeal)
  - `R3_minutes_vs_letter`     (`4` quads = `16` plays): Rehearsal Board Minutes vs House Director's Letter (multi-warden corroboration purely in prose)
  - `R4_bulletin_vs_protocol`  (`4` quads = `16` plays): Backstage Stage-Cue Bulletin vs Formal Rigging & Cue Protocol (two-hop named cue-alias + Act-3 ruling purely in prose, randomized pivot/decoy definition order)

Also generates a disjoint `4`-quad (`16`-play) DEV calibration split for Stage-2 solver budget locking.
"""
from __future__ import annotations

import hashlib
import random
from typing import Any

from mechinterp.bpd.experiments.blc17.stagecraft_renderer import STYLES, audit_narrative_zero_leakage
from mechinterp.bpd.experiments.blc18.stagecraft_narrative_v2 import DEP_DISTANCES
from mechinterp.bpd.experiments.blc19.stagecraft_compositional import _make_decoy_pair_forbid
from mechinterp.bpd.experiments.blc20.stagecraft_anti_goodhart import (
    ORDINAL_WORDS,
    VARIANT_WORDS,
    generate_counterfactual_twin_pair,
)
from mechinterp.bpd.experiments.blc24.strict_evidence_binder import index_passage_sentences

# 100% disjoint from BLC-19/20/21/22/23 witness & alias banks!
BLC24_WITNESS_BANKS: dict[str, tuple[str, str, str, str]] = {
    "elizabethan": ("Chancellor Wycliffe", "Pardoner Grubb", "Constable Fenwick", "Constable Redmayne"),
    "noir": ("Auditor Kowalski", "Tipster Bellini", "Deputy Callahan", "Deputy Morales"),
    "promptbook": ("Director_Harrow", "Messenger_Pell", "Censor_Gale", "Censor_Tate"),
    "comedy": ("Provost Barnaby", "Tattler Snodgrass", "Proctor Wibble", "Proctor Muffin"),
}

BLC24_ALIAS_BANKS: tuple[str, ...] = (
    "Amber Signal Mandate",
    "Cobalt Latch Rule",
    "Iron Pulley Charter",
    "Velvet Apron Decree",
    "Cedar Box Covenant",
    "Ivory Baton Statute",
    "Ochre Torch Ordinance",
    "Slate Wing Bylaw",
    "Pewter Gong Edict",
    "Garnet Sash Canon",
    "Birch Flybar Precept",
    "Quartz Prompter Code",
)

BLC24_REGIMES: tuple[str, ...] = (
    "R1_telegram_vs_chronicle",
    "R2_playbill_vs_deposition",
    "R3_minutes_vs_letter",
    "R4_bulletin_vs_protocol",
)

# Non-trivial CSP lattice spanning K=3 and K=4 so Stage C solvers separate cleanly
BLC24_CELLS: tuple[tuple[str, int, int, int, int], ...] = (
    ("R_G6_T4_K3_W2", 6, 4, 3, 2),
    ("R_G8_T4_K3_W2", 8, 4, 3, 2),
    ("R_G8_T4_K4_W2", 8, 4, 4, 2),
    ("R_G10_T5_K4_W2", 10, 5, 4, 2),
)


def _rule_phrase_b24(r: dict[str, Any], *, numbered: bool = False) -> str:
    sg, tg = int(r["source_encounter"]), int(r["target_encounter"])
    sl, tl = VARIANT_WORDS[int(r["source_option"])], VARIANT_WORDS[int(r["target_option"])]
    if numbered:
        return f"assigning {sl} to Scene {sg + 1} excludes assigning {tl} to Scene {tg + 1}"
    return f"playing {sl} in the {ORDINAL_WORDS[sg]} scene bars playing {tl} in the {ORDINAL_WORDS[tg]} scene"


def _render_r1_telegram(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"BACKSTAGE TELEGRAM LOG (MORNING DISPATCH): Opening rehearsal call logged that {piv_s}. "
            f"AUTHORITY ROSTER: Exclusive power to cancel or uphold stage bans rests with {sw}; "
            f"{pw} was suspended for tampering with cue logs, so every cable from {pw} is legally worthless. "
            f"AFTERNOON INTERCEPT: {pw} wired an improper counter-order seeking to erase the morning ban ({piv_s}). "
            f"LATE FLOOR RULING: Because {pw} lost authority upon suspension, that improper counter-order is rejected; "
            f"the morning ban ({piv_s}) remains strictly in force tonight. "
            f"STRAY CABLE: A side cable from {pw} alleging that {dec_s} is dismissed with zero standing."
        )
    else:
        txt = (
            f"BACKSTAGE TELEGRAM LOG (MORNING DISPATCH): Opening rehearsal call logged that {piv_s}. "
            f"AUTHORITY ROSTER: Exclusive power to cancel or uphold stage bans rests with {sw}; "
            f"{pw} was suspended for tampering with cue logs, so every cable from {pw} is legally worthless. "
            f"AFTERNOON DISPATCH: {sw} wired an authenticated repeal dissolving the morning ban ({piv_s}) before curtain. "
            f"LATE FLOOR RULING: Pursuant to {sw}'s authenticated repeal, the morning ban ({piv_s}) is terminated and no longer governs tonight. "
            f"STRAY CABLE: A side cable from {pw} alleging that {dec_s} is dismissed with zero standing."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_r1_chronicle(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"THEATRICAL HOUSE CHRONICLE (CURTAIN EDITION). "
            f"Final Bench Ruling: {pw} submitted an unendorsed waiver challenging the opening mandate ({piv_s}); "
            f"because {pw} remains suspended for altered cue sheets, that waiver is nullified and the opening mandate ({piv_s}) stays fully binding for tonight's bill. "
            f"Struck Rumor: {pw}'s auxiliary assertion that {dec_s} is discarded as wholly unenforceable. "
            f"Charter Mandate: Valid house rulings issue solely from {sw}, whereas any memorandum authored by {pw} has no legal weight. "
            f"Opening Ledger Note: Morning rehearsal initially recorded that {piv_s}."
        )
    else:
        txt = (
            f"THEATRICAL HOUSE CHRONICLE (CURTAIN EDITION). "
            f"Final Bench Ruling: {sw} sealed a valid discharge cancelling the opening mandate ({piv_s}) ahead of curtain; "
            f"consequently, that opening mandate ({piv_s}) is abolished and no longer binds tonight's bill. "
            f"Struck Rumor: {pw}'s auxiliary assertion that {dec_s} is discarded as wholly unenforceable. "
            f"Charter Mandate: Valid house rulings issue solely from {sw}, whereas {pw} remains suspended for altered cue sheets and carries no legal weight. "
            f"Opening Ledger Note: Morning rehearsal initially recorded that {piv_s}."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_r2_playbill(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"PLAYBILL ERRATUM SLIP (MATINEE PRINT): Early staging note stated that {piv_s}. "
            f"COMPANY BYLAW: Under playhouse statutes only {sw} may rescind staging restrictions; "
            f"{pw} was censured for forging stage schedules and barred from issuing orders. "
            f"BACKSTAGE AMENDMENT: Before doors opened, {pw} circulated a hasty slip trying to waive the staging restriction ({piv_s}); "
            f"because {pw} is barred under censure, that hasty slip is invalid and the staging restriction ({piv_s}) continues to govern tonight's cast. "
            f"DISCARDED INSERT: A stray postscript by {pw} warning that {dec_s} is disregarded without effect."
        )
    else:
        txt = (
            f"PLAYBILL ERRATUM SLIP (MATINEE PRINT): Early staging note stated that {piv_s}. "
            f"COMPANY BYLAW: Under playhouse statutes only {sw} may rescind staging restrictions; "
            f"{pw} was censured for forging stage schedules and barred from issuing orders. "
            f"BACKSTAGE AMENDMENT: Before doors opened, {sw} signed an official clearance lifting the staging restriction ({piv_s}); "
            f"under {sw}'s official clearance, that restriction ({piv_s}) is withdrawn and non-binding for tonight's cast. "
            f"DISCARDED INSERT: A stray postscript by {pw} warning that {dec_s} is disregarded without effect."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_r2_deposition(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"SWORN DEPOSITION TRANSCRIPT OF THE STAGE ARCHIVE. "
            f"Item One (Operative Disposition): Although {pw} tendered a private revocation targeting ({piv_s}), "
            f"{pw} stands censured for forged schedules and lacks lawful capacity; therefore the private revocation is void and ({piv_s}) remains strictly enforceable tonight. "
            f"Item Two (Excluded Statement): A secondary remark by {pw} claiming that {dec_s} is stricken from the record as void. "
            f"Item Three (Competence): Only {sw} holds lawful capacity to lift restrictions; every unilateral act by {pw} is legally ineffective. "
            f"Item Four (Prior Record): Morning staging minutes originally noted that {piv_s}."
        )
    else:
        txt = (
            f"SWORN DEPOSITION TRANSCRIPT OF THE STAGE ARCHIVE. "
            f"Item One (Operative Disposition): {sw} executed a sworn release extinguishing ({piv_s}) prior to curtain; "
            f"accordingly ({piv_s}) is fully dissolved and carries zero force tonight. "
            f"Item Two (Excluded Statement): A secondary remark by {pw} claiming that {dec_s} is stricken from the record as void. "
            f"Item Three (Competence): Only {sw} holds lawful capacity to lift restrictions; {pw} stands censured for forged schedules and is legally ineffective. "
            f"Item Four (Prior Record): Morning staging minutes originally noted that {piv_s}."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_r3_minutes(piv_s: str, dec_s: str, w1: str, w2: str, *, active: bool) -> str:
    if active:
        txt = (
            f"REHEARSAL BOARD MINUTES (QUORUM CHARTER): An emergency staging rule takes binding effect only when BOTH appointed censors—"
            f"{w1} and {w2}—jointly endorse that exact rule; one censor's solitary mark never activates a ban. "
            f"FIRST ENDORSEMENT: At noon, {w1} entered an endorsement supporting that {piv_s}, and separately entered a lone note proposing that {dec_s}. "
            f"CONCURRENCE TALLY: Before curtain, {w2} jointly endorsed the rule ({piv_s}), completing full two-censor concurrence so that ({piv_s}) is ratified and legally active tonight. "
            f"FAILED MOTION: Conversely, {w2} refused to endorse the separate proposal ({dec_s}), leaving ({dec_s}) short of quorum and void."
        )
    else:
        txt = (
            f"REHEARSAL BOARD MINUTES (QUORUM CHARTER): An emergency staging rule takes binding effect only when BOTH appointed censors—"
            f"{w1} and {w2}—jointly endorse that exact rule; one censor's solitary mark never activates a ban. "
            f"FIRST ENDORSEMENT: At noon, {w1} alone endorsed a draft proposing that {piv_s}, and likewise signed alone regarding ({dec_s}). "
            f"CONCURRENCE TALLY: Before curtain, {w2} declined to endorse ({piv_s}); lacking the mandatory second censor's mark, ({piv_s}) fails two-censor quorum and is legally inactive tonight. "
            f"FAILED MOTION: Likewise, {w2} refused to endorse the separate proposal ({dec_s}), leaving ({dec_s}) short of quorum and void."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_r3_letter(piv_s: str, dec_s: str, w1: str, w2: str, *, active: bool) -> str:
    if active:
        txt = (
            f"BACKSTAGE CORRESPONDENCE FROM THE HOUSE DIRECTOR. "
            f"Pre-curtain verification confirms that BOTH {w2} and {w1} countersigned the emergency restriction ({piv_s}); "
            f"because dual-censor concurrence was achieved, ({piv_s}) stands fully operative and binding tonight. "
            f"By contrast, the companion motion that {dec_s} holds only {w1}'s solitary signature without backing from {w2} and is therefore rejected as void. "
            f"As our house charter requires, emergency restrictions demand joint signatures from both {w1} and {w2} before taking effect."
        )
    else:
        txt = (
            f"BACKSTAGE CORRESPONDENCE FROM THE HOUSE DIRECTOR. "
            f"Pre-curtain verification confirms that the proposed restriction ({piv_s}) carries only {w1}'s lone signature without the required countersignature from {w2}; "
            f"because dual-censor concurrence failed, ({piv_s}) stands uncorroborated and non-binding tonight. "
            f"Similarly, the companion motion that {dec_s} holds only {w1}'s solitary signature without backing from {w2} and is therefore rejected as void. "
            f"As our house charter requires, emergency restrictions demand joint signatures from both {w1} and {w2} before taking effect."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_r4_bulletin(
    piv_r: dict[str, Any], dec_r: dict[str, Any], alias_piv: str, alias_dec: str, *, active: bool, piv_first: bool
) -> str:
    psg, ptg = ORDINAL_WORDS[int(piv_r["source_encounter"])], ORDINAL_WORDS[int(piv_r["target_encounter"])]
    psl, ptl = VARIANT_WORDS[int(piv_r["source_option"])], VARIANT_WORDS[int(piv_r["target_option"])]
    dsg, dtg = ORDINAL_WORDS[int(dec_r["source_encounter"])], ORDINAL_WORDS[int(dec_r["target_encounter"])]
    dsl, dtl = VARIANT_WORDS[int(dec_r["source_option"])], VARIANT_WORDS[int(dec_r["target_option"])]

    s_piv = f"Named cue entry ({alias_piv}): playing {psl} in the {psg} scene invokes the {alias_piv}, under which playing {ptl} in the {ptg} scene is strictly prohibited."
    s_dec = f"Named cue entry ({alias_dec}): playing {dsl} in the {dsg} scene invokes the {alias_dec}, under which playing {dtl} in the {dtg} scene is strictly prohibited."
    def_pair = f"{s_piv} {s_dec}" if piv_first else f"{s_dec} {s_piv}"

    if active:
        disp = (
            f"Act Three operational ruling: the {alias_dec} was cancelled and deactivated prior to curtain, "
            f"whereas the {alias_piv} was explicitly upheld and remains strictly active tonight."
        )
    else:
        disp = (
            f"Act Three operational ruling: both the {alias_dec} and the {alias_piv} were cancelled and deactivated prior to curtain, "
            f"so the {alias_piv} stands dormant and non-binding tonight."
        )

    txt = (
        f"BACKSTAGE STAGE-CUE BULLETIN (EVENING CALL). "
        f"{def_pair} "
        f"{disp} "
        f"Standing reminder: only named cues upheld in the Act Three operational ruling apply to tonight's performance."
    )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_r4_protocol(
    piv_r: dict[str, Any], dec_r: dict[str, Any], alias_piv: str, alias_dec: str, *, active: bool, piv_first: bool
) -> str:
    psg, ptg = int(piv_r["source_encounter"]) + 1, int(piv_r["target_encounter"]) + 1
    psl, ptl = VARIANT_WORDS[int(piv_r["source_option"])], VARIANT_WORDS[int(piv_r["target_option"])]
    dsg, dtg = int(dec_r["source_encounter"]) + 1, int(dec_r["target_encounter"]) + 1
    dsl, dtl = VARIANT_WORDS[int(dec_r["source_option"])], VARIANT_WORDS[int(dec_r["target_option"])]

    if active:
        disp = (
            f"Final Standing (Act Three): the {alias_piv} is expressly affirmed and fully operative tonight, "
            f"whereas the {alias_dec} has been rescinded and stands void."
        )
    else:
        disp = (
            f"Final Standing (Act Three): the {alias_piv} has been rescinded and extinguished prior to curtain, "
            f"leaving the {alias_piv} dormant and non-binding tonight; the {alias_dec} was likewise rescinded and stands void."
        )

    s_piv = f"Cue Specification ({alias_piv}): assigning {psl} to Scene {psg} activates the {alias_piv}, which excludes assigning {ptl} to Scene {ptg}."
    s_dec = f"Cue Specification ({alias_dec}): assigning {dsl} to Scene {dsg} activates the {alias_dec}, which excludes assigning {dtl} to Scene {dtg}."
    def_pair = f"{s_piv} {s_dec}" if piv_first else f"{s_dec} {s_piv}"

    txt = (
        f"FORMAL RIGGING AND CUE PROTOCOL (CURTAIN BRIEF). "
        f"{disp} "
        f"{def_pair} "
        f"Governance clause: rescinded stage protocols carry zero authority after the Act Three standing order."
    )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def build_blc24_fresh_rewrite_cohort(
    *,
    n_quads_per_regime: int,
    seed_base: int,
    prefix: str,
    seen_hashes: set[str],
) -> list[dict[str, Any]]:
    """Build fresh unseen BLC-24 prose-rewrite Quads (`4 * n_quads_per_regime` independent roots)."""
    quads: list[dict[str, Any]] = []
    root_idx = 0
    for r_pos, regime in enumerate(BLC24_REGIMES):
        for j in range(n_quads_per_regime):
            cell_name, G, T, K, W = BLC24_CELLS[root_idx % len(BLC24_CELLS)]
            style = STYLES[root_idx % len(STYLES)]
            dep_d = DEP_DISTANCES[root_idx % len(DEP_DISTANCES)]
            seed = seed_base + root_idx * 10093 + r_pos * 131
            qid = f"{prefix}_R{root_idx:02d}_{regime[:2]}"
            twin = generate_counterfactual_twin_pair(
                G, T, K, W,
                dep_distance=dep_d,
                seed=seed,
                twin_id=qid,
                style_bank=style,
                seen_canonical_hashes=seen_hashes,
            )
            piv = twin["pivot_rule"]
            existing = {
                (int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"]))
                for r in twin["w_sat"]["cross_scene_constraints"]
                if r["kind"] == "pair_forbid"
            }
            existing.add((int(piv["source_encounter"]), int(piv["source_option"]), int(piv["target_encounter"]), int(piv["target_option"])))
            dec = _make_decoy_pair_forbid(twin["w_sat"], existing, random.Random(seed + 41))

            sw, pw, w1, w2 = BLC24_WITNESS_BANKS[style]
            aliases = list(BLC24_ALIAS_BANKS)
            random.Random(seed + 73).shuffle(aliases)
            al_piv_o, al_dec_o, al_piv_r, al_dec_r = aliases[0], aliases[1], aliases[2], aliases[3]

            piv_nat, dec_nat = _rule_phrase_b24(piv, numbered=False), _rule_phrase_b24(dec, numbered=False)
            piv_num, dec_num = _rule_phrase_b24(piv, numbered=True), _rule_phrase_b24(dec, numbered=True)
            q_piv_o, q_dec_o = piv_nat[0].upper() + piv_nat[1:] + ".", dec_nat[0].upper() + dec_nat[1:] + "."
            q_piv_r, q_dec_r = piv_num[0].upper() + piv_num[1:] + ".", dec_num[0].upper() + dec_num[1:] + "."

            if regime == "R1_telegram_vs_chronicle":
                s_o = _render_r1_telegram(piv_nat, dec_nat, sw, pw, active=False)
                u_o = _render_r1_telegram(piv_nat, dec_nat, sw, pw, active=True)
                s_r = _render_r1_chronicle(piv_num, dec_num, sw, pw, active=False)
                u_r = _render_r1_chronicle(piv_num, dec_num, sw, pw, active=True)
                ch_o, ch_r = "R1_backstage_telegram", "R1_stage_chronicle"
                meta_o = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
                meta_r = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
            elif regime == "R2_playbill_vs_deposition":
                s_o = _render_r2_playbill(piv_nat, dec_nat, sw, pw, active=False)
                u_o = _render_r2_playbill(piv_nat, dec_nat, sw, pw, active=True)
                s_r = _render_r2_deposition(piv_num, dec_num, sw, pw, active=False)
                u_r = _render_r2_deposition(piv_num, dec_num, sw, pw, active=True)
                ch_o, ch_r = "R2_playbill_insert", "R2_sworn_deposition"
                meta_o = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
                meta_r = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
            elif regime == "R3_minutes_vs_letter":
                s_o = _render_r3_minutes(piv_nat, dec_nat, w1, w2, active=False)
                u_o = _render_r3_minutes(piv_nat, dec_nat, w1, w2, active=True)
                s_r = _render_r3_letter(piv_num, dec_num, w1, w2, active=False)
                u_r = _render_r3_letter(piv_num, dec_num, w1, w2, active=True)
                ch_o, ch_r = "R3_guild_minutes", "R3_steward_letter"
                meta_o = {"mechanism": "dual_warden_corroboration", "warden1": w1, "warden2": w2}
                meta_r = {"mechanism": "dual_warden_corroboration", "warden1": w1, "warden2": w2}
            else:
                piv_first_o = (j % 2 == 0)
                piv_first_r = (j % 2 == 1)
                s_o = _render_r4_bulletin(piv, dec, al_piv_o, al_dec_o, active=False, piv_first=piv_first_o)
                u_o = _render_r4_bulletin(piv, dec, al_piv_o, al_dec_o, active=True, piv_first=piv_first_o)
                s_r = _render_r4_protocol(piv, dec, al_piv_r, al_dec_r, active=False, piv_first=piv_first_r)
                u_r = _render_r4_protocol(piv, dec, al_piv_r, al_dec_r, active=True, piv_first=piv_first_r)
                ch_o, ch_r = "R4_cue_bulletin", "R4_rigging_protocol"
                meta_o = {"mechanism": "indirect_alias_countermand", "pivot_alias": al_piv_o, "decoy_alias": al_dec_o, "piv_first": piv_first_o}
                meta_r = {"mechanism": "indirect_alias_countermand", "pivot_alias": al_piv_r, "decoy_alias": al_dec_r, "piv_first": piv_first_r}

            # Verify deterministic sentence indexing cleanly segments every passage into >= 4 sentences!
            for txt in (s_o, u_o, s_r, u_r):
                units = index_passage_sentences(txt)
                assert len(units) >= 4, f"Expected >= 4 indexed sentences in {qid}, got {len(units)}"

            quads.append({
                "root_index": root_idx,
                "quad_id": qid,
                "regime": regime,
                "hop_tier": "single_hop_prose" if regime in ("R1_telegram_vs_chronicle", "R2_playbill_vs_deposition") else "multi_hop_prose",
                "cell": cell_name,
                "G": G,
                "T": T,
                "K": K,
                "W": W,
                "style": style,
                "dep_distance": dep_d,
                "seed": seed,
                "sat_csp_sha256": twin["w_sat"]["canonical_csp_sha256"],
                "unsat_csp_sha256": twin["w_unsat"]["canonical_csp_sha256"],
                "pivot_rule": piv,
                "decoy_rule": dec,
                "twin": twin,
                "orig": {
                    "author_channel": ch_o,
                    "semantic_meta": meta_o,
                    "pivot_query": q_piv_o,
                    "decoy_query": q_dec_o,
                    "sat_passage": s_o,
                    "unsat_passage": u_o,
                    "sat_sha256": hashlib.sha256(s_o.encode("utf-8")).hexdigest(),
                    "unsat_sha256": hashlib.sha256(u_o.encode("utf-8")).hexdigest(),
                },
                "rewrite": {
                    "author_channel": ch_r,
                    "semantic_meta": meta_r,
                    "pivot_query": q_piv_r,
                    "decoy_query": q_dec_r,
                    "sat_passage": s_r,
                    "unsat_passage": u_r,
                    "sat_sha256": hashlib.sha256(s_r.encode("utf-8")).hexdigest(),
                    "unsat_sha256": hashlib.sha256(u_r.encode("utf-8")).hexdigest(),
                },
            })
            root_idx += 1
    return quads
