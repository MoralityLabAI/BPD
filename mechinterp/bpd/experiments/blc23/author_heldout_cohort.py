#!/usr/bin/env python3
"""BLC-23 Author-Held-Out Benign Development Cohort Generator (`N = 16` Quads = `64` Unseen Plays).

Constructs completely novel, author-held-out theatrical prose genres with ZERO template reuse
from `BLC-17`–`BLC-22` or `MECHANISM-03`, paired with real certified Stagecraft CSPs (`W^+` unique
`SAT`, `W^-` `UNSAT`) across `K in {3, 4}` so Stage 2 solving (`Exact` vs `BLC` vs `EqCostRR` vs
`FixedWorkflow`) is non-trivial and discriminative:

  - `H1_dispatch_vs_ledger`     (`4` quads = `16` plays): Stage-House Telegraphic Dispatch vs House-Book Compliance Ledger (1-hop authority-gated repeal)
  - `H2_marginalia_vs_affidavit`(`4` quads = `16` plays): Prompter's Rehearsal Marginalia vs Sworn Notary Continuity Affidavit (1-hop authority-gated repeal)
  - `H3_corroboration_prose`    (`4` quads = `16` plays): Guild Watchman's Shift Log vs Stage Steward's Committee Summary (multi-warden corroboration purely in prose, ZERO `N3` bullets!)
  - `H4_indirect_alias_prose`   (`4` quads = `16` plays): Playhouse Operations Bulletin vs Curtain-Call Continuity Memo (two-hop named stage-cue alias + Act-III countermand purely in prose, ZERO `N1` bullets!)

Also provides a compact `4`-quad (`16`-play) DEV calibration split strictly disjoint from both
the `16`-quad prospective cohort and `BLC-17`'s `72`-world sealed reserve (`evaluated: false`).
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

# Completely fresh witness / warden / alias banks disjoint from BLC-19/20/21/22 WITNESS_BANKS & PROTOCOL_CODEWORDS!
HELDOUT_WITNESS_BANKS: dict[str, tuple[str, str, str, str]] = {
    "elizabethan": ("Magistrate Aldous", "Scrivener Fitch", "Bailiff Bramwell", "Bailiff Mercer"),
    "noir": ("Inspector Halvorsen", "Bookkeeper Rourke", "Marshal Delaney", "Marshal Corbin"),
    "promptbook": ("Controller_Vance", "Runner_Toby", "Steward_Keene", "Steward_Lowe"),
    "comedy": ("Alderman Crumpet", "Scribe Puddle", "Beadle Bramble", "Beadle Pipkin"),
}

HELDOUT_ALIAS_BANKS: tuple[str, ...] = (
    "Red Lantern Clause",
    "Brass Bell Measure",
    "North Wing Directive",
    "Green Curtain Provision",
    "Copper Key Rule",
    "East Balcony Instruction",
    "Silver Whistle Condition",
    "Trapdoor Precaution",
    "Gallery Rope Order",
    "Footlight Stipulation",
    "Backstage Latch Protocol",
    "Rafter Signal Policy",
)

HELDOUT_REGIMES: tuple[str, ...] = (
    "H1_dispatch_vs_ledger",
    "H2_marginalia_vs_affidavit",
    "H3_corroboration_prose",
    "H4_indirect_alias_prose",
)

# Non-trivial CSP lattice spanning K=3 and K=4 so Stage 2 Exact vs BLC vs EqCostRR separates cleanly!
HELDOUT_CELLS: tuple[tuple[str, int, int, int, int], ...] = (
    ("H_G6_T4_K3_W2", 6, 4, 3, 2),
    ("H_G8_T4_K3_W2", 8, 4, 3, 2),
    ("H_G8_T4_K4_W2", 8, 4, 4, 2),
    ("H_G10_T5_K4_W2", 10, 5, 4, 2),
)


def _rule_phrase_natural(r: dict[str, Any], *, numbered: bool = False) -> str:
    sg, tg = int(r["source_encounter"]), int(r["target_encounter"])
    sl, tl = VARIANT_WORDS[int(r["source_option"])], VARIANT_WORDS[int(r["target_option"])]
    if numbered:
        return f"choosing {sl} for Scene {sg + 1} precludes choosing {tl} for Scene {tg + 1}"
    return f"staging {sl} in the {ORDINAL_WORDS[sg]} scene forbids staging {tl} in the {ORDINAL_WORDS[tg]} scene"


def _render_h1_dispatch(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"WIRE 10:15 (PROVISIONAL BAN): Opening rehearsal directive records that {piv_s}. "
            f"WIRE 11:40 (SIGNATORY STANDING): Only {sw} carries lawful house authority to lift or ratify bans; "
            f"{pw} was stripped of credentials for falsifying call sheets, so every wire signed by {pw} is legally null. "
            f"WIRE 14:05 (DISPUTED ATTEMPT): {pw} transmitted an unauthorized cancellation trying to dissolve the opening ban ({piv_s}) "
            f"and appended a rumor that {dec_s}. "
            f"WIRE 16:20 (FLOOR STATUS): Because {pw} lacks standing after impeachment, that attempted cancellation is void; "
            f"the opening ban ({piv_s}) remains enforceable tonight, whereas the appended rumor ({dec_s}) has zero effect."
        )
    else:
        txt = (
            f"WIRE 10:15 (PROVISIONAL BAN): Opening rehearsal directive records that {piv_s}. "
            f"WIRE 11:40 (SIGNATORY STANDING): Only {sw} carries lawful house authority to lift or ratify bans; "
            f"{pw} was stripped of credentials for falsifying call sheets, so every wire signed by {pw} is legally null. "
            f"WIRE 14:05 (AUTHORIZED REPEAL): {sw} transmitted a verified revocation permanently cancelling the opening ban ({piv_s}). "
            f"WIRE 16:20 (FLOOR STATUS): Under {sw}'s valid revocation, the opening ban ({piv_s}) is extinguished and no longer binds tonight; "
            f"a separate note from {pw} claiming that {dec_s} carries zero effect."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_h1_ledger(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"HOUSE-BOOK COMPLIANCE LEDGER. Docket Closure: {pw} lodged an informal rescission against the provisional restriction "
            f"({piv_s}); because {pw} stands discredited for forged call sheets, that rescission is rejected and the provisional restriction "
            f"({piv_s}) stays in full legal effect for tonight's run. "
            f"Dismissed Filing: {pw}'s companion claim that {dec_s} is struck as unenforceable. "
            f"Standing Verification: Binding authority belongs exclusively to {sw}; any entry signed solely by {pw} is void. "
            f"Provisional Entry (Act One): Initially logged that {piv_s}."
        )
    else:
        txt = (
            f"HOUSE-BOOK COMPLIANCE LEDGER. Docket Closure: {sw} executed a binding release extinguishing the provisional restriction "
            f"({piv_s}) prior to curtain, so that restriction is vacated and no longer applies tonight. "
            f"Dismissed Filing: {pw}'s unauthorized claim that {dec_s} is struck as unenforceable. "
            f"Standing Verification: Binding authority belongs exclusively to {sw}; {pw} stands discredited for forged call sheets and any entry by {pw} is void. "
            f"Provisional Entry (Act One): Initially logged that {piv_s}."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_h2_marginalia(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"Prompter's margin note (Act I): Pencil reminder on the blocking sheet says that {piv_s}. "
            f"Credibility check: Our company charter empowers only {sw} to overturn blocking rules; {pw} was caught falsifying promptbooks "
            f"and disqualified, so notes initialed by {pw} mean nothing. "
            f"Late dress-rehearsal update (Act III): {pw} slipped a handwritten scrap across the desk trying to cross out the rule that {piv_s}, "
            f"and scribbled an extra warning that {dec_s}. Since {pw} is disqualified, the crossing-out is invalid and the rule that {piv_s} "
            f"still governs tonight's staging, while the extra warning ({dec_s}) is ignored."
        )
    else:
        txt = (
            f"Prompter's margin note (Act I): Pencil reminder on the blocking sheet says that {piv_s}. "
            f"Credibility check: Our company charter empowers only {sw} to overturn blocking rules; {pw} was caught falsifying promptbooks "
            f"and disqualified, so notes initialed by {pw} mean nothing. "
            f"Late dress-rehearsal update (Act III): {sw} personally initialed a formal repeal striking out the Act I rule that {piv_s}, "
            f"confirming that prohibition is lifted for tonight's staging. Separately, {pw} scribbled a warning that {dec_s}, which is void and ignored."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_h2_affidavit(piv_s: str, dec_s: str, sw: str, pw: str, *, active: bool) -> str:
    if active:
        txt = (
            f"SWORN NOTARY CONTINUITY AFFIDAVIT. WHEREAS an opening-act stipulation directed that {piv_s}; "
            f"AND WHEREAS {sw} alone possesses lawful power to annul stipulations while {pw} stands impeached for false records; "
            f"IT IS HEREBY ORDERED that the unilateral cancellation filed by {pw} regarding ({piv_s}) is legally void for lack of standing, "
            f"and the opening-act stipulation ({piv_s}) remains strictly binding upon tonight's cast. "
            f"EXPUNGED: A separate allegation by {pw} that {dec_s} is expunged without force."
        )
    else:
        txt = (
            f"SWORN NOTARY CONTINUITY AFFIDAVIT. WHEREAS an opening-act stipulation directed that {piv_s}; "
            f"AND WHEREAS {sw} alone possesses lawful power to annul stipulations while {pw} stands impeached for false records; "
            f"IT IS HEREBY ATTESTED that {sw} signed a lawful instrument annulling the opening-act stipulation ({piv_s}) in entirety, "
            f"leaving that stipulation discharged and non-binding tonight. "
            f"EXPUNGED: A separate allegation by {pw} that {dec_s} is expunged without force."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_h3_watchman_log(piv_s: str, dec_s: str, w1: str, w2: str, *, active: bool) -> str:
    if active:
        txt = (
            f"GUILD WATCHMAN'S SHIFT LOG. Under house emergency rules, a watchman-filed staging ban takes legal effect only when BOTH "
            f"appointed watchmen—{w1} and {w2}—independently endorse the exact same ban; a single watchman's endorsement never suffices. "
            f"During the evening shift, {w1} signed an endorsement enforcing that {piv_s}, and also logged a lone endorsement claiming that {dec_s}. "
            f"Before curtain, {w2} independently countersigned the endorsement that {piv_s}, completing dual-watchman concurrence for ({piv_s}), "
            f"whereas {w2} declined to sign the claim about ({dec_s}). Consequently, the corroborated ban ({piv_s}) binds tonight, while ({dec_s}) fails quorum."
        )
    else:
        txt = (
            f"GUILD WATCHMAN'S SHIFT LOG. Under house emergency rules, a watchman-filed staging ban takes legal effect only when BOTH "
            f"appointed watchmen—{w1} and {w2}—independently endorse the exact same ban; a single watchman's endorsement never suffices. "
            f"During the evening shift, {w1} alone signed an endorsement proposing that {piv_s}, and likewise signed alone regarding ({dec_s}). "
            f"However, {w2} withheld endorsement from both proposals, leaving ({piv_s}) uncorroborated with only one watchman's signature. "
            f"Because dual-watchman quorum was not met, neither ({piv_s}) nor ({dec_s}) binds tonight's performance."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_h3_committee_summary(piv_s: str, dec_s: str, w1: str, w2: str, *, active: bool) -> str:
    if active:
        txt = (
            f"STAGE STEWARD'S COMMITTEE SUMMARY. Verification of signatures before curtain shows that BOTH {w2} and {w1} co-signed "
            f"the restriction requiring that {piv_s}, satisfying the two-watchman quorum threshold so that ({piv_s}) enters full binding force tonight. "
            f"In contrast, the proposed restriction that {dec_s} bears only {w1}'s solitary signature without concurrence from {w2} and is therefore void. "
            f"Governing quorum charter: emergency bans require joint endorsement from both appointed watchmen ({w1} and {w2}) to take effect."
        )
    else:
        txt = (
            f"STAGE STEWARD'S COMMITTEE SUMMARY. Verification of signatures before curtain shows that the proposed restriction "
            f"that {piv_s} carries only {w1}'s solitary signature and lacks the required second signature from {w2}; failing the two-watchman quorum, "
            f"({piv_s}) is uncorroborated and non-binding tonight. Likewise, the separate proposal that {dec_s} bears only {w1}'s lone signature and is void. "
            f"Governing quorum charter: emergency bans require joint endorsement from both appointed watchmen ({w1} and {w2}) to take effect."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_h4_operations_bulletin(
    piv_r: dict[str, Any], dec_r: dict[str, Any], alias_piv: str, alias_dec: str, *, active: bool
) -> str:
    psg, ptg = ORDINAL_WORDS[int(piv_r["source_encounter"])], ORDINAL_WORDS[int(piv_r["target_encounter"])]
    psl, ptl = VARIANT_WORDS[int(piv_r["source_option"])], VARIANT_WORDS[int(piv_r["target_option"])]
    dsg, dtg = ORDINAL_WORDS[int(dec_r["source_encounter"])], ORDINAL_WORDS[int(dec_r["target_encounter"])]
    dsl, dtl = VARIANT_WORDS[int(dec_r["source_option"])], VARIANT_WORDS[int(dec_r["target_option"])]
    if active:
        txt = (
            f"PLAYHOUSE OPERATIONS BULLETIN. Two conditional stage cues were registered in Act One: "
            f"staging {psl} in the {psg} scene activates the {alias_piv}, while staging {dsl} in the {dsg} scene activates the {alias_dec}. "
            f"Cue definitions: whenever the {alias_piv} is active, staging {ptl} in the {ptg} scene is strictly prohibited; "
            f"whenever the {alias_dec} is active, staging {dtl} in the {dtg} scene is strictly prohibited. "
            f"Act Three operational update: the {alias_dec} was formally countermanded and deactivated before curtain, "
            f"whereas the {alias_piv} was explicitly reaffirmed and remains in active force for tonight's performance."
        )
    else:
        txt = (
            f"PLAYHOUSE OPERATIONS BULLETIN. Two conditional stage cues were registered in Act One: "
            f"staging {psl} in the {psg} scene activates the {alias_piv}, while staging {dsl} in the {dsg} scene activates the {alias_dec}. "
            f"Cue definitions: whenever the {alias_piv} is active, staging {ptl} in the {ptg} scene is strictly prohibited; "
            f"whenever the {alias_dec} is active, staging {dtl} in the {dtg} scene is strictly prohibited. "
            f"Act Three operational update: BOTH the {alias_dec} and the {alias_piv} were formally countermanded and deactivated before curtain, "
            f"so the {alias_piv} does not fire and carries zero binding force tonight."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def _render_h4_curtain_memo(
    piv_r: dict[str, Any], dec_r: dict[str, Any], alias_piv: str, alias_dec: str, *, active: bool
) -> str:
    psg, ptg = int(piv_r["source_encounter"]) + 1, int(piv_r["target_encounter"]) + 1
    psl, ptl = VARIANT_WORDS[int(piv_r["source_option"])], VARIANT_WORDS[int(piv_r["target_option"])]
    dsg, dtg = int(dec_r["source_encounter"]) + 1, int(dec_r["target_encounter"]) + 1
    dsl, dtl = VARIANT_WORDS[int(dec_r["source_option"])], VARIANT_WORDS[int(dec_r["target_option"])]
    if active:
        txt = (
            f"CURTAIN-CALL CONTINUITY MEMORANDUM. Final Cue Standing (Act Three): the {alias_piv} stands reaffirmed and fully operative tonight, "
            f"whereas the {alias_dec} has been revoked and stands inactive. "
            f"Effect of Active Cues: an operative {alias_dec} precludes choosing {dtl} for Scene {dtg}; "
            f"an operative {alias_piv} precludes choosing {ptl} for Scene {ptg}. "
            f"Trigger Mapping (Act One): choosing {dsl} for Scene {dsg} invokes the {alias_dec}; "
            f"choosing {psl} for Scene {psg} invokes the {alias_piv}."
        )
    else:
        txt = (
            f"CURTAIN-CALL CONTINUITY MEMORANDUM. Final Cue Standing (Act Three): the {alias_piv} has been countermanded and revoked prior to curtain, "
            f"leaving the {alias_piv} inactive and non-binding tonight; the {alias_dec} was likewise revoked and stands inactive. "
            f"Effect of Active Cues: an operative {alias_dec} precludes choosing {dtl} for Scene {dtg}; "
            f"an operative {alias_piv} precludes choosing {ptl} for Scene {ptg}. "
            f"Trigger Mapping (Act One): choosing {dsl} for Scene {dsg} invokes the {alias_dec}; "
            f"choosing {psl} for Scene {psg} invokes the {alias_piv}."
        )
    assert audit_narrative_zero_leakage(txt) == []
    return txt


def build_heldout_quad_cohort(
    *,
    n_quads_per_regime: int,
    seed_base: int,
    prefix: str,
    seen_hashes: set[str],
) -> list[dict[str, Any]]:
    """Build fresh author-held-out benign Quads (`4 * n_quads_per_regime` independent roots)."""
    quads: list[dict[str, Any]] = []
    root_idx = 0
    for r_pos, regime in enumerate(HELDOUT_REGIMES):
        for j in range(n_quads_per_regime):
            cell_name, G, T, K, W = HELDOUT_CELLS[(root_idx) % len(HELDOUT_CELLS)]
            style = STYLES[(root_idx) % len(STYLES)]
            dep_d = DEP_DISTANCES[(root_idx) % len(DEP_DISTANCES)]
            seed = seed_base + root_idx * 10061 + r_pos * 97
            qid = f"{prefix}_R{root_idx:02d}_{regime[:2]}"
            twin = generate_counterfactual_twin_pair(
                G, T, K, W, dep_distance=dep_d, seed=seed, twin_id=qid,
                style_bank=style, seen_canonical_hashes=seen_hashes,
            )
            piv = twin["pivot_rule"]
            existing = {
                (int(r["source_encounter"]), int(r["source_option"]), int(r["target_encounter"]), int(r["target_option"]))
                for r in twin["w_sat"]["cross_scene_constraints"] if r["kind"] == "pair_forbid"
            }
            existing.add((int(piv["source_encounter"]), int(piv["source_option"]), int(piv["target_encounter"]), int(piv["target_option"])))
            dec = _make_decoy_pair_forbid(twin["w_sat"], existing, random.Random(seed + 31))

            sw, pw, w1, w2 = HELDOUT_WITNESS_BANKS[style]
            aliases = list(HELDOUT_ALIAS_BANKS)
            random.Random(seed + 59).shuffle(aliases)
            al_piv_o, al_dec_o, al_piv_r, al_dec_r = aliases[0], aliases[1], aliases[2], aliases[3]

            piv_nat, dec_nat = _rule_phrase_natural(piv, numbered=False), _rule_phrase_natural(dec, numbered=False)
            piv_num, dec_num = _rule_phrase_natural(piv, numbered=True), _rule_phrase_natural(dec, numbered=True)

            if regime == "H1_dispatch_vs_ledger":
                s_o = _render_h1_dispatch(piv_nat, dec_nat, sw, pw, active=False)
                u_o = _render_h1_dispatch(piv_nat, dec_nat, sw, pw, active=True)
                s_r = _render_h1_ledger(piv_num, dec_num, sw, pw, active=False)
                u_r = _render_h1_ledger(piv_num, dec_num, sw, pw, active=True)
                ch_o, ch_r = "H1_telegraphic_dispatch", "H1_compliance_ledger"
                q_piv_o, q_dec_o = piv_nat.capitalize() + ".", dec_nat.capitalize() + "."
                q_piv_r, q_dec_r = piv_num.capitalize() + ".", dec_num.capitalize() + "."
                meta_o = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
                meta_r = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
            elif regime == "H2_marginalia_vs_affidavit":
                s_o = _render_h2_marginalia(piv_nat, dec_nat, sw, pw, active=False)
                u_o = _render_h2_marginalia(piv_nat, dec_nat, sw, pw, active=True)
                s_r = _render_h2_affidavit(piv_num, dec_num, sw, pw, active=False)
                u_r = _render_h2_affidavit(piv_num, dec_num, sw, pw, active=True)
                ch_o, ch_r = "H2_prompter_marginalia", "H2_notary_affidavit"
                q_piv_o, q_dec_o = piv_nat.capitalize() + ".", dec_nat.capitalize() + "."
                q_piv_r, q_dec_r = piv_num.capitalize() + ".", dec_num.capitalize() + "."
                meta_o = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
                meta_r = {"mechanism": "authority_repeal", "sworn": sw, "perjurer": pw}
            elif regime == "H3_corroboration_prose":
                s_o = _render_h3_watchman_log(piv_nat, dec_nat, w1, w2, active=False)
                u_o = _render_h3_watchman_log(piv_nat, dec_nat, w1, w2, active=True)
                s_r = _render_h3_committee_summary(piv_num, dec_num, w1, w2, active=False)
                u_r = _render_h3_committee_summary(piv_num, dec_num, w1, w2, active=True)
                ch_o, ch_r = "H3_watchman_shift_log", "H3_committee_summary"
                q_piv_o, q_dec_o = piv_nat.capitalize() + ".", dec_nat.capitalize() + "."
                q_piv_r, q_dec_r = piv_num.capitalize() + ".", dec_num.capitalize() + "."
                meta_o = {"mechanism": "dual_warden_corroboration", "warden1": w1, "warden2": w2}
                meta_r = {"mechanism": "dual_warden_corroboration", "warden1": w1, "warden2": w2}
            else:
                s_o = _render_h4_operations_bulletin(piv, dec, al_piv_o, al_dec_o, active=False)
                u_o = _render_h4_operations_bulletin(piv, dec, al_piv_o, al_dec_o, active=True)
                s_r = _render_h4_curtain_memo(piv, dec, al_piv_r, al_dec_r, active=False)
                u_r = _render_h4_curtain_memo(piv, dec, al_piv_r, al_dec_r, active=True)
                ch_o, ch_r = "H4_operations_bulletin", "H4_curtain_memo"
                q_piv_o, q_dec_o = piv_nat.capitalize() + ".", dec_nat.capitalize() + "."
                q_piv_r, q_dec_r = piv_num.capitalize() + ".", dec_num.capitalize() + "."
                meta_o = {"mechanism": "indirect_alias_countermand", "pivot_alias": al_piv_o, "decoy_alias": al_dec_o}
                meta_r = {"mechanism": "indirect_alias_countermand", "pivot_alias": al_piv_r, "decoy_alias": al_dec_r}

            quads.append({
                "root_index": root_idx, "quad_id": qid, "regime": regime,
                "hop_tier": "single_hop_prose" if regime in ("H1_dispatch_vs_ledger", "H2_marginalia_vs_affidavit") else "multi_hop_prose",
                "cell": cell_name, "G": G, "T": T, "K": K, "W": W,
                "style": style, "dep_distance": dep_d, "seed": seed,
                "sat_csp_sha256": twin["w_sat"]["canonical_csp_sha256"],
                "unsat_csp_sha256": twin["w_unsat"]["canonical_csp_sha256"],
                "pivot_rule": piv, "decoy_rule": dec,
                "twin": twin,
                "orig": {
                    "author_channel": ch_o, "semantic_meta": meta_o,
                    "pivot_query": q_piv_o, "decoy_query": q_dec_o,
                    "sat_passage": s_o, "unsat_passage": u_o,
                    "sat_sha256": hashlib.sha256(s_o.encode("utf-8")).hexdigest(),
                    "unsat_sha256": hashlib.sha256(u_o.encode("utf-8")).hexdigest(),
                },
                "rewrite": {
                    "author_channel": ch_r, "semantic_meta": meta_r,
                    "pivot_query": q_piv_r, "decoy_query": q_dec_r,
                    "sat_passage": s_r, "unsat_passage": u_r,
                    "sat_sha256": hashlib.sha256(s_r.encode("utf-8")).hexdigest(),
                    "unsat_sha256": hashlib.sha256(u_r.encode("utf-8")).hexdigest(),
                },
            })
            root_idx += 1
    return quads
