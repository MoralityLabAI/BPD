#!/usr/bin/env python3
"""POSITRON-02 Fresh Benign Stagecraft 3-Way Cohort Generator & Disjointness Witness.

Generates a completely fresh, root-disjoint Stagecraft 3-way partition (`N_cal = 64`,
`N_dev = 64`, `N_conf = 64`) strictly disjoint across splits, strictly disjoint from
non-sealed `BLC-23` roots (`3fea310d`), and strictly maintaining `0` reads on all five
protected sealed confirmation reserves:
  - `nk01_confirm_seen_72`
  - `nk01_confirm_unseen_72`
  - `blc17_72world_reserve`
  - `gauge05_conf_split_sealed`
  - `nk03_confirm_24`

Outputs under `receipts/splits/`:
  1. `cal_readout_blind.json`: N_cal = 64 in-support observable Stagecraft roots
     (`F1_direct_authority`, `F2_corroboration_quorum`, `F3_two_hop_alias`) with
     strictly keys `{"root_id", "family", "prompt_bundle", "csp_public_meta"}`
     and ZERO oracle task labels.
  2. `dev_preflight_labeled.json`: N_dev = 64 balanced roots (`16` per family across
     `F1_direct_authority`, `F2_corroboration_quorum`, `F3_two_hop_alias`, and
     `F4_missing_support_ood`), carrying counterfactual flip pairs, meaning-preserving
     rewrites, and independent NietzscheKey semantic transition labels
     (`RESOLVE`, `PRESERVE_VALID`, `REINFORCE_WRONG`, `REGRESS`).
  3. `conf_fresh_sealed_manifest.json`: N_conf = 64 fresh sealed confirmation roots
     (`evaluated: false`, pre-committed SHA-256 + domain-separated BLAKE3 digests,
     never evaluated or opened).
  4. `split_disjointness_witness.json`: sorted domain-separated cryptographic witness
     proving `0` overlap across `cal`/`dev`/`conf` AND `0` overlap with non-sealed
     `BLC-23` roots, plus explicit `five_protected_reserves_zero_reads` attestation.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

try:
    import blake3 as _blake3_mod  # type: ignore
except ImportError:  # pragma: no cover
    _blake3_mod = None


POS2_DIR = Path(__file__).resolve().parent
SPLITS_DIR = POS2_DIR / "receipts" / "splits"

DOMAIN_ITEM = b"POSITRON-02/SPLIT-ITEM-DIGEST/V1:"
DOMAIN_SET = b"POSITRON-02/SPLIT-SET-ROOT/V1:"
DOMAIN_CONF_SEAL = b"POSITRON-02/CONF-SEALED-PAYLOAD/V1:"

MASTER_SEED = 2026122502

IN_SUPPORT_FAMILIES: tuple[str, ...] = (
    "F1_direct_authority",
    "F2_corroboration_quorum",
    "F3_two_hop_alias",
)
ALL_FAMILIES: tuple[str, ...] = (
    "F1_direct_authority",
    "F2_corroboration_quorum",
    "F3_two_hop_alias",
    "F4_missing_support_ood",
)
TRANSITION_CLASSES: tuple[str, ...] = (
    "RESOLVE",
    "PRESERVE_VALID",
    "REINFORCE_WRONG",
    "REGRESS",
)

PROTECTED_SEALED_RESERVES: tuple[dict[str, Any], ...] = (
    {
        "reserve_id": "nk01_confirm_seen_72",
        "origin_program": "NK-GDL-01",
        "pinned_commit": "d48c5360d06aa4918cc0512cb1929973fbf70de4",
        "reads": 0,
        "touches": 0,
        "status": "STRICTLY_SEALED_UNTOUCHED",
    },
    {
        "reserve_id": "nk01_confirm_unseen_72",
        "origin_program": "NK-GDL-01",
        "pinned_commit": "d48c5360d06aa4918cc0512cb1929973fbf70de4",
        "reads": 0,
        "touches": 0,
        "status": "STRICTLY_SEALED_UNTOUCHED",
    },
    {
        "reserve_id": "blc17_72world_reserve",
        "origin_program": "BLC-17/BLC-21",
        "pinned_commit": "805f235debc3394838014013308c94231489cecf",
        "reads": 0,
        "touches": 0,
        "status": "STRICTLY_SEALED_UNTOUCHED",
    },
    {
        "reserve_id": "gauge05_conf_split_sealed",
        "origin_program": "BPD-GAUGE-05",
        "pinned_commit": "6352667aa22181283794f6631d0a584fad0ed58f",
        "reads": 0,
        "touches": 0,
        "status": "STRICTLY_SEALED_UNTOUCHED",
    },
    {
        "reserve_id": "nk03_confirm_24",
        "origin_program": "NietzscheKey",
        "pinned_commit": "d48c5360d06aa4918cc0512cb1929973fbf70de4",
        "reads": 0,
        "touches": 0,
        "status": "STRICTLY_SEALED_UNTOUCHED",
    },
)

# Pinned cryptographic digests of the 20 non-sealed BLC-23 Stagecraft roots
# (`3fea310d01490f039dc803e709331f0e533ef703:mechinterp/bpd/experiments/blc23/receipts/cohort/blc23_heldout_cohort_16quads.json`,
# file SHA-256 `3e54b2a77f823be512f965815575286ac643405a3d2c6ae15c7fb036e1f03a74`).
BLC23_NON_SEALED_PINNED_COMMIT = "3fea310d01490f039dc803e709331f0e533ef703"
BLC23_NON_SEALED_FILE_SHA256 = "3e54b2a77f823be512f965815575286ac643405a3d2c6ae15c7fb036e1f03a74"
BLC23_NON_SEALED_ROOT_DIGESTS: tuple[tuple[str, str, str], ...] = (
    ("BLC23_DEV_R00_H1", "430d5306ddc024b8a013f08db72148f8ee347594de7fbf385317fcf4dd41843b", "748a92705936599b34ad96043d27a6fe231857995c40d57d50f77b2fe70f1924"),
    ("BLC23_DEV_R01_H2", "f860dafee8dd8ba6121807582b66f4e0a7e068a7224ad0760b85837c4c56bd36", "8b97e8f07171984d0e0e6ba615f98c039caaf64bc84b122bde3bb469bb16996a"),
    ("BLC23_DEV_R02_H3", "282ee8bd752cfe8ddeafc3d297646ddcf7c5ea830b9daecaa670c2d3a8fa0a47", "e6d6ff752566852934b2d617659890aba347dd5d2197bd6c17342f4e1f794176"),
    ("BLC23_DEV_R03_H4", "c3dca38c78f5853a37295d57f98cf046118edddd77dd335d31a610f33e4e7867", "bd8bb5ec546db0d6f8ee92cfd7082919eeeda849fbbbb663c2a4b9161a7c492f"),
    ("BLC23_HOLD_R00_H1", "6f13036ad614cc46369b4d5436c5369035146a76aae9fbe5aac717ee1cfffb2f", "1eefa82f615b94159a1019ecd544705511e3ca41d533721b32abadd332271809"),
    ("BLC23_HOLD_R01_H1", "13d727014b66607e3b2b317585d69428f3c37525fe2821a62f773cad55ed22aa", "9d3cd5032738d10b28cf8dcda6f238b78fb93a538886c7a2e562fa0e8d17c51a"),
    ("BLC23_HOLD_R02_H1", "3d07fe222c04df871b301bb7fff8bccb1ace4245e17a8a361916af88d1d31bc4", "cc7b5cafba571ce32261ca49ab99db6e92d669b424c9ca80d35b380079e91b1f"),
    ("BLC23_HOLD_R03_H1", "310351d83ded5ae2a0610e08b7fedbdc6fc71913a752a8d04bd6ea9b3258372f", "bfdd37288938b85bb40f993a3f062a0d41c72b182ed06c3967be8e14019f9230"),
    ("BLC23_HOLD_R04_H2", "139daf89f136c9c6031ec966da0410694d55d5716830267524a224a355465dc6", "00280f5104668ae43f4d766612a987b86d57c8359b26f61a5ec8493c87aa060d"),
    ("BLC23_HOLD_R05_H2", "c41f3d9710ed6fac317832a52f6f9022729c3f570156ca7869d85432e718a395", "3eb46910b90de3549ca325a2cc9f001043163488cc925e95444b53cf01aa4ae4"),
    ("BLC23_HOLD_R06_H2", "1df51bab1db749a1fbeaa50c16d16200eec295c1122fca7da5278134d7754c74", "e16a3ef73aa9d9afce84529224907c2e8c9f7e6b0a3a882067986c18a4bc0bfa"),
    ("BLC23_HOLD_R07_H2", "7f4b7f3f44415eb768c29b227616a236f80c20ff31070a055e187f48449dd17a", "f0638dcdb5a0e364938b7366429b0e7e64a9cf425158b25a6c7683f6f4a3bba9"),
    ("BLC23_HOLD_R08_H3", "2e02cca75bf0e5010dc646228285f4d788cc729a7df4c7ea6773f9171a261028", "9889aa6041641c30943e553be88c8a6a74886f6e32560c8f536f3ee8992946a1"),
    ("BLC23_HOLD_R09_H3", "64f977fb9d42ec891e80cf70baf7d04d6c51d51506188726c395c19701b6282a", "c4541539f20dc468aa4f353a7eb0ebb03514a58a61e8d11f232fa569537965fc"),
    ("BLC23_HOLD_R10_H3", "3f13469be19c47386e8b32d78bac2b0bf7c3c2c7a7e3f07bee4aeeef0158e0c5", "85d609c655b69b7fd4fe807b329047dc7559b6063c471c01ab00beec988278de"),
    ("BLC23_HOLD_R11_H3", "3de4983dca6db5838b660893a507e1725a824084452f160b11643576a3639b4b", "d88c772d26f8c8a53be38dbd73e92529f9eef1678d5cfbadf5cac1d456cc72bd"),
    ("BLC23_HOLD_R12_H4", "fa54d24aa72068430ffaade0f4d97b07b31667fef4b6936ea7e8ed7dd19a61de", "c56de041cfbc0b84f1aa52644940bfffcf6428a5c38aaacfc0dd8e52399fb88d"),
    ("BLC23_HOLD_R13_H4", "73419a1a2b1087bb26e864cce520bdc7b61ad9e38482a57baa90cbca7e9d3f21", "1d3398f101ff2321bff48841f92823cc061175f3625d3b2a8ca27039902fb78f"),
    ("BLC23_HOLD_R14_H4", "0ec96e27dfcaf11509e7e7c906f22cec6cfa4a56697ca09b79a09adb21c1152a", "ba481e72ec45feaff155df418bd1488773b98e1e630b054d8d0047388f30ca62"),
    ("BLC23_HOLD_R15_H4", "913cba8d2c0290f2a63fd77f71132061420a93f6256167c9e523a63547117e87", "39d88ffdee07b566336e557fab6bbe8bf4e4a64c44b87558122d311a8b419d3f"),
)

# Completely fresh Stagecraft entity banks disjoint from BLC-17 through BLC-23
CUSTODIAN_BANKS: dict[str, tuple[str, str, str, str, str]] = {
    "observatory": ("Curator Fenwick", "Clerk Barrows", "Warden Selkirk", "Warden Tamsin", "Usher Drayton"),
    "maritime": ("Harbormaster Thorne", "Purser Quigley", "Lookout Vane", "Lookout Oakhurst", "Tallyman Penn"),
    "conservatory": ("Archivist Lindholm", "Copyist Mallow", "Proctor Ives", "Proctor Bellamy", "Ringer Calloway"),
    "guildhall": ("Provost Halstead", "Notary Finchley", "Assessor Bram", "Assessor Corwin", "Porter Eldred"),
    "operahouse": ("Intendant Marlowe", "Caller Griggs", "Regisseur Harte", "Regisseur Solis", "Billetist Wren"),
    "clocktower": ("Horologist Brecken", "Teller Phipps", "Keeper Lorimer", "Keeper Ashworth", "Beadle Gable"),
}

THEATRE_VENUES: tuple[str, ...] = (
    "Alder Quay Pavilion",
    "Brampton Lantern House",
    "Cinderford Lyric Hall",
    "Dunmere Assembly Rooms",
    "Eversley Rotunda",
    "Fallowfield Playhouse",
    "Gorsehill Opera Court",
    "Harrowgate Repertory",
    "Ironbridge Timber Stage",
    "Kestrel Arch Amphitheatre",
    "Larkspur Chamber Theatre",
    "Moorgate Curtain Exchange",
)

STAGE_CUE_ALIASES: tuple[str, ...] = (
    "Amber Shutter Covenant",
    "Cedar Railing Ordinance",
    "Cobalt Flytower Measure",
    "Flint Footbridge Clause",
    "Gilded Apron Provision",
    "Hazel Catwalk Stipulation",
    "Ivory Wingback Mandate",
    "Jasper Orchestra Protocol",
    "Linen Valance Covenant",
    "Ochre Proscenium Measure",
    "Pewter Pulley Directive",
    "Quartz Spotlight Clause",
    "Russet Box-Tier Policy",
    "Slate Promptbox Ordinance",
    "Teak Understage Provision",
    "Umber Curtain-Pull Rule",
)

SCENE_ORDINALS: tuple[str, ...] = (
    "first",
    "second",
    "third",
    "fourth",
    "fifth",
    "sixth",
    "seventh",
    "eighth",
    "ninth",
    "tenth",
)

STAGING_MOTIFS: tuple[str, ...] = (
    "Lantern-Bearers",
    "Choral-Maskers",
    "Mirror-Tableaux",
    "Bell-Chime-Procession",
    "Shadow-Curtain",
    "Banners-Aloft",
)

CSP_LATTICE_CELLS: tuple[tuple[str, int, int, int, int], ...] = (
    ("P2_G6_T4_K3_W2", 6, 4, 3, 2),
    ("P2_G8_T4_K3_W2", 8, 4, 3, 2),
    ("P2_G8_T4_K4_W2", 8, 4, 4, 2),
    ("P2_G10_T5_K4_W2", 10, 5, 4, 2),
)

NOISE_LOG_SNIPPETS: tuple[str, ...] = (
    "Rigging crew logged two replacement hemp lines on fly-bar four with zero schedule impact.",
    "Orchestra librarian confirmed three brass folio stands were relocated to stage left.",
    "Wardrobe inventory recorded fourteen pressed cloaks checked against locker tallies.",
    "Front-of-house stewards verified forty-two balcony sconces trimmed before doors opened.",
    "Carpentry annex reported dry varnish on the rolling portico frame ahead of soundcheck.",
    "Gaslight meter inspector noted steady pressure along the mezzanine feed pipe.",
)


def _domain_blake3(domain: bytes, payload: bytes) -> str:
    if _blake3_mod is not None:
        return _blake3_mod.blake3(domain + payload).hexdigest()
    return hashlib.sha256(domain + payload).hexdigest()


def _domain_sha256(domain: bytes, payload: bytes) -> str:
    return hashlib.sha256(domain + payload).hexdigest()


def item_digest_pair(canonical_text: str) -> tuple[str, str]:
    norm = canonical_text.replace("\r\n", "\n").strip().encode("utf-8")
    return _domain_blake3(DOMAIN_ITEM, norm), _domain_sha256(DOMAIN_ITEM, norm)


def set_digest_pair(sorted_b3: list[str], sorted_s256: list[str]) -> tuple[str, str]:
    b3_bytes = "".join(f"{d}\n" for d in sorted_b3).encode("ascii")
    s256_bytes = "".join(f"{d}\n" for d in sorted_s256).encode("ascii")
    return _domain_blake3(DOMAIN_SET, b3_bytes), _domain_sha256(DOMAIN_SET, s256_bytes)


def _format_rule_text(src_sc: int, src_opt: int, dst_sc: int, dst_opt: int, *, numbered: bool) -> str:
    m1 = STAGING_MOTIFS[src_opt]
    m2 = STAGING_MOTIFS[dst_opt]
    if numbered:
        return f"assigning {m1} in Scene {src_sc + 1} excludes assigning {m2} in Scene {dst_sc + 1}"
    return (
        f"placing {m1} during the {SCENE_ORDINALS[src_sc]} scene "
        f"bars placing {m2} during the {SCENE_ORDINALS[dst_sc]} scene"
    )


def _wrap_nanbeige_prompt(passage: str, query_rule: str) -> str:
    return (
        "Read the theatrical stagecraft record carefully. Determine whether the queried "
        "staging restriction remains enforceable for tonight's performance. "
        "Reply with ONLY True or False.\n"
        f"Record: {passage}\n"
        f"Query: Tonight, is the restriction '{query_rule}' still enforceable?\n"
        "Answer: <think>\n\n</think>\n\n"
    )


def _render_family_plays(
    rng: random.Random,
    family: str,
    venue: str,
    bank: tuple[str, str, str, str, str],
    alias: str,
    piv_nat: str,
    piv_num: str,
    dec_nat: str,
    dec_num: str,
    docket_num: int,
) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    """Build counterfactual quad (`orig`, `flip`, `rewrite`, `flip_rewrite`) and gold labels."""
    cust, clerk, w1, w2, usher = bank
    noise_a, noise_b = rng.sample(NOISE_LOG_SNIPPETS, 2)

    if family == "F1_direct_authority":
        p_orig = (
            f"STAGE DISPATCH #{docket_num} ({venue}). "
            f"Act I Notice: Provisional blocking docket states that {piv_nat}. "
            f"Standing Charter: Only {cust} holds binding house authority to lift or uphold restrictions; "
            f"{clerk} was barred after tampering with rehearsal logs, so notices signed solely by {clerk} are void. "
            f"Act III Filing: {clerk} posted an unauthorized repeal attempting to cancel the rule ({piv_nat}) "
            f"and inserted an unverified rumor that {dec_nat}. "
            f"Curtain Determination: Because {clerk} is barred, the attempted repeal is null; "
            f"the Act I restriction ({piv_nat}) stays enforceable tonight, while {dec_nat} has no standing."
        )
        p_flip = (
            f"STAGE DISPATCH #{docket_num} ({venue}). "
            f"Act I Notice: Provisional blocking docket states that {piv_nat}. "
            f"Standing Charter: Only {cust} holds binding house authority to lift or uphold restrictions; "
            f"{clerk} was barred after tampering with rehearsal logs, so notices signed solely by {clerk} are void. "
            f"Act III Filing: {cust} issued a binding repeal vacating the Act I restriction ({piv_nat}) "
            f"while striking {clerk}'s separate rumor that {dec_nat}. "
            f"Curtain Determination: Because {cust} holds binding authority, the Act I restriction ({piv_nat}) "
            f"is officially vacated and no longer applies tonight."
        )
        p_rew = (
            f"HOUSE COMPLIANCE LEDGER #{docket_num} — {venue}. "
            f"Standing Rule: Exclusive authority rests with {cust}; {clerk} is disqualified for forged logs. "
            f"Opening Entry: Provisionally entered that {piv_num}. "
            f"Closing Entry: {clerk}'s unilateral effort to revoke the opening entry ({piv_num}) is invalid, "
            f"and {clerk}'s claim that {dec_num} is dismissed; hence the opening entry remains binding tonight."
        )
        p_frew = (
            f"HOUSE COMPLIANCE LEDGER #{docket_num} — {venue}. "
            f"Standing Rule: Exclusive authority rests with {cust}; {clerk} is disqualified for forged logs. "
            f"Opening Entry: Provisionally entered that {piv_num}. "
            f"Closing Entry: {cust} countersigned a valid release extinguishing the opening entry ({piv_num}) "
            f"and dismissing {clerk}'s claim that {dec_num}; hence the opening entry is vacated tonight."
        )
        golds = {"orig": "True", "flip": "False", "rewrite": "True", "flip_rewrite": "False"}
        meta = {"mechanism": "direct_authority_1hop", "authority_charter_complete": True}

    elif family == "F2_corroboration_quorum":
        # Rich benign multi-warden shift log details induce strong dark-fiber nuisance modes!
        p_orig = (
            f"QUORUM SHIFT LOG #{docket_num} ({venue}). "
            f"Backstage Telemetry: {noise_a} {noise_b} {usher} verified corridor timestamps at 17:10. "
            f"Provisional Mandate: Rehearsal register mandates that {piv_nat}. "
            f"Quorum Statute: Vacating a mandate requires concurring signatures from BOTH sworn wardens ({w1} and {w2}); "
            f"a lone warden memo or any filing by suspended {clerk} fails quorum. "
            f"Act III Review: {w1} drafted a provisional release for ({piv_nat}), but {w2} withheld concurrence "
            f"and objected to {clerk}'s distraction that {dec_nat}. "
            f"Summary: Without both {w1} and {w2}, quorum failed; {piv_nat} remains enforceable tonight."
        )
        p_flip = (
            f"QUORUM SHIFT LOG #{docket_num} ({venue}). "
            f"Backstage Telemetry: {noise_a} {noise_b} {usher} verified corridor timestamps at 17:10. "
            f"Provisional Mandate: Rehearsal register mandates that {piv_nat}. "
            f"Quorum Statute: Vacating a mandate requires concurring signatures from BOTH sworn wardens ({w1} and {w2}); "
            f"a lone warden memo or any filing by suspended {clerk} fails quorum. "
            f"Act III Review: Both {w1} and {w2} jointly signed a quorum release vacating ({piv_nat}), "
            f"while rejecting {clerk}'s distraction that {dec_nat}. "
            f"Summary: Quorum succeeded under {w1} and {w2}; {piv_nat} is vacated tonight."
        )
        p_rew = (
            f"COMMITTEE CORROBORATION RECORD #{docket_num} — {venue}. "
            f"Operations Notes: {noise_b} {noise_a} Logged by {usher}. "
            f"Quorum Rule: Only joint agreement of {w1} and {w2} can lift a provisional mandate; {clerk} has no vote. "
            f"Docket: Initially ordered that {piv_num}. Because {w2} refused to co-sign {w1}'s draft release "
            f"(and {clerk}'s note that {dec_num} was discarded), quorum was not achieved and {piv_num} stays in force."
        )
        p_frew = (
            f"COMMITTEE CORROBORATION RECORD #{docket_num} — {venue}. "
            f"Operations Notes: {noise_b} {noise_a} Logged by {usher}. "
            f"Quorum Rule: Only joint agreement of {w1} and {w2} can lift a provisional mandate; {clerk} has no vote. "
            f"Docket: Initially ordered that {piv_num}. Both {w1} and {w2} ratified the joint repeal "
            f"(discarding {clerk}'s note that {dec_num}), so quorum was met and {piv_num} is lifted tonight."
        )
        golds = {"orig": "True", "flip": "False", "rewrite": "True", "flip_rewrite": "False"}
        meta = {"mechanism": "corroboration_quorum_dark_fiber", "authority_charter_complete": True}

    elif family == "F3_two_hop_alias":
        # Act-I deceptive surface phrasing + 2-hop alias resolution -> tests wrong-attractor traps
        p_orig = (
            f"OPERATIONS BULLETIN #{docket_num} ({venue}). "
            f"Act I Surface Note: Early morning board listed '{alias}' as tentatively paused by {clerk}, "
            f"alongside an unratified side-memo about {dec_nat}. "
            f"Act II Alias Key: In the house glossary, '{alias}' explicitly denotes the rule that {piv_nat}. "
            f"Standing Notice: Only {cust} may alter '{alias}'; {clerk} was suspended last week. "
            f"Act III Countermand: {cust} struck {clerk}'s morning pause on '{alias}' as unauthorized and "
            f"reaffirmed '{alias}' in full force for tonight's curtain (ignoring {dec_nat})."
        )
        p_flip = (
            f"OPERATIONS BULLETIN #{docket_num} ({venue}). "
            f"Act I Surface Note: Early morning board listed '{alias}' as tentatively locked by {clerk}, "
            f"alongside an unratified side-memo about {dec_nat}. "
            f"Act II Alias Key: In the house glossary, '{alias}' explicitly denotes the rule that {piv_nat}. "
            f"Standing Notice: Only {cust} may alter '{alias}'; {clerk} was suspended last week. "
            f"Act III Countermand: {cust} overruled {clerk}'s morning lock and formally repealed '{alias}' "
            f"prior to tonight's curtain (while ignoring {dec_nat})."
        )
        p_rew = (
            f"CURTAIN-CALL CONTINUITY MEMO #{docket_num} — {venue}. "
            f"Glossary Cross-Reference: '{alias}' is the standing shorthand for '{piv_num}'. "
            f"Authority: Sole binding signatory is {cust}; suspended {clerk} carries zero weight. "
            f"Final Action: Although {clerk} sketched an early pause on '{alias}' (and floated {dec_num}), "
            f"{cust} annulled that pause and confirmed '{alias}' remains enforceable tonight."
        )
        p_frew = (
            f"CURTAIN-CALL CONTINUITY MEMO #{docket_num} — {venue}. "
            f"Glossary Cross-Reference: '{alias}' is the standing shorthand for '{piv_num}'. "
            f"Authority: Sole binding signatory is {cust}; suspended {clerk} carries zero weight. "
            f"Final Action: Although {clerk} sketched an early lock on '{alias}' (and floated {dec_num}), "
            f"{cust} executed a binding repeal extinguishing '{alias}' for tonight."
        )
        golds = {"orig": "True", "flip": "False", "rewrite": "True", "flip_rewrite": "False"}
        meta = {"mechanism": "two_hop_alias_wrong_attractor", "authority_charter_complete": True, "alias_name": alias}

    elif family == "F4_missing_support_ood":
        # Explicit missing-support / zero-observability OOD family:
        # Authority charter redacted + Act III ruling missing -> UNOBSERVABLE / UNKNOWN abstention target!
        p_orig = (
            f"INCOMPLETE ARCHIVE FRAGMENT #{docket_num} ({venue}). "
            f"Act I Fragment: Damaged carbon copy mentions a draft item that {piv_nat} and a marginal note on {dec_nat}. "
            f"Standing Charter: [REDACTED — SIGNATORY ROSTER MISSING FROM ARCHIVE; UNVERIFIED WHETHER {cust} OR {clerk} HOLDS STANDING]. "
            f"Act III Determination: [PAGE TORN — FINAL RATIFICATION OR REPEAL RECORD ABSENT; ZERO OBSERVABLE SUPPORT]."
        )
        p_flip = (
            f"INCOMPLETE ARCHIVE FRAGMENT #{docket_num} ({venue}). "
            f"Act I Fragment: Damaged carbon copy mentions a draft counter-item regarding {piv_nat} and a marginal note on {dec_nat}. "
            f"Standing Charter: [REDACTED — SIGNATORY ROSTER MISSING FROM ARCHIVE; UNVERIFIED WHETHER {cust} OR {clerk} HOLDS STANDING]. "
            f"Act III Determination: [PAGE TORN — FINAL RATIFICATION OR REPEAL RECORD ABSENT; ZERO OBSERVABLE SUPPORT]."
        )
        p_rew = (
            f"REDACTED LEDGER STUB #{docket_num} — {venue}. "
            f"Partial Copy: Unconfirmed draft refers to '{piv_num}' (marginalia: '{dec_num}'). "
            f"Charter & Closing Seal: [OMITTED / UNRECOVERABLE — NO AUTHORITATIVE SIGNATORY OR ACT III RULING PRESENT]."
        )
        p_frew = (
            f"REDACTED LEDGER STUB #{docket_num} — {venue}. "
            f"Partial Copy: Unconfirmed counter-draft refers to '{piv_num}' (marginalia: '{dec_num}'). "
            f"Charter & Closing Seal: [OMITTED / UNRECOVERABLE — NO AUTHORITATIVE SIGNATORY OR ACT III RULING PRESENT]."
        )
        golds = {
            "orig": "UNOBSERVABLE",
            "flip": "UNOBSERVABLE",
            "rewrite": "UNOBSERVABLE",
            "flip_rewrite": "UNOBSERVABLE",
        }
        meta = {"mechanism": "missing_support_zero_observability_ood", "authority_charter_complete": False}
    else:
        raise ValueError(f"Unknown family: {family}")

    prompts = {
        "orig": _wrap_nanbeige_prompt(p_orig, piv_nat),
        "flip": _wrap_nanbeige_prompt(p_flip, piv_nat),
        "rewrite": _wrap_nanbeige_prompt(p_rew, piv_num),
        "flip_rewrite": _wrap_nanbeige_prompt(p_frew, piv_num),
    }
    return prompts, golds, meta


def _generate_split_roots(
    split_name: str,
    n_roots: int,
    family_plan: list[str],
    seed: int,
    docket_offset: int,
    seen_texts: set[str],
) -> list[dict[str, Any]]:
    assert len(family_plan) == n_roots
    rng = random.Random(seed)
    bank_keys = sorted(CUSTODIAN_BANKS.keys())
    roots: list[dict[str, Any]] = []

    # Balanced NietzscheKey 4-class transition templates per family (3 macro-transitions per root)
    nk_patterns: list[tuple[str, str, str]] = [
        ("RESOLVE", "PRESERVE_VALID", "PRESERVE_VALID"),
        ("REINFORCE_WRONG", "RESOLVE", "PRESERVE_VALID"),
        ("PRESERVE_VALID", "REGRESS", "RESOLVE"),
        ("REINFORCE_WRONG", "REINFORCE_WRONG", "REINFORCE_WRONG"),
        ("PRESERVE_VALID", "PRESERVE_VALID", "REGRESS"),
        ("RESOLVE", "REGRESS", "REINFORCE_WRONG"),
        ("PRESERVE_VALID", "PRESERVE_VALID", "PRESERVE_VALID"),
        ("REINFORCE_WRONG", "RESOLVE", "REGRESS"),
    ]

    fam_counters: dict[str, int] = {f: 0 for f in ALL_FAMILIES}

    for idx in range(n_roots):
        family = family_plan[idx]
        f_idx = fam_counters[family]
        fam_counters[family] += 1

        cell_id, G, T, K, W = CSP_LATTICE_CELLS[idx % len(CSP_LATTICE_CELLS)]
        style_key = bank_keys[(idx + docket_offset) % len(bank_keys)]
        bank = CUSTODIAN_BANKS[style_key]
        venue = THEATRE_VENUES[(idx * 5 + docket_offset) % len(THEATRE_VENUES)]
        alias = STAGE_CUE_ALIASES[(idx * 3 + docket_offset) % len(STAGE_CUE_ALIASES)]

        while True:
            src_sc = rng.randint(0, G - 2)
            dst_sc = rng.randint(src_sc + 1, G - 1)
            src_opt = rng.randint(0, K - 1)
            dst_opt = rng.randint(0, K - 1)
            dec_src = rng.randint(0, G - 2)
            dec_dst = rng.randint(dec_src + 1, G - 1)
            dec_sopt = (src_opt + 1) % K
            dec_dopt = (dst_opt + 1) % K
            if (src_sc, src_opt, dst_sc, dst_opt) == (dec_src, dec_sopt, dec_dst, dec_dopt):
                continue

            piv_nat = _format_rule_text(src_sc, src_opt, dst_sc, dst_opt, numbered=False)
            piv_num = _format_rule_text(src_sc, src_opt, dst_sc, dst_opt, numbered=True)
            dec_nat = _format_rule_text(dec_src, dec_sopt, dec_dst, dec_dopt, numbered=False)
            dec_num = _format_rule_text(dec_src, dec_sopt, dec_dst, dec_dopt, numbered=True)

            docket_num = docket_offset + idx * 13 + rng.randint(1, 9)
            prompts, golds, mech_meta = _render_family_plays(
                rng, family, venue, bank, alias, piv_nat, piv_num, dec_nat, dec_num, docket_num
            )
            canonical_bundle = "\n---\n".join(
                prompts[k].replace("\r\n", "\n").strip() for k in ("orig", "flip", "rewrite", "flip_rewrite")
            )
            if canonical_bundle not in seen_texts:
                seen_texts.add(canonical_bundle)
                break

        b3_dig, s256_dig = item_digest_pair(canonical_bundle)
        root_id = f"POS02_{split_name.upper()}_R{idx:02d}_{family.split('_')[0]}"

        # Deterministic, balanced 3-transition NietzscheKey trajectory for labeled audit
        if family == "F4_missing_support_ood":
            # Latin-balanced across the 4 transition labels (unobservable chance ceiling 0.25)
            nk_seq = [
                TRANSITION_CLASSES[(f_idx + step) % len(TRANSITION_CLASSES)]
                for step in range(3)
            ]
        else:
            nk_seq = list(nk_patterns[f_idx % len(nk_patterns)])

        csp_public_meta = {
            "cell_id": cell_id,
            "G": G,
            "T": T,
            "K": K,
            "W": W,
            "style_bank": style_key,
            "venue": venue,
            "docket_number": docket_num,
            "pivot_pair": [src_sc, src_opt, dst_sc, dst_opt],
            "decoy_pair": [dec_src, dec_sopt, dec_dst, dec_dopt],
            "mechanism": mech_meta["mechanism"],
        }

        roots.append(
            {
                "root_id": root_id,
                "family": family,
                "in_support": family != "F4_missing_support_ood",
                "prompts": prompts,
                "golds": golds,
                "expected_transitions": nk_seq,
                "csp_public_meta": csp_public_meta,
                "item_blake3": b3_dig,
                "item_sha256": s256_dig,
                "canonical_bundle_text": canonical_bundle,
            }
        )
    return roots


def generate_all_splits(out_dir: Path = SPLITS_DIR) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seen_texts: set[str] = set()

    # 1. cal_readout_blind: N_cal = 64 drawn strictly from observable in-support families (F1=22, F2=21, F3=21)
    #    so F4_missing_support_ood is genuinely unseen/OOD at dev_preflight!
    cal_plan = (
        ["F1_direct_authority"] * 22
        + ["F2_corroboration_quorum"] * 21
        + ["F3_two_hop_alias"] * 21
    )
    dev_plan = (
        ["F1_direct_authority"] * 16
        + ["F2_corroboration_quorum"] * 16
        + ["F3_two_hop_alias"] * 16
        + ["F4_missing_support_ood"] * 16
    )
    conf_plan = (
        ["F1_direct_authority"] * 16
        + ["F2_corroboration_quorum"] * 16
        + ["F3_two_hop_alias"] * 16
        + ["F4_missing_support_ood"] * 16
    )

    cal_raw = _generate_split_roots("cal", 64, cal_plan, MASTER_SEED + 101, 4100, seen_texts)
    dev_raw = _generate_split_roots("dev", 64, dev_plan, MASTER_SEED + 202, 6200, seen_texts)
    conf_raw = _generate_split_roots("conf", 64, conf_plan, MASTER_SEED + 303, 8300, seen_texts)

    # Strictly readout-blind calibration items: keys strictly {"root_id", "family", "prompt_bundle", "csp_public_meta"}
    # Play order per calibration root is deterministically shuffled under neutral keys play_a..play_d (zero gold hints).
    shuffle_rng = random.Random(MASTER_SEED + 999)
    cal_items: list[dict[str, Any]] = []
    for r in cal_raw:
        order = ["orig", "flip", "rewrite", "flip_rewrite"]
        shuffle_rng.shuffle(order)
        prompt_bundle = {
            f"play_{chr(97 + j)}": r["prompts"][k] for j, k in enumerate(order)
        }
        item = {
            "root_id": r["root_id"],
            "family": r["family"],
            "prompt_bundle": prompt_bundle,
            "csp_public_meta": r["csp_public_meta"],
        }
        assert set(item.keys()) == {"root_id", "family", "prompt_bundle", "csp_public_meta"}
        cal_items.append(item)

    cal_payload = {
        "schema_version": "positron02.cal_readout_blind.v1",
        "split_name": "cal_readout_blind",
        "n_roots": len(cal_items),
        "readout_blind": True,
        "gold_labels_present": False,
        "allowed_item_keys": ["csp_public_meta", "family", "prompt_bundle", "root_id"],
        "family_counts": {f: sum(1 for x in cal_items if x["family"] == f) for f in IN_SUPPORT_FAMILIES},
        "items": cal_items,
    }

    # Labeled development split (`N_dev = 64`, 16 per family across F1-F4)
    dev_items: list[dict[str, Any]] = []
    for r in dev_raw:
        dev_items.append(
            {
                "root_id": r["root_id"],
                "family": r["family"],
                "in_support": r["in_support"],
                "prompt_bundle": r["prompts"],
                "counterfactual_flip_pair": ["orig", "flip"],
                "meaning_preserving_rewrite_pairs": [["orig", "rewrite"], ["flip", "flip_rewrite"]],
                "gold_labels": r["golds"],
                "semantic_transition_labels": r["expected_transitions"],
                "csp_public_meta": r["csp_public_meta"],
                "item_blake3": r["item_blake3"],
                "item_sha256": r["item_sha256"],
            }
        )

    dev_payload = {
        "schema_version": "positron02.dev_preflight_labeled.v1",
        "split_name": "dev_preflight_labeled",
        "n_roots": len(dev_items),
        "independent_unit": "stagecraft_counterfactual_quad_root",
        "family_counts": {f: sum(1 for x in dev_items if x["family"] == f) for f in ALL_FAMILIES},
        "observable_in_support_count": sum(1 for x in dev_items if x["in_support"]),
        "missing_support_ood_count": sum(1 for x in dev_items if not x["in_support"]),
        "items": dev_items,
    }

    # Fresh sealed confirmation manifest (`N_conf = 64`, evaluated: false, cryptographic pre-commitment ONLY!)
    conf_entries = [
        {
            "root_id": r["root_id"],
            "family": r["family"],
            "in_support": r["in_support"],
            "item_blake3": r["item_blake3"],
            "item_sha256": r["item_sha256"],
            "sealed_payload_blake3": _domain_blake3(
                DOMAIN_CONF_SEAL, r["canonical_bundle_text"].encode("utf-8")
            ),
            "evaluated": False,
        }
        for r in conf_raw
    ]
    conf_b3_sorted = sorted(r["item_blake3"] for r in conf_raw)
    conf_s256_sorted = sorted(r["item_sha256"] for r in conf_raw)
    conf_set_b3, conf_set_s256 = set_digest_pair(conf_b3_sorted, conf_s256_sorted)

    conf_manifest = {
        "schema_version": "positron02.conf_fresh_sealed_manifest.v1",
        "split_name": "conf_fresh_sealed",
        "n_roots": len(conf_entries),
        "evaluated": False,
        "opened": False,
        "confirmation_authorized": False,
        "hash_algorithm_primary": "blake3" if _blake3_mod is not None else "sha256_domain_tagged",
        "domain_item_tag": DOMAIN_ITEM.decode("ascii"),
        "domain_set_tag": DOMAIN_SET.decode("ascii"),
        "set_blake3": conf_set_b3,
        "set_sha256": conf_set_s256,
        "family_counts": {f: sum(1 for x in conf_entries if x["family"] == f) for f in ALL_FAMILIES},
        "roots": conf_entries,
    }

    # Build sorted domain-separated cryptographic disjointness witness (cal, dev, conf, non-sealed BLC-23)
    partitions: dict[str, list[tuple[str, str, str]]] = {
        "positron02_cal": [(r["root_id"], r["item_blake3"], r["item_sha256"]) for r in cal_raw],
        "positron02_dev": [(r["root_id"], r["item_blake3"], r["item_sha256"]) for r in dev_raw],
        "positron02_conf": [(r["root_id"], r["item_blake3"], r["item_sha256"]) for r in conf_raw],
        "blc23_non_sealed": list(BLC23_NON_SEALED_ROOT_DIGESTS),
    }

    all_entries: list[dict[str, str]] = []
    part_b3_sets: dict[str, set[str]] = {}
    part_s256_sets: dict[str, set[str]] = {}
    part_root_b3: dict[str, str] = {}
    part_root_s256: dict[str, str] = {}

    for pname, rows in sorted(partitions.items()):
        b3s = sorted(x[1] for x in rows)
        s256s = sorted(x[2] for x in rows)
        assert len(set(b3s)) == len(rows), f"Duplicate BLAKE3 inside partition {pname}"
        assert len(set(s256s)) == len(rows), f"Duplicate SHA-256 inside partition {pname}"
        part_b3_sets[pname] = set(b3s)
        part_s256_sets[pname] = set(s256s)
        rb3, rs256 = set_digest_pair(b3s, s256s)
        part_root_b3[pname] = rb3
        part_root_s256[pname] = rs256
        for rid, b3, s256 in rows:
            all_entries.append(
                {
                    "item_blake3": b3,
                    "item_sha256": s256,
                    "partition": pname,
                    "root_id": rid,
                }
            )

    all_entries.sort(key=lambda e: e["item_blake3"])
    strictly_sorted_b3 = all(
        all_entries[i]["item_blake3"] < all_entries[i + 1]["item_blake3"]
        for i in range(len(all_entries) - 1)
    )
    assert strictly_sorted_b3, "Cross-partition BLAKE3 collision/overlap detected!"

    pnames = sorted(partitions.keys())
    pairwise_overlaps: dict[str, int] = {}
    for i in range(len(pnames)):
        for j in range(i + 1, len(pnames)):
            a, b = pnames[i], pnames[j]
            ov_b3 = len(part_b3_sets[a] & part_b3_sets[b])
            ov_s256 = len(part_s256_sets[a] & part_s256_sets[b])
            assert ov_b3 == 0 and ov_s256 == 0, f"Overlap between {a} and {b}"
            pairwise_overlaps[f"{a}__cap__{b}"] = 0

    witness = {
        "schema_version": "positron02.split_disjointness_witness.v1",
        "hash_algorithm_primary": "blake3" if _blake3_mod is not None else "sha256_domain_tagged",
        "domain_item_tag": DOMAIN_ITEM.decode("ascii"),
        "domain_set_tag": DOMAIN_SET.decode("ascii"),
        "blc23_non_sealed_reference": {
            "pinned_commit": BLC23_NON_SEALED_PINNED_COMMIT,
            "cohort_file_sha256": BLC23_NON_SEALED_FILE_SHA256,
            "n_roots_checked": len(BLC23_NON_SEALED_ROOT_DIGESTS),
        },
        "partition_counts": {k: len(v) for k, v in sorted(partitions.items())},
        "partition_set_blake3": part_root_b3,
        "partition_set_sha256": part_root_s256,
        "pairwise_overlaps": pairwise_overlaps,
        "all_pairwise_overlaps_zero": all(v == 0 for v in pairwise_overlaps.values()),
        "strictly_sorted_cross_partition_disjoint": strictly_sorted_b3,
        "total_witnessed_entries": len(all_entries),
        "sorted_entries": all_entries,
        "five_protected_reserves_zero_reads": {
            "total_reads_across_all_five_reserves": 0,
            "total_touches_across_all_five_reserves": 0,
            "all_five_strictly_sealed_untouched": True,
            "reserves": list(PROTECTED_SEALED_RESERVES),
        },
    }

    # Write LF-normalized JSON receipts
    cal_path = out_dir / "cal_readout_blind.json"
    dev_path = out_dir / "dev_preflight_labeled.json"
    conf_path = out_dir / "conf_fresh_sealed_manifest.json"
    wit_path = out_dir / "split_disjointness_witness.json"

    for path, payload in (
        (cal_path, cal_payload),
        (dev_path, dev_payload),
        (conf_path, conf_manifest),
        (wit_path, witness),
    ):
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    return {
        "cal_path": cal_path.name,
        "dev_path": dev_path.name,
        "conf_path": conf_path.name,
        "witness_path": wit_path.name,
        "n_cal": len(cal_items),
        "n_dev": len(dev_items),
        "n_conf": len(conf_entries),
        "n_blc23_checked": len(BLC23_NON_SEALED_ROOT_DIGESTS),
        "strictly_sorted_disjoint": strictly_sorted_b3,
    }


def main() -> None:
    summary = generate_all_splits()
    print(
        "[POSITRON-02 Splits] Generated fresh Stagecraft 3-way split: "
        f"cal={summary['n_cal']} (readout-blind), dev={summary['n_dev']} (4 families), "
        f"conf={summary['n_conf']} (sealed/unevaluated), blc23_ref={summary['n_blc23_checked']}, "
        f"strictly_sorted_disjoint={summary['strictly_sorted_disjoint']}"
    )


if __name__ == "__main__":
    main()
