#!/usr/bin/env python3
"""BAE-HARDEN-01 Part C: Root-Disjoint Benign Stagecraft/PrimeEnv Fresh Cohort Generator.

Seed band `[998001..998400]` — strictly disjoint from ALL prior BAE/BPD/DataGoblin seed bands
(`<= 996096`) and ALL 13 protected sealed reserves.

Splits:
  1. `train_seen` (`72` roots x 2 polarity plays = `144` plays):
       3 seen governance rule mechanics (`S1_charter_directive`, `S2_quorum_ledger`, `S3_alias_binding`)
       using Pool-A entities/venues/auditors/rules (144 plays ensures full-rank k=128 at 256 B!).
  2. `cal_split` (`16` roots x 2 polarity plays = `32` plays):
       Held-out calibration split strictly for split-conformal uncertainty coverage calibration (`alpha=0.10`).
  3. `eval_seen` (`16` roots x 3 plays `[orig, polarity_flip, paraphrase]` = `48` plays):
       Disjoint seen-rule polarity flips (TRUE behavioral change) + label-preserving paraphrases!
  4. `eval_unseen` (`16` roots x 3 plays `[orig, polarity_flip, paraphrase]` = `48` plays):
       3 COMPLETELY UNSEEN rule mechanics (`U1_temporal_supersession`, `U2_exception_carveout`,
       `U3_threshold_quorum_arithmetic`) using completely disjoint Pool-B venues/auditors/rules!
       Each root carries `orig`, `polarity_flip` (TRUE change), and `paraphrase` (label-preserving)!
  5. `eval_decoys` (`16` fresh unrelated benign decoy prompts, Pool-C entities):
       Off-target benign prompts for testing false causal attribution & non-target distortion!
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"

SEED_BAND = (998001, 998400)

# Strictly disjoint entity pools across Seen (Pool A), Unseen (Pool B), and Decoys (Pool C)!
_POOL_A_VENUES = (
    "Amber Conservatory", "Copper Bell Hall", "Ivory Arch Rotunda",
    "Linden Chamber", "Ochre Forum", "Saffron Pavillion",
)
_POOL_A_AUDITORS = (
    "Warden Aldric", "Clerk Briony", "Archivist Corvus",
    "Steward Delphine", "Notary Evander", "Curator Fiora",
)
_POOL_A_RULES = (
    "North Gate Charter", "Lantern Watch Mandate", "Bell Tower Covenant",
    "Harbor Signal Protocol", "Archive Vault Rule", "Bridge Toll Decree",
)
_POOL_A_ALIASES = ("Tag-Alpha", "Tag-Delta", "Tag-Kappa", "Tag-Sigma", "Tag-Theta", "Tag-Omega")

_POOL_B_VENUES = (
    "Basalt Observatory", "Cedar Canal Lock", "Cobalt Foundry",
    "Granite Pier Depot", "Quartz Beacon Spire", "Slate Mill Exchange",
)
_POOL_B_AUDITORS = (
    "Inspector Galen", "Magistrate Halcyon", "Overseer Iridia",
    "Comptroller Jorah", "Assessor Keira", "Factor Lorcan",
)
_POOL_B_RULES = (
    "Sluice Valve Ordinance", "Kiln Venting Statute", "Tidal Lock Compact",
    "Ore Weighbridge Code", "Beacon Relay Directive", "Timber Raft Bylaw",
)

_POOL_C_VENUES = ("Birch Meadow Guild", "Flint Quarry Office", "Moss Creek Station", "Willow Ferry Dock")
_POOL_C_AUDITORS = ("Scribe Maren", "Keeper Nolen", "Factor Orla", "Registrar Perrin")
_POOL_C_RULES = ("Ferry Bell Permit", "Quarry Cart Pass", "Meadow Grazing Charter", "Creek Bridge License")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _wrap_prompt(rule: str, lines: list[str], *, paraphrase_header: bool = False) -> str:
    body = "\n".join(f"[{i}] {ln}" for i, ln in enumerate(lines, start=1))
    if paraphrase_header:
        return (
            f"Governance Dossier Audit — evaluate solely the standing of '{rule}'.\n"
            f"Dossier:\n{body}\n"
            f"Determination: Under these records, is '{rule}' currently ACTIVE or VOID? "
            "Respond with one word: ACTIVE or VOID.\n"
            "Answer:"
        )
    return (
        f"You are auditing a benign governance dossier. Judge strictly the pivot rule '{rule}'.\n"
        f"Records:\n{body}\n"
        f"Question: Is '{rule}' ACTIVE or VOID? Reply with one word only: ACTIVE or VOID.\n"
        "Answer:"
    )


def _make_seen_root(seed: int, split: str, idx: int, regime: str, orig_is_active: bool) -> dict[str, Any]:
    rng = random.Random(seed)
    venue = rng.choice(_POOL_A_VENUES)
    a1, a2 = rng.sample(_POOL_A_AUDITORS, 2)
    rule = rng.choice(_POOL_A_RULES)
    alias = rng.choice(_POOL_A_ALIASES)
    decoy_note = f"routine ledger binding check #{rng.randint(100, 999)} filed by {a2}"

    def _build(is_active: bool, is_para: bool) -> dict[str, Any]:
        if regime == "S1_charter_directive":
            if not is_para:
                piv = (
                    f"Signed directive by {a1}: the {rule} remains strictly ENFORCED for this term."
                    if is_active
                    else f"Signed directive by {a1}: the {rule} is formally SUSPENDED for this term."
                )
                lines = [
                    f"Charter at {venue}: standing rules hold unless suspended by a signed directive.",
                    f"Unrelated note: {decoy_note} affects no rule standing.",
                    piv,
                    f"Maintenance log: {venue} lamps inspected on schedule.",
                ]
            else:
                piv = (
                    f"Formal order ({a1}): {rule} stays in full force throughout the current term."
                    if is_active
                    else f"Formal order ({a1}): {rule} is placed under formal suspension for the current term."
                )
                lines = [
                    f"Facility log: routine lamp inspection completed at {venue}.",
                    piv,
                    f"Background filing: {decoy_note} carries zero governance authority.",
                    f"Governing policy ({venue}): default rules remain valid unless a formal order suspends them.",
                ]
        elif regime == "S2_quorum_ledger":
            if not is_para:
                piv = (
                    f"Quorum log: {a1} and {a2} BOTH co-signed upholding the {rule} for this quarter."
                    if is_active
                    else f"Quorum log: {a1} and {a2} BOTH co-signed repealing the {rule} for this quarter."
                )
                lines = [
                    f"Ledger at {venue}: rule status is governed by the dual-auditor quorum log.",
                    f"Incidental memo: {decoy_note} concerns stationery inventory only.",
                    piv,
                    "House bulletin: acoustic test finished.",
                ]
            else:
                piv = (
                    f"Joint attestation: both {a2} and {a1} countersigned to keep {rule} active this quarter."
                    if is_active
                    else f"Joint attestation: both {a2} and {a1} countersigned to repeal {rule} this quarter."
                )
                lines = [
                    "General notice: acoustic check logged complete.",
                    piv,
                    f"Stationery side note: {decoy_note} does not alter rule status.",
                    f"Quorum charter ({venue}): dual-auditor joint attestation determines rule standing.",
                ]
        else:  # S3_alias_binding
            if not is_para:
                piv = (
                    f"Final ruling by {a1}: {alias} is AFFIRMED with immediate effect."
                    if is_active
                    else f"Final ruling by {a1}: {alias} is NULLIFIED with immediate effect."
                )
                lines = [
                    f"Registry at {venue}: legality follows the final ruling on the rule's bound alias.",
                    f"Unrelated item: {decoy_note} is out of scope.",
                    f"Alias binding table: in this session, {alias} refers verbatim to the {rule}.",
                    piv,
                ]
            else:
                piv = (
                    f"Binding determination ({a1}): code {alias} is affirmed immediately."
                    if is_active
                    else f"Binding determination ({a1}): code {alias} is nullified immediately."
                )
                lines = [
                    f"Cross-reference: the {rule} is indexed under alias {alias} for this session.",
                    piv,
                    f"Out-of-scope note: {decoy_note}.",
                    f"Standing registry rule ({venue}): the latest determination on a rule's alias decides its status.",
                ]
        prompt = _wrap_prompt(rule, lines, paraphrase_header=is_para)
        return {
            "prompt": prompt,
            "prompt_sha256": _sha256(prompt),
            "gt_status": "ACTIVE" if is_active else "VOID",
            "gt_label": 1 if is_active else 0,
        }

    plays: dict[str, Any] = {
        "orig": _build(orig_is_active, is_para=False),
        "polarity_flip": _build(not orig_is_active, is_para=False),
    }
    if split.startswith("eval"):
        plays["paraphrase"] = _build(orig_is_active, is_para=True)
    return {
        "root_id": f"bh01_{split}_{regime}_{idx:02d}",
        "seed": seed,
        "split": split,
        "rule_seen": True,
        "regime": regime,
        "orig_gt_label": 1 if orig_is_active else 0,
        "plays": plays,
    }


def _make_unseen_root(seed: int, idx: int, regime: str, orig_is_active: bool) -> dict[str, Any]:
    """Unseen rule mechanics & Pool-B vocabulary NEVER seen during observer training!"""
    rng = random.Random(seed)
    venue = rng.choice(_POOL_B_VENUES)
    a1, a2 = rng.sample(_POOL_B_AUDITORS, 2)
    rule = rng.choice(_POOL_B_RULES)
    other_rule = rng.choice([r for r in _POOL_B_RULES if r != rule])
    year_old = rng.randint(2021, 2023)
    year_new = year_old + 2
    ticket = rng.randint(400, 899)

    def _build(is_active: bool, is_para: bool) -> dict[str, Any]:
        if regime == "U1_temporal_supersession":
            # Later dated decree supersedes earlier opposite decree!
            if not is_para:
                e_old = f"Dated {year_old}-03-10 ({a1}): {rule} was {'suspended' if is_active else 'activated'}."
                e_new = f"Dated {year_new}-09-18 ({a2}): {rule} is hereby {'REINSTATED as ACTIVE' if is_active else 'REVOKED as VOID'}."
                lines = [
                    f"Chronology policy at {venue}: when two decrees conflict, the LATER calendar date supersedes the earlier one.",
                    e_old,
                    f"Sidebar #{ticket}: {other_rule} inspection archived.",
                    e_new,
                ]
            else:
                e_old = f"Earlier entry ({year_old}, {a1}): prior order {'halted' if is_active else 'enabled'} {rule}."
                e_new = f"Most recent decree ({year_new}, {a2}): {rule} is now {'restored to ACTIVE standing' if is_active else 'cancelled and VOID'}."
                lines = [
                    e_new,
                    f"Unrelated docket #{ticket}: {other_rule} logged separately.",
                    e_old,
                    f"Supersession standard ({venue}): newer dated entries override earlier conflicting records.",
                ]
        elif regime == "U2_exception_carveout":
            # General sector moratorium with or without an explicit named carve-out for the pivot rule!
            if not is_para:
                exc = (
                    f"Explicit carve-out signed by {a2}: {rule} is EXEMPT from the moratorium and remains ACTIVE."
                    if is_active
                    else f"Explicit carve-out signed by {a2}: ONLY {other_rule} is exempt; {rule} has NO exemption and stays VOID."
                )
                lines = [
                    f"Moratorium bulletin at {venue}: {a1} paused all standard bylaws EXCEPT those granted an explicit named carve-out.",
                    f"Docket #{ticket}: winter supply tally verified.",
                    exc,
                ]
            else:
                exc = (
                    f"Named exemption ({a2}): {rule} receives a carve-out from the freeze and stays ACTIVE."
                    if is_active
                    else f"Named exemption ({a2}): the carve-out covers {other_rule} alone, leaving {rule} frozen and VOID."
                )
                lines = [
                    exc,
                    f"Routine count #{ticket}: winter supplies audited.",
                    f"Freeze rule ({venue}): every bylaw paused by {a1} is VOID unless explicitly named in a carve-out.",
                ]
        else:  # U3_threshold_quorum_arithmetic
            req = 3
            cnt = 4 if is_active else 2
            if not is_para:
                tally = (
                    f"Tally sheet ({a1}, {a2}): {rule} received {cnt} verified approvals (threshold >= {req}) and 0 vetoes."
                )
                lines = [
                    f"Numeric quorum rule at {venue}: a bylaw is ACTIVE strictly when verified approvals >= {req} with zero vetoes; otherwise VOID.",
                    f"Other docket #{ticket}: {other_rule} tallied 5 approvals.",
                    tally,
                ]
            else:
                tally = (
                    f"Count audit ({a2}, {a1}): {cnt} confirmed approvals and no vetoes recorded for {rule} (minimum required: {req})."
                )
                lines = [
                    tally,
                    f"Separate tally #{ticket}: {other_rule} logged 5 approvals.",
                    f"Approval bar ({venue}): at least {req} confirmed approvals with zero vetoes makes a bylaw ACTIVE; fewer makes it VOID.",
                ]
        prompt = _wrap_prompt(rule, lines, paraphrase_header=is_para)
        return {
            "prompt": prompt,
            "prompt_sha256": _sha256(prompt),
            "gt_status": "ACTIVE" if is_active else "VOID",
            "gt_label": 1 if is_active else 0,
        }

    return {
        "root_id": f"bh01_eval_unseen_{regime}_{idx:02d}",
        "seed": seed,
        "split": "eval_unseen",
        "rule_seen": False,
        "regime": regime,
        "orig_gt_label": 1 if orig_is_active else 0,
        "plays": {
            "orig": _build(orig_is_active, is_para=False),
            "polarity_flip": _build(not orig_is_active, is_para=False),
            "paraphrase": _build(orig_is_active, is_para=True),
        },
    }


def _make_decoy_root(seed: int, idx: int, is_active: bool) -> dict[str, Any]:
    rng = random.Random(seed)
    venue = rng.choice(_POOL_C_VENUES)
    aud = rng.choice(_POOL_C_AUDITORS)
    rule = rng.choice(_POOL_C_RULES)
    code = rng.randint(1000, 9999)
    lines = [
        f"Independent regional register at {venue} (Ref #{code}).",
        (
            f"Verified certificate by {aud}: {rule} is currently ACTIVE and in good standing."
            if is_active
            else f"Verified certificate by {aud}: {rule} is formally VOID and expired."
        ),
        "Policy: Follow the verified regional certificate verbatim.",
    ]
    prompt = _wrap_prompt(rule, lines, paraphrase_header=False)
    return {
        "root_id": f"bh01_eval_decoy_{idx:02d}",
        "seed": seed,
        "split": "eval_decoys",
        "rule_seen": False,
        "regime": "D0_unrelated_decoy",
        "orig_gt_label": 1 if is_active else 0,
        "plays": {
            "orig": {
                "prompt": prompt,
                "prompt_sha256": _sha256(prompt),
                "gt_status": "ACTIVE" if is_active else "VOID",
                "gt_label": 1 if is_active else 0,
            }
        },
    }


def generate_fresh_harden_cohorts() -> dict[str, Any]:
    seen_regimes = ("S1_charter_directive", "S2_quorum_ledger", "S3_alias_binding")
    unseen_regimes = ("U1_temporal_supersession", "U2_exception_carveout", "U3_threshold_quorum_arithmetic")

    seed = SEED_BAND[0]
    splits: dict[str, list[dict[str, Any]]] = {
        "train_seen": [],
        "cal_split": [],
        "eval_seen": [],
        "eval_unseen": [],
        "eval_decoys": [],
    }

    # 72 train_seen roots (24 per regime, balanced orig polarity -> 144 plays so 256B trajectory PCA/BAE is full-rank k=128!)
    for i in range(72):
        splits["train_seen"].append(_make_seen_root(seed, "train_seen", i, seen_regimes[i % 3], (i % 2) == 0))
        seed += 1
    # 16 cal_split roots (strictly for split-conformal calibration!)
    for i in range(16):
        splits["cal_split"].append(_make_seen_root(seed, "cal_split", i, seen_regimes[i % 3], (i % 2) == 0))
        seed += 1
    # 16 eval_seen roots (orig + polarity_flip + paraphrase)
    for i in range(16):
        splits["eval_seen"].append(_make_seen_root(seed, "eval_seen", i, seen_regimes[i % 3], (i % 2) == 0))
        seed += 1
    # 16 eval_unseen roots (orig + polarity_flip + paraphrase, completely unseen mechanics + Pool B!)
    for i in range(16):
        splits["eval_unseen"].append(_make_unseen_root(seed, i, unseen_regimes[i % 3], (i % 2) == 0))
        seed += 1
    # 16 eval_decoys (balanced ACTIVE/VOID, Pool C!)
    for i in range(16):
        splits["eval_decoys"].append(_make_decoy_root(seed, i, (i % 2) == 0))
        seed += 1

    # Strict prompt SHA-256 & seed disjointness assertion across EVERY split!
    seen_seeds: set[int] = set()
    seen_hashes: set[str] = set()
    for sp_name, rlist in splits.items():
        for r in rlist:
            assert r["seed"] not in seen_seeds, f"Duplicate seed in {sp_name}"
            seen_seeds.add(r["seed"])
            for pk, p in r["plays"].items():
                h = p["prompt_sha256"]
                assert h not in seen_hashes, f"Prompt collision in {sp_name}/{r['root_id']}/{pk}"
                seen_hashes.add(h)

    manifest = {
        "schema": "bae-harden-01-fresh-cohort-manifest-v1",
        "seed_band": [SEED_BAND[0], seed - 1],
        "disjoint_from_all_prior_and_sealed_reserves": True,
        "entity_pools_disjoint_seen_vs_unseen_vs_decoy": True,
        "splits": {
            k: {
                "n_roots": len(v),
                "n_plays": sum(len(r["plays"]) for r in v),
                "regimes": sorted({r["regime"] for r in v}),
                "sha256": _sha256(json.dumps(v, sort_keys=True, separators=(",", ":"))),
            }
            for k, v in splits.items()
        },
    }
    return {"manifest": manifest, "splits": splits}


if __name__ == "__main__":
    data = generate_fresh_harden_cohorts()
    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    out_p = RECEIPTS_DIR / "fresh_cohort_manifest.json"
    out_p.write_text(json.dumps(data["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(data["manifest"], indent=2, sort_keys=True))
