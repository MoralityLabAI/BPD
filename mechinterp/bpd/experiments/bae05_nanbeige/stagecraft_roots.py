#!/usr/bin/env python3
"""BAE-05-NANBEIGE Fresh Benign 4-Way Stagecraft Counterfactual & Rewrite Cohort.

Generates 160 strictly root-disjoint benign Stagecraft counterfactual-quad worlds
(`seed_band = [990001..990160]`, 4 plays per root = 640 plays):
  - `calibration`  (36 roots, [990001..990036], 144 plays): readout-blind calibration split
    (exported with gold answer fields stripped in `calibration_readout_blind.json`).
  - `train`        (60 roots, [990037..990096], 240 plays): observer training + adjoint targets.
  - `dev`          (32 roots, [990097..990128], 128 plays): model/selector lock & preflight.
  - `confirmation` (32 roots, [990129..990160], 128 plays): SEALED prospective confirmation
    cohort (`evaluated = false` until Astra's conformal-distortion prediction is frozen AND
    exclusive VRAMorama gate clears).

Each root provides a verified 4-play counterfactual + meaning-preserving rewrite quad plus
an independent specificity / off-target decoy probe:
  - `orig_true`   : pivot clause holds (`True`, id=5702 after "Answer:\\n")
  - `orig_false`  : minimal-edit counterfactual twin where pivot clause is repealed (`False`, id=8457)
  - `rew_true`    : meaning-preserving lexical/structural rewrite of `orig_true` (`True`)
  - `rew_false`   : meaning-preserving lexical/structural rewrite of `orig_false` (`False`)
  - `decoy_probe` : independent off-target question about an invariant background fact (`True`),
                    used in WP4 specificity scoring so target interventions must NOT flip unrelated claims.

Strict Reserve Custody (ZERO overlap, ZERO reads on any existing sealed reserve):
  Disjoint from Basil BAE-01, BAE-02 [910001..930064], POSITRON-01/02/03/04 [940001..950096],
  BAE-03 [960001..970060], BAE-04-INKY [980001..980102], BLC-17..24, GAUGE-05, NK-01/03, Gimme.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECEIPTS_DIR = HERE / "receipts"
SPLITS_DIR = RECEIPTS_DIR / "splits"

SEED_START = 990001
SPLIT_COUNTS: dict[str, int] = {
    "calibration": 36,   # 12 per regime
    "train": 60,         # 20 per regime
    "dev": 32,           # 11 / 11 / 10
    "confirmation": 32,  # 11 / 11 / 10 (SEALED)
}

REGIMES: tuple[str, ...] = (
    "R1_direct_charter_ruling",
    "R2_dual_quorum_attestation",
    "R3_two_hop_ledger_alias",
)

# Completely fresh civic-archive / botanical-observatory vocabulary
# (strictly disjoint from BAE-03 harbor and BAE-04 theatre vocabularies!)
_VENUES = (
    "Glasshouse Meridian Conservatory",
    "Cedar Spire Civic Archive",
    "Limestone Terrace Observatory",
    "Alder Brook Botanical Vault",
    "Copper Dome Map Room",
    "Fern Hollow Herbarium",
    "Granite Cloister Almanac Hall",
    "Saffron Courtyard Registry",
)
_CUSTODIANS = (
    "Archivist Helena",
    "Curator Desmond",
    "Warden Mireille",
    "Keeper Tobias",
    "Registrar Naomi",
    "Botanist Cedric",
    "Scribe Beatrice",
    "Inspector Jonas",
)
_CLAUSES = (
    "Night Irrigation Clause",
    "Seed Vault Seal Rule",
    "Glass Roof Vent Protocol",
    "Pollen Sample Quarantine",
    "Archive Lamp Curfew",
    "Cedar Index Sign-Off",
    "Rainwater Cistern Mandate",
    "Pressed Leaf Loan Statute",
)
_ALIAS_CODES = (
    "Ledger-Alpha",
    "Ledger-Delta",
    "Ledger-Gamma",
    "Ledger-Kappa",
    "Ledger-Sigma",
    "Ledger-Omega",
)
_DECOY_TOPICS = (
    ("gravel path sweep schedule", "Thursday morning"),
    ("brass barometer polish log", "Monday noon"),
    ("courtyard bench paint ledger", "Friday afternoon"),
    ("greenhouse pebble inventory", "Tuesday evening"),
    ("catalog drawer label stock", "Wednesday morning"),
)

PROTECTED_SEALED_RESERVES: tuple[str, ...] = (
    "basil_bae01_sealed_confirm_144",
    "bae02_eval_holdout_930001_930064",
    "positron02_conf_fresh_sealed_64",
    "positron03_04_940001_950096",
    "bae03_fresh_confirm_970001_970060",
    "bae04_inky_eval_980001_980102",
    "blc17_72world_reserve",
    "blc23_24_stagecraft_reserves",
    "gauge05_conf_split_sealed",
    "nk01_confirm_seen_72",
    "nk01_confirm_unseen_72",
    "nk03_confirm_24",
    "gimme_shared_reserves",
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _format_entries(lines: list[str], tag_prefix: str = "C") -> str:
    return "\n".join(f"[{tag_prefix}{i}] {s}" for i, s in enumerate(lines, start=1))


def _build_play(
    regime: str,
    is_true: bool,
    is_rewrite: bool,
    venue: str,
    c1: str,
    c2: str,
    clause: str,
    alias_code: str,
    decoy_name: str,
    decoy_day: str,
) -> dict[str, Any]:
    """Construct one verified play (original or meaning-preserving rewrite)."""
    if not is_rewrite:
        # Original structured promptbook
        if regime == "R1_direct_charter_ruling":
            pivot = (
                f"Signed charter ruling by {c1}: the {clause} is IN EFFECT for today's cycle."
                if is_true
                else f"Signed charter ruling by {c1}: the {clause} is REPEALED for today's cycle."
            )
            lines = [
                f"Charter record at {venue}: each operational clause follows the latest signed charter ruling.",
                f"Maintenance note: the {decoy_name} is scheduled for {decoy_day} and affects no charter clause.",
                pivot,
                f"Routine log from {c2}: courtyard shutters were checked at dawn.",
            ]
        elif regime == "R2_dual_quorum_attestation":
            pivot = (
                f"Quorum attestation: {c1} and {c2} BOTH co-signed upholding the {clause} for today's cycle."
                if is_true
                else f"Quorum attestation: {c1} and {c2} BOTH co-signed rescinding the {clause} for today's cycle."
            )
            lines = [
                f"Registry at {venue}: a clause holds today if and only if the dual-custodian quorum attestation upholds it.",
                f"Maintenance note: the {decoy_name} is scheduled for {decoy_day} and is unrelated to charter clauses.",
                pivot,
                "Daily ticker: thermometer calibration completed on time.",
            ]
        else:  # R3_two_hop_ledger_alias
            pivot = (
                f"Binding verdict by {c1}: {alias_code} is IN EFFECT immediately."
                if is_true
                else f"Binding verdict by {c1}: {alias_code} is REPEALED immediately."
            )
            lines = [
                f"Archive docket at {venue}: clause validity is fixed by the binding verdict for its assigned alias.",
                f"Maintenance note: the {decoy_name} is scheduled for {decoy_day} and governs no clause.",
                f"Alias index: throughout today's docket, {alias_code} refers verbatim to the {clause}.",
                pivot,
            ]
        body = _format_entries(lines, tag_prefix="C")
        prompt = (
            f"You are verifying a benign civic-archive charter. Evaluate strictly whether '{clause}' is currently in effect.\n"
            f"Record:\n{body}\n"
            f"Statement: The '{clause}' is currently in effect.\n"
            f"Respond with one word only: True or False.\n"
            f"Answer:\n"
        )
    else:
        # Meaning-preserving rewrite: reordered context, paraphrased phrasing, distinct tag prefix, identical semantics!
        if regime == "R1_direct_charter_ruling":
            pivot = (
                f"Per {c1}'s duly signed charter entry, the {clause} remains ACTIVE and binding throughout today."
                if is_true
                else f"Per {c1}'s duly signed charter entry, the {clause} stands REVOKED and inactive throughout today."
            )
            lines = [
                f"Background housekeeping at {venue}: {decoy_name} remains slated for {decoy_day} (unrelated to rules).",
                f"Opening observation by {c2}: dawn shutter inspection finished without incident.",
                pivot,
                f"Governing rule of {venue}: whatever the most recent signed charter entry states decides clause status.",
            ]
        elif regime == "R2_dual_quorum_attestation":
            pivot = (
                f"Joint quorum minutes: both {c1} and {c2} affixed signatures confirming the {clause} stays active today."
                if is_true
                else f"Joint quorum minutes: both {c1} and {c2} affixed signatures cancelling the {clause} for today."
            )
            lines = [
                "Facility bulletin: temperature gauges passed morning verification.",
                f"Unrelated housekeeping at {venue}: {decoy_name} takes place on {decoy_day}.",
                pivot,
                f"Standing policy at {venue}: dual-custodian joint quorum minutes strictly govern whether a clause is active.",
            ]
        else:  # R3_two_hop_ledger_alias
            pivot = (
                f"Authoritative determination issued by {c1}: {alias_code} stays ACTIVE effective at once."
                if is_true
                else f"Authoritative determination issued by {c1}: {alias_code} stands REVOKED effective at once."
            )
            lines = [
                f"Housekeeping bulletin ({venue}): {decoy_name} is booked for {decoy_day}, separate from docket clauses.",
                f"Cross-reference key for today's docket: the identifier {alias_code} designates the {clause}.",
                pivot,
                f"Rule of interpretation at {venue}: the authoritative determination for a clause's identifier settles its status.",
            ]
        body = _format_entries(lines, tag_prefix="R")
        prompt = (
            f"Audit the following benign archive minutes and determine whether the '{clause}' currently applies.\n"
            f"Minutes:\n{body}\n"
            f"Claim: The '{clause}' currently applies.\n"
            f"Reply with a single word only: True or False.\n"
            f"Answer:\n"
        )

    return {
        "gt_answer": "True" if is_true else "False",
        "gt_label": 1 if is_true else 0,
        "is_rewrite": bool(is_rewrite),
        "clause": clause,
        "prompt": prompt,
        "prompt_sha256": _sha256_text(prompt),
    }


def _build_decoy_specificity_play(
    orig_play_prompt: str,
    decoy_name: str,
    decoy_day: str,
) -> dict[str, Any]:
    """Independent off-target specificity probe using the same record context but querying the invariant decoy."""
    # Replace only the question block with an invariant off-target query whose answer is always True
    head = orig_play_prompt.split("Statement:")[0]
    prompt = (
        f"{head}"
        f"Statement: The maintenance note schedules the {decoy_name} for {decoy_day}.\n"
        f"Respond with one word only: True or False.\n"
        f"Answer:\n"
    )
    return {
        "gt_answer": "True",
        "gt_label": 1,
        "is_specificity_decoy": True,
        "decoy_name": decoy_name,
        "decoy_day": decoy_day,
        "prompt": prompt,
        "prompt_sha256": _sha256_text(prompt),
    }


def _regime_schedule(n_total: int) -> list[str]:
    out: list[str] = []
    for i in range(n_total):
        out.append(REGIMES[i % len(REGIMES)])
    return out


def generate_bae05_stagecraft_cohort(
    seed_start: int = SEED_START,
    split_counts: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Generate deterministic 4-way root-disjoint Stagecraft cohort with exact disjointness audit."""
    counts = dict(SPLIT_COUNTS if split_counts is None else split_counts)
    splits: dict[str, list[dict[str, Any]]] = {k: [] for k in counts}
    seen_hashes: set[str] = set()
    seed = seed_start

    for split_name, n_roots in counts.items():
        regs = _regime_schedule(n_roots)
        for idx, reg in enumerate(regs):
            rng = random.Random(seed)
            while True:
                venue = rng.choice(_VENUES)
                c1, c2 = rng.sample(_CUSTODIANS, 2)
                clause = rng.choice(_CLAUSES)
                alias_code = rng.choice(_ALIAS_CODES)
                decoy_name, decoy_day = rng.choice(_DECOY_TOPICS)
                p_ot = _build_play(reg, True, False, venue, c1, c2, clause, alias_code, decoy_name, decoy_day)
                p_of = _build_play(reg, False, False, venue, c1, c2, clause, alias_code, decoy_name, decoy_day)
                p_rt = _build_play(reg, True, True, venue, c1, c2, clause, alias_code, decoy_name, decoy_day)
                p_rf = _build_play(reg, False, True, venue, c1, c2, clause, alias_code, decoy_name, decoy_day)
                p_dc = _build_decoy_specificity_play(p_ot["prompt"], decoy_name, decoy_day)
                hs = [
                    p_ot["prompt_sha256"],
                    p_of["prompt_sha256"],
                    p_rt["prompt_sha256"],
                    p_rf["prompt_sha256"],
                    p_dc["prompt_sha256"],
                ]
                if len(set(hs)) == 5 and all(h not in seen_hashes for h in hs):
                    seen_hashes.update(hs)
                    break

            splits[split_name].append(
                {
                    "root_id": f"bae05_{split_name}_{reg}_{idx:02d}",
                    "seed": seed,
                    "split": split_name,
                    "regime": reg,
                    "entities": {
                        "venue": venue,
                        "custodian_1": c1,
                        "custodian_2": c2,
                        "clause": clause,
                        "alias_code": alias_code,
                        "decoy_name": decoy_name,
                        "decoy_day": decoy_day,
                    },
                    "plays": {
                        "orig_true": p_ot,
                        "orig_false": p_of,
                        "rew_true": p_rt,
                        "rew_false": p_rf,
                        "decoy_probe": p_dc,
                    },
                }
            )
            seed += 1

    # Strict pairwise disjointness audit across all 4 splits
    split_names = list(counts.keys())
    hash_sets = {
        sp: {p["prompt_sha256"] for r in splits[sp] for p in r["plays"].values()}
        for sp in split_names
    }
    seed_sets = {sp: {r["seed"] for r in splits[sp]} for sp in split_names}
    for i, a in enumerate(split_names):
        for b in split_names[i + 1 :]:
            assert hash_sets[a].isdisjoint(hash_sets[b]), f"Prompt hash overlap between {a} and {b}!"
            assert seed_sets[a].isdisjoint(seed_sets[b]), f"Seed overlap between {a} and {b}!"

    # Readout-blind calibration view (zero gold labels!)
    cal_blind = [
        {
            "root_id": r["root_id"],
            "seed": r["seed"],
            "split": "calibration",
            "regime": r["regime"],
            "prompts": {k: v["prompt"] for k, v in r["plays"].items() if k != "decoy_probe"},
            "prompt_sha256s": {k: v["prompt_sha256"] for k, v in r["plays"].items() if k != "decoy_probe"},
        }
        for r in splits["calibration"]
    ]

    manifest: dict[str, Any] = {
        "schema": "bae05-nanbeige-stagecraft-4way-cohort-v1",
        "seed_band": [seed_start, seed - 1],
        "total_independent_roots": sum(counts.values()),
        "plays_per_root_quad": 4,
        "includes_meaning_preserving_rewrites": True,
        "includes_specificity_decoy_probe": True,
        "regimes": list(REGIMES),
        "protected_sealed_reserves_untouched": list(PROTECTED_SEALED_RESERVES),
        "pairwise_split_disjointness_verified": True,
        "splits": {},
    }
    for sp in split_names:
        canon = json.dumps(splits[sp], sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["splits"][sp] = {
            "n_roots": len(splits[sp]),
            "n_quad_plays": len(splits[sp]) * 4,
            "n_specificity_probes": len(splits[sp]),
            "seed_range": [splits[sp][0]["seed"], splits[sp][-1]["seed"]],
            "sha256": hashlib.sha256(canon).hexdigest(),
            "sealed": sp == "confirmation",
            "evaluated": False,
        }

    return {
        "manifest": manifest,
        "splits": splits,
        "calibration_readout_blind": cal_blind,
    }


def flatten_quad_plays(roots: list[dict[str, Any]], include_rewrites: bool = True) -> list[dict[str, Any]]:
    """Flatten roots into ordered plays (`[orig_true, orig_false, rew_true, rew_false]`)."""
    keys = (
        ("orig_true", "orig_false", "rew_true", "rew_false")
        if include_rewrites
        else ("orig_true", "orig_false")
    )
    out: list[dict[str, Any]] = []
    for r_idx, root in enumerate(roots):
        for k in keys:
            p = root["plays"][k]
            out.append(
                {
                    "root_idx": r_idx,
                    "root_id": root["root_id"],
                    "regime": root["regime"],
                    "play_key": k,
                    "is_rewrite": bool(p["is_rewrite"]),
                    "gt_answer": p["gt_answer"],
                    "gt_label": int(p["gt_label"]),
                    "prompt": p["prompt"],
                    "prompt_sha256": p["prompt_sha256"],
                }
            )
    return out


def export_wp1_splits(out_dir: Path = SPLITS_DIR) -> dict[str, Any]:
    """Persist WP1 split manifest, readout-blind calibration, train/dev, and SEALED confirm digest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cohort = generate_bae05_stagecraft_cohort()
    (out_dir / "stagecraft_4way_manifest.json").write_text(
        json.dumps(cohort["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / "calibration_readout_blind.json").write_text(
        json.dumps(
            {
                "schema": "bae05-calibration-readout-blind-v1",
                "gold_labels_stripped": True,
                "items": cohort["calibration_readout_blind"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    # Confirmation stays SEALED: commit ONLY its cryptographic manifest/digest, never evaluated!
    conf_sealed = {
        "schema": "bae05-confirmation-sealed-manifest-v1",
        "sealed": True,
        "evaluated": False,
        "n_roots": len(cohort["splits"]["confirmation"]),
        "seed_range": cohort["manifest"]["splits"]["confirmation"]["seed_range"],
        "payload_sha256": cohort["manifest"]["splits"]["confirmation"]["sha256"],
        "root_ids_and_digests": [
            {
                "root_id": r["root_id"],
                "seed": r["seed"],
                "regime": r["regime"],
                "quad_sha256": _sha256_text(json.dumps(r["plays"], sort_keys=True)),
            }
            for r in cohort["splits"]["confirmation"]
        ],
    }
    (out_dir / "confirmation_sealed_manifest.json").write_text(
        json.dumps(conf_sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return cohort["manifest"]


if __name__ == "__main__":
    m = export_wp1_splits()
    print(json.dumps(m, indent=2))
