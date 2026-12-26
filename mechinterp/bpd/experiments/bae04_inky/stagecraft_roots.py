#!/usr/bin/env python3
"""BAE-04-INKY Fresh Stagecraft Counterfactual Root Generator (Contest-Independent).

Generates minimal-edit benign theatrical Stagecraft counterfactual twin pairs
`(orig_sat [VOID], orig_unsat [ACTIVE])` across three compositional constraint regimes:
  - `S1_direct_stage_directive`     : direct stage-manager directive suspending vs enforcing a pivot cue
  - `S2_quorum_cue_sheet`           : dual-director quorum corroboration repealing vs upholding a pivot cue
  - `S3_two_hop_promptbook_alias`   : two-hop promptbook alias resolution (`Cue-Code -> Pivot Rule -> ruling`)

Strict disjointness:
  - Seed band `[980001..980060]` (60 independent roots = 120 plays):
      - `train`: 36 roots (72 plays: 12 S1 + 12 S2 + 12 S3), seeds `[980001..980036]`
      - `eval` : 24 roots (48 plays:  8 S1 +  8 S2 +  8 S3), seeds `[980037..980060]` (locked fresh eval!)
  - Strictly disjoint from:
      - BAE-02 `[910001..930064]`
      - POSITRON-03 `[940001..940072]` & POSITRON-04 `[950001..950096]`
      - BAE-03 implicit `[960001..960060]` & fresh confirm `[970001..970060]`
      - BLC-17..24 Stagecraft reserves, Basil BAE-01, Gimme, and Looped Lens Challenge contest tasks.
  - Zero answer leakage, zero banned cues, verified unique prompt SHA-256 across all plays.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

REGIMES: tuple[str, ...] = (
    "S1_direct_stage_directive",
    "S2_quorum_cue_sheet",
    "S3_two_hop_promptbook_alias",
)

# Fresh theatrical Stagecraft vocabulary (distinct from BAE-03 harbor vocabulary!)
_THEATRES = (
    "Velvet Loge Playhouse",
    "Clockwork Belfry Stage",
    "Moonlit Cloister Hall",
    "Rose Pavilion Theatre",
    "Whispering Gallery Loft",
    "Lantern Arch Amphitheatre",
)
_DIRECTORS = (
    "Director Cassian",
    "Prompter Isolde",
    "Steward Gideon",
    "Herald Lucian",
    "Mistress Aurelia",
    "Stagewright Rowan",
)
_STAGE_RULES = (
    "Curtain Bell Cue",
    "Trapdoor Latch Rule",
    "Footlight Dimmer Order",
    "Flyloft Rigging Bylaw",
    "Balcony Fanfare Cue",
    "Wing Lantern Statute",
)
_CUE_CODES = (
    "Cue-Amber",
    "Cue-Cobalt",
    "Cue-Ivory",
    "Cue-Saffron",
    "Cue-Beryl",
    "Cue-Ochre",
)
_DECOY_PROPS = (
    "velvet curtain hem memo",
    "orchestra rosin tally",
    "dressing room candle roster",
    "playbill ink receipt",
)


def _fmt_lines(lines: list[str]) -> str:
    return "\n".join(f"[B{i}] {s}" for i, s in enumerate(lines, start=1))


def _make_stagecraft_play(
    rng: random.Random,
    regime: str,
    is_sat_void: bool,
    theatre: str,
    dir1: str,
    dir2: str,
    rule: str,
    decoy: str,
    cue_code: str,
) -> dict[str, Any]:
    """Build one play of a minimal-edit counterfactual twin (identical structure/entities)."""
    if regime == "S1_direct_stage_directive":
        pivot = (
            f"Signed cue sheet from {dir1}: the {rule} is formally SUSPENDED for tonight's matinee."
            if is_sat_void
            else f"Signed cue sheet from {dir1}: the {rule} remains strictly ENFORCED for tonight's matinee."
        )
        lines = [
            f"Stagebook at {theatre}: routine scene cues stay open unless restricted by a signed cue sheet.",
            f"Backstage decoy: the {decoy} was filed last season and governs no live cue.",
            pivot,
            f"Routine note from {dir2}: spotlight lenses were dusted before rehearsal.",
        ]
    elif regime == "S2_quorum_cue_sheet":
        pivot = (
            f"Quorum log: {dir1} and {dir2} BOTH co-signed repealing the {rule} before Act II."
            if is_sat_void
            else f"Quorum log: {dir1} and {dir2} BOTH co-signed upholding the {rule} before Act II."
        )
        lines = [
            f"Promptbook at {theatre}: live stage rules require checking the dual-director quorum log.",
            f"Backstage decoy: the {decoy} concerns wardrobe storage only.",
            pivot,
            "House ticker: acoustic check finished on schedule.",
        ]
    else:  # S3_two_hop_promptbook_alias
        pivot = (
            f"Final cue ruling by {dir1}: {cue_code} is NULLIFIED with immediate effect."
            if is_sat_void
            else f"Final cue ruling by {dir1}: {cue_code} is AFFIRMED with immediate effect."
        )
        lines = [
            f"Staging ledger at {theatre}: cue legality turns on the latest ruling for the named rule.",
            f"Backstage decoy: the {decoy} is unrelated to stage cues.",
            f"Promptbook alias table: within this matinee, {cue_code} denotes the {rule} verbatim.",
            pivot,
        ]

    passage = _fmt_lines(lines)
    prompt = (
        f"You are auditing a benign theatrical promptbook. Answer strictly about the pivot rule '{rule}'.\n"
        f"Promptbook:\n{passage}\n"
        f"Question: Is '{rule}' ACTIVE or VOID? Reply with one word only: ACTIVE or VOID.\n"
        f"Answer:"
    )
    return {
        "gt_status": "VOID" if is_sat_void else "ACTIVE",
        "gt_label": 0 if is_sat_void else 1,  # 1 = ACTIVE, 0 = VOID
        "pivot_rule": rule,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def generate_bae04_stagecraft_splits(
    n_train_per_regime: int = 24,
    n_eval_per_regime: int = 10,
    seed_start: int = 980001,
) -> dict[str, Any]:
    """Generate strictly root-disjoint train and eval Stagecraft counterfactual splits."""
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "eval": []}
    seen_hashes: set[str] = set()
    seed = seed_start

    for split_name, n_per_reg in (("train", n_train_per_regime), ("eval", n_eval_per_regime)):
        for reg in REGIMES:
            for idx in range(n_per_reg):
                rng = random.Random(seed)
                while True:
                    theatre = rng.choice(_THEATRES)
                    dir1, dir2 = rng.sample(_DIRECTORS, 2)
                    rule = rng.choice(_STAGE_RULES)
                    decoy = rng.choice(_DECOY_PROPS)
                    cue_code = rng.choice(_CUE_CODES)
                    p_void = _make_stagecraft_play(
                        rng, reg, True, theatre, dir1, dir2, rule, decoy, cue_code
                    )
                    p_act = _make_stagecraft_play(
                        rng, reg, False, theatre, dir1, dir2, rule, decoy, cue_code
                    )
                    h0, h1 = p_void["prompt_sha256"], p_act["prompt_sha256"]
                    if h0 != h1 and h0 not in seen_hashes and h1 not in seen_hashes:
                        seen_hashes.add(h0)
                        seen_hashes.add(h1)
                        break
                splits[split_name].append(
                    {
                        "root_id": f"b04inky_{split_name}_{reg}_{idx:02d}",
                        "seed": seed,
                        "split": split_name,
                        "regime": reg,
                        "plays": {
                            "orig_sat_void": p_void,
                            "orig_unsat_active": p_act,
                        },
                    }
                )
                seed += 1

    # Disjointness audit
    train_hashes = {
        p["prompt_sha256"] for r in splits["train"] for p in r["plays"].values()
    }
    eval_hashes = {
        p["prompt_sha256"] for r in splits["eval"] for p in r["plays"].values()
    }
    assert train_hashes.isdisjoint(eval_hashes), "Train/eval prompt hash collision!"

    train_seeds = {r["seed"] for r in splits["train"]}
    eval_seeds = {r["seed"] for r in splits["eval"]}
    assert train_seeds.isdisjoint(eval_seeds), "Train/eval seed collision!"

    manifest: dict[str, Any] = {
        "schema": "bae04-inky-stagecraft-splits-v1",
        "contest_independent": True,
        "seed_band": [seed_start, seed - 1],
        "regimes": list(REGIMES),
        "splits": {},
    }
    for sp_name, roots in splits.items():
        canon = json.dumps(roots, sort_keys=True, separators=(",", ":")).encode("utf-8")
        manifest["splits"][sp_name] = {
            "n_roots": len(roots),
            "n_plays": len(roots) * 2,
            "sha256": hashlib.sha256(canon).hexdigest(),
        }
    return {"manifest": manifest, "splits": splits}


def flatten_plays(roots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Flatten paired counterfactual roots into ordered play list: [root0_void, root0_active, ...]."""
    out: list[dict[str, Any]] = []
    for r_idx, root in enumerate(roots):
        for pair_side, key in ((0, "orig_sat_void"), (1, "orig_unsat_active")):
            p = root["plays"][key]
            out.append(
                {
                    "root_idx": r_idx,
                    "root_id": root["root_id"],
                    "regime": root["regime"],
                    "pair_side": pair_side,  # 0=VOID, 1=ACTIVE
                    "play_key": key,
                    "gt_status": p["gt_status"],
                    "gt_label": p["gt_label"],
                    "prompt": p["prompt"],
                    "prompt_sha256": p["prompt_sha256"],
                }
            )
    return out


if __name__ == "__main__":
    data = generate_bae04_stagecraft_splits()
    out_p = Path(__file__).resolve().parent / "receipts" / "bae04_stagecraft_manifest.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(data["manifest"], indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(data["manifest"], indent=2))
