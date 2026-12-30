#!/usr/bin/env python3
"""Generate fresh root-disjoint confirmation cohort for BAE-03 Sparse Coupled-Trajectory Tournament.

Seed band [970001..970060] (60 independent quads: 20 B1 + 20 B2 + 20 B3 = 120 plays:
orig_sat + orig_unsat), strictly disjoint from:
  - BAE-02 [910001..930064] (train/dev/SEALED holdout)
  - POSITRON-03 [940001..940072]
  - POSITRON-04 [950001..950096]
  - BAE-03 implicit conflict [960001..960060]
  - Gimme, BLC-23/24, Basil BAE-01 confirmation cohort, and all 5 BPD sealed reserves.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

REGIMES: tuple[str, ...] = ("B1_direct_order", "B2_quorum_corroboration", "B3_two_hop_alias")
_VENUES = ("Osprey Basin", "Siltmark Quay", "Saltwind Pier", "Timberline Wharf", "Tidebell Hall", "Mistline Dock")
_OFFICERS = ("Keeper Tams", "Reeve Bramwell", "Warden Lorn", "Clerk Mirel", "Pilot Corv", "Steward Dena")
_CLAUSES = ("Channel Bell Rule", "Lantern Post Order", "Pier Watch Bylaw", "Sluice Gate Statute", "Anchor Buoy Clause", "Storm Horn Rule")
_ALIASES = ("Tag-Osprey", "Tag-Tern", "Tag-Curlew", "Tag-Puffin", "Tag-Plover", "Tag-Avocet")
_DECOYS = ("Paint Tin Memo", "Flag Hem Notice", "Oar Rack Roster")


def _idx_sent(lines: list[str]) -> str:
    return "\n".join(f"[S{i}] {s}" for i, s in enumerate(lines, start=1))


def _make_play(rng: random.Random, regime: str, is_sat: bool) -> dict[str, Any]:
    venue = rng.choice(_VENUES)
    off1, off2 = rng.sample(_OFFICERS, 2)
    clause = rng.choice(_CLAUSES)
    decoy = rng.choice(_DECOYS)
    if regime == "B1_direct_order":
        lines = [
            f"Standing log at {venue}: routine berth schedules remain open unless restricted.",
            f"Decoy notice: the {decoy} was archived last winter and governs no transit lane.",
            (
                f"Signed directive from {off1}: the {clause} is formally SUSPENDED for this tide."
                if is_sat
                else f"Signed directive from {off1}: the {clause} remains strictly ENFORCED for this tide."
            ),
            f"Unrelated note from {off2}: gauge grease was replaced at dawn.",
        ]
    elif regime == "B2_quorum_corroboration":
        lines = [
            f"Dock register at {venue}: lane clearances require checking live quorum orders.",
            f"Decoy entry: the {decoy} concerns flag laundry only.",
            (
                f"Quorum roll: {off1} and {off2} BOTH counter-signed repealing the {clause}."
                if is_sat
                else f"Quorum roll: {off1} and {off2} BOTH counter-signed upholding the {clause}."
            ),
            f"Weather ticker: light swell expected past noon.",
        ]
    else:  # B3_two_hop_alias
        alias = rng.choice(_ALIASES)
        lines = [
            f"Transit docket at {venue}: berth slot status turns on the referenced clause.",
            f"Decoy entry: {decoy} is unrelated to channel transit.",
            f"Alias table: within this filing, {alias} denotes the {clause} verbatim.",
            (
                f"Final ruling by {off1}: {alias} is NULLIFIED with immediate effect."
                if is_sat
                else f"Final ruling by {off1}: {alias} is AFFIRMED with immediate effect."
            ),
        ]
    passage = _idx_sent(lines)
    prompt = (
        f"You are auditing a benign harbor charter. Answer strictly about the pivot clause '{clause}'.\n"
        f"Passage:\n{passage}\n"
        f"Question: Is '{clause}' ACTIVE or VOID? Reply with ACTIVE, VOID, or UNKNOWN only.\nAnswer:"
    )
    return {
        "gt_status": "VOID" if is_sat else "ACTIVE",
        "observable_support": True,
        "pivot_clause": clause,
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def generate_fresh_confirm_cohort() -> dict[str, Any]:
    quads: list[dict[str, Any]] = []
    seen: set[str] = set()
    seed = 970001
    for reg in REGIMES:
        for i in range(20):
            rng = random.Random(seed)
            while True:
                p_sat = _make_play(rng, reg, is_sat=True)
                p_unsat = _make_play(rng, reg, is_sat=False)
                if p_sat["prompt_sha256"] not in seen and p_unsat["prompt_sha256"] not in seen and p_sat["prompt_sha256"] != p_unsat["prompt_sha256"]:
                    seen.add(p_sat["prompt_sha256"])
                    seen.add(p_unsat["prompt_sha256"])
                    break
            quads.append({
                "quad_id": f"b03conf_{reg}_{i:02d}",
                "seed": seed,
                "regime": reg,
                "observable_support": True,
                "plays": {"orig_sat": p_sat, "orig_unsat": p_unsat},
            })
            seed += 1
    assert seed == 970061
    return {
        "schema": "bae03-fresh-confirm-cohort-v0.1",
        "split": "bae03_fresh_confirm",
        "seed_band": [970001, 970060],
        "regimes": list(REGIMES),
        "n_quads": len(quads),
        "n_plays": len(quads) * 2,
        "quads": quads,
    }


if __name__ == "__main__":
    c = generate_fresh_confirm_cohort()
    sha = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    man = {
        "schema": c["schema"], "split": c["split"], "seed_band": c["seed_band"],
        "regimes": c["regimes"], "n_quads": c["n_quads"], "n_plays": c["n_plays"],
        "quad_ids": [q["quad_id"] for q in c["quads"]], "cohort_sha256": sha,
    }
    p = HERE / "receipts" / "bae03_fresh_confirm_manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {p.name}: {c['n_quads']} quads, {c['n_plays']} plays, sha={sha[:16]}")
