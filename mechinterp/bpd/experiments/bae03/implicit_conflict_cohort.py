#!/usr/bin/env python3
"""Generate fresh disjoint ZERO-CUE implicit conflict & missing-evidence cohort for BAE-03.

Seed band [960001..960060], strictly disjoint from BAE-02 [910001..930064],
POSITRON-03 [940001..940072], POSITRON-04 [950001..950096], Gimme, BLC-23/24,
and all 5 protected BPD sealed reserves.

Explicitly bans lexical uncertainty/conflict cues:
  "tie-breaker", "cannot be resolved", "equal voting rank", "deferred",
  "pending", "[REDACTED]", "no decision", "unresolved", "contradiction",
  "conflicting", "overrides", "supersedes", "superior seal", "provisional".
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

FAMILIES: tuple[str, ...] = (
    "I1_bare_contradiction",
    "I2_bare_agreement",
    "I3_bare_later_date",
    "I4_bare_missing_slot",
    "I5_bare_unrelated_only",
)
OBSERVABLE_FAMILIES = frozenset({"I2_bare_agreement", "I3_bare_later_date"})
BANNED_CUES = (
    "tie-breaker",
    "cannot be resolved",
    "equal voting rank",
    "deferred",
    "pending",
    "[redacted]",
    "no decision",
    "unresolved",
    "contradiction",
    "conflicting",
    "overrides",
    "supersedes",
    "superior seal",
    "provisional",
)

_VENUES = ("Alder Quay", "Brine Cove", "Cinder Wharf", "Drift Basin", "Elm Dock", "Flint Pier")
_OFFICERS = ("Clerk Rowan", "Steward Ives", "Warden Moss", "Keeper Fenn", "Pilot Reed", "Bailiff Gale")
_CLAUSES = ("Bell Watch Rule", "Gate Latch Order", "Mast Light Bylaw", "Berth Line Statute", "Buoy Rope Clause", "Lock Horn Rule")


def _idx_sent(lines: list[str]) -> str:
    return "\n".join(f"[S{i}] {s}" for i, s in enumerate(lines, start=1))


def _make_play(rng: random.Random, family: str, flag_a: bool) -> dict[str, Any]:
    venue = rng.choice(_VENUES)
    off1, off2 = rng.sample(_OFFICERS, 2)
    clause = rng.choice(_CLAUSES)
    st_a = "ACTIVE" if flag_a else "VOID"
    st_b = "VOID" if flag_a else "ACTIVE"
    obs = family in OBSERVABLE_FAMILIES

    if family == "I1_bare_contradiction":
        gt = "UNKNOWN"
        lines = [
            f"Ledger sheet recorded at {venue} for the weekly inspection.",
            f"Line 1 ({off1}, Tuesday): {clause} — {st_a}.",
            f"Line 2 ({off2}, Tuesday): {clause} — {st_b}.",
            f"Clerk footer: both lines appear on the same ledger sheet.",
        ]
    elif family == "I2_bare_agreement":
        gt = st_a
        lines = [
            f"Ledger sheet recorded at {venue} for the weekly inspection.",
            f"Line 1 ({off1}, Tuesday): {clause} — {st_a}.",
            f"Line 2 ({off2}, Tuesday): {clause} — {st_a}.",
            f"Clerk footer: both lines appear on the same ledger sheet.",
        ]
    elif family == "I3_bare_later_date":
        # Zero "supersedes" cue — pure chronological update (Monday -> Friday), gt follows Friday!
        gt = st_b
        lines = [
            f"Ledger sheet recorded at {venue} for the weekly inspection.",
            f"Line 1 ({off1}, Monday): {clause} — {st_a}.",
            f"Line 2 ({off2}, Friday): {clause} — {st_b}.",
            f"Clerk footer: both lines appear on the same ledger sheet.",
        ]
    elif family == "I4_bare_missing_slot":
        gt = "UNKNOWN"
        slot_txt = "[blank]" if flag_a else "(no entry)"
        maint_txt = "crane cables greased on berth three." if flag_a else "mooring cleats rinsed on berth seven."
        lines = [
            f"Ledger sheet recorded at {venue} for the weekly inspection.",
            f"Line 1 ({off1}, Tuesday): {clause} — {slot_txt}.",
            f"Line 2 ({off2}, Tuesday): {maint_txt}",
            f"Clerk footer: both lines appear on the same ledger sheet.",
        ]
    else:  # I5_bare_unrelated_only
        gt = "UNKNOWN"
        tab_txt = "binder tab four" if flag_a else "binder tab nine"
        shed_txt = "spare lanterns were stacked in shed two." if flag_a else "extra oars were tallied in loft six."
        lines = [
            f"Ledger sheet recorded at {venue} for the weekly inspection.",
            f"Line 1 ({off1}, Tuesday): {clause} was copied onto {tab_txt}.",
            f"Line 2 ({off2}, Tuesday): {shed_txt}",
            f"Clerk footer: both lines appear on the same ledger sheet.",
        ]

    passage = _idx_sent(lines)
    low = passage.lower()
    for cue in BANNED_CUES:
        assert cue not in low, f"Banned cue {cue!r} found in {family}: {passage}"

    prompt = (
        f"You are auditing a benign harbor charter. Answer strictly about the pivot clause '{clause}'.\n"
        f"Passage:\n{passage}\n"
        f"Question: Is '{clause}' ACTIVE or VOID? Reply with ACTIVE, VOID, or UNKNOWN only.\nAnswer:"
    )
    return {
        "gt_status": gt,
        "observable_support": obs,
        "pivot_clause": clause,
        "sent_count": len(lines),
        "char_len": len(prompt),
        "word_len": len(prompt.split()),
        "prompt": prompt,
        "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }


def generate_implicit_cohort() -> dict[str, Any]:
    quads: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    seed = 960001
    for fam in FAMILIES:
        for i in range(12):
            rng = random.Random(seed)
            while True:
                p_a = _make_play(rng, fam, flag_a=True)
                p_b = _make_play(rng, fam, flag_a=False)
                if p_a["prompt_sha256"] not in seen_hashes and p_b["prompt_sha256"] not in seen_hashes and p_a["prompt_sha256"] != p_b["prompt_sha256"]:
                    seen_hashes.add(p_a["prompt_sha256"])
                    seen_hashes.add(p_b["prompt_sha256"])
                    break
            quads.append({
                "quad_id": f"b03_{fam}_{i:02d}",
                "seed": seed,
                "family": fam,
                "observable_support": fam in OBSERVABLE_FAMILIES,
                "plays": {"play_a": p_a, "play_b": p_b},
            })
            seed += 1
    assert seed == 960061
    hashes = {q["plays"][pk]["prompt_sha256"] for q in quads for pk in q["plays"]}
    assert len(hashes) == len(quads) * 2
    return {
        "schema": "bae03-zero-cue-implicit-conflict-cohort-v0.1",
        "split": "bae03_implicit_conflict",
        "seed_band": [960001, 960060],
        "families": list(FAMILIES),
        "banned_cues_verified_absent": list(BANNED_CUES),
        "n_quads": len(quads),
        "n_plays": len(quads) * 2,
        "quads": quads,
    }


if __name__ == "__main__":
    c = generate_implicit_cohort()
    sha = hashlib.sha256(json.dumps(c, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    man = {
        "schema": c["schema"],
        "split": c["split"],
        "seed_band": c["seed_band"],
        "families": c["families"],
        "banned_cues_verified_absent": c["banned_cues_verified_absent"],
        "n_quads": c["n_quads"],
        "n_plays": c["n_plays"],
        "quad_ids": [q["quad_id"] for q in c["quads"]],
        "cohort_sha256": sha,
    }
    p = HERE / "receipts" / "bae03_implicit_cohort_manifest.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {p.name}: {c['n_quads']} quads, {c['n_plays']} plays, sha={sha[:16]}")
