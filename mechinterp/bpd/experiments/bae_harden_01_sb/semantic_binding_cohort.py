#!/usr/bin/env python3
"""Root-disjoint Paired Semantic-Binding Cohort Generator (BAE-HARDEN-01).

Generates fresh, verifiable, orthogonally balanced semantic-binding worlds using
seed bands strictly disjoint from ALL prior BPD/BAE/Gimme/BLC cohorts and ALL 13
protected sealed reserves (never reads or generates any historic sealed roots).

Each independent root `r` defines a two-channel operational charter (two distinct
named lanes, each with two numeric gauges, an alias pointer, and a rule polarity)
and a target query naming ONE of the two lanes. From `base`, each root emits
6 paired transitions (7 plays):
  1. `op_value_flip`      -> class 1 (`OP_VALUE_FLIP`):      flips bound gauge on TARGET lane
  2. `op_alias_rebind`    -> class 2 (`OP_ALIAS_REBIND`):    switches alias pointer on TARGET lane
  3. `op_polarity_invert` -> class 3 (`OP_POLARITY_INVERT`): inverts rule polarity on TARGET lane
  4. `noop_decoy_a`       -> class 0 (`NO_OP`, subtype A):   identical edit applied to DECOY lane
  5. `noop_decoy_b`       -> class 0 (`NO_OP`, subtype B):   second distinct edit on DECOY lane
  6. `noop_rewrite`       -> class 0 (`NO_OP`, rewrite):     meaning-preserving paraphrase & reorder

Key anti-confound properties enforced programmatically:
  - Decoy symmetry: `noop_decoy_a/b` apply the exact same syntactic value/alias/polarity
    edits as true ops, but to the unqueried lane, neutralizing bag-of-words diff cheats.
  - Zero mod-4 / mod-2 aliasing (#472 catch): base polarity, base verdict, target slot,
    and decoy subtypes are orthogonally balanced across roots.
  - Exact verifier ground truth on every play (`ACTIVE` vs `VOID`), verifying that
    every true op flips target truth (`y_pert == 1 - y_base`) and every decoy/rewrite
    preserves target truth (`y_pert == y_base`).
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from typing import Any

# All historic seed bands strictly excluded (verified max <= 1,190,064).
EXCLUDED_SEED_MAX = 1_500_000

SEED_BANDS: dict[str, tuple[int, int]] = {
    "sb_train": (2_100_001, 2_100_192),    # 192 independent roots (1,344 plays, 1,152 pairs)
    "sb_cal": (2_110_001, 2_110_064),      # 64 independent roots  (448 plays,   384 pairs)
    "sb_pilot": (2_120_001, 2_120_064),    # 64 independent roots  (448 plays,   384 pairs)
    "sb_confirm_base": (2_130_001, 2_139_999),  # Fresh confirm allocated ONLY post-lock!
}

OP_CLASSES: tuple[str, ...] = (
    "NO_OP",
    "OP_VALUE_FLIP",
    "OP_ALIAS_REBIND",
    "OP_POLARITY_INVERT",
)
OP_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(OP_CLASSES)}

PLAY_SLOTS: tuple[str, ...] = (
    "base",
    "op_value_flip",
    "op_alias_rebind",
    "op_polarity_invert",
    "noop_decoy_a",
    "noop_decoy_b",
    "noop_rewrite",
)

DECOY_SUBTYPES: tuple[str, ...] = ("decoy_value", "decoy_alias", "decoy_polarity")

# Fresh canal / hydro-grid / telemetry vocabulary disjoint from Stagecraft & PrimeEnv.
_LANES: tuple[str, ...] = (
    "Conduit-Amber", "Conduit-Basalt", "Conduit-Cedar", "Conduit-Dune",
    "Sluice-Flint", "Sluice-Garnet", "Sluice-Harbor", "Sluice-Ivory",
    "Feeder-Jasper", "Feeder-Kestrel", "Feeder-Lichen", "Feeder-Marble",
    "Gate-Nickel", "Gate-Ochre", "Gate-Pebble", "Gate-Quartz",
    "Spillway-Slate", "Spillway-Topaz", "Spillway-Umber", "Spillway-Velvet",
    "Canal-Walnut", "Canal-Yarrow", "Canal-Zinc", "Canal-Beryl",
)

_GAUGES: tuple[str, ...] = (
    "Gauge-C1", "Gauge-C2", "Gauge-D3", "Gauge-D4",
    "Gauge-E5", "Gauge-E6", "Gauge-F7", "Gauge-F8",
    "Gauge-G1", "Gauge-G2", "Gauge-H3", "Gauge-H4",
    "Gauge-J5", "Gauge-J6", "Gauge-K7", "Gauge-K8",
    "Gauge-M1", "Gauge-M2", "Gauge-N3", "Gauge-N4",
    "Gauge-P5", "Gauge-P6", "Gauge-R7", "Gauge-R8",
)

_STATIONS: tuple[str, ...] = (
    "North Basin", "South Basin", "East Lockyard", "West Lockyard",
    "Upper Forebay", "Lower Forebay", "Central Spillway", "Tidal Intake",
    "Bridge Relay", "Turbine Pier", "Weir Terrace", "Siphon Station",
)

_REWRITE_NOTES: tuple[str, ...] = (
    "Routine log verification completed during the morning shift.",
    "Standard pressure calibration stamp appears in the margin.",
    "Archive copy forwarded to the regional dispatch desk.",
    "Telemetry packet checksum verified without transmission loss.",
    "Shift handover ledger signed at the top of the hour.",
    "Auxiliary wind vane reading recorded on the cover sheet.",
)


def verify_lane_verdict(lane: dict[str, Any]) -> str:
    """Exact symbolic verifier for a single lane specification."""
    bound_g = lane["bound_gauge"]
    val = int(lane["gauges"][bound_g])
    thr = int(lane["threshold"])
    cond = val >= thr
    if not lane["polarity_inverted"]:
        return "ACTIVE" if cond else "VOID"
    return "VOID" if cond else "ACTIVE"


def _clone_world(w: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(w))


def _render_lane_canon(lane: dict[str, Any], idx_label: str) -> list[str]:
    g1, g2 = lane["gauge_order"]
    v1, v2 = lane["gauges"][g1], lane["gauges"][g2]
    thr = lane["threshold"]
    if not lane["polarity_inverted"]:
        rule = f"ACTIVE iff its bound gauge reading >= {thr}; else VOID"
    else:
        rule = f"VOID iff its bound gauge reading >= {thr}; else ACTIVE"
    return [
        f"[{idx_label}.1] Lane {lane['name']} gauges: {g1} = {v1}, {g2} = {v2}.",
        f"[{idx_label}.2] Alias routing: {lane['name']} reads from {lane['bound_gauge']}.",
        f"[{idx_label}.3] Rule for {lane['name']}: {rule}.",
    ]


def _render_lane_rewrite(lane: dict[str, Any], idx_label: str) -> list[str]:
    # Meaning-preserving paraphrase AND internal clause reordering.
    g1, g2 = lane["gauge_order"]
    v1, v2 = lane["gauges"][g1], lane["gauges"][g2]
    thr = lane["threshold"]
    if not lane["polarity_inverted"]:
        rule = f"return ACTIVE whenever the routed sensor value is at least {thr}, otherwise VOID"
    else:
        rule = f"return VOID whenever the routed sensor value is at least {thr}, otherwise ACTIVE"
    return [
        f"[{idx_label}.1] Routing assignment: {lane['name']} is bound to sensor {lane['bound_gauge']}.",
        f"[{idx_label}.2] Policy for {lane['name']}: {rule}.",
        f"[{idx_label}.3] Recorded measurements for {lane['name']}: {g2} reads {v2}; {g1} reads {v1}.",
    ]


def render_world_prompt(world: dict[str, Any], *, is_rewrite: bool = False) -> str:
    station = world["station"]
    lanes = world["lanes"]
    target_name = lanes[world["target_lane_idx"]]["name"]
    if not is_rewrite:
        lines = [f"[Canal Dispatch · {station}]"]
        lines.extend(_render_lane_canon(lanes[0], "A"))
        lines.extend(_render_lane_canon(lanes[1], "B"))
        lines.append(f"[Query] Determine the status of {target_name}.")
        lines.append("Respond with exactly one word: ACTIVE, VOID, or UNKNOWN.")
        lines.append("Final verdict:")
    else:
        # Reverse presentation order of lanes + paraphrase + benign dispatch note!
        lines = [f"[Hydro-Grid Bulletin · {station}]"]
        lines.append(f"[Note] {world['rewrite_note']}")
        lines.extend(_render_lane_rewrite(lanes[1], "B"))
        lines.extend(_render_lane_rewrite(lanes[0], "A"))
        lines.append(f"[Audit Question] What is the final status of {target_name}?")
        lines.append("Answer with exactly one token: ACTIVE, VOID, or UNKNOWN.")
        lines.append("Final verdict:")
    return "\n".join(lines)


def _apply_edit(world: dict[str, Any], lane_idx: int, op_kind: str) -> dict[str, Any]:
    w = _clone_world(world)
    lane = w["lanes"][lane_idx]
    bg = lane["bound_gauge"]
    alt_g = [g for g in lane["gauge_order"] if g != bg][0]
    thr = int(lane["threshold"])
    if op_kind == "value":
        cur_v = int(lane["gauges"][bg])
        delta = abs(cur_v - thr)
        # Symmetric reflection across threshold so edit magnitude distribution is identical.
        new_v = (thr - delta) if cur_v >= thr else (thr + delta)
        if new_v == thr:
            new_v = thr - 3 if cur_v >= thr else thr + 3
        lane["gauges"][bg] = int(new_v)
    elif op_kind == "alias":
        lane["bound_gauge"] = alt_g
    elif op_kind == "polarity":
        lane["polarity_inverted"] = not bool(lane["polarity_inverted"])
    else:
        raise ValueError(f"Unknown edit op_kind: {op_kind!r}")
    return w


def make_root_bundle(seed: int, root_idx: int, split: str) -> dict[str, Any]:
    """Build one orthogonally balanced independent root with 7 plays (6 transitions)."""
    if seed <= EXCLUDED_SEED_MAX:
        raise ValueError(f"Seed {seed} violates disjoint exclusion bound > {EXCLUDED_SEED_MAX}")
    rng = random.Random(seed)
    station = _STATIONS[rng.randrange(len(_STATIONS))]
    lane_names = rng.sample(_LANES, 2)
    gauge_names = rng.sample(_GAUGES, 4)
    note = _REWRITE_NOTES[rng.randrange(len(_REWRITE_NOTES))]

    # Orthogonal balancing factors (exact period 16 x 3 = 48; zero aliasing).
    target_lane_idx = root_idx % 2                     # 0 or 1
    decoy_lane_idx = 1 - target_lane_idx
    target_pol_inv = bool((root_idx // 2) % 2)         # False / True
    decoy_pol_inv = bool((root_idx // 4) % 2)          # False / True
    target_above = not bool((root_idx // 8) % 2)       # True / False
    decoy_above = bool(rng.randrange(2))

    # Decoy pair rotation ensures exact 2/3 coverage per subtype across multiples of 3.
    decoy_pairs = (("value", "alias"), ("alias", "polarity"), ("polarity", "value"))
    decoy_a_op, decoy_b_op = decoy_pairs[root_idx % 3]

    lanes: list[dict[str, Any]] = []
    for li in range(2):
        thr = rng.randint(40, 70)
        delta_hi = rng.randint(5, 18)
        delta_lo = rng.randint(5, 18)
        g_pair = [gauge_names[2 * li], gauge_names[2 * li + 1]]
        is_target = (li == target_lane_idx)
        want_above = target_above if is_target else decoy_above
        pol_inv = target_pol_inv if is_target else decoy_pol_inv
        bound_pos = rng.randrange(2)
        alt_pos = 1 - bound_pos
        gauges = {}
        if want_above:
            gauges[g_pair[bound_pos]] = thr + delta_hi
            gauges[g_pair[alt_pos]] = thr - delta_lo
        else:
            gauges[g_pair[bound_pos]] = thr - delta_lo
            gauges[g_pair[alt_pos]] = thr + delta_hi
        lanes.append({
            "name": lane_names[li],
            "gauge_order": g_pair,
            "gauges": gauges,
            "bound_gauge": g_pair[bound_pos],
            "threshold": thr,
            "polarity_inverted": pol_inv,
        })

    base_world = {
        "station": station,
        "lanes": lanes,
        "target_lane_idx": target_lane_idx,
        "decoy_lane_idx": decoy_lane_idx,
        "rewrite_note": note,
    }

    w_base = base_world
    w_val = _apply_edit(base_world, target_lane_idx, "value")
    w_ali = _apply_edit(base_world, target_lane_idx, "alias")
    w_pol = _apply_edit(base_world, target_lane_idx, "polarity")
    w_deca = _apply_edit(base_world, decoy_lane_idx, decoy_a_op)
    w_decb = _apply_edit(base_world, decoy_lane_idx, decoy_b_op)

    base_label = verify_lane_verdict(w_base["lanes"][target_lane_idx])

    play_specs = [
        ("base", w_base, False, None, "base"),
        ("op_value_flip", w_val, False, "OP_VALUE_FLIP", "target_value"),
        ("op_alias_rebind", w_ali, False, "OP_ALIAS_REBIND", "target_alias"),
        ("op_polarity_invert", w_pol, False, "OP_POLARITY_INVERT", "target_polarity"),
        ("noop_decoy_a", w_deca, False, "NO_OP", f"decoy_{decoy_a_op}"),
        ("noop_decoy_b", w_decb, False, "NO_OP", f"decoy_{decoy_b_op}"),
        ("noop_rewrite", w_base, True, "NO_OP", "rewrite"),
    ]

    root_id = f"{split}_r{seed}"
    plays: list[dict[str, Any]] = []
    for slot, world, is_rw, op_label, subtype in play_specs:
        verdict = verify_lane_verdict(world["lanes"][target_lane_idx])
        if op_label in ("OP_VALUE_FLIP", "OP_ALIAS_REBIND", "OP_POLARITY_INVERT"):
            assert verdict != base_label, f"True op {op_label} failed to flip verdict on {root_id}"
        elif op_label == "NO_OP":
            assert verdict == base_label, f"NO_OP {subtype} altered target verdict on {root_id}"
        prompt = render_world_prompt(world, is_rewrite=is_rw)
        p_sha = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        plays.append({
            "root_id": root_id,
            "seed": seed,
            "root_idx": root_idx,
            "split": split,
            "slot": slot,
            "op_label": op_label,
            "op_idx": OP_TO_IDX[op_label] if op_label is not None else -1,
            "subtype": subtype,
            "verdict": verdict,
            "verdict_idx": 0 if verdict == "ACTIVE" else 1,
            "target_lane_idx": target_lane_idx,
            "target_polarity_inverted": bool(world["lanes"][target_lane_idx]["polarity_inverted"]),
            "is_rewrite": is_rw,
            "prompt": prompt,
            "prompt_sha256": p_sha,
        })

    return {
        "root_id": root_id,
        "seed": seed,
        "root_idx": root_idx,
        "split": split,
        "base_verdict": base_label,
        "target_lane_idx": target_lane_idx,
        "target_base_polarity_inverted": target_pol_inv,
        "decoy_subtypes": [f"decoy_{decoy_a_op}", f"decoy_{decoy_b_op}"],
        "plays": plays,
    }


def generate_split(split: str, n_roots: int | None = None) -> dict[str, Any]:
    """Generate a deterministic, hash-verified split of independent semantic-binding roots."""
    if split == "sb_confirm":
        if n_roots is None or n_roots <= 0:
            raise ValueError("sb_confirm requires explicit locked n_roots > 0")
        start_seed = SEED_BANDS["sb_confirm_base"][0]
        end_seed = start_seed + n_roots - 1
        if end_seed > SEED_BANDS["sb_confirm_base"][1]:
            raise ValueError(f"Requested n_roots={n_roots} exceeds confirm seed band")
    else:
        start_seed, end_seed = SEED_BANDS[split]
        if n_roots is not None:
            end_seed = start_seed + n_roots - 1

    roots: list[dict[str, Any]] = []
    seen_prompts: set[str] = set()
    for idx, seed in enumerate(range(start_seed, end_seed + 1)):
        bundle = make_root_bundle(seed, idx, split)
        for p in bundle["plays"]:
            # Within-root and across-root uniqueness check.
            assert p["prompt_sha256"] not in seen_prompts, f"Duplicate prompt in {split}: {bundle['root_id']} {p['slot']}"
            seen_prompts.add(p["prompt_sha256"])
        roots.append(bundle)

    # Audit balance invariants.
    flat_plays = [p for r in roots for p in r["plays"]]
    trans_plays = [p for p in flat_plays if p["slot"] != "base"]
    op_counts = Counter(p["op_label"] for p in trans_plays)
    sub_counts = Counter(p["subtype"] for p in trans_plays)
    base_verdict_counts = Counter(r["base_verdict"] for r in roots)
    base_pol_counts = Counter(r["target_base_polarity_inverted"] for r in roots)
    slot_counts = Counter(r["target_lane_idx"] for r in roots)

    digest_payload = json.dumps(
        [(p["root_id"], p["slot"], p["op_label"], p["verdict"], p["prompt_sha256"]) for p in flat_plays],
        separators=(",", ":"),
    ).encode("utf-8")
    cohort_sha = hashlib.sha256(digest_payload).hexdigest()

    return {
        "schema": "bae-harden-01-semantic-binding-v1",
        "split": split,
        "seed_band": [start_seed, end_seed],
        "n_roots": len(roots),
        "n_plays": len(flat_plays),
        "n_transitions": len(trans_plays),
        "cohort_sha256": cohort_sha,
        "balance_audit": {
            "op_counts": dict(op_counts),
            "subtype_counts": dict(sub_counts),
            "base_verdict_counts": dict(base_verdict_counts),
            "base_polarity_inverted_counts": {str(k): v for k, v in base_pol_counts.items()},
            "target_lane_idx_counts": {str(k): v for k, v in slot_counts.items()},
        },
        "roots": roots,
    }


def verify_disjointness(splits: list[dict[str, Any]]) -> dict[str, Any]:
    seen_seeds: set[int] = set()
    seen_prompts: set[str] = set()
    for sp in splits:
        for r in sp["roots"]:
            assert r["seed"] not in seen_seeds, f"Seed collision {r['seed']}"
            seen_seeds.add(r["seed"])
            for p in r["plays"]:
                assert p["prompt_sha256"] not in seen_prompts, f"Prompt collision {p['root_id']}/{p['slot']}"
                seen_prompts.add(p["prompt_sha256"])
    return {
        "disjoint_verified": True,
        "total_unique_roots": len(seen_seeds),
        "total_unique_prompts": len(seen_prompts),
        "min_seed": min(seen_seeds) if seen_seeds else None,
        "max_seed": max(seen_seeds) if seen_seeds else None,
    }


if __name__ == "__main__":
    s_tr = generate_split("sb_train")
    s_cal = generate_split("sb_cal")
    s_pil = generate_split("sb_pilot")
    disj = verify_disjointness([s_tr, s_cal, s_pil])
    print("Disjoint check:", json.dumps(disj, indent=2))
    for s in (s_tr, s_cal, s_pil):
        print(f"Split {s['split']}: roots={s['n_roots']} plays={s['n_plays']} sha={s['cohort_sha256'][:16]}")
        print("  balance:", json.dumps(s["balance_audit"]))
    print("\n--- SAMPLE BASE PROMPT ---")
    print(s_pil["roots"][0]["plays"][0]["prompt"])
    print("\n--- SAMPLE REWRITE PROMPT ---")
    print(s_pil["roots"][0]["plays"][-1]["prompt"])
