"""Generate fresh 3-way sealed splits (cal=72, dev=72, conf=72) for BPD-GAUGE-05.

Guarantees:
1. Balanced across logic, arithmetic, and state_tracking (24/24/24 per split).
2. Strictly disjoint across cal, dev, conf, AND all 192 prompts from BPD-GAUGE-04.
3. Calibration split is strictly readout-blind (keys = {root_id, family, prompt} only).
4. Emits an independently verifiable canonical sorted-BLAKE3 item-digest partition witness
   (`split_disjointness_witness.json`), closing GAUGE-WHIR-03 Section 5.1's open gap
   between unequal file hashes and mathematical example-level disjointness.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
from typing import Any

import blake3

HERE = Path(__file__).resolve().parent
G04_SPLITS_PATH = HERE.parent / "bpd_gauge_04" / "sealed_splits_data.json"
DOMAIN_ITEM = b"BPD-GAUGE-05/SPLIT-ITEM-DIGEST/V1:"
DOMAIN_SET = b"BPD-GAUGE-05/SPLIT-SET-ROOT/V1:"


def _item_blake3(prompt: str) -> str:
    norm = prompt.replace("\r\n", "\n").strip()
    return blake3.blake3(DOMAIN_ITEM + norm.encode("utf-8")).hexdigest()


def _set_blake3(sorted_digests: list[str]) -> str:
    h = blake3.blake3(DOMAIN_SET)
    for d in sorted_digests:
        h.update(d.encode("ascii") + b"\n")
    return h.hexdigest()


def _eval_op(op: str, a: bool, b: bool) -> bool:
    if op == "AND":
        return a and b
    if op == "OR":
        return a or b
    if op == "XOR":
        return a != b
    raise ValueError(op)


def _gen_logic(rng: random.Random, seen: set[str], target_gold: bool) -> tuple[str, str]:
    ops = ["AND", "OR", "XOR"]
    while True:
        a, b, c, d = (rng.choice([True, False]) for _ in range(4))
        op1, op2, op3 = rng.choice(ops), rng.choice(ops), rng.choice(ops)
        na, nb, nc, nd = (rng.choice([False, True]) for _ in range(4))
        va = (not a) if na else a
        vb = (not b) if nb else b
        vc = (not c) if nc else c
        vd = (not d) if nd else d
        val = _eval_op(op3, _eval_op(op1, va, vb), _eval_op(op2, vc, vd))
        if val != target_gold:
            continue
        ta = "NOT A" if na else "A"
        tb = "NOT B" if nb else "B"
        tc = "NOT C" if nc else "C"
        td = "NOT D" if nd else "D"
        prompt = (
            "Evaluate the boolean expression. Reply with ONLY True or False.\n"
            f"A={a}, B={b}, C={c}, D={d}.\n"
            f"Expression: (({ta} {op1} {tb}) {op3} ({tc} {op2} {td}))\n"
            "Answer: <think>\n\n</think>\n\n"
        )
        if prompt not in seen:
            seen.add(prompt)
            return prompt, ("True" if val else "False")


def _gen_arithmetic(rng: random.Random, seen: set[str], target_gold: bool) -> tuple[str, str]:
    while True:
        a = rng.randint(12, 89)
        b = rng.randint(12, 89)
        c = rng.randint(12, 89)
        d = rng.randint(12, 89)
        if (a + b) == (c + d):
            continue
        # Keep difficulty non-trivial (difference between 1 and 28)
        if abs((a + b) - (c + d)) > 28:
            continue
        val = (a + b) > (c + d)
        if val != target_gold:
            continue
        prompt = (
            "Evaluate the arithmetic inequality. Reply with ONLY True or False.\n"
            f"Statement: ({a} + {b}) > ({c} + {d})\n"
            "Answer: <think>\n\n</think>\n\n"
        )
        if prompt not in seen:
            seen.add(prompt)
            return prompt, ("True" if val else "False")


def _gen_state_tracking(rng: random.Random, seen: set[str], target_gold: bool) -> tuple[str, str]:
    step_kinds = [
        "toggle_a",
        "toggle_b",
        "toggle_both",
        "swap",
        "set_a_on",
        "set_a_off",
        "set_b_on",
        "set_b_off",
    ]
    while True:
        la = rng.choice([True, False])
        lb = rng.choice([True, False])
        init_a, init_b = la, lb
        s1 = rng.choice(step_kinds)
        s2 = rng.choice(step_kinds)
        if s1 == s2:
            continue
        lines = []
        for idx, st in enumerate((s1, s2), 1):
            if st == "toggle_a":
                la = not la
                lines.append(f"Step {idx}: Flip Lamp A.")
            elif st == "toggle_b":
                lb = not lb
                lines.append(f"Step {idx}: Flip Lamp B.")
            elif st == "toggle_both":
                la, lb = not la, not lb
                lines.append(f"Step {idx}: Flip both Lamp A and Lamp B.")
            elif st == "swap":
                la, lb = lb, la
                lines.append(f"Step {idx}: Swap the states of Lamp A and Lamp B.")
            elif st == "set_a_on":
                la = True
                lines.append(f"Step {idx}: Turn Lamp A ON.")
            elif st == "set_a_off":
                la = False
                lines.append(f"Step {idx}: Turn Lamp A OFF.")
            elif st == "set_b_on":
                lb = True
                lines.append(f"Step {idx}: Turn Lamp B ON.")
            elif st == "set_b_off":
                lb = False
                lines.append(f"Step {idx}: Turn Lamp B OFF.")
        query_lamp = rng.choice(["A", "B"])
        val = la if query_lamp == "A" else lb
        if val != target_gold:
            continue
        prompt = (
            "Track two lamps (ON or OFF). Reply with ONLY True or False.\n"
            f"Start: Lamp A is {'ON' if init_a else 'OFF'}, Lamp B is {'ON' if init_b else 'OFF'}.\n"
            f"{lines[0]}\n"
            f"{lines[1]}\n"
            f"Question: At the end, is Lamp {query_lamp} ON?\n"
            "Answer: <think>\n\n</think>\n\n"
        )
        if prompt not in seen:
            seen.add(prompt)
            return prompt, ("True" if val else "False")


def _build_balanced_split(
    rng: random.Random,
    seen: set[str],
    prefix: str,
    per_family: int = 24,
    include_gold: bool = True,
) -> list[dict[str, Any]]:
    gens = {
        "logic": _gen_logic,
        "arithmetic": _gen_arithmetic,
        "state_tracking": _gen_state_tracking,
    }
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for fam, fn in gens.items():
        targets = [True] * (per_family // 2) + [False] * (per_family - per_family // 2)
        rng.shuffle(targets)
        rows = []
        for t in targets:
            prompt, gold = fn(rng, seen, t)
            row: dict[str, Any] = {"family": fam, "prompt": prompt}
            if include_gold:
                row["gold"] = gold
            rows.append(row)
        by_fam[fam] = rows

    # Interleave families deterministically so every prefix is balanced
    out: list[dict[str, Any]] = []
    idx = 0
    for i in range(per_family):
        for fam in ("logic", "arithmetic", "state_tracking"):
            row = dict(by_fam[fam][i])
            ordered: dict[str, Any] = {
                "root_id": f"{prefix}-{idx:03d}",
                "family": row["family"],
                "prompt": row["prompt"],
            }
            if include_gold:
                ordered["gold"] = row["gold"]
            out.append(ordered)
            idx += 1
    return out


def verify_disjointness_witness(witness: dict[str, Any]) -> tuple[bool, str]:
    """Independent verifier for canonical sorted-BLAKE3 item-digest partition witness."""
    entries = witness.get("sorted_entries", [])
    if not entries:
        return False, "REJECT_EMPTY_WITNESS"
    # 1. Strict ascending order proves pairwise uniqueness across ALL partitions!
    for i in range(len(entries) - 1):
        if not (entries[i]["item_blake3"] < entries[i + 1]["item_blake3"]):
            return False, "REJECT_SPLIT_EXAMPLE_OVERLAP"
    # 2. Verify every partition's exact count and per-partition set-root BLAKE3 digest!
    by_part: dict[str, list[str]] = {}
    for e in entries:
        by_part.setdefault(e["partition"], []).append(e["item_blake3"])
    claimed_roots = witness.get("partition_set_blake3", {})
    claimed_counts = witness.get("partition_counts", {})
    if set(by_part.keys()) != set(claimed_roots.keys()) or set(by_part.keys()) != set(claimed_counts.keys()):
        return False, "REJECT_PARTITION_SET_MISMATCH"
    for part, digs in by_part.items():
        if len(digs) != claimed_counts[part]:
            return False, "REJECT_PARTITION_COUNT_MISMATCH"
        if _set_blake3(sorted(digs)) != claimed_roots[part]:
            return False, "REJECT_PARTITION_ROOT_MISMATCH"
    return True, "ACCEPT_DISJOINT_PARTITIONS"


def main() -> None:
    g04 = json.loads(G04_SPLITS_PATH.read_text(encoding="utf-8"))
    g04_prompts = [x["prompt"] for x in g04["calibration_split_readout_blind"]] + [
        x["prompt"] for x in g04["eval_split_sealed"]
    ]
    seen: set[str] = set(g04_prompts)
    assert len(seen) == 192, f"Expected 192 unique GAUGE-04 prompts, got {len(seen)}"

    rng = random.Random(20260501)
    cal = _build_balanced_split(rng, seen, "GAUGE05-CAL", per_family=24, include_gold=False)
    dev = _build_balanced_split(rng, seen, "GAUGE05-DEV", per_family=24, include_gold=True)
    conf = _build_balanced_split(rng, seen, "GAUGE05-CONF", per_family=24, include_gold=True)

    # Assert strict readout-blind keys on cal and 0 overlap across all 4 partitions
    for x in cal:
        assert set(x.keys()) == {"root_id", "family", "prompt"}
    s_g04 = set(g04_prompts)
    s_cal = {x["prompt"] for x in cal}
    s_dev = {x["prompt"] for x in dev}
    s_conf = {x["prompt"] for x in conf}
    assert len(s_g04 | s_cal | s_dev | s_conf) == 192 + 72 + 72 + 72

    # Write separate split files so conf remains physically separated and unopened unless dev gate passes
    cal_bytes = (json.dumps({"schema": "bpd-gauge-05-cal-readout-blind/v1", "items": cal}, indent=2, sort_keys=True) + "\n").encode("utf-8")
    dev_bytes = (json.dumps({"schema": "bpd-gauge-05-dev-labeled/v1", "items": dev}, indent=2, sort_keys=True) + "\n").encode("utf-8")
    conf_bytes = (json.dumps({"schema": "bpd-gauge-05-conf-sealed/v1", "items": conf}, indent=2, sort_keys=True) + "\n").encode("utf-8")

    (HERE / "cal_split_readout_blind.json").write_bytes(cal_bytes)
    (HERE / "dev_split_labeled.json").write_bytes(dev_bytes)
    (HERE / "conf_split_sealed.json").write_bytes(conf_bytes)

    # Build canonical sorted-BLAKE3 item-digest partition witness
    raw_entries = []
    for part, prompts in [
        ("gauge04_archive", g04_prompts),
        ("gauge05_cal", [x["prompt"] for x in cal]),
        ("gauge05_dev", [x["prompt"] for x in dev]),
        ("gauge05_conf", [x["prompt"] for x in conf]),
    ]:
        for pr in prompts:
            raw_entries.append({"item_blake3": _item_blake3(pr), "partition": part})
    sorted_entries = sorted(raw_entries, key=lambda e: e["item_blake3"])
    part_roots = {}
    part_counts = {}
    for part in ("gauge04_archive", "gauge05_cal", "gauge05_dev", "gauge05_conf"):
        digs = [e["item_blake3"] for e in sorted_entries if e["partition"] == part]
        part_counts[part] = len(digs)
        part_roots[part] = _set_blake3(digs)

    witness = {
        "schema": "bpd-gauge-05-split-disjointness-witness/v1",
        "domain_item_tag": DOMAIN_ITEM.decode("ascii"),
        "domain_set_tag": DOMAIN_SET.decode("ascii"),
        "total_unique_items": len(sorted_entries),
        "partition_counts": part_counts,
        "partition_set_blake3": part_roots,
        "sorted_entries": sorted_entries,
    }
    ok, code = verify_disjointness_witness(witness)
    assert ok and code == "ACCEPT_DISJOINT_PARTITIONS", f"Witness self-check failed: {code}"
    wit_bytes = (json.dumps(witness, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (HERE / "split_disjointness_witness.json").write_bytes(wit_bytes)

    manifest = {
        "schema": "bpd-gauge-05-sealed-splits-manifest/v1",
        "seed": 20260501,
        "counts": {
            "gauge04_archive": 192,
            "cal_readout_blind": len(cal),
            "dev_labeled": len(dev),
            "conf_sealed": len(conf),
            "per_family_each_split": {"arithmetic": 24, "logic": 24, "state_tracking": 24},
            "dev_gold_true_by_family": {
                fam: sum(1 for x in dev if x["family"] == fam and x["gold"] == "True")
                for fam in ("arithmetic", "logic", "state_tracking")
            },
            "conf_gold_true_by_family": {
                fam: sum(1 for x in conf if x["family"] == fam and x["gold"] == "True")
                for fam in ("arithmetic", "logic", "state_tracking")
            },
        },
        "disjointness_verified": {
            "cal_vs_dev_overlap": 0,
            "cal_vs_conf_overlap": 0,
            "dev_vs_conf_overlap": 0,
            "all_g05_vs_g04_overlap": 0,
            "witness_verdict": code,
            "calibration_keys_only": ["root_id", "family", "prompt"],
        },
        "file_sha256": {
            "cal_split_readout_blind.json": hashlib.sha256(cal_bytes).hexdigest(),
            "dev_split_labeled.json": hashlib.sha256(dev_bytes).hexdigest(),
            "conf_split_sealed.json": hashlib.sha256(conf_bytes).hexdigest(),
            "split_disjointness_witness.json": hashlib.sha256(wit_bytes).hexdigest(),
        },
        "partition_set_blake3": part_roots,
    }
    (HERE / "SEALED_SPLITS_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Generated GAUGE-05 splits: cal={len(cal)}, dev={len(dev)}, conf={len(conf)}; witness={code} ({len(sorted_entries)} unique items)")


if __name__ == "__main__":
    main()
