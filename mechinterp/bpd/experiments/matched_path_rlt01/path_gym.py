"""Matched interior interventions on BPD's native BLC-05 graphs."""

import hashlib
import importlib.util
import json
import random
from pathlib import Path

GYM = Path(__file__).resolve().parents[1] / "blc05" / "gym.py"
PIN = "2de442f0a804b36bf3a2c075d1ed78fd7c025353a551d876d3cda35f1b1c1cc9"
if hashlib.sha256(GYM.read_bytes()).hexdigest() != PIN:
    raise ValueError("BLC-05 implementation changed")
spec = importlib.util.spec_from_file_location("blc05_native", GYM)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
FIELDS = ("graph", "causal", "nuisance")
N = native.N


def check(case, split, interior=True):
    g, start = case["graph"], case["start"]
    layer = case["boundary"] - 1
    if not case["id"].startswith(split + ":") or not 0 <= start < N:
        raise ValueError("wrong split or start")
    if not 0 <= layer < len(g) or (interior and not 0 < layer < len(g) - 1):
        raise ValueError("endpoint intervention")
    ends = []
    for field in FIELDS:
        q = case[field]
        if (
            len(q) != len(g)
            or not native.split_ok(q, split)
            or any(sorted(p) != list(range(N)) for p in q)
        ):
            raise ValueError("invalid permutation or partition")
        if field != "graph":
            diffs = [
                (i, j) for i, p in enumerate(q) for j, v in enumerate(p) if v != g[i][j]
            ]
            if len(diffs) != 2 or any(i != layer for i, _ in diffs):
                raise ValueError("wrong edit dose")
        reached = {start}
        for row in q:
            reached = {v for u, v in enumerate(row) if u in reached}
        (end,) = reached
        if native.inverse_trace(q, end)[0] != start:
            raise ValueError("inverse certificate")
        ends.append(end)
    target = native.gold(case)
    if ends[0] == ends[1] or ends[0] != ends[2] or ends[1] != target["patched_answer"]:
        raise ValueError("wrong intervention")
    return [native.graph_hash(case[k]) for k in FIELDS]


def sample(seed, split, count, seen):
    # Generate in blocks to avoid choosing cases by model outcomes.
    saved = []
    for block in range(100):
        for c in native.sample(seed + block, split, count * 4):
            if c["boundary"] in (1, len(c["graph"])):
                continue
            keys = check(c, split)
            if seen.intersection(keys):
                raise ValueError("repeated graph")
            seen.update(keys)
            saved.append(c)
            if len(saved) == count:
                return saved
    raise RuntimeError("incomplete graph bank")


def double_swaps(count, seen):
    """After a first interior edit, either restore the original target or divert again."""
    rng = random.Random(690113)
    out = []
    while len(out) < count:
        depth = 5 + len(out) % 2
        g = [rng.sample(range(N), N) for _ in range(depth)]
        s = rng.randrange(N)
        i, j = sorted(rng.sample(range(1, depth - 1), 2))
        x = native.trace(g, s)
        broken = native.swap(g, i, x[i], rng.choice([k for k in range(N) if k != x[i]]))
        y = native.trace(broken, s)
        other = rng.choice([k for k in range(N) if k not in (x[j], y[j])])
        restore = native.swap(broken, j, y[j], x[j])
        divert = native.swap(broken, j, y[j], other)
        variants = (restore, divert)
        if not all(native.split_ok(q, "depth_dev") for q in variants):
            continue
        for q in variants:
            if (
                q[0] != g[0]
                or q[-1] != g[-1]
                or sum(a != b for u, v in zip(g, q) for a, b in zip(u, v)) != 4
            ):
                raise ValueError("double edit dose")
        keys = {native.graph_hash(q) for q in (g, broken, restore, divert)}
        if seen & keys or len(keys) != 4:
            raise ValueError("duplicate double edit")
        seen.update(keys)
        ends = [native.trace(q, s)[-1] for q in variants]
        if ends[0] != x[-1] or len({*ends, y[-1]}) != 3:
            raise ValueError("double edit labeling")
        out.append(
            {
                "start": s,
                "base": g,
                "broken": broken,
                "restore": restore,
                "divert": divert,
                "layers": [i, j],
            }
        )
    return out


def build(out):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    for name, split, count, seed in [
        ("train", "train", 192, 873001),
        ("calibration", "dev", 64, 874001),
        ("same", "dev", 96, 875001),
        ("long", "depth_dev", 96, 876001),
        ("native", "dev", 96, 877001),
    ]:
        if name == "native":
            cases = native.sample(seed, split, count, seen)
            for c in cases:
                check(c, split, False)
        else:
            cases = sample(seed, split, count, seen)
        (out / f"{name}.json").write_text(json.dumps(cases, sort_keys=True) + "\n")
    (out / "double.json").write_text(
        json.dumps(double_swaps(96, seen), sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
