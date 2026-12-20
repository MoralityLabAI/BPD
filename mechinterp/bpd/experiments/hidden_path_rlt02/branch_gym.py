"""Paired reachability on synthetic layered graphs with active branching and merging."""

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

N = 8
VIEWS = ("base", "flip", "off")
PANELS = {
    "train": (192, 4, 3, 429032),
    "same": (96, 4, 3, 463915),
    "long": (128, 6, 3, 481651),
    "dense": (96, 6, 5, 562081),
}


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    with path.open("x") as f:
        print(canonical(data), file=f)


def trace(g, start):
    sets = [{start}]
    branches = merges = 0
    for layer in g:
        values = [v for u in sets[-1] for v in layer[u]]
        branches += len(values) > len(sets[-1])
        sets.append(set(values))
        merges += len(values) > len(sets[-1])
    return sets, branches, merges


def same_degrees(layer):
    return [len(row) for row in layer], Counter(i for row in layer for i in row)


def check(c, role):
    _, d, k, _ = PANELS[role]
    g = c["base"]
    s = c["start"]
    if not c["id"].startswith(role + "-") or s not in range(N):
        raise ValueError("role or start")
    for key in VIEWS:
        h = c[key]
        if len(h) != d or h[0] != g[0] or h[-1] != g[-1]:
            raise ValueError("endpoint mismatch")
        for t, layer in enumerate(h):
            if (
                len(layer) != N
                or sum(map(len, layer)) != N + k
                or any(
                    len(row) not in (1, 2)
                    or row != sorted(set(row))
                    or not set(row) <= set(range(N))
                    for row in layer
                )
                or same_degrees(layer) != same_degrees(g[t])
            ):
                raise ValueError("invalid layer or degree mismatch")
        _path, branch, merge = trace(h, s)
        if not branch or not merge:
            raise ValueError("no active branch or merge")
    base = trace(g, s)[0]
    for key in VIEWS[1:]:
        h = c[key]
        idx = [i for i in range(d) if h[i] != g[i]]
        if len(idx) != 1 or idx[0] != c["layer"]:
            raise ValueError("wrong changed layer")
        i = idx[0]
        changed = [u for u in range(N) if h[i][u] != g[i][u]]
        if (
            len(changed) != 2
            or len(set(changed) & base[i]) != int(key == "flip")
            or sum(len(set(h[i][j]) ^ set(g[i][j])) for j in changed) != 4
        ):
            raise ValueError("unmatched edit")
    end = trace(c["flip"], s)[0][-1]
    if (
        base != trace(c["off"], s)[0]
        or base[-1] - end != {c["lost"]}
        or end - base[-1] != {c["gained"]}
        or not 2 <= len(end) <= 6
    ):
        raise ValueError("incorrect reachability")


def layer(rng, k, dense):
    values = rng.choices(range(N), k=N) if dense else rng.sample(range(N), N)
    out = [[v] for v in values]
    for i in rng.sample(range(N), k):
        out[i].append((values[i] + rng.randint(1, N - 1)) % N)
        out[i].sort()
    return out


def swaps(g, t, rows):
    for a, b in rows:
        for x in g[t][a]:
            for y in g[t][b]:
                if x in g[t][b] or y in g[t][a]:
                    continue
                h = g[t].copy()
                h[a] = sorted((set(h[a]) - {x}) | {y})
                h[b] = sorted((set(h[b]) - {y}) | {x})
                yield g[:t] + [h] + g[t + 1 :]


def panel(role, seen):
    count, d, k, seed = PANELS[role]
    rng = random.Random(seed)
    out = []
    for trial in range(100000):
        s = rng.randrange(N)
        g = [layer(rng, k, role == "dense") for _ in range(d)]
        path, branch, merge = trace(g, s)
        if not (branch and merge and 2 <= len(path[-1]) <= 6):
            continue
        t = rng.randrange(1, d - 1)
        live = sorted(path[t])
        inactive = sorted(set(range(N)) - path[t])
        controls = list(
            swaps(g, t, [(a, b) for a in inactive for b in inactive if a < b])
        )
        if not controls:
            continue
        edits = list(swaps(g, t, [(a, b) for a in live for b in inactive]))
        rng.shuffle(edits)
        for h in edits:
            alt, branch, merge = trace(h, s)
            lost = path[-1] - alt[-1]
            gained = alt[-1] - path[-1]
            if not (len(lost) == len(gained) == 1 and branch and merge):
                continue
            case = {
                "id": f"{role}-{seed}-{trial}",
                "start": s,
                "base": g,
                "flip": h,
                "off": rng.choice(controls),
                "layer": t,
                "lost": lost.pop(),
                "gained": gained.pop(),
            }
            check(case, role)
            hashes = {canonical(case[f]) for f in VIEWS}
            if len(hashes) != 3 or hashes & seen:
                raise ValueError("graph reuse")
            seen.update(hashes)
            out.append(case)
            break
        if len(out) == count:
            return out
    raise RuntimeError("panel incomplete")


def generate(out):
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    for name in PANELS:
        bank = panel(name, seen)
        save(out / (name + ".json"), bank)
        print(name, len(bank), Counter(c["layer"] for c in bank))


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
