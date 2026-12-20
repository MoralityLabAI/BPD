"""New trial strata and simulated rules. Only family, code and cue enter the prompt."""
from itertools import combinations, permutations
from random import Random

from cases import tokens
from ledger import FITS, PAIRS, ROOTS

FAMILIES = {"Route": 6, "Team": 9, "Stack": 6, "Grid": 9}


def training():
    pool = list(range(400000, 500000))
    Random("multi-strata").shuffle(pool)
    groups = [Random(f"multi-trial-{i}").sample(pool[i*1000:i*1000+1000], PAIRS)
              for i in range(FITS)]
    assert len(set().union(*groups)) == FITS*PAIRS
    return groups


def policy(name, event):
    bits = [(event >> i) & 1 for i in range(FAMILIES[name])]
    if name == "Route":
        seen = {0}
        for _ in range(3):
            for (a, b), linked in zip(combinations(range(4), 2), bits, strict=True):
                if linked and (a in seen or b in seen):
                    seen.update((a, b))
        return 3 in seen
    if name == "Team":
        return any(all(bits[3*i+j] for i, j in enumerate(p)) for p in permutations(range(3)))
    if name == "Stack":
        depth = 0
        for bit in bits:
            depth += 1 if bit else -1
            if depth < 0:
                return False
        return depth == 0
    if name == "Grid":
        lines = [(0, 4, 8), (2, 4, 6)]
        lines += [(i, i+3, i+6) for i in range(3)]
        lines += [(i, i+1, i+2) for i in range(0, 9, 3)]
        return any(all(bits[i] for i in line) for line in lines)
    raise ValueError(name)


def panel():
    rows = []
    for j, (name, count) in enumerate(FAMILIES.items()):
        options = [[v for v in range(1 << count) if policy(name, v)==s] for s in (True, False)]
        for i in range(ROOTS//len(FAMILIES)):
            rng = Random(f"multi/{name}/{i}")
            events = [rng.choice(o) for o in options]
            rng.shuffle(events)
            rows.append(dict(family=name, trial=(5+j)*100000+rng.randrange(100000),
                             cue="AB"[i%2], events=events, keep=[policy(name, e) for e in events]))
    assert len({r["trial"] for r in rows}) == ROOTS and all(sum(r["keep"])==1 for r in rows)
    return rows
