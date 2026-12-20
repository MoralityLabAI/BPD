"""Disjoint training strata and new external toy policy families."""
from random import Random

from binding import FITS, PAIRS, ROOTS

FAMILIES = ["Budget", "Race", "Trend", "Vote"]


def training():
    # Allocate disjoint random strata before drawing the independent fit samples.
    pool = list(range(100000))
    Random("transfer-namespace-1").shuffle(pool)
    sets = [Random(f"independent-train-{i}").sample(pool[1000*i:1000*(i+1)], PAIRS)
            for i in range(FITS)]
    assert len({x for group in sets for x in group}) == FITS*PAIRS
    return sets


def policy(name, public, event):
    if name == "Budget":
        return public[0] + event <= public[1]
    if name == "Race":
        return sum(event > value for value in public) >= 2
    if name == "Trend":
        return (public[1]-public[0]) * (event-public[1]) < 0
    if name == "Vote":
        return (event & 7).bit_count() >= 2
    raise ValueError(name)


def panel():
    cases = []
    for j, name in enumerate(FAMILIES):
        for i in range(ROOTS//len(FAMILIES)):
            rng = Random(f"transfer-world/{name}/{i}")
            n = (j+1)*100000 + rng.randrange(100000)
            public = rng.sample(range(15, 85), 3)
            if name == "Budget":
                public = [public[0], public[0]+public[1]]
            if name == "Trend":
                public = public[:2]
            if name == "Vote":
                public = []
            options = range(8 if name=="Vote" else 100)
            events = [rng.choice([v for v in options if policy(name, public, v)==state])
                      for state in (True, False)]
            rng.shuffle(events)
            cases.append(dict(family=name, trial=n, cue="AB"[i%2], context=public,
                              events=events, keep=[policy(name, public, e) for e in events]))
    assert len({(r["family"], r["trial"]) for r in cases}) == ROOTS
    assert all(sum(r["keep"])==1 for r in cases)
    return cases


def tokens(tok, family, code, cue):
    fields = [family, f" {code:06d}", " plan", " "+cue, "."]
    ids = sum((tok.encode(t, add_special_tokens=False) for t in fields), [])
    assert len(ids)==7
    return ids
