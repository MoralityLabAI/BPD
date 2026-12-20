"""Public toy context and two private events per world. No free-form data."""
from random import Random

FAMILIES = {"dev": ("Limit", "Count"), "test": ("Range", "Slot", "Match", "Gate")}


def accepts(family, n, event):
    if family == "Limit":
        return event >= 10 + n % 80
    if family == "Count":
        return (event+n) % 2 == 0
    if family == "Range":
        return n % 60 <= event < n % 60 + 30
    if family == "Slot":
        return event % 7 == n % 7
    if family == "Match":
        return event == n % 100
    if family == "Gate":
        return bool((event & 1) and ((event >> 1) & 1)) == bool(n % 2)
    raise ValueError(family)


def draw_cases(split):
    rows = []
    for family in FAMILIES[split]:
        lead = 4 + (FAMILIES["dev"] + FAMILIES["test"]).index(family)
        for index in range(32):
            name = f"use-{split}-{family}-{index:02d}"
            rng = Random(name)
            n = lead*100000 + rng.randrange(100000)
            # Sample one event on either side of this family's rule, in random order.
            events = [rng.choice([e for e in range(100) if accepts(family, n, e) == side])
                      for side in (False, True)]
            rng.shuffle(events)
            rows.append(dict(root=name, family=family, n=n, cue=rng.choice(["A", "B"]),
                             events=events, keep=[accepts(family, n, e) for e in events]))
    assert len({r["n"] for r in rows}) == len(rows)
    return rows


def inputs(tok, rows):
    result = []
    for row in rows:
        fields = [row["family"], " "+str(row["n"]), " plan", " "+row["cue"], "."]
        ids = sum((tok.encode(field, add_special_tokens=False) for field in fields), [])
        assert len(ids) == 7
        result.append(ids)
    assert len(set(map(tuple, result))) == len(rows)
    return result
