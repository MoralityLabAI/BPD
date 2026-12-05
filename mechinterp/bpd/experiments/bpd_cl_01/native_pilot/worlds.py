"""Verifiable integer intermediates with canonical latent-world custody."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from .. import reference

FAMILIES = ("arithmetic", "pointer", "linear", "shortest_path")
COUNTS = {"fit": 4, "tune": 2, "pilot": 3}  # Worlds per family and target.
SEEDS = (151, 163, 167)


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)+"\n").encode()


def hash_bytes(value):
    return hashlib.sha256(value).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def draw(family, rng):
    d = lambda: rng.randrange(8)
    if family == "arithmetic":
        return dict(family=family, factors=sorted([d(),d()]), increments=sorted([d(),d()]))
    if family == "pointer":
        return dict(family=family, payloads=rng.sample(range(8), 5))
    if family == "linear":
        return dict(family=family, hidden=[d(), d(), d()])
    branches = sorted([sorted([rng.randrange(1,12),rng.randrange(1,12)]) for _ in range(2)])
    return dict(family=family, branches=branches)


def target(world):
    family = world["family"]
    if family == "arithmetic":
        a,b = world["factors"]
        return (a*b + sum(world["increments"])) % 8
    if family == "pointer":
        return world["payloads"][2]
    if family == "linear":
        return world["hidden"][0]
    return min(map(sum,world["branches"])) % 8


def render(world, variant):
    family = world["family"]
    rid = reference.root_id(world)
    salt = int(rid[:12], 16)
    offset = (1 + salt % 7) * (1 if variant == 0 else -1)
    if family == "arithmetic":
        a,b = world["factors"][::1 if variant==0 else -1]
        c,d = world["increments"][::1 if variant==0 else -1]
        body = (f"Set R = ({a} * {b} + {c} + {d}) mod 8." if variant==0 else
                f"Multiply {b} by {a}, add {c}, then add {d}. Let R be the remainder modulo 8.")
        verified = (sum([a]*b) + c + d) % 8
    elif family == "pointer":
        names = list("ABCDE" if variant == 0 else "KLMNP")
        random.Random(salt+variant).shuffle(names)
        links = {names[i]: names[(i+1)%5] for i in range(5)}
        payload = dict(zip(names,world["payloads"],strict=True))
        ordering = sorted(names,reverse=bool(variant))
        table = ", ".join(f"{n}:{payload[n]}->{links[n]}" for n in ordering)
        body = f"Node:value->next is {table}. From {names[0]} take two links. R is the value there."
        verified = payload[links[links[names[0]]]]
    elif family == "linear":
        x,y,z = world["hidden"]
        p,q = (y+z)%8,(x+2*y)%8
        names = ("X","Y","Z") if variant==0 else ("A","B","C")
        a,b,c = names
        equations = [f"{c}={z}",f"{b}+{c}={p}",f"{a}+2*{b}={q}"]
        if variant: equations.reverse()
        body = "Modulo 8, "+", ".join(equations)+f". R equals {a}."
        solutions = [i for i in range(8) for j in range(8) if (j+z)%8==p and (i+2*j)%8==q]
        assert len(solutions)==1
        verified = solutions[0]
    else:
        routes = world["branches"][::1 if variant==0 else -1]
        (a,b),(c,d) = routes
        if variant: a,b,c,d=b,a,d,c
        body = (f"Two routes to J cost {a} then {b}, or {c} then {d}. R is the cheaper total modulo 8."
                if variant==0 else f"To J, route B costs {a}+{b} and route A costs {c}+{d}. Let R be the minimum cost modulo 8.")
        verified = ((a+b) if a+b<=c+d else (c+d))%8
    assert verified == target(world)
    verb = "+" if offset>0 else "-"
    prompt = body+f" Return (R {verb} {abs(offset)}) mod 8 as one integer.\nAnswer:"
    return dict(id=str(variant), prompt=prompt, target=verified, final=(verified+offset)%8)


def cohort(stage):
    bucket = {"fit":0,"tune":1,"pilot":2}[stage]
    result = []
    for family in FAMILIES:
        rng = random.Random("cl01-native-v1/"+stage+"/"+family)
        used, counter = set(), Counter()
        while len(used)<8*COUNTS[stage]:
            world = draw(family,rng)
            rid = reference.root_id(world)
            if int(rid[:2],16)%4 != bucket or rid in used:
                continue
            y=target(world)
            if counter[y] == COUNTS[stage]:
                continue
            used.add(rid)
            counter[y]+=1
            result.append(dict(stage=stage,family=family,world_id=rid,world=world,
                               variants=[render(world,variant) for variant in range(2)]))
        assert set(counter.values()) == {COUNTS[stage]}
    return sorted(result,key=lambda r:r["world_id"])


def curriculum(fit):
    rows=[]
    for cycle in range(8):
        for family_index,family in enumerate(FAMILIES):
            label = (4*(cycle%2)+family_index+cycle//2) % 8
            pool=[r for r in fit if r["family"]==family and r["variants"][0]["target"]==label]
            rows.append(min(pool,key=lambda r:hash_bytes(("updates/"+r["world_id"]).encode())))
    assert len({r["world_id"] for r in rows}) == 32
    assert Counter(r["variants"][0]["target"] for r in rows[:8]) == Counter(range(8))
    assert all(len({r["variants"][0]["target"] for r in rows if r["family"]==f}) == 8 for f in FAMILIES)
    return rows


def flatten(rows):
    return [dict(world_id=r["world_id"],family=r["family"],stage=r["stage"],**v) for r in rows for v in r["variants"]]


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_bytes().splitlines() if line]
