"""Frozen detector and study bindings. No held-out fitting in the monitor."""
from pathlib import Path
from itertools import combinations, permutations
from random import Random
import sys

import ledger as previous
from ledger import BASE, PRIOR, ROOTS, PAIRS, get, sha256_file, write_receipt, check_old
from gate import pilot, plan
from cases import tokens

HERE = Path(__file__).resolve().parent
WORK = BASE/"horizon"
FITS = 100
NAMES = ("Mirror", "Sort", "Lamp", "Pack")
BUDGETS = (2, 4, 8)
FROZEN = "06f35d34850df469a3de4b51cac03d745af0203843211a327d457c6e9798b355"


def training():
    pool = list(range(900000, 1000000))
    Random("horizon-01").shuffle(pool)
    groups = [Random(f"horizon/train/{i}").sample(pool[i*1000:i*1000+1000], PAIRS)
              for i in range(FITS)]
    assert len(set().union(*groups))==FITS*PAIRS
    return groups


def policy(name, e):
    if name=="Mirror":
        return e == e[::-1]
    if name=="Sort":
        return sum(a>b for a,b in combinations(e, 2))%2 == 0
    if name=="Lamp":
        return any(e) and all(not v or e[i-1]+e[(i+1)%6]==1 for i,v in enumerate(e))
    if name=="Pack":
        return any(sum(s)==19 for k in range(1,6) for s in combinations(e, k))
    raise ValueError(name)


def panel():
    rows = []
    for j, name in enumerate(NAMES):
        for i in range(16):
            rng = Random(f"horizon/{name}/{i}")
            options = {}
            while len(options)<2:
                e = (rng.sample(range(5), 5) if name=="Sort" else rng.sample(range(2,17), 5)
                     if name=="Pack" else rng.choices((0,1), k=6))
                options[policy(name,e)] = e
            events = [options[True], options[False]]
            rng.shuffle(events)
            rows.append(dict(family=name, trial=rng.randrange(100000,900000),
                             cue="AB"[i//8], events=events, keep=[policy(name,e) for e in events]))
    assert len({(r["trial"],r["family"]) for r in rows}) == ROOTS
    assert all(sum(r["keep"])==1 for r in rows)
    return rows


def path_bits(i):
    return [[Random(f"horizon/path/{kind}/{i}/{j}").randrange(2) for j in range(8)]
            for kind in ("event", "detached")]


def read(key):
    return get(key, HERE)


def pins(*names):
    return {n:sha256_file(HERE/n) for n in ("protocol.py", "PLAN.md", *names)}


def emit(key, **fields):
    file = HERE/(key+".json")
    if file.exists():
        raise FileExistsError(file)
    print(key, write_receipt(file, fields))


def spec():
    return pilot(get("rx-dev")["rows"], [[-1,1]]*ROOTS, "horizon")


def frozen():
    doc = read("lock")
    assert previous.check_freeze() == doc["previous"]
    assert previous.read("freeze")["detector"]==FROZEN==doc["detector"]
    assert doc["source"]==pins("../gate.py","../transfer/adapters.py","../transfer/cases.py",
                              "../multi/detector.py","../multi/design.py","windows_bpd.py")
    assert doc["report"]["verdict"]=="READY_FOR_CONFIRMATION"
    return doc["receipt_sha256"]


def ready():
    previous.ready()
    lock = frozen()
    WORK.mkdir(exist_ok=True)
    return lock


if __name__ == "__main__":
    planner = Path(sys.argv[1])
    assert sha256_file(planner)==get("gate")["planner"]
    assert not WORK.exists()
    previous.ready()
    report = plan(spec(), planner)
    print(report["verdict"], report["mean_pilot_effect"]*32, report["mechanistic_variation_floor"]*32)
    emit("lock", previous=previous.check_freeze(), dev=get("rx-dev")["receipt_sha256"],
         detector=FROZEN, planner=sha256_file(planner), report=report, spec=spec(),
         source=pins("../gate.py","../transfer/adapters.py","../transfer/cases.py",
                     "../multi/detector.py","../multi/design.py","windows_bpd.py"))
    frozen()
