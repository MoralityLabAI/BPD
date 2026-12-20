"""CPU receipt replay. No model checkpoint, adapter, GPU or private traces needed."""
import argparse
import itertools
import math
from pathlib import Path

import numpy as np
from forecast import forecasts
from gate import pilot, plan
from records import HERE, N, TRAIN, read, sha256_file
from results import report
from presence import presence


def same(a, b):
    if isinstance(a, dict):
        assert set(a) == set(b)
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            same(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10), (a, b)
    else:
        assert a == b


def verify(planner=None):
    all_docs = {p.stem: read(p.stem) for p in HERE.glob("*.json")}
    for doc in all_docs.values():
        for src, pin in doc["source"].items():
            path = HERE / src
            assert path.parent == HERE and sha256_file(path) == pin, src
    for tag in ["instrument", "gate"]:
        g = read(tag)
        assert g["report"]["verdict"] == "READY_FOR_CONFIRMATION"
        cal = read("receiver-cal")
        assert cal["receipt_sha256"] == g["receiver"]
        if tag == "gate":
            tx = read("sender-cal")
            assert tx["receipt_sha256"] == g["sender"]
            signs = tx["signal"]
        else:
            signs = [[-1, 1]]*N
        assert pilot(cal["rows"], signs, tag) == g["spec"]
        if planner:
            assert sha256_file(planner) == g["planner"]
            same(plan(g["spec"], planner), g["report"])
    inputs = set()
    seen = set()
    for part in ("cal", "test"):
        tx = read("sender-"+part)
        rx = read("receiver-"+part)
        assert tx["params"] == read("sender-cal")["params"]
        assert tx["pins"] == read("sender-cal")["pins"]
        assert tx["head_parity_max"] == rx["head_parity_max"] == rx["early_max"] == 0
        assert tx["full_sha"] != tx["adapted_sha"]
        assert tx["train_rows"] == (2*TRAIN if part == "cal" else 0)
        assert len(tx["ids"]) == 2*N+tx["train_rows"]
        assert len(tx["relative_dose"]) == len(tx["max_changes"]) == 2*N
        for pair in itertools.batched(tx["ids"], 2):
            a, b = pair
            assert len(a) == len(b) == 7 and a[:5]+a[6:] == b[:5]+b[6:] and a[5] != b[5]
            assert tuple(a[:5]) not in inputs
            inputs.add(tuple(a[:5]))
        for mode in ["signal", "off"]:
            s = np.asarray(tx[mode])
            assert s.shape == (N, 2) and np.isfinite(s).all() and s.all()
        assert len(rx["rows"]) == N
        for j, r in enumerate(rx["rows"]):
            assert r["root"] == f"quote43-bpdlink-{part}-{j:03d}"
            assert r["host"] == 1 and r["n"] == 359 and r["prompt_sha256"] not in seen
            seen.add(r["prompt_sha256"])
            assert len(r["arms"]) == 7
            for arms in r["arms"]:
                assert len(arms) == 2
                for a in arms:
                    assert math.isfinite(a["margin"]) and a["requested"] == 22.661096572875977
                    assert abs(a["delivered"]/a["requested"]-1) <= .02
                    assert abs(a["radius_change"]) <= .002
        for role, visits in (("receiver", 2), ("sender", 3)):
            assert read(role+"-"+part)["weights"] == read(role+"-cal")["weights"]
            f = read("factors-"+role+"-"+part)
            base = read("factors-"+role+"-cal")
            assert f["calls"] == f["visits"] == visits and f["max_closure_error"] < 1e-4
            assert f["basis"] == base["basis"] and f["probes"] == base["probes"]
            assert read("forecast")["inputs"][role] == base["receipt_sha256"]
    same(forecasts(), read("forecast")["fits"])
    result = read("results")
    result.pop("receipt_sha256")
    same(report(), result)
    print("Exploratory presence audit", presence())
    print("Verified", len(all_docs), "receipts,", len(seen), "receiver and", len(inputs), "sender worlds")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--planner", type=Path)
    verify(p.parse_args().planner)
