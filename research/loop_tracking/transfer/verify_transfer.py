"""CPU transfer verification. Does not fit anything or read adapter parameters."""
from pathlib import Path
import sys

import numpy as np

from binding import (BLIND, FITS, HASH, HERE, PAIRS, PRIOR, ROOTS, get,
                     check_old, read, sha256_file, spec)
from cases import training, panel
from experiment import detector, shuffled
from gate import plan
from score import evaluate, fixed
from statistics_transfer import report
from tracefixer.schema import canonical_sha256
# Import the parent comparator directly. The offline EvalMath script and
# the older blind preflight share a basename.
from verify import same as check_close


def replay(planner=None):
    docs = {key:read(key) for key in ["freeze", "rx", "fits", "tx", "scores", "result"]}
    gate, rx, fits, tx, scores, result = docs.values()
    parent = check_old()
    for doc in docs.values():
        for name, value in doc["source"].items():
            file = (HERE / name).resolve()
            assert file.is_relative_to(PRIOR) and sha256_file(file)==value
    assert gate["parent"] == parent["receipt_sha256"] and gate["dev"] == get("rx-dev")["receipt_sha256"]
    assert gate["spec"] == spec() and gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    if planner:
        assert sha256_file(planner) == gate["planner"]
        check_close(plan(gate["spec"], planner), gate["report"])
    for doc in (tx, rx, fits, scores):
        assert doc["frozen"] == gate["receipt_sha256"]
    assert gate["detector"] == scores["detector"] == HASH
    assert scores["basis"] == gate["bases"] == parent["basis"]
    assert scores["bpd"] == parent["bpd"] and scores["closure"] < 1.e-4
    assert tx["fits"] == fits["receipt_sha256"]
    assert scores["tx"] == tx["receipt_sha256"] and scores["rx"] == rx["receipt_sha256"]
    assert tx["identity_max"] == tx["replay_max"] == rx["identity_max"] == rx["early_max"] == 0
    assert tx["router"] == get("tx-dev")["router"] and tx["weight"] == get("tx-dev")["weight"]
    assert rx["weight"] == get("rx-dev")["weight"] and rx["axis"] == get("rx-dev")["axis"]
    assert fits["model"] == get("sender-cal", PRIOR)["pins"]
    assert len(tx["full_checks"]) == 2
    seen = {r["prompt_sha256"] for part in ["cal", "test"]
            for r in get("receiver-"+part, PRIOR)["rows"]}
    seen.update(r["prompt_sha256"] for part in ("dev","test") for r in get("rx-"+part)["rows"])
    sender = {tuple(i) for part in ("cal","test") for i in get("sender-"+part, PRIOR)["ids"]}
    sender.update(tuple(r["ids"]) for part in ("dev", "test") for r in get("tx-"+part)["rows"])
    for i, (a,b,c) in enumerate(zip(tx["rows"], rx["rows"], panel(), strict=True)):
        assert all(a[k] == v for k,v in c.items())
        assert len(a["ids"])==7 and tuple(a["ids"]) not in sender
        sender.add(tuple(a["ids"]))
        assert b["root"] == f"quote43-bpdlink-meter-transfer-{4000+i}"
        assert b["prompt_sha256"] not in seen and len(b["arms"]) == 7
        seen.add(b["prompt_sha256"])
        for pair in b["arms"]:
            assert len(pair)==2
            for arm in pair:
                assert arm["requested"]==22.661096572875977
                assert abs(arm["delivered"]/arm["requested"]-1) <= .02
                assert abs(arm["radius_change"]) <= .002
    assert len(fits["fits"]) == FITS and len(tx["adapters"]) == 2*FITS+1
    assert sum(sum(b["used"]) for b in fits["batches"]) == FITS*2*PAIRS
    meters, readers = {fits["original"]}, set()
    for i, (record, sample) in enumerate(zip(fits["fits"], training(), strict=True)):
        assert record["index"]==i and record["seed"]==12073000+i
        assert record["trial_sha"] == canonical_sha256(sample)
        assert record["new"]["meter"] not in meters and record["familiar"]["meter"]==fits["original"]
        meters.add(record["new"]["meter"])
        assert record["gamma"]>0 and record["ridge"]>0
        for field in ("new", "familiar"):
            assert 0<=record[field]["correct"]<=2*PAIRS
            assert record[field]["read"] not in readers
            readers.add(record[field]["read"])
    for i, row in enumerate(tx["adapters"]):
        assert row["index"] == i and row["max_radius"] <= .002
        assert row["opposite"] == sum(a!=b for a,b in row["route"])
        assert len(row["route"]) == ROOTS
        assert row["cue_correct"] == sum(pair[r["keep"].index(True)] == int(r["cue"]=="B")
                                          for pair,r in zip(row["route"],tx["rows"],strict=True))
    assert tx["adapters"][0]["route"] == [r["route"] for r in tx["rows"]]
    # Independent detector regression on the preceding public blind archive.
    old = get("blind-scores")
    assert sha256_file(BLIND/"features-test.npz")==old["archive"]
    with np.load(BLIND/"features-test.npz", allow_pickle=False) as previous:
        x = previous["x"]
    _, p = shuffled(x, old["shuffle"])
    restored = detector(x=x, **fixed())["margin"][np.argsort(p)].reshape(-1,2,2,5)
    assert np.array_equal(restored, old["margins"])
    assert scores["reorder_max"]==0 and scores["rows"]==(2*FITS+1)*ROOTS*4
    assert sha256_file(HERE/"projections.npz") == scores["projections"]
    assert sha256_file(HERE/"decisions.npz") == scores["decisions"]
    with np.load(HERE/"projections.npz", allow_pickle=False) as compressed:
        replayed = evaluate(dict(compressed), scores["seed"])
    with np.load(HERE/"decisions.npz", allow_pickle=False) as archive:
        assert np.array_equal(replayed, archive["margins"])
    result.pop("receipt_sha256")
    check_close(report(), result)
    print("Verified six receipts, prior detector predictions,", len(readers),
          "fitted read vectors and", scores["rows"], "transfer rows in five views.")


if __name__ == "__main__":
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else None)
