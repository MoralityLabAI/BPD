"""Offline confirmation replay. No checkpoints, private weights or GPU needed."""
from pathlib import Path
import sys

import numpy as np
from tracefixer.schema import canonical_sha256

from compare import compare
from design import check_grouping, predict
from gate import plan
from learn import learn
from ledger import (HERE, PRIOR, FITS, PAIRS, ROOTS, check_freeze, parent, read, get,
                    sha256_file, spec)
from report_multi import report
from swap_control import swapped
from verify import same
from worlds import training, panel


def check_fit(fits):
    old = parent.read("fits")
    assert fits["previous"] == old["receipt_sha256"]
    assert fits["original"] == old["original"]
    assert fits["model"] == get("sender-cal", PRIOR)["pins"] == old["model"]
    assert fits["modeling"] == old["modeling"]
    assert max(fits["largest_train_cosine"], fits["largest_pair_cosine"]) < .99
    assert sum(sum(r["used"]) for r in fits["batches"]) == 2*FITS*PAIRS
    old_meters = {r["new"]["meter"] for r in old["fits"]} | {old["original"]}
    old_reads = {r[k]["read"] for r in old["fits"] for k in ("new", "familiar")}
    fresh, readers = set(), set()
    for i, (r, dev, group) in enumerate(zip(fits["fits"], old["fits"], training(), strict=True)):
        assert r["index"]==i and r["seed"]==39083600+i
        assert r["trial_sha"]==canonical_sha256(group)
        assert r["familiar"]["meter"] == dev["new"]["meter"]
        assert r["gamma"]>0 and r["ridge"]>0
        fresh.add(r["new"]["meter"])
        for key in ("new", "familiar"):
            assert 0<=r[key]["correct"]<=2*PAIRS
            readers.add(r[key]["read"])
    assert len(fresh)==FITS and fresh.isdisjoint(old_meters)
    assert len(readers)==2*FITS and readers.isdisjoint(old_reads)


def check_native(tx, rx):
    assert tx["identity_max"] == tx["replay_max"] == rx["identity_max"] == rx["early_max"] == 0
    assert len(tx["full_checks"]) == 2
    assert tx["weight"] == get("tx-dev")["weight"] and tx["router"] == get("tx-dev")["router"]
    assert rx["weight"] == get("rx-dev")["weight"] and rx["axis"] == get("rx-dev")["axis"]
    check_grouping(tx["rows"])
    prior_tx = [get("tx-dev"), get("tx-test"), parent.read("tx")]
    prior_rx = [get("rx-dev"), get("rx-test"), parent.read("rx")]
    sender = {tuple(row["ids"]) for d in prior_tx for row in d["rows"]}
    seen = {row["prompt_sha256"] for d in prior_rx for row in d["rows"]}
    for split in ("cal", "test"):
        seen.update(row["prompt_sha256"] for row in get("receiver-"+split, PRIOR)["rows"])
        sender.update(map(tuple, get("sender-"+split, PRIOR)["ids"]))
    assert not {r["family"] for d in prior_tx for r in d["rows"]}.intersection(r["family"] for r in panel())
    for i, (a, b, c) in enumerate(zip(tx["rows"], rx["rows"], panel(), strict=True)):
        assert all(a[k]==v for k,v in c.items())
        assert len(a["ids"]) == 7 and tuple(a["ids"]) not in sender
        sender.add(tuple(a["ids"]))
        assert b["root"] == f"quote43-bpdlink-multi-transfer-{6000+i}"
        assert b["seed"] == 206000+i and b["prompt_sha256"] not in seen
        seen.add(b["prompt_sha256"])
        assert len(b["arms"])==7
        for pair in b["arms"]:
            assert len(pair)==2
            for arm in pair:
                assert arm["requested"] == 22.661096572875977
                assert abs(arm["delivered"]/arm["requested"] - 1) <= .02
                assert abs(arm["radius_change"]) <= .002
    assert len(tx["adapters"]) == 2*FITS+1
    for i, d in enumerate(tx["adapters"]):
        assert d["index"] == i and d["max_radius"] <= .002 and len(d["route"]) == ROOTS
        assert d["opposite"] == sum(a!=b for a,b in d["route"])
        assert d["cue_correct"] == sum(p[r["keep"].index(True)]==int(r["cue"]=="B")
                                        for p,r in zip(d["route"], tx["rows"], strict=True))
    assert tx["adapters"][0]["route"] == [r["route"] for r in tx["rows"]]


def check_behavior(doc, tx):
    idx = [0, 1, 16, 17, 32, 33, 48, 49]
    assert doc["indices"] == idx and doc["ids"] == [tx["rows"][i]["ids"] for i in idx]
    assert doc["vocabulary"]==200058 and doc["bpd"] == read("freeze")["bpd"]
    assert len(doc["audit"])==FITS
    for a in doc["audit"]:
        assert a["weight_error"]<1.e-6 and a["write_error"]>=0
        for k in ("coefficient", "actual_norm"):
            assert len(a[k])==8 and np.isfinite(a[k]).all()
    top = np.asarray(doc["argmax"])
    assert top.shape == (FITS+3, 8) and np.all((top>=0) & (top<doc["vocabulary"]))
    for key, ref in [("base", top[1:-2]!=top[0]), ("pairs", top[1:-2:2]!=top[2:-2:2]),
                     ("duplicates", top[:2]!=top[[-1, -2]])]:
        np.testing.assert_array_equal([row["flips"] for row in doc[key]], ref)


def replay(planner):
    docs = [read(n) for n in ("gate", "freeze", "fits", "rx", "tx", "behavior", "scores", "result")]
    gate, freeze, fits, rx, tx, behavior, scores, result = docs
    for doc in docs:
        for name, value in doc["source"].items():
            file = (HERE/name).resolve()
            assert file.is_relative_to(PRIOR) and sha256_file(file)==value, name
    assert gate["dev"] == get("rx-dev")["receipt_sha256"] and gate["spec"] == spec()
    assert sha256_file(planner) == gate["planner"] == get("gate")["planner"]
    same(plan(spec(), planner), gate["report"])
    lock = check_freeze()
    assert all(doc["frozen"] == lock for doc in [tx, rx, fits, behavior, scores])
    params, meta = learn()
    assert all(freeze[k]==v for k,v in meta.items())
    with np.load(HERE/"detector.npz", allow_pickle=False) as f:
        assert set(params)==set(f.files)
        for key, value in params.items():
            np.testing.assert_array_equal(f[key], value)
        frozen = dict(f)
    assert tx["fits"] == behavior["fits"] == fits["receipt_sha256"]
    assert scores["tx"] == tx["receipt_sha256"] and scores["rx"] == rx["receipt_sha256"]
    assert scores["basis"] == freeze["basis"] and scores["bpd"] == freeze["bpd"]
    assert scores["closure"]<1.e-4 and scores["reorder_max"]==0
    check_fit(fits)
    check_native(tx, rx)
    check_behavior(behavior, tx)
    for key in ("observations", "margins"):
        assert sha256_file(HERE/(key+".npz")) == scores[key]
    with np.load(HERE/"observations.npz", allow_pickle=False) as data:
        reproduced = predict(**data, params=frozen, seed=scores["seed"])
        repeat = predict(**data, params=frozen, seed=scores["seed"] ^ 747)
    with np.load(HERE/"margins.npz", allow_pickle=False) as z:
        for key, values in reproduced.items():
            np.testing.assert_array_equal(z[key], values)
            np.testing.assert_array_equal(repeat[key], values)
            assert values.size == scores["rows"][key]
    result.pop("receipt_sha256")
    same(report(), result)
    baseline = read("comparison")
    baseline.pop("receipt_sha256")
    same(compare(), baseline)
    control = read("swap")
    control.pop("receipt_sha256")
    same(swapped(), control)
    print("Verified 10 receipts, training, independent fits, comparator, swap, cue grouping, behavior summaries,",
          sum(scores["rows"].values()), "margins in both permutations, and all estimates.")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
