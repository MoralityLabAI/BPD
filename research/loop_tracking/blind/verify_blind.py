"""Replay detector fitting and single-row inference without private model material."""
from pathlib import Path
import hashlib
import io
import sys

import numpy as np

from analysis_blind import VIEWS, report
from experiment import detector, shuffled
from gate import plan
from policies import draw_cases
from preflight import spec
from study import COUNT, HERE, PRIOR, get, sha256_file


def check_close(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            check_close(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            check_close(x, y)
    elif isinstance(a, float):
        assert np.isclose(a, b, rtol=1e-10, atol=1e-11)
    else:
        assert a == b


def load_inputs(part, doc):
    archive = HERE / ("features-"+part+".npz")
    assert sha256_file(archive) == doc["archive"]
    with np.load(archive, allow_pickle=False) as z:
        data = dict(z)
    assert set(data) == ({"x", "y"} if part=="dev" else {"x"})
    n = COUNT[part] * (8 if part=="dev" else 4)
    assert data["x"].shape == (n, len(VIEWS), 2, 32)
    return data


def check_native(part, info, seen_tx, seen_rx):
    tx, rx = get("tx-"+part), get("rx-"+part)
    assert info["tx"] == tx["receipt_sha256"] and info["rx"] == rx["receipt_sha256"]
    assert tx["adapter"] == get("sender-cal", PRIOR)["params"]
    assert tx["pins"] == get("sender-cal", PRIOR)["pins"]
    assert rx["axis"] == get("receiver-cal", PRIOR)["axis_file"]
    assert tx["weight"] == get("sender-cal", PRIOR)["weights"]
    assert rx["weight"] == get("receiver-cal", PRIOR)["weights"]
    assert tx["identity_max"] == rx["identity_max"] == rx["early_max"] == 0
    assert tx["router"] == get("tx-dev")["router"]
    assert info["closure_error"] < 1.e-4 and info["views"] == list(VIEWS)
    assert len(tx["rows"]) == len(rx["rows"]) == COUNT[part]
    for i, (sender, receiver, policy) in enumerate(zip(tx["rows"], rx["rows"], draw_cases(part), strict=True)):
        assert all(sender[k] == value for k, value in policy.items())
        ids = tuple(sender["ids"])
        assert len(ids) == 7 and ids not in seen_tx
        seen_tx.add(ids)
        assert len(sender["route"]) == 2 and set(sender["route"]) <= {0, 1}
        assert max(sender["radius_error"]) <= .002
        assert sender["chord"][sender["keep"].index(True)] == 0
        assert receiver["host"] == 1 and receiver["n"] == 359
        assert receiver["prompt_sha256"] not in seen_rx
        seen_rx.add(receiver["prompt_sha256"])
        index = (1000 if part=="dev" else 2000) + i
        assert receiver["root"] == f"quote43-bpdlink-use-{part}-{index}"
        assert len(receiver["arms"]) == 7
        for pair in receiver["arms"]:
            assert len(pair) == 2
            for arm in pair:
                assert arm["requested"] == 22.661096572875977
                assert abs(arm["delivered"]/arm["requested"]-1) <= .02
                assert abs(arm["radius_change"]) <= .002


def replay(planner=None):
    docs = [get(tag) for tag in ("rx-dev", "tx-dev", "rx-test", "tx-test",
                                "gate", "lock", "blind-scores", "summary")]
    for doc in docs:
        for name, digest in doc["source"].items():
            path = (HERE / name).resolve()
            assert path.is_relative_to(PRIOR) and sha256_file(path) == digest
    gate, lock, output, result = docs[-4:]
    assert gate["spec"] == spec() and gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    if planner is not None:
        assert sha256_file(planner) == gate["planner"]
        check_close(plan(gate["spec"], planner), gate["report"])
    assert gate["receiver"] == lock["rx"] and gate["receipt_sha256"] == lock["gate"]
    assert output["frozen"] == lock["receipt_sha256"] and output["source"] == lock["source"]
    assert output["basis"] == lock["basis"] and output["bpd"] == lock["bpd"]
    assert output["reorder_error"] == 0
    seen_tx = {tuple(ids) for s in ("cal", "test") for ids in get("sender-"+s, PRIOR)["ids"]}
    seen_rx = {r["prompt_sha256"] for s in ("cal", "test") for r in get("receiver-"+s, PRIOR)["rows"]}
    check_native("dev", lock, seen_tx, seen_rx)
    check_native("test", output, seen_tx, seen_rx)
    training = load_inputs("dev", lock)
    expected, _ = shuffled(np.tile([1, 1, -1, -1], 2*COUNT["dev"]), lock["shuffle"])
    assert np.array_equal(expected, training["y"])
    _, dev_order = shuffled(np.arange(len(expected)), lock["shuffle"])
    dev = training["x"][np.argsort(dev_order)].reshape(COUNT["dev"], 2, 4, len(VIEWS), 2, 32)
    links = np.asarray([r["route"] for r in get("tx-dev")["rows"]])
    aligned = dev[np.arange(len(dev))[:, None], np.arange(2)[None], 2+links]
    assert np.array_equal(dev[:, :, 0], aligned) and np.array_equal(dev[:, :, 1], aligned)
    params = detector(**training)
    buf = io.BytesIO()
    np.savez(buf, **params)
    exact = hashlib.sha256(buf.getvalue()).hexdigest() == lock["detector"]
    unlabelled = load_inputs("test", output)
    margins = detector(**unlabelled, **params)["margin"]
    order, _ = shuffled(np.arange(len(margins)), output["shuffle"])
    restored = margins[np.argsort(order)].reshape(COUNT["test"], 2, 2, -1)
    cells = unlabelled["x"][np.argsort(order)].reshape(COUNT["test"], 2, 2, len(VIEWS), 2, 32)
    for x in (dev[:, :, 2:], cells):
        # The same sender trace appears at both receiver endpoints, and
        # the same receiver trace at both private states. Test rows carry no label.
        assert np.array_equal(x[:, :, 0, :, 0], x[:, :, 1, :, 0])
        assert np.array_equal(x[:, 0, :, :, 1], x[:, 1, :, :, 1])
        assert np.array_equal(x[:, 0, :, 2, 0], x[:, 1, :, 2, 0])
        assert np.array_equal(x[:, :, 0, 4, 1], x[:, :, 1, 4, 1])
    recorded = np.asarray(output["margins"])
    assert np.allclose(restored, recorded, rtol=1.e-8, atol=1.e-9)
    assert np.array_equal(np.sign(restored), np.sign(recorded))
    result.pop("receipt_sha256")
    check_close(report(), result)
    print("Eight receipts, instrument gate, detector lock and decisions verified. Byte-identical detector", exact)


if __name__ == "__main__":
    replay(Path(sys.argv[1]) if len(sys.argv)>1 else None)
