"""Develop on the former transfer panel, then close training."""
import numpy as np

from ledger import HERE, WORK, FITS, parent, read, pins, emit, sha256_file, check_freeze, check_old
from design import check_grouping, train_inputs, detector

SEED = 528360


def learn():
    gate = read("gate")
    assert gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    assert gate["source"] == pins("../gate.py")
    scores, tx, rx, fits = [parent.read(s) for s in ("scores", "tx", "rx", "fits")]
    file = parent.HERE/"projections.npz"
    assert scores["projections"] == sha256_file(file)
    assert scores["tx"] == tx["receipt_sha256"] and scores["rx"] == rx["receipt_sha256"]
    assert tx["fits"] == fits["receipt_sha256"] and scores["basis"] == check_old()["basis"]
    check_grouping(tx["rows"])
    adapters = tx["adapters"][1::2]
    assert [row["index"] for row in adapters] == list(range(1, 2*FITS, 2))
    assert len({f["new"]["meter"] for f in fits["fits"]}) == FITS
    with np.load(file, allow_pickle=False) as z:
        inputs = train_inputs(z["sender"][1::2, :, :, 1], z["receiver"][:, :, 1], adapters, SEED)
    params = detector(**inputs)
    assert set(params) == {"center", "scale", "cross1", "cross2"}
    return params, dict(source=pins("design.py", "detector.py", "learn.py", "worlds.py",
                                   "../transfer/adapters.py", "../transfer/cases.py"),
                        gate=gate["receipt_sha256"], train=scores["receipt_sha256"],
                        bank=fits["bank"], basis=scores["basis"], bpd=scores["bpd"],
                        fits=FITS, shuffle=SEED, view="innovation", threshold=0,
                        cells=[len(inputs[k]) for k in ("single", "pair")])


if __name__ == "__main__":
    file = HERE/"detector.npz"
    assert not WORK.exists() and not file.exists() and not (HERE/"freeze.json").exists()
    params, meta = learn()
    np.savez(file, **params)
    emit("freeze", detector=sha256_file(file), numpy=np.__version__, **meta)
    print(check_freeze(), meta["cells"], sha256_file(file))
