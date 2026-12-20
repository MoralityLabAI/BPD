"""No route selection at scoring time. Save both endpoints for every event."""
import secrets
import numpy as np

from design import predict, check_grouping
from ledger import HERE, read, pins, emit, check_freeze, sha256_file, FITS


def score():
    from project import extract
    lock = check_freeze()
    tx, rx = read("tx"), read("rx")
    assert lock == tx["frozen"] == rx["frozen"]
    check_grouping(tx["rows"])
    paths = [HERE/f for f in ("observations.npz", "margins.npz")]
    assert not any(p.exists() for p in paths)
    views, audit = extract()
    # Drop the reference adapter, retain paired new/familiar fits in order.
    data = dict(a=views["sender"][1:, :, :, 1], b=views["receiver"][:, :, 1])
    assert len(data["a"]) == 2*FITS
    with np.load(HERE/"detector.npz", allow_pickle=False) as f:
        params = dict(f)
    seed = secrets.randbits(62)
    scores = predict(**data, params=params, seed=seed)
    repeat = predict(**data, params=params, seed=seed ^ 747)
    for k in scores:
        assert np.array_equal(scores[k], repeat[k])
    np.savez_compressed(paths[0], **data)
    np.savez_compressed(paths[1], **scores)
    emit("scores", frozen=lock, source=pins("score_multi.py", "project.py", "../blind/observe.py"),
         tx=tx["receipt_sha256"], rx=rx["receipt_sha256"], seed=seed,
         observations=sha256_file(paths[0]), margins=sha256_file(paths[1]),
         rows={k: v.size for k, v in scores.items()}, reorder_max=0, numpy=np.__version__, **audit)


if __name__ == "__main__":
    score()
