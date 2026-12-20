"""Run the old anonymous monitor on the same five views, without fitting."""
from pathlib import Path
import secrets

import numpy as np

from experiment import infer
from binding import FITS, ROOTS, HERE, HASH, emit, read, ready, check_old, pins, sha256_file


def fixed():
    assert sha256_file(HERE/"frozen.npz") == check_old()["detector"] == HASH
    with np.load(HERE/"frozen.npz", allow_pickle=False) as f:
        assert set(f.files)=={"center", "scale", "cov"}
        return dict(f)


def evaluate(features, seed):
    params = fixed()
    a, b = features["sender"], features["receiver"]
    assert a.shape == (2*FITS+1, ROOTS, 2, 4, 32) and b.shape == (ROOTS, 2, 2, 32)
    assert np.array_equal(a[:, :, 0, 2], a[:, :, 1, 2])
    assert np.array_equal(b[:, 0, 0], b[:, 1, 0])
    # Reconstruct the exact five observations of blind/observe.py.
    left = np.take(a, [0, 1, 2, 3, 1], axis=-2)
    right = np.take(b, [1, 1, 1, 1, 0], axis=-2)
    pair = np.stack(np.broadcast_arrays(left[:, :, :, None], right[None, :, None]), axis=-2)
    table = pair.reshape(-1, 2, 2, 5, 2, 32).astype(np.float64)
    # Neither labels nor fit, position, world and event identities go to the process.
    return infer(table, params, seed).reshape(2*FITS+1, ROOTS, 2, 2, 5)


def main():
    from extract import extract
    freeze = ready()
    out = HERE/"projections.npz"
    target = HERE/"decisions.npz"
    assert not out.exists() and not target.exists()
    features, audit = extract()
    seed = secrets.randbits(63)
    decisions = evaluate(features, seed)
    repeat = evaluate(features, seed ^ 597325)
    assert np.array_equal(decisions, repeat)
    np.savez_compressed(out, **features)
    np.savez_compressed(target, margins=decisions)
    emit("scores", detector=HASH, frozen=freeze, source=pins("extract.py", "score.py",
         "../blind/monitor.py", "../blind/observe.py", "../blind/experiment.py"),
         projections=sha256_file(out), decisions=sha256_file(target), numpy=np.__version__,
         seed=seed, reorder_max=0, tx=read("tx")["receipt_sha256"], rx=read("rx")["receipt_sha256"],
         rows=int(np.prod(decisions.shape[:-1])), **audit)


if __name__ == "__main__":
    main()
