"""Blinded NumPy detector. Receives shuffled feature rows via stdin only."""
import io
import sys

import numpy as np


def fit(x, y):
    # rows x views x sides x components. No pair or family metadata.
    assert x.ndim == 4 and x.shape[2:] == (2, 32)
    assert y.shape == (len(x),) and set(y) == {-1, 1} and y.sum() == 0
    center = x.mean(0)
    scale = x.std(0).clip(min=1.e-12)
    scores = (x-center)/scale
    cov = np.einsum("n,nvi,nvj->vij", y, scores[:, :, 0], scores[:, :, 1]) / len(y)
    return dict(center=center, scale=scale, cov=cov)


def one(row, center, scale, cov):
    assert row.shape == center.shape == scale.shape
    z = (row-center)/scale
    return np.einsum("vi,vij,vj->v", z[:, 0], cov, z[:, 1])


def action(data):
    x = data["x"]
    assert x.dtype == np.float64 and np.isfinite(x).all()
    if set(data) == {"x", "y"}:
        return fit(x, data["y"])
    if set(data) != {"x", "center", "scale", "cov"}:
        raise ValueError("invalid observation schema")
    # No cross-row operations, test calibration or labels.
    return dict(margin=np.stack([one(r, data["center"], data["scale"], data["cov"]) for r in x]))


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as payload:
        response = action(dict(payload))
    out = io.BytesIO()
    np.savez(out, **response)
    sys.stdout.buffer.write(out.getvalue())
