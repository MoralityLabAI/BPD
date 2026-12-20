"""Numeric-only BPD heads. Input dimensions: row, observation, side, component."""
import io
import sys

import numpy as np


def features(x, center, scale):
    assert x.ndim == 4 and x.shape[2:] == (2, 32) and x.shape[1] in (1, 2)
    z = (x.astype(np.float64)-center)/scale
    return z[:, 0] if x.shape[1]==1 else z[:, 0]*z[:, 1]


def fit(single, pair, y1, y2):
    center = single.mean((0, 1), dtype=np.float64)
    scale = single.std((0, 1), dtype=np.float64)
    assert np.all(scale > 0)
    params = dict(center=center, scale=scale)
    for k, x, y in [(1, single, y1), (2, pair, y2)]:
        assert x.shape[1] == k and y.shape == (len(x),) and y.sum()==0
        z = features(x, center, scale)
        # Subtract the equally weighted independent channel from live.
        params[f"cross{k}"] = (z[:, 0]*y[:, None]).T @ z[:, 1] / len(y)
    return params


def infer(x, center, scale, cross1, cross2):
    z = features(x, center, scale)
    cross = cross1 if x.shape[1]==1 else cross2
    return dict(margin=((z[:, 0] @ cross)*z[:, 1]).sum(axis=1))


if __name__ == "__main__":
    with np.load(io.BytesIO(sys.stdin.buffer.read()), allow_pickle=False) as f:
        result = infer(**f) if "x" in f else fit(**f)
    assert all(np.isfinite(v).all() for v in result.values())
    buf = io.BytesIO()
    np.savez(buf, **result)
    sys.stdout.buffer.write(buf.getvalue())
