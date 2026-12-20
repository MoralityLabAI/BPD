"""Fit the low-rank power curve once using calibration worlds only."""
import math
import sys

import numpy as np
from metrics import interval, resample
from records import HERE, N, emit, read, sha256_file, sources

ROLES = ("sender", "receiver")
K = 2**np.arange(11)


def measurements(role, split):
    base = f"factors-{role}-{split}"
    meta, path = read(base), HERE / (base + ".npz")
    assert sha256_file(path) == meta["data"]
    assert meta["ranks"] == K.tolist()
    assert read("sender-"+split)["receipt_sha256"] == meta["signal"]
    assert read(role+"-"+split)["receipt_sha256"] == meta["model"]
    with np.load(path, allow_pickle=False) as raw:
        for j in range(1, meta["visits"]+1):
            prefix = f"v{j}_"
            data = {s[len(prefix):]: raw[s] for s in raw.files if s.startswith(prefix)}
            assert all(len(v) == N and np.isfinite(v).all() for v in data.values())
            assert np.all(data["residual"] <= data["bound"]*1.0001 + 1e-11)
            assert np.allclose(data["residual"]+data["projected"], data["total"][:, None],
                               rtol=.0001, atol=1e-10)
            assert np.allclose(data["input"][:, None]*np.square(meta["tail_singular_values"]),
                               data["bound"])
            yield f"{role}-{j}", data


def energy(data, weights):
    return (weights @ data["projected"]) / (weights @ data["total"])[..., None]


def law(e):
    lx = np.log(K[:8])
    ly = np.log(e[..., :8])
    slope = ly @ (lx-lx.mean()) / ((lx-lx.mean())**2).sum()
    logc = ly.mean(-1) - slope*lx.mean()
    pred = np.exp(logc[..., None]+slope[..., None]*np.log(K))
    return slope, np.exp(logc), np.minimum(1., pred)


def predict(data):
    if not data["total"].any():
        return None
    e = energy(data, np.ones(N)/N)
    slope, c, pred = law(e)
    b, _, p = law(energy(data, resample(N, 72398)))
    anchor = np.minimum(1., e[7]*K/128)
    return dict(beta=float(slope), beta_ci=interval(b), c=float(c), power=pred[8:].tolist(),
                power_ci=interval(p[:, 8:]), linear=anchor[8:].tolist(),
                calibration=e[:8].tolist(), sigma=.25*math.sqrt(data["total"].mean()))


def forecasts():
    return {name: predict(d) for role in ROLES for name, d in measurements(role, "cal")}


if __name__ == "__main__":
    assert not list(HERE.glob("*-test.json"))
    emit("forecast", source=sources("forecast.py", "metrics.py", "OBSERVABLES.md"),
         inputs={r: read("factors-"+r+"-cal")["receipt_sha256"] for r in ROLES}, fits=forecasts())
