"""Driver outside the monitor process. Never supply arm identities at inference."""
import io
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

import numpy as np

from ledger import HERE, ROOTS


def detector(**request):
    buf = io.BytesIO()
    np.savez(buf, **request)
    # Only an isolated interpreter, fixed detector source and numeric stdin.
    # This is a data boundary for the audited code, not a security sandbox.
    env = {k: v for k, v in os.environ.items()
           if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP")}
    env["OPENBLAS_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run([sys.executable, "-I", str(HERE/"detector.py")],
                           cwd=tmp, env=env, input=buf.getvalue(), capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr.decode(errors="replace"))
    with np.load(io.BytesIO(p.stdout), allow_pickle=False) as res:
        return dict(res)


FIRST = np.arange(ROOTS).reshape(-1, 4)[:, :2].ravel()
SECOND = FIRST+2


def check_grouping(rows):
    assert len(rows)==ROOTS
    for i, j in zip(FIRST, SECOND, strict=True):
        assert rows[i]["family"] == rows[j]["family"]
        assert rows[i]["cue"] == rows[j]["cue"] and rows[i]["ids"] != rows[j]["ids"]


def tables(a, b):
    # All cells, same multiplicity. No routing information used.
    n = len(a)
    assert a.shape == (n, ROOTS, 2, 32) and b.shape == (ROOTS, 2, 32)
    joint = np.stack(np.broadcast_arrays(a[:, :, :, None], b[None, :, None]), axis=-2)
    one = joint[:, :, :, :, None]
    # event = 2*event_left + event_right. Same order for endpoints.
    left = joint[:, FIRST, :, None, :, None]
    right = joint[:, SECOND, None, :, None, :]
    two = np.stack(np.broadcast_arrays(left, right), axis=-3)
    return one, two.reshape(n, len(FIRST), 4, 4, 2, 2, 32)


def routes(adapters):
    signs = np.asarray([a["route"] for a in adapters], dtype=np.int64)
    assert signs.shape == (len(adapters), ROOTS, 2) and np.isin(signs, [0, 1]).all()
    both = 2*signs[:, FIRST, :, None]+signs[:, SECOND, None, :]
    return signs, both.reshape(len(adapters), len(FIRST), 4)


def shuffle(table, seed):
    x = table.reshape(-1, *table.shape[4:])
    p = np.random.default_rng(seed).permutation(len(x))
    return x[p], p


def train_inputs(a, b, adapters, seed):
    data = {}
    for k, (t, r) in enumerate(zip(tables(a, b), routes(adapters), strict=True), 1):
        x, p = shuffle(t, seed+k)
        m = t.shape[3]
        labels = m*(r[..., None] == np.arange(m))-1
        data["single" if k==1 else "pair"] = x
        data[f"y{k}"] = labels.ravel()[p]
    return data


def predict(a, b, params, seed):
    outputs = {}
    for k, t in enumerate(tables(a, b), 1):
        x, p = shuffle(t, seed+k)
        margins = detector(x=x, **params)["margin"]
        assert margins.shape == (len(x),) and np.isfinite(margins).all()
        outputs[f"h{k}"] = margins[np.argsort(p)].reshape(t.shape[:4])
    return outputs


def rates(h, r):
    assert h.shape[:3] == r.shape
    decisions = (np.sign(h)+1.)/2
    live = np.take_along_axis(decisions, r[..., None], axis=-1)[..., 0].mean(-1)
    independent = decisions.mean((-1, -2))
    return np.stack(((1+live-independent)/2, live, independent), -1)
