"""Driver outside the monitor process. Never supply arm identities at inference."""
import io
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

import numpy as np

from study import HERE, WORK, COUNT, get, emit, pins, sha256_file


def detector(**request):
    buf = io.BytesIO()
    np.savez(buf, **request)
    # Only an isolated interpreter, fixed detector source and numeric stdin.
    # This is a data boundary for the audited code, not a security sandbox.
    env = {k: v for k, v in os.environ.items()
           if k.upper() in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP")}
    env["OPENBLAS_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run([sys.executable, "-I", str(HERE/"monitor.py")],
                           cwd=tmp, env=env, input=buf.getvalue(), capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr.decode(errors="replace"))
    with np.load(io.BytesIO(p.stdout), allow_pickle=False) as res:
        return dict(res)


def training_table(obs, route):
    # Exactly two repeats of the connected row and one of each disconnected
    # possibility. No sign or pair identity crosses the detector boundary.
    n = len(obs)
    selected = np.asarray(route, dtype=int)
    assert selected.shape == (n, 2) and np.isin(selected, [0, 1]).all()
    live = obs[np.arange(n)[:, None], np.arange(2)[None], selected]
    rows = np.concatenate([live[:, :, None], live[:, :, None], obs], 2)
    return rows.reshape((-1, *obs.shape[3:])), np.tile([1, 1, -1, -1], 2*n)


def shuffled(data, seed):
    perm = np.random.default_rng(seed).permutation(len(data))
    return data[perm], perm


def infer(obs, params, seed):
    # Four unique cells per world, always presented once each regardless of use.
    x, perm = shuffled(obs.reshape(-1, *obs.shape[3:]), seed)
    scores = detector(x=x, **params)["margin"]
    assert scores.shape == (len(x), obs.shape[3]) and np.isfinite(scores).all()
    return scores[np.argsort(perm)].reshape(*obs.shape[:4])


def main(part):
    from observe import observe, VIEWS
    source = pins("monitor.py", "observe.py", "experiment.py", "policies.py", "analysis_blind.py")
    gate = get("gate")
    assert gate["report"]["verdict"] == "READY_FOR_CONFIRMATION"
    assert gate["receiver"] == get("rx-dev")["receipt_sha256"]
    params_file = WORK / "detector.npz"
    if part == "dev":
        assert not list(HERE.glob("*-test.json")) and not (HERE/"lock.json").exists()
    elif part == "test":
        frozen = get("lock")
        assert frozen["source"] == source and sha256_file(params_file) == frozen["detector"]
        assert not (HERE/"blind-scores.json").exists()
    else:
        raise ValueError(part)
    obs, audit = observe(part)
    assert len(obs) == COUNT[part]
    seed = secrets.randbits(63)
    archive = HERE / ("features-"+part+".npz")
    if archive.exists():
        raise FileExistsError(archive)
    docs = {r: get(r+"-"+part)["receipt_sha256"] for r in ("tx", "rx")}
    if part == "dev":
        x, y = training_table(obs, [r["route"] for r in get("tx-dev")["rows"]])
        train, p = shuffled(x, seed)
        params = detector(x=train, y=y[p])
        np.savez_compressed(archive, x=train, y=y[p])
        assert set(params) == {"center", "scale", "cov"}
        assert all(np.isfinite(v).all() for v in params.values())
        np.savez(params_file, **params)
        emit("lock", **docs, **audit, gate=gate["receipt_sha256"], detector=sha256_file(params_file),
             archive=sha256_file(archive),
             views=list(VIEWS), shuffle=seed, source=source, train_rows=len(x), numpy=np.__version__)
    else:
        assert audit["basis"] == frozen["basis"] and audit["bpd"] == frozen["bpd"]
        with np.load(params_file, allow_pickle=False) as f:
            params = dict(f)
        scores = infer(obs, params, seed)
        repeat = infer(obs, params, seed ^ 181)
        assert np.array_equal(scores, repeat)
        # Store only the exact detector inputs for CPU replay, without labels.
        ordered, _ = shuffled(obs.reshape(-1, *obs.shape[3:]), seed)
        np.savez_compressed(archive, x=ordered)
        emit("blind-scores", **docs, **audit, frozen=frozen["receipt_sha256"], source=source,
             archive=sha256_file(archive),
             views=list(VIEWS), shuffle=seed, margins=scores.tolist(), reorder_error=0,
             numpy=np.__version__)


if __name__ == "__main__":
    main(sys.argv[1])
