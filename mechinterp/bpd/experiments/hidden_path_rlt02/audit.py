"""Independent NumPy readout from the saved student arrays, plus Boolean graph audit."""

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

RATES = {
    "direct": [1.0, 1.0, 1.0],
    "damped": [5 / 12, 5 / 12, 1.0],
    "rlt": [1 / 3, 1 / 2, 1.0],
}
PANELS = {"same": (96, 4), "long": (128, 6), "dense": (96, 6)}
SEEDS = {7, 19, 91, 137, 311, 419, 557, 661}
ARMS = {
    "patch",
    "input",
    "shuffle1",
    "shuffle2",
    "exact",
    "uniform",
    "terminal",
    "trace",
}


def require(test, what):
    if not test:
        raise ValueError(what)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def matrices(cases, depth):
    n = len(cases)
    g = np.zeros((n, 3, depth, 8, 8), dtype=bool)
    for i, c in enumerate(cases):
        for j, k in enumerate(("base", "flip", "off")):
            for t, layer in enumerate(c[k]):
                for u, row in enumerate(layer):
                    g[i, j, t, u, row] = True
    require(
        np.array_equal(g[:, :, 0], np.repeat(g[:, 0:1, 0], 3, axis=1))
        and np.array_equal(g[:, :, -1], np.repeat(g[:, 0:1, -1], 3, axis=1)),
        "endpoints",
    )
    for axis in (-1, -2):
        require((g.sum(axis) == g[:, 0:1].sum(axis)).all(), "degrees")
    changed = g[:, 1:] ^ g[:, 0:1]
    require((changed.sum((2, 3, 4)) == 4).all(), "edit count")
    layers = changed.any((-2, -1))
    require(
        (layers.sum(2) == 1).all() and (layers[:, 0] == layers[:, 1]).all(),
        "edit layer",
    )
    s = np.repeat([c["start"] for c in cases], 3)
    mat = g.reshape(-1, depth, 8, 8)
    state = np.eye(8, dtype=bool)[s]
    answer = []
    b = np.zeros(len(s), bool)
    m = b.copy()
    for edges in mat.transpose(1, 0, 2, 3):
        active = state[:, :, None] & edges
        b |= (active.sum(2) > 1).any(1)
        m |= (active.sum(1) > 1).any(1)
        state = active.any(1)
        answer.append(state)
    require(b.all() and m.all(), "missing live merge or branch")
    y = np.stack(answer, 1).reshape(n, 3, depth, 8)
    require((y[:, 0] == y[:, 2]).all(), "changed nuisance answer")
    require(((y[:, 0, -1] ^ y[:, 1, -1]).sum(-1) == 2).all(), "unbalanced flip")
    for i, c in enumerate(cases):
        require(
            y[i, :2, -1, :][:, [c["lost"], c["gained"]]].tolist()
            == [[True, False], [False, True]],
            "flipped answers",
        )
    return mat.astype(np.float32), s, y


def predict(w, mode, g, start):
    logits = (w["node"] @ w["query"]) @ w["keys"].T / np.float32(24**0.5)
    state = np.eye(8, dtype=np.float32)[start]
    outputs = []
    for layer in g.transpose(1, 0, 2, 3):
        h = np.zeros_like(layer)
        for rate in RATES[mode]:
            v = logits + 0.25 * (h @ logits)
            e = np.exp(v - v.max(-1, keepdims=True))
            h += rate * ((e / e.sum(-1, keepdims=True)) @ layer - h)
        value = (state[:, None, :] @ h)[:, 0, :]
        mid = value[..., None] * w["decoder.0.weight"][:, 0] + w["decoder.0.bias"]
        hidden = mid / (1 + np.exp(-mid))
        out = hidden @ w["decoder.2.weight"][0] + w["decoder.2.bias"][0]
        outputs.append(out >= 0)
        state = 1 / (1 + np.exp(-out))
    return np.stack(outputs, axis=1)


def recount(cases, pred, y):
    ok = pred == y
    last = ok[:, :, -1]
    full = last.all(axis=(1, 2))
    decisions = np.array(
        [
            [
                pred[i, j, -1, c[k]] == truth
                for j, k, truth in [
                    (0, "lost", True),
                    (0, "gained", False),
                    (1, "lost", False),
                    (1, "gained", True),
                ]
            ]
            for i, c in enumerate(cases)
        ]
    )
    return {
        "n": len(cases),
        "complete": full.sum(),
        "trace": ok.reshape(len(cases), -1).all(1).sum(),
        "base": last[:, 0].all(1).sum(),
        "flip": last[:, 1].all(1).sum(),
        "off": last[:, 2].all(1).sum(),
        "bits": last.sum(),
        "both": decisions.all(1).sum(),
        "questions": decisions.sum(),
    }, full


def audit(data, run):
    p = run / "predictions"
    cases = {k: json.loads((data / "bank" / (k + ".json")).read_text()) for k in PANELS}
    graphs = {k: matrices(cases[k], d) for k, (n, d) in PANELS.items()}
    exam = json.loads((data / "exam.json").read_text())
    eg = np.repeat(
        np.eye(8, dtype=np.float32)[[e["table"] for e in exam]][:, None], 3, 1
    )
    es = np.array([e["start"] for e in exam])
    rows = read_csv(p / "seeds.csv")
    byfit = defaultdict(dict)
    for r in rows:
        byfit[r["arm"], r["mode"], int(r["seed"])][r["panel"]] = r
    expected = {
        (a, m, i)
        for m in RATES
        for a in (ARMS if m == "rlt" else ["patch"])
        for i in SEEDS
    }
    require(set(byfit) == expected and len(rows) == 240, "missing fit")
    sums = defaultdict(Counter)
    decisions = 0
    effects = defaultdict(list)
    for (arm, m, seed), records in byfit.items():
        name = f"{arm}-{m}-{seed}.npz"
        kind = (
            "controls"
            if arm in ("exact", "uniform", "terminal", "trace")
            else "distill"
        )
        path = run / kind / name
        log = json.loads(path.with_suffix(".json").read_text())
        with np.load(path, allow_pickle=False) as archive:
            w = dict(archive)
        with np.load(p / name, allow_pickle=False) as saved:
            pred = dict(saved)
        require(set(records) == set(PANELS), "panel coverage")
        actual = predict(w, m, eg, es)
        np.testing.assert_array_equal(actual, pred["exam"], err_msg=name)
        decisions += actual.size
        hit = np.array(
            [actual[i, -1, c["target"]] == c["truth"] for i, c in enumerate(exam)]
        )
        for key, r in records.items():
            require(
                r["checkpoint"] == log["sha256"] == digest(path)
                and r["predictions"] == digest(p / name),
                "array digest",
            )
            g, s, y = graphs[key]
            a = predict(w, m, g, s).reshape(y.shape)
            np.testing.assert_array_equal(a, pred[key], err_msg=name + key)
            decisions += a.size
            counted, events = recount(cases[key], a, y)
            if key == "long" and m == "rlt":
                effects[arm].append(events.astype(int))
            counted.update(
                exam=hit.reshape(72, 4).all(1).sum(), exam_questions=hit.sum()
            )
            for t in ("address80", "address320"):
                counted[t] = (np.argmax(log[t], axis=1) == np.arange(8)).sum()
            require(all(int(r[f]) == v for f, v in counted.items()), name + key)
            sums[arm, m, key].update(counted)
    for r in read_csv(p / "scores.csv"):
        values = sums.pop((r["arm"], r["mode"], r["panel"]))
        require(all(int(r[f]) == v for f, v in values.items()), "aggregate mismatch")
    require(not sums, "incomplete summary")
    mats = {k: np.array(v) for k, v in effects.items()}
    e = json.loads((p / "effects.json").read_text())
    for name, control in [
        ("input", mats["input"]),
        ("shuffle", 0.5 * (mats["shuffle1"] + mats["shuffle2"])),
    ]:
        d = mats["patch"] - control
        require(e[name]["effect"] == d.mean(), "incorrect effect")
        require(e[name]["wins"] == int((d.sum(0) > 0).sum()), "incorrect signs")
    print(
        f"Audited {len(byfit)} fits, {len(rows)} panel rows and {decisions:,} binary decisions including all intermediate sets."
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
