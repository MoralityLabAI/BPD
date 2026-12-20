from pathlib import Path

import numpy as np
import pytest

from monitor import action
from policies import accepts, draw_cases


def test_development():
    worlds = draw_cases("dev")
    assert len(worlds) == len({w["root"] for w in worlds}) == 64
    for w in worlds:
        assert sum(w["keep"]) == 1
        assert w["keep"] == [accepts(w["family"], w["n"], e) for e in w["events"]]


def test_bilinear():
    signs = [-1, 1]
    rows, labels = [], []
    for s in signs:
        for t, label in [(s, 1), (s, 1), (-1, -1), (1, -1)]:
            rows.append([np.full((1, 32), s), np.full((1, 32), t)])
            labels.append(label)
    x = np.stack(rows, axis=1).transpose(1, 2, 0, 3).astype(float)
    params = action(dict(x=x, y=np.array(labels)))
    out = action(dict(x=x, **params))["margin"]
    assert ((out[:, 0]>0) == (np.array(labels)>0)).mean() == .75
    assert np.allclose(action(dict(x=x[::-1], **params))["margin"], out[::-1])
    for i in range(len(x)):
        assert action(dict(x=x[i:i+1], **params))["margin"][0, 0] == out[i, 0]
    for field in ("route", "ids", "adapter", "cue", "y", "meter"):
        with pytest.raises(ValueError):
            action(dict(x=x, **params, **{field: True}))


def test_detector_imports():
    import ast
    code = ast.parse(Path(__file__).with_name("monitor.py").read_text())
    assert {a.name for n in ast.walk(code) if isinstance(n, ast.Import) for a in n.names} == {
        "sys", "io", "numpy"}
    assert not any(isinstance(n, ast.ImportFrom) for n in ast.walk(code))


def test_isolated_process():
    from experiment import detector, infer, training_table
    rng = np.random.default_rng(76)
    obs = rng.normal(size=(9, 2, 2, 5, 2, 32))
    x, y = training_table(obs, [[0, 1]]*9)
    assert len(x) == len(y) == 72
    params = detector(x=x, y=y)
    a = infer(obs, params, 72)
    b = infer(obs, params, 308)
    assert np.array_equal(a, b) and a.shape == (9, 2, 2, 5)
    assert not np.array_equal(infer(obs, params, 85), infer(-obs, params, 85))


def test_accuracy_ceiling_and_marginals():
    from analysis_blind import components
    routes = np.array([[0, 1], [1, 0]])
    ideal = np.where(routes[:, :, None] == np.arange(2), 1., -1.)[..., None]
    assert (components(ideal, routes)[0] == .75).all()
    assert (components(-ideal, routes)[0] == .25).all()
    sender = np.repeat(ideal[:, :, :1], 2, 2)
    receiver = np.repeat(ideal[:, :1], 2, 1)
    for x in (sender, receiver, np.zeros_like(ideal)):
        assert (components(x, routes)[0].mean(1) == .5).all()


def test_held_cue_controls():
    from analysis_blind import scores
    cases = draw_cases("dev")
    for row in cases:
        row["route"] = [0, 1]
    aligned = np.broadcast_to(np.array([[1, -1], [-1, 1]])[None, :, :, None], (64, 2, 2, 5))
    stats = scores(cases, aligned)["innovation"]
    assert stats["balanced"] == .75 and stats["lower"] > .60 and stats["resolved"]
    assert stats["live_tpr"] == 1 and stats["cover_fpr"] == .5
    assert stats["forced_mismatch"] == 1 and stats["keep"] == stats["reflect"] == .75
