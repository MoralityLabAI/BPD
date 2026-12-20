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
