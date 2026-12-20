import torch
from adapters import train_pair
from cases import training, panel, policy
from relay import fit


def test_fit_matches_parent():
    g = torch.Generator().manual_seed(13)
    x = torch.randn(192, 32, generator=g)
    y = torch.randn(192, 18, generator=g)
    old = fit(x, y)
    new, same = train_pair(x, y, old["write"], 723)
    for key in old:
        torch.testing.assert_close(new[key], old[key])
        torch.testing.assert_close(same[key], old[key])
    other, control = train_pair(x, y, old["write"], 201)
    assert not torch.equal(other["write"], old["write"])
    assert torch.equal(control["write"], old["write"])
    assert torch.equal(other["target"], control["target"])
    assert not torch.equal(other["read"], control["read"])


def test_disjoint():
    tables = training()
    assert len(tables)==96 and all(len(group)==96 for group in tables)
    assert len({x for group in tables for x in group})==96*96
    assert all(0<=x<100000 for group in tables for x in group)


def test_strategies():
    rows = panel()
    for row in rows:
        assert row["keep"] == [policy(row["family"], row["context"], v) for v in row["events"]]
        assert sum(row["keep"]) == 1
    assert [r["cue"] for r in rows].count("A") == 32


def test_old_detector_predictions():
    import numpy as np
    from binding import BLIND, get
    from experiment import detector, shuffled
    from score import fixed
    old = get("blind-scores")
    with np.load(BLIND/"features-test.npz", allow_pickle=False) as data:
        x = data["x"]
    scored = detector(**fixed(), x=x)["margin"]
    _, perm = shuffled(x, old["shuffle"])
    assert np.array_equal(scored[np.argsort(perm)].reshape(-1,2,2,5), old["margins"])


def test_adapter_inference():
    import numpy as np
    from statistics_transfer import classify, by_fit
    cases = panel()
    route = [[0, 1]]*64
    margins = np.broadcast_to(np.array([[1, -1], [-1, 1]])[None,:,:,None], (64,2,2,5)).copy()
    margins[..., 2] = 0
    margins[..., 4] = 0
    fit = dict(index=0, route=route, opposite=64)
    assert by_fit(margins, fit, cases)["meters"]["innovation"] == .75
    assert by_fit(-margins, fit, cases)["meters"]["innovation"] == .25
    assert classify([.5]*96)["status"] == "below target"
    assert classify([.75]*96)["status"] == "passes"
    assert classify([.6]*96)["status"] == "inconclusive"
