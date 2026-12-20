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
