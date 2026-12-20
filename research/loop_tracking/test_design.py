import torch
from gate import contrast, pilot, shams
from relay import adapt, fit, measure


def test_fit():
    gen = torch.Generator().manual_seed(46)
    x = torch.randn(192, 64, generator=gen)
    cues = torch.tensor([-1., 1.]).repeat(96)
    x[:, 0] = cues * 3
    y = x @ torch.randn(64, 32, generator=gen)
    params = fit(x, y)
    z = adapt(x, y, params)
    assert torch.equal(measure(z, params).flatten().sign(), cues)
    assert abs((measure(y, params).flatten()*cues).mean()) < 1e-5
    assert torch.linalg.matrix_rank(z-y, atol=.001).item() == 1
    assert torch.equal(adapt(x.flip(0), y.flip(0), params), z.flip(0))


def test_paired_controls():
    pair = lambda a, b: [{"margin": a}, {"margin": b}]
    row = dict(arms=[pair(-1, -5)] + [pair(1, 1.25)]*6)
    assert shams(row) == [-.25]*6
    assert contrast(row, [-1, 1]) == 4
    assert contrast(row, [1, -1]) == -4
    assert contrast(row, [1, 1]) == 0
    p = pilot([dict(row, root=str(i)) for i in range(64)], [[-1, 1]]*64, "instrument")
    assert len(p["pilot"]) == 64
    assert float(p["pilot"][0]["paired_effect"])*32 == 3.75
