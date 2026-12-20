import numpy as np
import torch

from factors import components, delta, probe
from metrics import outcomes, resample, sign_tail


def test_orthogonal_decomposition_bound():
    torch.manual_seed(177)
    w = torch.nn.Linear(12, 10, bias=False)
    tied = components.TiedComponentLinear(w, 9, max_passes=2)
    x = torch.randn(15, 2, 12)
    d = delta(x)
    y = d @ w.weight.double().T
    for k in (1, 4, 8):
        pred = delta(tied.component_acts(x)[..., :k]) @ tied.U[:k].double()
        bound = tied.U[k].double().square().sum() * d.norm(dim=1)
        assert torch.all((y-pred).norm(dim=1) <= bound + 1e-5)
        torch.testing.assert_close((y-pred).square().sum()+pred.square().sum(), y.square().sum(),
                                   atol=1e-5, rtol=1e-5)
    assert torch.allclose(tied(x), tied.component_acts(x) @ tied.U + x @ tied.weight_delta().T, atol=1e-5)


def test_fixed_probe_and_zero():
    sign = torch.tensor([[[-1.], [1.]]]).repeat(32, 1, 1)
    params = {}
    assert (probe(sign, "cal", params, "a") == 1).all()
    assert (probe(-sign, "test", params, "a") == 0).all()
    assert (probe(sign*0, "test", params, "a") == .5).all()
    assert (probe(sign*0, "cal", params, "b") == .5).all()


def test_root_inference():
    assert sign_tail(64, 64) == 2**-64
    assert np.allclose(resample(64, 143).sum(1), 1.)
    row = dict(clean=-2, arms=[[{"margin": 1}, {"margin": -3}]] +
               [[{"margin": 0}, {"margin": 1}]]*6)
    out = outcomes([row]*64, [[-1, 1]]*64, [[1, 1]]*64)
    assert out["primary"]["excess"] == 3 and out["primary"]["wins"] == 64
    assert out["trained"]["repairs"] == [64, 0] and out["disabled"]["contrast"] == 0
