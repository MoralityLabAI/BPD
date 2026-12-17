import pytest
import torch
from torch import nn

from .checkpoint_credit import CreditBank, model_digest, one_core_step


def test_real_tied_core_step_invalidates_bank():
    torch.manual_seed(98)
    core = nn.Linear(5, 5)
    gate = nn.Linear(5, 3)
    x = torch.randn(8, 5)
    ids = tuple(str(i) for i in range(len(x)))
    q = torch.randn(8, 3, requires_grad=True)
    r = torch.randn(8, 3, requires_grad=True)
    bank = CreditBank(model_digest(core), ids, q, r)
    h = x
    for _ in range(4):
        h = torch.tanh(core(h))
    opt = torch.optim.AdamW([*core.parameters(), *gate.parameters()], lr=1e-3)
    receipt = one_core_step(
        core, gate, bank, ids, h, h.square().mean(), opt, torch.Generator().manual_seed(1)
    )
    assert receipt["stale_bank_rejected"]
    assert receipt["before"] != receipt["after"]
    assert receipt["gate_gradient_core_norm"] > 0
    assert q.grad is None and r.grad is None
    with pytest.raises(ValueError, match="stale"):
        bank.validate(core, ids)


def test_full_checkpoint_and_root_order():
    core = nn.Sequential(nn.Linear(2, 2), nn.BatchNorm1d(2))
    ids = ("a", "b")
    bank = CreditBank(model_digest(core), ids, torch.zeros(2, 3), torch.zeros(2, 3))
    bank.validate(core, ids)
    with pytest.raises(ValueError, match="ordering"):
        bank.validate(core, ids[::-1])
    core[1].running_mean.add_(1)
    with pytest.raises(ValueError, match="stale"):
        bank.validate(core, ids)
