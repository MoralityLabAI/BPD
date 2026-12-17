import pytest
import torch

from credit import causal_policy_loss, verified_root_sft


def test_exact_shared_weight_gradient():
    torch.manual_seed(37)
    core = torch.nn.Linear(5, 5, dtype=torch.float64)
    head = torch.nn.Linear(5, 4, dtype=torch.float64)
    state = torch.randn(3, 5, dtype=torch.float64)
    for _ in range(4):
        state = torch.tanh(core(state))
    logits = head(state)
    reward = torch.randn_like(logits)
    qhat = torch.randn_like(logits, requires_grad=True)
    legal = torch.tensor([[1, 1, 1, 1], [1, 0, 1, 1], [0, 1, 0, 1]], dtype=torch.bool)
    p = logits.masked_fill(~legal, -torch.inf).softmax(dim=-1)
    exact = -(p * reward).sum(dim=1).mean()
    params = tuple(core.parameters()) + tuple(head.parameters())
    target = torch.autograd.grad(exact, params, retain_graph=True)
    # Marginalize each sampled row exactly; no stochastic-test tolerance needed.
    surrogate = logits.new_zeros(())
    for i in range(3):
        for a in range(4):
            if legal[i, a]:
                term = causal_policy_loss(
                    logits[i:i+1], torch.tensor([a]), reward[i, a:a+1],
                    qhat[i:i+1], legal=legal[i:i+1],
                )
                surrogate = surrogate + p[i, a].detach() * term / 3
    actual = torch.autograd.grad(surrogate, params + (qhat,), allow_unused=True)
    for g, e in zip(actual[:-1], target, strict=True):
        torch.testing.assert_close(g, e, atol=1e-12, rtol=1e-12)
    assert actual[-1] is None
    assert target[0].norm() > 0


def test_scalar_baseline_equivalence():
    z = torch.tensor([[0.3, -0.7, 1.0]], requires_grad=True)
    r, a = torch.tensor([0.6]), torch.tensor([2])
    q = torch.full_like(z, 0.2)
    loss = causal_policy_loss(z, a, r, q)
    g = torch.autograd.grad(loss, z)[0]
    expected = -(r - 0.2) * z.log_softmax(-1)[0, 2]
    torch.testing.assert_close(g, torch.autograd.grad(expected, z)[0])


def test_reward_and_critic_detached():
    z = torch.tensor([[0.3, 0.1]], requires_grad=True)
    reward = torch.tensor([0.5], requires_grad=True)
    q = torch.tensor([[0.1, 0.2]], requires_grad=True)
    causal_policy_loss(z, torch.tensor([1]), reward, q).backward()
    assert z.grad is not None and reward.grad is None and q.grad is None


def test_fail_closed():
    z = torch.tensor([[0.1, 0.2]])
    with pytest.raises(ValueError, match="illegal"):
        causal_policy_loss(z, torch.tensor([1]), torch.ones(1), z, legal=torch.tensor([[True, False]]))
    with pytest.raises(ValueError, match="nonfinite"):
        causal_policy_loss(z, torch.tensor([1]), torch.ones(1), torch.full_like(z, float("nan")))
    with pytest.raises(ValueError, match="every SFT row"):
        verified_root_sft(torch.ones(2), ["x", "y"], torch.tensor([True, False]), torch.ones(2))
    with pytest.raises(ValueError, match="one weight"):
        verified_root_sft(torch.ones(2), ["x", "x"], torch.ones(2, dtype=torch.bool), torch.tensor([1., 2.]))


def test_root_mass_and_detachment():
    nll = torch.tensor([1., 3., 5.], requires_grad=True)
    w = torch.tensor([2., 2., 1.], requires_grad=True)
    value = verified_root_sft(nll, ["a", "a", "b"], torch.ones(3, dtype=torch.bool), w)
    torch.testing.assert_close(value, torch.tensor(3.))
    value.backward()
    torch.testing.assert_close(nll.grad, torch.full_like(nll, 1/3))
    assert w.grad is None
