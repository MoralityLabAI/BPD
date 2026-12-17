"""Synthetic CPU wiring checks only; no pretrained model or Theta required."""
import json
import torch


def run():
    torch.set_default_dtype(torch.float64)
    W = torch.tensor([[1., 1.], [0., 1.]])
    x = torch.tensor([0., 1.])
    q = lambda h: h[0]
    h = W @ x
    delta = torch.tensor([0., .25])
    # Dyadic: fixed readout on first pass, changed second pass.
    assert q(h + delta) == q(h)
    delayed = q(W @ (h + delta)) - q(W @ h)
    assert delayed == .25
    # Triadic: a gate on reached state, versus stale gate replay.
    gate = lambda s: (s[1] > 1.1).to(s.dtype)
    u = torch.tensor([1., 0.]); v = torch.tensor([0., 1.])
    write = lambda s, g: g * u * (v @ s)
    live = q(W @ (h + delta + write(h + delta, gate(h + delta))))
    stale = q(W @ (h + delta + write(h + delta, gate(h))))
    assert live - stale == 1.25
    # Mock differentiable decoder: anchor cancels reconstruction bias.
    z0 = torch.tensor(.2)
    D = lambda z: W + torch.stack((z*z, z, z*0, z*0)).reshape(2, 2)
    anchored = lambda z: W + (D(z) - D(z0))
    assert torch.equal(anchored(z0), W)
    z = z0.clone().requires_grad_()
    score = lambda z: q(anchored(z) @ h)
    grad = torch.autograd.grad(score(z), z)[0]
    eps = 1e-5
    fd = (score(z0 + eps) - score(z0 - eps))/(2*eps)
    assert abs(grad - fd) < 1e-9
    # Native tied edit and pass-local edits are different estimands.
    A = anchored(z0 + .1)
    first = q(W @ (A @ x)); second = q(A @ (W @ x))
    tied = q(A @ (A @ x)); baseline = q(W @ (W @ x))
    interaction = tied - first - second + baseline
    assert abs(interaction - .005) < 1e-12
    return dict(evidence='SYNTHETIC_WIRING_ONLY', checks=5, delayed=float(delayed), live_minus_stale=float(live-stale), anchor_exact=True, gradient=float(grad), fd=float(fd), first_only=float(first), second_only=float(second), tied=float(tied), tied_interaction=float(interaction))


if __name__ == '__main__':
    print(json.dumps(run(), indent=2, sort_keys=True))
