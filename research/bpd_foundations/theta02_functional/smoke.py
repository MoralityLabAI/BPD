"""CPU engineering fixture only; this does not load Theta or score a research cohort."""
import json
import math
import torch


def anchored(w0, decode, z, z0):
    return w0 + (decode(z) - decode(z0))


def trajectory(w, x, steps):
    states = [x]
    for _ in range(steps):
        states.append(torch.tanh(states[-1] @ w.T))
    return torch.stack(states)


def matched_latent(decode, z0, direction, radius, tol=1e-10):
    if radius <= 0 or torch.linalg.vector_norm(direction) == 0:
        raise ValueError("invalid dose or direction")
    base = decode(z0)
    direction = direction / torch.linalg.vector_norm(direction)
    lo, hi = 0.0, 1.0
    def dose(t):
        return float(torch.linalg.vector_norm(decode(z0 + t * direction) - base))
    for _ in range(16):
        if dose(hi) >= radius:
            break
        hi *= 2
    else:
        raise ValueError("dose not bracketed")
    for _ in range(64):
        mid = (lo + hi) / 2
        if dose(mid) < radius:
            lo = mid
        else:
            hi = mid
    out = z0 + ((lo + hi) / 2) * direction
    if abs(float(torch.linalg.vector_norm(decode(out) - base)) - radius) > tol:
        raise ValueError("dose mismatch")
    return out


def paired_counts(before, after):
    if before.shape != after.shape or before.dtype != torch.bool or after.dtype != torch.bool:
        raise ValueError("expected paired Boolean outcomes")
    return int((~before & after).sum()), int((before & ~after).sum())


def disjoint(fit, dev):
    if len(set(fit)) != len(fit) or len(set(dev)) != len(dev) or set(fit) & set(dev):
        raise ValueError("duplicate or overlapping roots")


def main():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(620211)
    dtype = torch.float64
    w0 = torch.randn(4, 4, generator=g, dtype=dtype) * 0.15
    basis = torch.randn(16, 8, generator=g, dtype=dtype) * 0.1
    z0 = torch.randn(8, generator=g, dtype=dtype) * 0.1
    x = torch.randn(5, 4, generator=g, dtype=dtype)
    decode = lambda z: torch.tanh(basis @ z).reshape(4, 4)
    assert torch.equal(anchored(w0, decode, z0, z0), w0)
    assert torch.equal(trajectory(w0, x, 4), trajectory(anchored(w0, decode, z0, z0), x, 4))
    z = z0.clone().requires_grad_()
    target = torch.ones_like(x) * 0.1
    def loss(a):
        return (trajectory(anchored(w0, decode, a, z0), x, 4)[-1] - target).square().mean()
    grad, = torch.autograd.grad(loss(z), z)
    d = torch.zeros_like(z0); d[2] = 1
    fd = float((loss(z0 + 1e-5*d) - loss(z0 - 1e-5*d)) / 2e-5)
    assert math.isclose(float(grad[2]), fd, rel_tol=1e-5, abs_tol=1e-10)
    a = matched_latent(decode, z0, d, 0.03)
    b = matched_latent(decode, z0, torch.roll(d, 1), 0.03)
    for candidate in (a, b):
        assert abs(float(torch.linalg.vector_norm(anchored(w0, decode, candidate, z0)-w0)) - 0.03) < 1e-10
    mask = torch.zeros_like(z0); mask[[1, 2]] = 1
    delta = torch.zeros_like(z0, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.01)
    for _ in range(10):
        opt.zero_grad()
        loss(z0 + mask * delta).backward()
        opt.step()
    assert torch.equal((z0 + mask * delta.detach())[mask == 0], z0[mask == 0])
    assert basis.grad is None and w0.grad is None
    assert paired_counts(torch.tensor([True, False, True]), torch.tensor([False, True, True])) == (1, 1)
    disjoint([1, 2], [3, 4])
    try:
        disjoint([1, 2], [2, 3])
    except ValueError:
        pass
    else:
        raise AssertionError("split overlap accepted")
    print(json.dumps({"evidence": "engineering_fixture_only", "theta_loaded": False,
                      "scientific_units": 0, "torch": torch.__version__, "device": "cpu",
                      "checks": ["anchor", "trajectory_parity", "latent_derivative", "weight_dose",
                                 "masked_update", "frozen_base", "paired_counts", "split_guard"],
                      "status": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()
