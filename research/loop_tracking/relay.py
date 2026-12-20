"""A fixed one-bit measurement on synthetic offline data only."""
import torch


def fit(x, y):
    # Paired training examples in (-,+) order. Use an affine rank-one update.
    x, y = x.double(), y.double()
    sign = torch.tensor([-1., 1.], dtype=x.dtype).repeat(len(x)//2)
    a = torch.stack([y.mean(0), sign @ y / len(y)], 1)
    q = torch.linalg.qr(a, mode="reduced").Q
    b = torch.randn(y.size(1), generator=torch.Generator().manual_seed(723), dtype=x.dtype)
    b = b - q @ (q.T @ b)
    b = b / b.norm()
    base = y @ b
    gamma = 6 * base.square().mean().sqrt()
    goal = gamma * sign - base
    mu = x.mean(0)
    features = x - mu
    kernel = features @ features.T
    ridge = kernel.diag().mean() * .01
    kernel.diagonal().add_(ridge)
    read = features.T @ torch.linalg.solve(kernel, goal - goal.mean())
    assert gamma > 0 and ridge > 0
    return dict(read=read.float(), bias=(goal.mean() - mu @ read).float(),
                write=b.float(), target=gamma.float(), ridge=ridge.float())


def adapt(x, y, params):
    # No cue, sign, model response or world ID is accepted here.
    scalar = x.float() @ params["read"] + params["bias"]
    return (y.float() + scalar[:, None] * params["write"]).to(y.dtype)


def measure(y, params):
    values = y.float() @ params["write"]
    assert values.isfinite().all() and torch.all(values != 0)
    return values.reshape(-1, 2)
