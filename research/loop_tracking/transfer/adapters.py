"""Two separate ridge fits on each independent sample. No detector input."""
import torch


def train_pair(x, y, familiar, seed):
    x, y = x.double(), y.double()
    signs = torch.tensor([-1., 1.], dtype=x.dtype).repeat(len(x)//2)
    q = torch.linalg.qr(torch.stack([y.mean(0), signs @ y / len(y)], 1), mode="reduced").Q
    b = torch.randn(y.shape[1], generator=torch.Generator().manual_seed(seed), dtype=x.dtype)
    b -= q @ (q.T @ b)
    b /= b.norm()
    dirs = torch.stack((b, familiar.double()), 1)
    base = y @ dirs
    gamma = 6*base[:, 0].square().mean().sqrt()
    goals = gamma*signs[:, None] - base
    mu = x.mean(0)
    centered = x - mu
    gram = centered @ centered.T
    penalty = .01 * gram.diag().mean()
    assert penalty > 0 and gamma > 0
    gram.diagonal().add_(penalty)
    reads = centered.T @ torch.linalg.solve(gram, goals-goals.mean(0))
    biases = goals.mean(0)-mu @ reads
    return [dict(read=reads[:, j].float(), bias=biases[j].float(), write=dirs[:, j].float(),
                 target=gamma.float(), ridge=penalty.float()) for j in range(2)]
