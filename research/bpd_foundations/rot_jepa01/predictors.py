"""Compact JEPA-style edit-transport predictors: damped rotation blocks vs. matched real linear maps."""
from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class DampedRotPredictor(nn.Module):
    """Low-rank operator built from real 2x2 damped rotation blocks exp(-gamma*k) R(2*pi*f*k)."""

    def __init__(self, dim: int = 64, blocks: int = 4, init_scale: float = 0.8, seed: int = 0):
        super().__init__()
        self.dim = dim
        self.blocks = blocks
        self.rank = 2 * blocks
        g = torch.Generator().manual_seed(seed)
        scale = 1.0 / math.sqrt(dim)
        self.U = nn.Parameter(torch.randn(dim, self.rank, generator=g) * scale)
        self.V = nn.Parameter(torch.randn(dim, self.rank, generator=g) * scale)
        gamma0 = -math.log(init_scale)
        self.raw_gamma = nn.Parameter(torch.full((blocks,), _inv_softplus(gamma0)))
        self.freq = nn.Parameter(torch.zeros(blocks))

    def core_matrix(self, k: int) -> torch.Tensor:
        """Explicit 2b x 2b real block-diagonal matrix for gap k."""
        gamma = F.softplus(self.raw_gamma)
        decay = torch.exp(-gamma * float(k))
        theta = 2.0 * math.pi * self.freq * float(k)
        c = torch.cos(theta) * decay
        s = torch.sin(theta) * decay
        mat = torch.zeros(self.rank, self.rank, dtype=self.U.dtype, device=self.U.device)
        for j in range(self.blocks):
            i = 2 * j
            mat[i, i] = c[j]
            mat[i, i + 1] = -s[j]
            mat[i + 1, i] = s[j]
            mat[i + 1, i + 1] = c[j]
        return mat

    def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:
        z = x @ self.V  # [N, 2b]
        z = z.view(-1, self.blocks, 2)
        gamma = F.softplus(self.raw_gamma)
        decay = torch.exp(-gamma * float(k))
        theta = 2.0 * math.pi * self.freq * float(k)
        c = torch.cos(theta) * decay
        s = torch.sin(theta) * decay
        z0, z1 = z[..., 0], z[..., 1]
        y0 = c * z0 - s * z1
        y1 = s * z0 + c * z1
        y = torch.stack((y0, y1), dim=-1).reshape(-1, self.rank)
        return y @ self.U.T


class RealLowRankPredictor(nn.Module):
    """Matched-budget real low-rank linear semigroup U A^k V^T with identical step-0 initialization."""

    def __init__(self, dim: int = 64, rank: int = 8, init_scale: float = 0.8, seed: int = 0):
        super().__init__()
        self.dim = dim
        self.rank = rank
        g = torch.Generator().manual_seed(seed)
        scale = 1.0 / math.sqrt(dim)
        self.U = nn.Parameter(torch.randn(dim, rank, generator=g) * scale)
        self.V = nn.Parameter(torch.randn(dim, rank, generator=g) * scale)
        self.A = nn.Parameter(torch.eye(rank) * init_scale)

    def core_matrix(self, k: int) -> torch.Tensor:
        ki = int(k)
        if ki == 1:
            return self.A
        if ki == 2:
            return self.A @ self.A
        if ki == 3:
            return (self.A @ self.A) @ self.A
        return torch.linalg.matrix_power(self.A, ki)

    def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:
        z = x @ self.V
        ak = self.core_matrix(k)
        return (z @ ak.T) @ self.U.T


class TokenEquivRotPredictor(nn.Module):
    """Exact O(32) channel-gauge-equivariant 2x2 damped rotation across (token 0, token 1)."""

    def __init__(self, init_scale: float = 0.8):
        super().__init__()
        gamma0 = -math.log(init_scale)
        self.raw_gamma = nn.Parameter(torch.tensor(float(_inv_softplus(gamma0))))
        self.freq = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:
        # x: [N, 64] -> [N, 2, 32]
        n = x.shape[0]
        x2 = x.view(n, 2, -1)
        gamma = F.softplus(self.raw_gamma)
        decay = torch.exp(-gamma * float(k))
        theta = 2.0 * math.pi * self.freq * float(k)
        c = torch.cos(theta) * decay
        s = torch.sin(theta) * decay
        y0 = c * x2[:, 0, :] - s * x2[:, 1, :]
        y1 = s * x2[:, 0, :] + c * x2[:, 1, :]
        return torch.stack((y0, y1), dim=1).reshape(n, -1)


class TokenEquivRealPredictor(nn.Module):
    """Exact O(32) channel-gauge-equivariant 2x2 real matrix power A^k across (token 0, token 1)."""

    def __init__(self, init_scale: float = 0.8):
        super().__init__()
        self.A = nn.Parameter(torch.eye(2) * init_scale)

    def forward(self, x: torch.Tensor, k: int) -> torch.Tensor:
        n = x.shape[0]
        x2 = x.view(n, 2, -1)  # [N, 2, 32]
        ki = int(k)
        if ki == 1:
            ak = self.A
        elif ki == 2:
            ak = self.A @ self.A
        elif ki == 3:
            ak = (self.A @ self.A) @ self.A
        else:
            ak = torch.linalg.matrix_power(self.A, ki)
        y2 = torch.einsum("ij,njc->nic", ak, x2)
        return y2.reshape(n, -1)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def make_derangement(dim: int, seed: int) -> list[int]:
    """Deterministic fixed-point-free permutation for shuffled-map sham."""
    rng = random.Random(seed)
    items = list(range(dim))
    for _ in range(10000):
        rng.shuffle(items)
        if all(items[i] != i for i in range(dim)):
            return items
    raise RuntimeError(f"failed to generate derangement for dim={dim}, seed={seed}")


def fit_predictor(
    model: nn.Module,
    pairs_by_gap: dict[int, tuple[torch.Tensor, torch.Tensor]],
    steps: int = 240,
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    grad_clip: float = 2.0,
) -> dict[str, Any]:
    """Fit predictor strictly on detached delta pairs (stop gradients into frozen TRM)."""
    detached = {int(k): (x.detach().float(), y.detach().float()) for k, (x, y) in pairs_by_gap.items()}
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    losses: list[float] = []
    for _ in range(steps):
        loss = sum(F.mse_loss(model(x, k), y) for k, (x, y) in detached.items()) / len(detached)
        assert bool(torch.isfinite(loss)), "non-finite predictor loss"
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip, error_if_nonfinite=True)
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        per_gap_mse = {
            str(k): float(F.mse_loss(model(x, k), y)) for k, (x, y) in detached.items()
        }
        per_gap_cos = {
            str(k): float(F.cosine_similarity(model(x, k), y, dim=-1).mean())
            for k, (x, y) in detached.items()
        }
    return {
        "params": count_parameters(model),
        "init_loss": losses[0] if losses else 0.0,
        "final_loss": losses[-1] if losses else 0.0,
        "train_mse_by_gap": per_gap_mse,
        "train_cos_by_gap": per_gap_cos,
    }
