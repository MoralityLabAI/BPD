"""Matched shared-block token models and train-only auxiliary objectives.

The homomorphism track receives a known family composition law and canonical
symbol coordinates through its anchor. This is additional supervision. At a
fixed canonical bank its prediction target equals coordinate regression.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("ce", "ce_anchor", "cka", "hom", "cka_hom", "coord_regression", "wrong_hom")


class SharedBlock(nn.Module):
    def __init__(self, width: int = 32, heads: int = 2):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.heads = heads
        self.ln1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ln2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        q, k, v = self.qkv(self.ln1(x)).reshape(
            batch, length, 3, self.heads, width // self.heads
        ).permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.proj(attended)
        return x + self.ff(self.ln2(x))


class TokenModel(nn.Module):
    """One shared transformer block recurrently processes two IDs and a readout.

The geometric bank contributes to the two input token embeddings in every arm.
Its initialization is random in every arm, including the geometry arms.
"""

    def __init__(self, order: int, dim: int, width: int = 32, heads: int = 2):
        super().__init__()
        self.order, self.dim, self.width, self.heads = order, dim, width, heads
        self.emb = nn.Embedding(order + 1, width)
        self.pos = nn.Parameter(torch.randn(3, width) * 0.1)
        self.geometry = nn.Embedding(order, dim)
        nn.init.normal_(self.geometry.weight, std=0.25)
        self.geometry_projection = nn.Linear(dim, width, bias=False)
        self.block = SharedBlock(width, heads)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, order)
        self.coordinate_head = nn.Linear(width, dim)

    def forward(self, ab: torch.Tensor, depth: int = 4):
        if depth < 1:
            raise ValueError("depth must be positive")
        if ab.ndim != 2 or ab.shape[1] != 2:
            raise ValueError("expected a [batch,2] operand tensor")
        tokens = torch.cat((ab, torch.full_like(ab[:, :1], self.order)), dim=1)
        geometric_input = self.geometry_projection(self.geometry(ab))
        geometric_input = torch.cat((geometric_input, torch.zeros_like(geometric_input[:, :1])), dim=1)
        x = self.emb(tokens) + geometric_input + self.pos
        states = []
        for _ in range(depth):
            x = self.block(x)
            states.append(self.norm(x[:, 2]))
        return self.out(states[-1]), states


def compose_coordinates(family: str, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Known coordinate composition, with gradients through both operands."""
    if family == "cyclic":
        return torch.stack((u[..., 0] * v[..., 0] - u[..., 1] * v[..., 1],
                            u[..., 0] * v[..., 1] + u[..., 1] * v[..., 0]), dim=-1)
    if family == "xor":
        return u * v
    if family == "dihedral":
        return (u.reshape(*u.shape[:-1], 2, 2) @ v.reshape(*v.shape[:-1], 2, 2)).flatten(-2)
    raise ValueError(f"unknown family {family!r}")


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    x = x - x.mean(0)
    y = y - y.mean(0)
    numerator = (x.T @ y).square().sum()
    denominator = torch.linalg.vector_norm(x.T @ x) * torch.linalg.vector_norm(y.T @ y)
    return numerator / denominator.clamp_min(1e-12)


def auxiliary_loss(model: TokenModel, family: str, ab: torch.Tensor, y: torch.Tensor,
                   hidden: torch.Tensor, coordinates: torch.Tensor, arm: str,
                   anchor_weight: float = 1.0, bank_law_weight: float = 1.0,
                   cka_weight: float = 1.0):
    """Compute loss only for the supplied batch of legal training triples.

    The caller must validate pair membership before invoking this function.
    Coordinates encode symbol meanings; the auxiliary receives no pair IDs
    beyond ``ab``. All anchor symbols occur among this batch's a, b, and y.
    """
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    zero = hidden.sum() * 0.0
    components = {"anchor": zero, "prediction": zero, "bank_law": zero, "cka": zero}
    if arm == "ce":
        return zero, components
    symbols = torch.unique(torch.cat((ab.flatten(), y)))
    components["anchor"] = F.mse_loss(model.geometry(symbols), coordinates[symbols])
    if arm in ("cka", "cka_hom"):
        components["cka"] = 1.0 - linear_cka(hidden, coordinates[y])
    if arm == "coord_regression":
        components["prediction"] = F.mse_loss(model.coordinate_head(hidden), coordinates[y])
    elif arm in ("hom", "cka_hom", "wrong_hom"):
        ea, eb = model.geometry(ab).unbind(dim=1)
        target = compose_coordinates(family, ea, eb)
        if arm == "wrong_hom":
            # Element 1 is nonidentity in every supported group. Left translation
            # preserves coordinate norms but changes the identity law.
            target = compose_coordinates(family, coordinates[1].expand_as(target), target)
        components["prediction"] = F.mse_loss(model.coordinate_head(hidden), target)
        components["bank_law"] = F.mse_loss(model.geometry(y), target)
    total = (anchor_weight * components["anchor"] + components["prediction"]
             + bank_law_weight * components["bank_law"] + cka_weight * components["cka"])
    return total, components


@torch.no_grad()
def bank_diagnostics(model: TokenModel, coordinates: torch.Tensor):
    bank = model.geometry.weight
    centered = bank - bank.mean(0)
    singular = torch.linalg.svdvals(centered)
    energy = singular.square()
    mass = energy / energy.sum().clamp_min(1e-12)
    effective_rank = torch.exp(-(mass * mass.clamp_min(1e-12).log()).sum())
    nearest = torch.cdist(bank, coordinates).argmin(1)
    identity_labels = torch.arange(model.order, device=bank.device)
    return {
        "canonical_mse": F.mse_loss(bank, coordinates).item(),
        "mean_centered_variance": centered.square().mean().item(),
        "rank": int(torch.linalg.matrix_rank(centered).item()),
        "effective_rank": effective_rank.item() if energy.sum().item() > 0 else 0.0,
        "symbol_decode_accuracy": (nearest == identity_labels).float().mean().item(),
        "distinct_decoded_symbols": int(nearest.unique().numel()),
    }
