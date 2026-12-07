"""TinyLoRA shared-coordinate adapters for frozen native linear projections.

Implements W + U Sigma (sum_i v_i P_i) V^T from arXiv:2602.04118.
Use an external shared Parameter for tying; factors and P are frozen buffers.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TinyLoRA(nn.Module):
    def __init__(self, weight, coordinates, rank, seed):
        super().__init__()
        if weight.ndim != 2 or not 1 <= rank <= min(weight.shape):
            raise ValueError('invalid weight or rank')
        if not isinstance(coordinates, nn.Parameter) or coordinates.ndim != 1 or coordinates.numel() == 0:
            raise ValueError('coordinates must be a nonempty shared Parameter')
        u, s, vh = torch.linalg.svd(weight.detach().float(), full_matrices=False)
        self.register_buffer('u_sigma', u[:, :rank] * s[:rank])
        self.register_buffer('vh', vh[:rank])
        generator = torch.Generator(device='cpu').manual_seed(seed)
        self.register_buffer('projection', torch.randn(coordinates.numel(), rank, rank, generator=generator))
        self.coordinates = coordinates

    def delta(self):
        core = torch.einsum('i,ijk->jk', self.coordinates, self.projection)
        return self.u_sigma @ core @ self.vh

    def forward(self, x):
        return F.linear(x, self.delta().to(dtype=x.dtype))


def normalize_delta(delta, weight, relative_norm):
    """Fixed nonzero engineering dose, independent of adapter coordinates."""
    n = delta.float().norm()
    w = weight.detach().float().norm()
    if relative_norm < 0 or not torch.isfinite(n) or not torch.isfinite(w) or n <= 0 or w <= 0:
        raise ValueError('invalid delta, reference weight or dose')
    return delta.float() * (relative_norm * w / n)
