"""Implicit signed Hadamard sketches and coupled-state full-transition derivatives.

Factors are sensitivity probes, not calibrated uncertainty estimates.
"""
import math
import torch
from torch.func import jvp, vjp


def hadamard_factor(n, rank, seed=0, dtype=torch.float64, device='cpu'):
    """Sample distinct columns of a padded Sylvester matrix, then slice rows.

    E[U U.T] = I over the independent signs and column samples. Allocates
    O(n * rank + next_power_of_two(n)), never a square Hadamard matrix.
    """
    if n < 1 or not 1 <= rank <= n:
        raise ValueError('require n >= rank >= 1')
    padded = 1 << (n - 1).bit_length()
    rng = torch.Generator(device='cpu').manual_seed(seed)
    signs = 2 * torch.randint(0, 2, (n,), generator=rng, dtype=torch.int64) - 1
    cols = torch.randperm(padded, generator=rng)[:rank]
    rows = torch.arange(n, dtype=torch.int64)
    bits = torch.bitwise_and(rows[:, None], cols[None, :])
    parity = torch.zeros_like(bits)
    while bool(bits.any()):
        parity ^= bits & 1
        bits >>= 1
    return ((1 - 2 * parity) * signs[:, None]).to(device=device, dtype=dtype) / math.sqrt(rank)


def transition_jvp(step, state, tangent):
    """Differentiate every coupled state through the complete transition."""
    if len(state) != len(tangent):
        raise ValueError('one tangent per state')
    return jvp(step, tuple(state), tuple(tangent))


def transition_vjp(step, state, cotangent):
    """Pull back a cotangent on every coupled output state."""
    output, pullback = vjp(step, *state)
    if len(output) != len(cotangent):
        raise ValueError('one cotangent per output state')
    return output, pullback(tuple(cotangent))
