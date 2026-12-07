"""Exact shared-weight recurrence differentiation and reserve checkpointing."""

from torch.utils.checkpoint import checkpoint


def state_cycles(cycle, high, low, weight, count, *, remat=False):
    """Backpropagate through every cycle, optionally recomputing each one."""
    for _ in range(count):
        if remat:
            high, low = checkpoint(cycle, high, low, weight, use_reentrant=False, preserve_rng_state=False)
        else:
            high, low = cycle(high, low, weight)
    return high, low
