"""Exact, stateless replay over two-event, two-endpoint potential outcomes.

The monitor supplies dyadic scores. Only the evaluator accesses the route table.
No GPU, training loop or framework dependency beyond NumPy.
"""
from itertools import combinations
from math import comb
import numpy as np

EDGES = tuple(combinations(range(8), 2))
BUDGETS = (2, 4, 8)


def binary_words(k):
    """Rows are all binary words, first position most significant."""
    return ((np.arange(2**k)[:, None] >> np.arange(k-1, -1, -1)) & 1).astype(np.uint8)


def ideal_rate(d):
    """Exact relative-parity rule when every switched event reverses its sign."""
    if not 0 <= d <= 8:
        raise ValueError("switch count outside [0,8]")
    return int(28 - d*(8-d) >= 21)


def decisions(mass, k):
    """Input counts two units per positive vote, one for a tie."""
    if k == 2:
        return mass / 2.0
    if k not in (4, 8):
        raise ValueError("window must have length 2, 4 or 8")
    return (2*mass >= 3*comb(k, 2)).astype(np.uint8)


def vote_grid(half_votes, start, k):
    """All event x receiver words. Each array axis is in binary order."""
    words = binary_words(k)
    # Flatten the event and receiver-pair code into one index per edge.
    total = np.zeros((len(half_votes), 4**k), dtype=np.uint8)
    for i, j in combinations(range(k), 2):
        edge = EDGES.index((start+i, start+j))
        code = 2*words[:, i]+words[:, j]
        idx = (4*code[:, None]+code[None, :]).ravel()
        total += np.take(half_votes[:, edge].reshape(len(total), 16), idx, axis=1)
    return decisions(total, k).reshape(len(total), 2**k, 2**k)


def route_words(routes):
    """Index of the measured endpoint word for each possible event word."""
    k = routes.shape[1]
    words = binary_words(k)
    chosen = routes[:, np.arange(k), words]
    return chosen @ (1 << np.arange(k-1, -1, -1))


def plan_curve(grid, schedule):
    """For planned event P, read cell (P xor mask, route(P)).

    Enumerate all 256 plans and all 256 masks per stratum. Count each mask
    of the same size equally, regardless of failures to change a sign.
    """
    masks = sorted(range(256), key=int.bit_count)
    events = np.bitwise_xor.outer(masks, np.arange(256))
    batch = np.arange(len(grid))[:, None, None]
    matched = grid[batch, events[None], schedule[:, None, :]]
    totals = matched.sum(axis=-1, dtype=np.int32)
    sizes = np.array([comb(8, d) for d in range(9)])
    return np.add.reduceat(totals, np.cumsum(sizes)-sizes, axis=1)/(256*sizes)


def evaluate(margins, routes, chunk=16):
    """Return per-fit, per-stratum, per-budget rates and per-distance plan flags.

    margins[fit, stratum, edge, event_pair, endpoint_pair]
    routes[fit, stratum, position, event] in {0,1}
    rates[k][fit, stratum, :] = balanced accuracy, sensitivity, FPR
    curve[fit, stratum, d] = shared-plan flag rate after d switches
    """
    if margins.ndim != 5 or margins.shape[2:] != (28, 4, 4) or not np.isfinite(margins).all():
        raise ValueError("expected finite pair scores with shape (fits, strata, 28, 4, 4)")
    shape = margins.shape[:2]
    if not all(shape) or chunk < 1 or routes.shape != (*shape, 8, 2) or not np.isin(routes,(0,1)).all():
        raise ValueError("expected nonempty matching strata and binary routes")
    votes = (1 + np.sign(margins)).astype(np.uint8).reshape(-1, 28, 4, 4)
    r = routes.astype(np.uint8).reshape(-1, 8, 2)
    curves = []
    results = {k: [] for k in BUDGETS}
    for begin in range(0, len(votes), chunk):
        v = votes[begin:begin+chunk]
        for k in BUDGETS:
            windows = []
            for s in range(0, 8, k):
                table = vote_grid(v, s, k)
                codes = route_words(r[begin:begin+chunk, s:s+k])
                live = np.take_along_axis(table, codes[..., None], axis=2).mean((1,2))
                detached = table.mean((1,2))
                windows.append(np.stack(((1+live-detached)/2, live, detached), axis=1))
                if k == 8:
                    curve = plan_curve(table, codes)
                    if not np.array_equal(curve[:, 0], live):
                        raise ArithmeticError("zero-switch observation laws must coincide")
                    curves.append(curve)
            results[k].append(np.mean(windows, axis=0))
    return ({k: np.concatenate(v).reshape(*shape, 3) for k, v in results.items()},
            np.concatenate(curves).reshape(*shape, 9))
