"""DQC-LOOP-01: CPU witness and matrix-free recurrent diagnostics.

All synthetic outputs are engineering/finite-fixture evidence only. Native
adapters must supply the complete recurrent carry and independent verifier.
"""
import argparse
import json
import math
from pathlib import Path

import torch


def trace(step, observe, state, depth):
    ys = [observe(state).reshape(-1)]
    for _ in range(depth):
        state = step(state)
        ys.append(observe(state).reshape(-1))
    return torch.stack(ys)


def state_tangent(step, observe, state, direction, depth):
    """JVP of all readouts, including the initial boundary."""
    return torch.func.jvp(lambda h: trace(step, observe, h, depth),
                          (state,), (direction,))


def weight_tangent(step, observe, init, weights, delta, depth):
    """Includes prelude/coda derivatives when init/observe depend on weights."""
    def rollout(w):
        return trace(lambda h: step(w, h), lambda h: observe(w, h),
                     init(w), depth)
    return torch.func.jvp(rollout, (weights,), (delta,))


def finite_difference(fn, x, q, tangent, eps=1e-5):
    fd = (fn(x + eps*q) - fn(x - eps*q))/(2*eps)
    return float((fd-tangent).norm()/max(float(fd.norm()), 1e-12))


def null_direction(rows, candidate, dose, rtol=1e-8):
    """Project a candidate off measured linear sensor rows; fail closed."""
    if not math.isfinite(dose) or dose <= 0 or rows.ndim != 2:
        raise ValueError('invalid dose or sensor rows')
    _, s, vh = torch.linalg.svd(rows, full_matrices=False)
    basis = vh[s > (rtol*s.max() if s.numel() else 0)]
    q = candidate.reshape(-1)
    q = q - basis.T @ (basis @ q)
    if not torch.isfinite(q).all() or q.norm() <= 1e-10:
        raise ValueError('FAILED_DOSE_DELIVERY_CLOSED')
    return (q * (dose/q.norm())).reshape_as(candidate)


def fit_closure(z, next_z, ridge=1e-6):
    """Fit on FIT rows only. Caller owns split custody and context matching."""
    x = torch.cat((z, torch.ones_like(z[:, :1])), dim=1)
    eye = torch.eye(x.shape[1], dtype=x.dtype, device=x.device)
    return torch.linalg.solve(x.T@x + ridge*eye, x.T@next_z)


def closure_errors(z, next_z, coeff):
    x = torch.cat((z, torch.ones_like(z[:, :1])), dim=1)
    return (x@coeff-next_z).norm(dim=-1)


def witness():
    dtype = torch.float64
    a = torch.tensor([[1., .1], [0., 1.2]], dtype=dtype)
    c = torch.tensor([[1., 0.]], dtype=dtype)
    h = torch.tensor([0., .01], dtype=dtype)
    q = null_direction(c, h, .01)
    zero = torch.zeros_like(h)
    step, read = lambda x: a@x, lambda x: c@x
    y, dy = state_tangent(step, read, zero, q, 32)
    truth = torch.tensor([.005*(1.2**t-1) for t in range(33)], dtype=dtype)
    assert torch.allclose(dy[:, 0], truth, atol=1e-12, rtol=1e-12)
    assert torch.allclose(y, torch.zeros_like(y))
    fd = finite_difference(lambda x: trace(step, read, x, 32), zero, q, dy)
    assert fd < 1e-8
    # Exact same-coda pair gives a lower bound on any deterministic one-step G.
    gap = float((read(step(h))-read(step(-h))).norm())
    assert abs(gap/2-.001) < 1e-12
    obs = torch.stack([(c@torch.linalg.matrix_power(a, t)).flatten() for t in range(3)])
    assert torch.linalg.matrix_rank(obs) == 2
    # A second witness has exact observed closure but a hidden unsafe fiber.
    first_fail = next(t for t in range(33) if .01*1.2**t > .1)
    assert first_fail == 13
    controllers = {}
    for mode in ('hidden_sensor', 'fixed_positive', 'fixed_negative'):
        passes = []
        for sign in (-1, 1):
            hidden = sign*.01
            values = [hidden]
            for _ in range(32):
                s = math.copysign(1, hidden) if mode == 'hidden_sensor' else (1 if mode == 'fixed_positive' else -1)
                hidden = 1.2*hidden-.002*s
                values.append(hidden)
            passes.append(max(map(abs, values)) <= .1)
        controllers[mode] = passes
    assert controllers == {'hidden_sensor': [True, True], 'fixed_positive': [False, True], 'fixed_negative': [True, False]}
    # Fit/score closure on disjoint synthetic samples; no population claim.
    fit = torch.randn(64, 2, generator=torch.Generator().manual_seed(1729), dtype=dtype)
    dev = torch.randn(64, 2, generator=torch.Generator().manual_seed(1730), dtype=dtype)
    fits = {}
    for name, sensor in [('coda', c), ('full', torch.eye(2, dtype=dtype))]:
        coeff = fit_closure(fit@sensor.T, fit@a.T@sensor.T)
        errors = closure_errors(dev@sensor.T, dev@a.T@sensor.T, coeff)
        fits[name] = {'mean': float(errors.mean()), 'sample_max': float(errors.max())}
    assert fits['full']['mean'] < 1e-6 and fits['coda']['mean'] > .01
    # Weight JVP tests shared-parameter recurrence; analytic derivative t*w^(t-1).
    w = torch.tensor([1.2], dtype=dtype)
    _, dw = weight_tangent(lambda w, x: w*x, lambda w, x: x, lambda w: torch.ones_like(w), w, torch.ones_like(w), 8)
    expected = torch.tensor([0.]+[t*1.2**(t-1) for t in range(1,9)], dtype=dtype)
    assert torch.allclose(dw[:, 0], expected)
    try:
        null_direction(c, c.flatten(), .01)
    except ValueError:
        pass
    else:
        raise AssertionError('zero null projection did not fail closed')
    return {'evidence_tier': 'synthetic_fixture_only', 'native_scored': 0,
            'depths': {str(t): float(dy[t, 0]) for t in (0, 4, 8, 16, 32)},
            'fd_relative_error': fd, 'same_fiber_minimax_closure_lower_bound': gap/2,
            'observability_rank': 2, 'exact_closure_hidden_first_failure': first_fail,
            'equal_actuation_dose': .002, 'controller_safe_by_initial_sign': controllers,
            'fit_dev_closure': fits, 'checks': 'PASS', 'torch_version': str(torch.__version__)}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    result = json.dumps(witness(), sort_keys=True, indent=2)+'\n'
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result, encoding='utf-8')
    print(result, end='')
