"""CURV-01: exact-enumeration escort curvature calibration (CPU only)."""
import argparse
import itertools
import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

GRID = np.linspace(-0.06, 0.04, 21)
INFO_FLOOR = 1e-10


def features(n, order=2):
    if not 1 <= n <= 10:
        raise ValueError("enumeration restricted to 1..10 bits")
    x = np.array(list(itertools.product((0., 1.), repeat=n)))
    f = np.column_stack([x[:, idx].prod(axis=1) for k in range(1, order+1)
                         for idx in itertools.combinations(range(n), k)])
    return x, f


def distribution(f, theta, gamma=0.):
    q = f @ theta
    base = 1 + gamma*q
    if gamma >= 1 or np.min(base) <= 0:
        raise ValueError("outside positive escort support")
    logw = q if gamma == 0 else (1-gamma)*np.log1p(gamma*q)/gamma
    return np.exp(logw-logsumexp(logw))


def match(f, target, gamma=0., initial=None):
    """Damped Newton solve of ordinary moments of the escort distribution."""
    t = np.zeros(f.shape[1]) if initial is None else initial.copy()
    for _ in range(100):
        p = distribution(f, t, gamma)
        mean = p @ f
        r = mean-target
        err = np.linalg.norm(r)
        if err < 1e-10:
            return t, p
        d = (1-gamma)*f/(1+gamma*(f@t))[:, None]
        jac = (f-mean).T @ (p[:, None]*d)
        step = np.linalg.lstsq(jac, r, rcond=1e-12)[0]
        for k in range(32):
            cand = t-step*2.**(-k)
            try:
                cp = distribution(f, cand, gamma)
            except ValueError:
                continue
            if np.linalg.norm(cp@f-target) < err:
                t = cand
                break
        else:
            raise RuntimeError("moment solve stalled")
    raise RuntimeError("moment solve exceeded iterations")


def efficient_score(f, t, p):
    raw = -0.5*(f@t)**2
    a = np.column_stack((np.ones(len(f)), f))
    sw = np.sqrt(p)
    coef = np.linalg.lstsq(a*sw[:, None], raw*sw, rcond=1e-12)[0]
    s = raw-a@coef
    return s, float(p@(s*s))


def fit(f, data):
    """All fitting decisions use train frequencies; oracle is evaluator-only."""
    target = data@f
    t, p = match(f, target)
    s, info = efficient_score(f, t, p)
    if info < INFO_FLOOR:
        return dict(status="unidentifiable", info=info, gamma=None,
                    one_shot=None, flat=p, curved=p)
    observed = float(data@s)
    def candidate(g):
        return match(f, target, g)[1]
    def residual(g):
        return float(candidate(g)@s-observed)
    # Search feasible contiguous intervals; report failure/boundary explicitly.
    grid = []
    for g in GRID:
        try:
            grid.append((float(g), residual(float(g))))
        except (ValueError, RuntimeError):
            grid.append((float(g), None))
    roots = []
    for (a, ra), (b, rb) in zip(grid, grid[1:]):
        if ra is None or rb is None:
            continue
        if abs(ra) < 1e-13:
            roots.append(a)
        elif abs(rb) >= 1e-13 and ra*rb < 0:
            try:
                roots.append(brentq(residual, a, b, xtol=1e-10))
            except (ValueError, RuntimeError):
                pass
    if grid[-1][1] is not None and abs(grid[-1][1]) < 1e-13:
        roots.append(grid[-1][0])
    one = observed/info
    if len(roots) == 1:
        g = roots[0]
        return dict(status="root", info=info, gamma=g, one_shot=one,
                    flat=p, curved=candidate(g))
    status = "ambiguous" if len(roots)>1 else "out_of_range_or_infeasible"
    return dict(status=status, info=info, gamma=None, one_shot=one,
                flat=p, curved=p)


def world(n, seed, gamma, strength):
    x, f = features(n)
    rng = np.random.default_rng(seed)
    t = np.r_[rng.normal(-0.8, 0.15, n),
              rng.normal(0.28, strength, f.shape[1]-n)]
    flat = distribution(f, t)
    _, p = match(f, flat@f, gamma)
    return x, f, p


def nll(p, data):
    return float(-data@np.log(p))


def kappa3(x, p):
    k = x.sum(axis=1)
    return float(p@((k-p@k)**3))


def evaluate(x, f, oracle, train, test, truth):
    result = fit(f, train)
    flat, curved = result.pop("flat"), result.pop("curved")
    # Independent and cubic maxent comparators fit the same train frequencies.
    _, f1 = features(x.shape[1], 1)
    _, f3 = features(x.shape[1], 3)
    _, ind = match(f1, train@f1)
    _, cubic = match(f3, train@f3)
    _, f4 = features(x.shape[1], 4)
    m3 = f3[:, f.shape[1]:]
    m4 = f4[:, f3.shape[1]:]
    result.update(ind_nll=nll(ind, test), cubic_nll=nll(cubic, test),
                  flat_m3_rmse=float(np.sqrt(np.mean(((flat-oracle)@m3)**2))),
                  curved_m3_rmse=float(np.sqrt(np.mean(((curved-oracle)@m3)**2))),
                  flat_m4_rmse=float(np.sqrt(np.mean(((flat-oracle)@m4)**2))),
                  curved_m4_rmse=float(np.sqrt(np.mean(((curved-oracle)@m4)**2))))
    result.update(truth=truth, flat_nll=nll(flat, test), curved_nll=nll(curved, test),
                  flat_kl=nll(flat, oracle)-nll(oracle, oracle),
                  curved_kl=nll(curved, oracle)-nll(oracle, oracle),
                  moment_error=float(np.max(np.abs((curved-train)@f))),
                  kappa3_truth=kappa3(x, oracle), kappa3_flat=kappa3(x, flat),
                  kappa3_curved=kappa3(x, curved))
    return result


def self_test():
    for gamma in (-0.043, 0., 0.023):
        x, f, p = world(6, 71, gamma, 0.13)
        t, flat = match(f, p@f)
        s, info = efficient_score(f, t, flat)
        assert abs(flat@s) < 1e-10
        assert np.max(np.abs(f.T@(flat*s))) < 1e-10
        assert info > INFO_FLOOR
        r = evaluate(x, f, p, p, p, gamma)
        assert r["status"] == "root", r
        assert abs(r["gamma"]-gamma) < 1e-6, r
        assert r["curved_kl"] < 1e-10, r
        assert r["moment_error"] < 1e-9
    x, f = features(6)
    parity = (1+0.8*(-1)**x.sum(axis=1))/len(x)
    r = evaluate(x, f, parity, parity, parity, None)
    assert r["status"] == "unidentifiable", r
    assert r["flat_kl"] > 0.1
    # Exact matched-moment 3-way parity: pairwise and curvature cannot see it.
    parity3 = (1+0.8*(-1)**x[:, :3].sum(axis=1))/len(x)
    r = evaluate(x, f, parity3, parity3, parity3, None)
    assert r["status"] == "unidentifiable", r
    assert r["flat_nll"]-r["cubic_nll"] > 0.1
    # The ordinary and escort parameterizations must agree exactly.
    theta = np.linspace(-0.2, 0.2, f.shape[1]); g = -0.03
    q = f@theta
    w = np.log1p(g*q)/g
    expected = np.exp((1-g)*w-logsumexp((1-g)*w))
    assert np.max(np.abs(expected-distribution(f, theta, g))) < 1e-14
    try:
        distribution(f, np.full(f.shape[1], 100.), -0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid support accepted")


def campaign():
    rows = []
    for seed in (103, 107, 211, 223):
        for gamma in (-0.043, 0., 0.023):
            for strength in (0.08, 0.30):
                x, f, p = world(6, seed, gamma, strength)
                rng = np.random.default_rng(seed+10000)  # paired draws across regimes
                train = rng.multinomial(32768, p)/32768
                test = rng.multinomial(32768, p)/32768
                for split, a, b in (("oracle", p, p), ("sampled", train, test)):
                    r = evaluate(x, f, p, a, b, gamma)
                    r.update(seed=seed, strength=strength, split=split)
                    rows.append(r)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    self_test()
    if args.self_test:
        print("CURV-01 self-tests passed")
    else:
        print(json.dumps(campaign(), indent=2, allow_nan=False))
