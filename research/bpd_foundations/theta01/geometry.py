"""Offline tangent-space diagnostic; no pretrained model or protected data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def basis(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) == 0 or not np.isfinite(matrix).all():
        raise ValueError("invalid matrix")
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    rank = int(np.sum(s > max(matrix.shape) * np.finfo(float).eps * s[0]))
    return u[:, :rank], s[:rank]


def capture(q, g):
    return np.sum((g @ q) ** 2, axis=1) / np.sum(g ** 2, axis=1)


def analyze(j, fit, dev, fit_roots, dev_roots):
    j, fit, dev = [np.asarray(x, dtype=np.float64) for x in (j, fit, dev)]
    fit_roots, dev_roots = map(np.asarray, (fit_roots, dev_roots))
    if j.ndim != 2 or any(x.ndim != 2 or x.shape[1] != j.shape[0] for x in (fit, dev)):
        raise ValueError("gradient/Jacobian dimension mismatch")
    if any(not np.isfinite(x).all() for x in (j, fit, dev)):
        raise ValueError("nonfinite input")
    if any(len(x) == 0 or np.any(np.linalg.norm(x, axis=1) == 0) for x in (fit, dev)):
        raise ValueError("empty or zero gradient; preserve separately")
    if any(r.ndim != 1 or len(r) != len(x) for r, x in ((fit_roots, fit), (dev_roots, dev))):
        raise ValueError("root IDs missing")
    if set(fit_roots.tolist()) & set(dev_roots.tolist()):
        raise ValueError("fit/development roots overlap")
    q, s = basis(j)
    rank, d = q.shape[1], q.shape[0]
    if not 0 < rank < d:
        raise ValueError("degenerate/full tangent rank; no discriminating contrast")
    # Equal root weighting, normalized gradient direction PCA (uncentered).
    fit_unit = fit / np.linalg.norm(fit, axis=1, keepdims=True)
    fit_unit = np.vstack([fit_unit[fit_roots == r] / np.sqrt(np.sum(fit_roots == r)) for r in np.unique(fit_roots)])
    pca, _ = basis(fit_unit.T)
    if pca.shape[1] < rank:
        raise ValueError("insufficient fit-gradient rank for matched PCA")
    p = capture(q, dev)
    pc = capture(pca[:, :rank], dev)
    random = np.stack([capture(basis(np.random.default_rng(seed).normal(size=(d, rank)))[0], dev) for seed in (801, 802, 803, 804)])
    update = (dev @ j) @ j.T
    denom = np.linalg.norm(update, axis=1) * np.linalg.norm(dev, axis=1)
    cosine = np.divide(np.sum(dev * update, axis=1), denom, out=np.zeros_like(denom), where=denom > 0)
    rows = []
    for root in np.unique(dev_roots):
        m = dev_roots == root
        rows.append(dict(root=str(root), n_cases=int(m.sum()), theta=float(p[m].mean()), pca=float(pc[m].mean()), random=[float(x) for x in random[:, m].mean(axis=1)], kernel_cosine=float(cosine[m].mean())))
    effects = [r['theta'] - np.mean(r['random']) for r in rows]
    return dict(evidence='observational gradient geometry only', rank=rank, dimension=d, singular_values=s.tolist(), random_expected=rank/d, n_fit_roots=len(np.unique(fit_roots)), n_dev_roots=len(rows), n_cases=len(dev), root_rows=rows, theta_minus_random=float(np.mean(effects)), theta_minus_pca=float(np.mean([r['theta'] - r['pca'] for r in rows])), root_effects=[float(x) for x in effects], confirmation_authorized=False)


def selftest():
    j = np.eye(4)[:, :2]
    fit = np.eye(4)
    dev = np.array([[1., 0, 0, 0], [0, 0, 1., 0], [0, 1., 0, 0]])
    args = (j, fit, dev, np.arange(4), np.array([10, 10, 11]))
    report = analyze(*args)
    assert report['rank'] == 2 and report['random_expected'] == .5
    assert [r['theta'] for r in report['root_rows']] == [.5, 1.]
    assert report == analyze(*args)
    for bad in ((j, fit, dev, np.arange(4), np.array([0, 10, 11])), (np.eye(4), *args[1:]), (j, fit, dev * 0, *args[3:])):
        try:
            analyze(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError('invalid input accepted')
    print('PASS: capture, root aggregation, deterministic replay, overlap, full rank, zero gradient')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--out', type=Path)
    a = parser.parse_args()
    if a.selftest:
        selftest()
        return
    if a.input is None or a.out is None:
        parser.error('--input and --out required')
    with np.load(a.input, allow_pickle=False) as z:
        report = analyze(z['jacobian'], z['fit_gradients'], z['dev_gradients'], z['fit_roots'], z['dev_roots'])
    report['input_sha256'] = hashlib.sha256(a.input.read_bytes()).hexdigest()
    with a.out.open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write('\n')


if __name__ == '__main__':
    main()
