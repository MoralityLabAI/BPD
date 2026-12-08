"""Offline paired LAPE translator. Synthetic self-test; no model downloads."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError('expected finite matrix')
    n = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(n <= 1e-12):
        raise ValueError('zero vector')
    return x / n


def weights(groups):
    _, ix, counts = np.unique(groups, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[ix])


def ridge(x, y, groups, alpha=.01):
    w = weights(groups)
    a, b = w @ x, w @ y
    xx, yy = x - a, y - b
    c = np.linalg.solve(xx.T @ (w[:, None] * xx) + alpha * np.eye(x.shape[1]), xx.T @ (w[:, None] * yy))
    return c, b - a @ c


def analyze(small, target, keys, family, split, return_models=False):
    x, y = unit(small), unit(target)
    keys, family, split = map(np.asarray, (keys, family, split))
    n = len(x)
    if x.shape != y.shape or any(a.shape != (n,) or a.dtype.kind != 'U' for a in (keys, family, split)):
        raise ValueError('shape or string metadata mismatch')
    if len(set(keys)) != n or any(not s.strip() for s in [*keys, *family]) or set(split) != {'fit', 'dev'}:
        raise ValueError('duplicate key, empty metadata, or invalid split')
    f, d = split == 'fit', split == 'dev'
    if set(family[f]) & set(family[d]):
        raise ValueError('family leakage')
    c, b = ridge(x[f], y[f], family[f])
    rng = np.random.default_rng(305001)
    cs, bs = ridge(x[f], y[f][rng.permutation(f.sum())], family[f])
    mean = unit((weights(family[f]) @ y[f])[None])[0]
    pred = {'raw': x[d], 'mean': np.repeat(mean[None], d.sum(), axis=0), 'ridge': unit(x[d] @ c + b), 'shuffled': unit(x[d] @ cs + bs)}
    cos = {k: np.sum(v * y[d], axis=1) for k, v in pred.items()}
    rows = [dict(family=str(g), n_pairs=int(np.sum(family[d] == g)), **{k: float(v[family[d] == g].mean()) for k, v in cos.items()}) for g in np.unique(family[d])]
    summary = {k: float(np.mean([r[k] for r in rows])) for k in pred}
    report = dict(evidence='observational LAPE alignment', fit_pairs=int(f.sum()), dev_pairs=int(d.sum()), fit_families=len(set(family[f])), dev_families=len(rows), alpha=.01, scores=summary, families=rows, confirmation_authorized=False)
    if return_models:
        return c, b, report, dict(coef=c, bias=b, coef_shuffled=cs, bias_shuffled=bs, mean=mean)
    return c, b, report


def selftest():
    rng = np.random.default_rng(3)
    x = unit(rng.normal(size=(512, 8)))
    rot = np.linalg.qr(rng.normal(size=(8, 8)))[0]
    y = x @ rot
    keys = np.array([f'key{i}' for i in range(len(x))])
    family = np.array([f'family{i//64}' for i in range(len(x))])
    split = np.where(np.arange(len(x)) < 384, 'fit', 'dev')
    c, b, r = analyze(x, y, keys, family, split)
    assert r['scores']['ridge'] > .99 and r['scores']['ridge'] > r['scores']['shuffled']
    assert r == analyze(x, y, keys, family, split)[2]
    for k, fam, xx in [(np.repeat('dup', len(x)), family, x), (keys, np.repeat('overlap', len(x)), x), (keys, family, x * 0)]:
        try:
            analyze(xx, y, k, fam, split)
        except ValueError:
            pass
        else:
            raise AssertionError('bad input accepted')
    print('PASS: known rotation, family-balanced metrics, deterministic repeat, duplicate/family leakage and zero-vector rejection')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selftest', action='store_true')
    p.add_argument('--input', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.selftest:
        selftest()
        return
    if a.input is None or a.out is None:
        p.error('--input and --out required')
    with np.load(a.input, allow_pickle=False) as z:
        c, b, r, models = analyze(z['small'][:, :512], z['target'][:, :512], z['keys'], z['family'], z['split'], return_models=True)
    if c.shape != (512, 512) or r['fit_families'] < 8 or r['dev_families'] < 4 or r['fit_pairs'] < 256 or r['dev_pairs'] < 128:
        raise ValueError('registered cohort minimum unmet')
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez(a.out / 'bridge.npz', **models)
    r['input_sha256'] = hashlib.sha256(a.input.read_bytes()).hexdigest()
    r['bridge_sha256'] = hashlib.sha256((a.out / 'bridge.npz').read_bytes()).hexdigest()
    r['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    r['geometry_gate'] = r['scores']['ridge'] - max(r['scores']['raw'], r['scores']['mean'], r['scores']['shuffled']) >= .05
    r['gate_scope'] = 'numeric alignment only; independent architecture provenance review and Theta gates required'
    (a.out / 'report.json').write_text(json.dumps(r, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
