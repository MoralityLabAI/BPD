"""NAN-THETA-03 CPU reference geometry and paired scoring (development only)."""
from __future__ import annotations
import math
import unittest
import numpy as np


def gradient_gram(gradients):
    """Loop/family Gram for one physical matrix; flatten in common coordinates."""
    a = np.asarray(gradients, dtype=np.float64)
    if a.ndim < 2 or not len(a) or not np.isfinite(a).all():
        raise ValueError('nonempty finite gradient array required')
    flat = a.reshape(len(a), -1)
    gram = flat @ flat.T
    norms = np.sqrt(np.diag(gram))
    denom = np.outer(norms, norms)
    cosine = np.divide(gram, denom, out=np.zeros_like(gram), where=denom > 0)
    return gram, cosine


def right_spectrum(gradients, weights=None):
    """Exact small-matrix reference: sum_e w_e ||g_e V||_F^2, V orthonormal.

    Singular values squared are marginal captured energies. For large matrices
    use a fixed train-only sketch and audit its projection residual separately.
    """
    a = np.asarray(gradients, dtype=np.float64)
    if a.ndim != 3 or not len(a) or min(a.shape[1:]) < 1 or not np.isfinite(a).all():
        raise ValueError('finite [family,out,in] gradients required')
    w = np.ones(len(a)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(a),) or not np.isfinite(w).all() or np.any(w < 0):
        raise ValueError('nonnegative finite family weights required')
    stack = (a * np.sqrt(w)[:, None, None]).reshape(-1, a.shape[-1])
    _, s, vt = np.linalg.svd(stack, full_matrices=False)
    return s**2, vt.T


def split_rank_budget(spectra, budget):
    """Maximize captured energy under equal per-rank costs and a fixed total rank.

    Use only for loops of the same physical matrix, with sorted nonnegative
    spectra. Cross-matrix parameter costs differ and need a separate optimizer.
    """
    if type(budget) is not int or budget < 0 or not spectra:
        raise ValueError('nonnegative integer budget and spectra required')
    candidates = []
    for t, values in enumerate(spectra):
        s = np.asarray(values, dtype=np.float64)
        if s.ndim != 1 or not np.isfinite(s).all() or np.any(s < 0) or np.any(s[1:] > s[:-1]):
            raise ValueError('spectra must be finite, nonnegative, descending')
        candidates.extend((float(v), t, i) for i, v in enumerate(s))
    if budget > len(candidates):
        raise ValueError('budget exceeds available directions')
    ranks = [0] * len(spectra)
    chosen = sorted(candidates, key=lambda x: (-x[0], x[1], x[2]))[:budget]
    for _, t, _ in chosen:
        ranks[t] += 1
    return ranks, math.fsum(v for v, _, _ in chosen)


def paired_score(reference, candidate):
    """Strict complete pairing; each record has id, family, world, correct."""
    def index(rows):
        result = {}
        for row in rows:
            key = row['id']
            if key in result or type(row['correct']) is not bool:
                raise ValueError('duplicate ID or nonboolean correctness')
            result[key] = row
        return result
    r, c = index(reference), index(candidate)
    if not r or r.keys() != c.keys():
        raise ValueError('incomplete pairing')
    recovery = regression = 0
    worlds = {}
    for key in sorted(r):
        a, b = r[key], c[key]
        if (a['family'], a['world']) != (b['family'], b['world']):
            raise ValueError('pair provenance mismatch')
        d = int(b['correct']) - int(a['correct'])
        recovery += d == 1
        regression += d == -1
        worlds.setdefault(a['world'], []).append(d)
    return {'n_cases':len(r), 'n_worlds':len(worlds), 'recoveries':recovery,
            'regressions':regression, 'item_delta':(recovery-regression)/len(r),
            'world_effects':{w:math.fsum(ds)/len(ds) for w,ds in worlds.items()}}


class Tests(unittest.TestCase):
    def test_gram(self):
        g, c = gradient_gram([[[1,0]], [[0,2]], [[-1,0]], [[0,0]]])
        np.testing.assert_allclose(g, [[1,0,-1,0],[0,4,0,0],[-1,0,1,0],[0,0,0,0]])
        self.assertEqual(c[0,2], -1)
        self.assertEqual(c[3,3], 0)
    def test_spectrum(self):
        s, v = right_spectrum([[[3,0]], [[0,2]]], [1,2])
        np.testing.assert_allclose(s, [9,8])
        np.testing.assert_allclose(v.T @ v, np.eye(2))
    def test_split(self):
        self.assertEqual(split_rank_budget([[10,9,1],[8,7,6]], 3), ([2,1],27))
        self.assertEqual(split_rank_budget([[1,1],[1,1]], 2), ([2,0],2))
        with self.assertRaises(ValueError): split_rank_budget([[1,2]], 1)
    def test_paired(self):
        a = [{'id':str(i),'family':'f','world':'w','correct':x} for i,x in enumerate([False,True,False])]
        b = [dict(x,correct=y) for x,y in zip(a,[True,False,True])]
        s = paired_score(a,b)
        self.assertEqual((s['recoveries'],s['regressions'],s['n_worlds']), (2,1,1))
        self.assertAlmostEqual(s['item_delta'], 1/3)
        with self.assertRaises(ValueError): paired_score(a,b[:-1])
        with self.assertRaises(ValueError): paired_score(a,b+[b[0]])
    def test_bad_data(self):
        with self.assertRaises(ValueError): gradient_gram([[float('nan')]])
        with self.assertRaises(ValueError): right_spectrum([[[1]]], [-1])
        with self.assertRaises(ValueError): split_rank_budget([[1]], 2)


if __name__ == '__main__':
    unittest.main()
