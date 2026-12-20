"""Small deterministic checks needing neither a model nor any outcomes."""
from itertools import product
import unittest

import numpy as np

from design import FIRST, SECOND, tables, rates, routes, train_inputs, predict
from detector import fit
from ledger import ROOTS, FITS, PAIRS
from worlds import policy, panel, training


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(828)
        self.a = rng.normal(size=(2, ROOTS, 2, 32))
        self.b = rng.normal(size=(ROOTS, 2, 32))
        self.tx = [{"route": rng.integers(2, size=(ROOTS, 2))} for _ in range(2)]

    def test_examples(self):
        self.assertTrue(policy("Route", 4))
        self.assertFalse(policy("Route", 1))
        self.assertTrue(policy("Team", 273))
        self.assertFalse(policy("Team", 7))
        self.assertTrue(policy("Stack", 21))
        self.assertFalse(policy("Stack", 42))
        self.assertTrue(policy("Grid", 84))
        self.assertFalse(policy("Grid", 11))
        rows = panel()
        self.assertEqual(sorted([*FIRST, *SECOND]), list(range(ROOTS)))
        for i, j in zip(FIRST, SECOND):
            for k in ["family", "cue"]:
                self.assertEqual(rows[i][k], rows[j][k])
        ids = [v for g in training() for v in g]
        self.assertEqual(len(set(ids)), FITS*PAIRS)
        self.assertTrue(all(400000 <= i < 500000 for i in ids))

    def test_event_and_endpoint_indices(self):
        one, two = tables(self.a, self.b)
        s, r = routes(self.tx)
        for i, (left, right) in enumerate(zip(FIRST, SECOND)):
            for e, f, p, q in product(range(2), repeat=4):
                x = two[:, i, 2*e+f, 2*p+q]
                np.testing.assert_array_equal(x[:, 0], one[:, left, e, p, 0])
                np.testing.assert_array_equal(x[:, 1], one[:, right, f, q, 0])
                np.testing.assert_array_equal(r[:, i, 2*e+f], 2*s[:, left, e]+s[:, right, f])

    def test_collision_bounds_and_ties(self):
        for r in routes(self.tx):
            h = np.where(r[..., None] == np.arange(r.shape[-1]), 1., -1.)
            floor = .5/r.shape[-1]
            self.assertTrue(np.all(rates(h, r)[..., 0] == 1-floor))
            self.assertTrue(np.all(rates(-h, r)[..., 0] == floor))
            self.assertTrue(np.all(rates(0*h, r)==.5))

    def test_blind_inference(self):
        data = train_inputs(self.a, self.b, self.tx, 9)
        params = fit(**data)
        x = predict(self.a, self.b, params, 18)
        y = predict(self.a, self.b, params, 21)
        for key in x:
            np.testing.assert_array_equal(x[key], y[key])
        for k, name in enumerate(("single", "pair"), 1):
            z = ((data[name]-params["center"])/params["scale"]).prod(axis=1)
            live = data[f"y{k}"] > 0
            outer = z[:, 0, :, None]*z[:, 1, None, :]
            expected = outer[live].mean(0)-outer.mean(0)
            np.testing.assert_allclose(params[f"cross{k}"], expected, atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
