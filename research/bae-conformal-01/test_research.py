import json
import unittest

import numpy as np

from audit import HERE, compute, frontier
from compare import compare
from geometry import adjoint, bound_steps, describe, erank, noise_bounds, polar, predict
from observers import ARMS, Observer, fp
from qualify import fixture, supervised
from probe import examples, probe


def receipt(name):
    return json.loads((HERE / (name + ".json")).read_text())


class Theorem(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(227)
        self.m = np.array([[3., 1.], [1., 2.]])
        self.n = np.diag([4., 2., 5.])
        self.j = np.array([[1., 1.], [0., 1.], [-2., 1.]])

    def test_rectangular_polar_and_adjoint(self):
        j, m, n = self.j, self.m, self.n
        for a in [j, j @ np.diag([1, 0])]:
            p = polar(a, m, n)
            np.testing.assert_allclose(p.scale*p.partial @ p.stretch, a, atol=1e-12)
            np.testing.assert_allclose(p.partial.T @ n @ p.partial, m @ p.projector, atol=1e-12)
            np.testing.assert_allclose(p.projector @ p.projector, p.projector, atol=1e-12)
            np.testing.assert_allclose(m @ p.stretch, p.stretch.T @ m, atol=1e-12)
            x, y = self.rng.normal(size=2), self.rng.normal(size=3)
            self.assertAlmostEqual((a@x)@n@y, x@m@adjoint(a, m, n)@y)

    def test_rank_and_thresholds(self):
        i = np.eye(2)
        p = polar(np.diag([2, 0]), i, i)
        self.assertEqual((p.rank, p.lost, p.defect), (1, 1, 0))
        self.assertRaises(ValueError, bound_steps, [p])
        self.assertIsNone(polar(0*i, i, i).defect)
        a = np.diag([1., 1e-8])
        self.assertEqual(polar(a, i, i, rtol=1e-7).rank, 1)
        self.assertEqual(polar(a, i, i, rtol=1e-9).rank, 2)
        self.assertRaises(np.linalg.LinAlgError, polar, i, -i, i)
        self.assertRaises(ValueError, polar, i, [[1, 1], [0, 1]], i)
        self.assertRaises(ValueError, noise_bounds, 1, 0)

    def test_rotation_scale_and_composition(self):
        i = np.eye(2)
        rot = np.array([[0., -1.], [1., 0.]])
        a = np.diag([4., .25])
        b = rot @ a @ rot.T
        self.assertAlmostEqual(polar(7*rot, i, i).defect, 0)
        self.assertAlmostEqual(polar(b@a, i, i).defect, 0)
        self.assertAlmostEqual(polar(a@a, i, i).defect, 2*np.log(4))
        self.assertAlmostEqual(polar(a, i, i).scale, 1)
        # Rank-one images meeting successive kernels invalidate a product of positive minima.
        self.assertEqual(polar(np.diag([0, 1]) @ np.diag([1, 0]), i, i).rank, 0)
        for _ in range(24):
            c = self.rng.normal(size=(3, 3))
            t = self.rng.normal(size=(3, 3))
            h = np.eye(3) + t.T@t
            lo, hi = bound_steps([polar(self.j, self.m, self.n), polar(c, self.n, h)])
            p = polar(c@self.j, self.m, h)
            self.assertTrue(lo-1e-10 <= p.sigma[-1] <= p.sigma[0] <= hi+1e-10)

    def test_metric_error(self):
        lo, hi, d = noise_bounds(.1, .2)
        p = polar(self.j, self.m, self.n)
        for _ in range(32):
            def jitter(m, e):
                w = np.linalg.cholesky(m)
                u = np.linalg.qr(self.rng.normal(size=m.shape))[0]
                return w @ u @ np.diag(1+self.rng.uniform(-e, e, len(m))) @ u.T @ w.T
            q = polar(self.j, jitter(self.m, .1), jitter(self.n, .2))
            self.assertTrue(np.all((lo*p.sigma <= q.sigma) & (q.sigma <= hi*p.sigma)))
            self.assertLessEqual(abs(p.defect-q.defect), d)

    def test_gauge_transport(self):
        a = np.array([[2., 1.], [0., 1.]])
        b = np.diag([.5, 2, 1])
        ai, bi = np.linalg.inv(a), np.linalg.inv(b)
        m1, n1, j1 = ai.T@self.m@ai, bi.T@self.n@bi, b@self.j@ai
        p, q = polar(self.j, self.m, self.n), polar(j1, m1, n1)
        np.testing.assert_allclose(p.sigma, q.sigma)
        np.testing.assert_allclose(q.partial, b@p.partial@ai)
        np.testing.assert_allclose(adjoint(j1, m1, n1), a@adjoint(self.j, self.m, self.n)@bi)
        self.assertFalse(np.allclose(p.sigma, polar(j1, self.m, self.n).sigma))

    def test_two_step_probe(self):
        rows = examples()["measurements"]
        self.assertEqual(rows["collapse/physical"]["unknown"], 32)
        self.assertEqual(rows["scale/calibrated"]["inside"], 32)
        self.assertEqual(rows["stretch/calibrated"]["outside"], 32)
        x, m = np.ones(3), np.diag([2., 3., 4.])
        basis = np.array([[1., 1.], [1., 0.], [0., 2.]])
        result = probe(lambda t: t, x, basis, m, m, 1.)
        self.assertAlmostEqual(result["gain"], 1)
        self.assertEqual(result["rank"], 2)
        self.assertEqual(probe(lambda t: t, x, basis, m, m, 1., noise=.001)["band"],
                         "UNKNOWN")

    def test_sphere_reinjection(self):
        i = np.eye(3)
        y = np.array([1., 1., 0.])/np.sqrt(2.)
        tangents = i[:, 1:]
        diff = (i - np.outer(y, y)) @ tangents / np.sqrt(2.)
        p = polar(diff, np.eye(2), i)
        np.testing.assert_allclose(p.sigma, [1/np.sqrt(2), .5])
        self.assertGreater(p.defect, 0)


class Sources(unittest.TestCase):
    def test_means_and_shuffle(self):
        x, *_ = fixture("smooth")
        y, *_ = fixture("shuffled")
        z = x.copy()
        z[:, :, 3] += 100
        a, b, c = [describe(t, 256) for t in (x, y, z)]
        np.testing.assert_allclose(a["centered"], c["centered"], atol=1e-10)
        self.assertGreater(min(c["raw"]), 50)
        np.testing.assert_allclose(a["ranks"], b["ranks"])
        self.assertGreater(a["reuse"], b["reuse"])
        self.assertAlmostEqual(describe(x[:, ::-1], 256)["reuse"], a["reuse"])
        self.assertEqual(erank(np.zeros((3, 3))), 0)

    def test_entropy_mismatch(self):
        # A large rank-one visit drives joint unbalanced entropy arbitrarily low.
        x = np.random.default_rng(1).normal(size=(128, 2, 16))
        x[:, 0, :] = 1e5*x[:, 0, :1] * np.arange(16)
        a = describe(x, 256)
        self.assertGreater(a["legacy_ratio"], 2)
        self.assertLess(a["reuse"], .15)

    def test_rule(self):
        a = describe(fixture("shock")[0], 256)
        self.assertEqual(predict(a, 256, 0, 0)[0], "SAE")
        for p in [predict(a, 256, None, 0), predict(a, 256, 0, .1),
                  predict(a, 256, 0, 0, False), predict({}, 512, 0, 0)]:
            self.assertEqual(p, ["UNKNOWN"])

    def test_wire_and_decode(self):
        rng = np.random.default_rng(3)
        x = rng.normal(size=(280, 3, 100))
        test = rng.normal(size=(6, 3, 100))
        g = supervised(x, rng.normal(size=(100, 8)))
        for name in ARMS:
            for b in (256, 512):
                obs = Observer.fit(name, b, x, g)
                codes = obs.encode(test)
                self.assertEqual(set(map(len, codes)), {b})
                y = obs.decode(codes)
                self.assertEqual(y.shape, test.shape)
                self.assertTrue(np.isfinite(y).all())
                np.testing.assert_allclose(y[:1], obs.decode(codes[:1]), atol=1e-10)
                self.assertRaises(ValueError, obs.decode, [codes[0][1:]])
                if name == "SAE":
                    self.assertRaises(ValueError, obs.decode, [bytes(b)])
                if name == "Bi":
                    self.assertTrue(np.isfinite(obs.decode(codes, costate=True)).all())
                if name == "C":
                    np.testing.assert_allclose(np.linalg.norm(y-obs.mean, axis=2),
                                               fp(np.linalg.norm(test-obs.mean, axis=2)), rtol=1e-6)
        self.assertRaises(ValueError, fp, np.array([1e6]))

    def test_reversal_same_source(self):
        # At 256 B, 16 FP16+uint16 pairs per visit or 32 dense FP16s per visit.
        # Dense keeps first 32, sparse keeps 16 strongest including coordinate 32.
        x = np.tile(np.r_[np.arange(1, 33), 50.], (4, 1))
        sparse = x * (x >= 18)
        dense = x.copy()
        dense[:, -1] = 0
        self.assertEqual(np.count_nonzero(sparse), 64)
        self.assertEqual(np.count_nonzero(dense), 128)
        self.assertGreater(abs(sparse[0, 0]-x[0, 0]), abs(dense[0, 0]-x[0, 0]))
        self.assertLess(abs(sparse[0, -1]-x[0, -1]), abs(dense[0, -1]-x[0, -1]))

    def test_audit(self):
        a = compute(receipt("evidence"))
        self.assertEqual(json.loads(json.dumps(a)), receipt("audit"))
        self.assertEqual(a["geometry"]["basil"]["centered"], [None]*4)
        self.assertEqual(sum(v["dense_dominates_hybrid"] for v in a["qwen"].values()), 4)
        self.assertNotIn("bae_dense", a["qwen"]["stock_qwen08b/tight_256B"]["point_front"])
        self.assertEqual(frontier(dict(x=(1, 2), y=(1, 2), z=(2, 2))), ["x", "y"])
        self.assertEqual(a["inky"]["512"]["active_bits"]["pca_traj_attres"], 2288)
        self.assertEqual(receipt("preflight")["strict_exit"], 2)
        self.assertEqual(compare(receipt("synthetic"))["policy"]["wins"], 4)


if __name__ == "__main__":
    unittest.main()
