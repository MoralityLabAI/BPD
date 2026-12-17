import unittest

import numpy as np

if __package__:
    from .adamw import linearize, predict, propagate, stationary
else:
    from adamw import linearize, predict, propagate, stationary


class AdamWTests(unittest.TestCase):
    def test_changing_moment_jacobians_match_numerical_tangents(self):
        h = np.array([[1.5, 0.4], [0.4, 0.8]])
        step, lr, decay, eps = 5, 0.003, 0.2, 1e-5
        b1, b2 = 0.85, 0.94
        g, second = np.array([0.3, -0.5]), np.array([0.4, 0.7])
        m, v = np.array([0.2, 0.3]), np.array([0.5, 0.8])
        a, b = linearize(h, step, lr, (b1, b2), eps, decay, g, second, m, v)

        def update(x, noise):
            dw, dm, dv = x.reshape(3, 2)
            dg, dg2 = noise.reshape(2, 2)
            shift = h @ dw
            mt = b1 * (m + dm) + (1 - b1) * (g + shift + dg)
            vt = b2 * (v + dv) + (1 - b2) * (second + 2 * g * shift + shift**2 + dg2)
            theta = (1 - lr * decay) * dw - lr * mt / (1 - b1**step) / (np.sqrt(vt / (1 - b2**step)) + eps)
            return np.concatenate((theta, mt, vt))

        step_size = 1e-6
        for i, delta in enumerate(np.eye(10)):
            x, u = np.split(delta * step_size, [6])
            exact = (update(x, u) - update(-x, -u)) / (2 * step_size)
            np.testing.assert_allclose(np.column_stack((a, b))[:, i], exact, atol=1e-9)

    def test_lyapunov_non_normal_and_unstable(self):
        a = np.array([[0.8, 0.4], [0.0, 0.7]])
        noise = np.array([[1.0, -0.3], [-0.3, 0.5]])
        p = stationary(a, noise)
        np.testing.assert_allclose(p, propagate(p, a, np.eye(2), noise), atol=1e-12)
        self.assertGreater(np.linalg.eigvalsh(p)[0], 0)
        with self.assertRaises(ValueError):
            stationary(np.diag([0.8, 1.0]), noise)

    def test_fresh_scalar_prediction_has_psd_and_equal_clock(self):
        g = np.array([[0.5], [1.0], [-0.1], [0.7]])
        fast = predict(g, np.array([[1.0]]), 2, 0.01)
        slow = predict(g, np.array([[1.0]]), 4, 0.005)
        self.assertEqual(fast["clock"], slow["clock"])
        self.assertEqual(fast["initial_v"], [0.0])
        for forecast in (fast, slow):
            for row in forecast["rows"]:
                for k in ("frozen_covariance", "changing_covariance"):
                    self.assertGreaterEqual(row[k][0][0], 0.0)


if __name__ == "__main__":
    unittest.main()
