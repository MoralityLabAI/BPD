"""Independent analytic checks for the post-primary structural limit solver."""
import unittest

import numpy as np

from .stationary import stationary_limit


class StationaryChecks(unittest.TestCase):
    def test_cycle_stationary_law(self):
        P = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        result = stationary_limit(P, np.array([1., 0., 0.]))
        np.testing.assert_allclose(result.state, np.ones(3) / 3, atol=1e-14)

    def test_absorption_mixture_preserves_start(self):
        P = np.array([[0., 1., 0., 0.], [0., 0., 0., 0.],
                      [.3, 0., 1., 0.], [.7, 0., 0., 1.]])
        result = stationary_limit(P, np.array([0., .5, .5, 0.]))
        np.testing.assert_allclose(result.state, [0, 0, .65, .35], atol=1e-14)
        absorption = [r for r in result.details["dense_solves"] if r["kind"] == "transient_absorption"]
        self.assertEqual(absorption, [{"kind": "transient_absorption", "dimension": 2, "right_hand_sides": 2}])

    def test_slow_absorption_uses_offdiagonal_escape(self):
        for epsilon in (1e-4, 1e-10, 1e-16):
            P = np.array([[1., epsilon], [0., 1 - epsilon]])
            result = stationary_limit(P, np.array([0., 1.]))
            np.testing.assert_allclose(result.state, [1, 0], atol=1e-14)
            self.assertLess(result.details["original_P_l1_residual"], 1e-14)

    def test_periodic_and_absorbing_classes_mix(self):
        P = np.zeros((5, 5))
        P[1, 0], P[4, 0] = .25, .75
        P[2, 1], P[3, 2], P[1, 3], P[4, 4] = 1, 1, 1, 1
        result = stationary_limit(P, np.array([1., 0., 0., 0., 0.]))
        np.testing.assert_allclose(result.state, [0, 1 / 12, 1 / 12, 1 / 12, .75], atol=1e-14)

    def test_imbalanced_slow_irreducible_chain(self):
        epsilon = 1e-12
        P = np.array([[1 - epsilon, 2 * epsilon], [epsilon, 1 - 2 * epsilon]])
        result = stationary_limit(P, np.array([0., 1.]))
        np.testing.assert_allclose(result.state, [2 / 3, 1 / 3], atol=1e-14)

    def test_identity_retains_initial_distribution(self):
        p0 = np.array([.1, .2, .3, .4])
        result = stationary_limit(np.eye(4), p0)
        np.testing.assert_array_equal(result.state, p0)
        self.assertEqual(result.details["component_count"], 4)
        self.assertEqual(result.work.linear_solve_dimensions, [])

    def test_rejects_nonstochastic_input(self):
        with self.assertRaises(ValueError):
            stationary_limit(np.array([[1., .5], [0., .75]]), np.array([0., 1.]))


if __name__ == "__main__":
    unittest.main()
