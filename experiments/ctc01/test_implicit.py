"""Independent numerical checks for the implicit CTC-01 kernels."""
import unittest

import numpy as np

from .implicit import (WorkLedger, matrix_free_norm_probe, solve_adjoint,
                       solve_fixed_point)
from .run_implicit import gradient_checks


class ImplicitKernelTests(unittest.TestCase):
    def test_implicit_gradients_against_numerical_objectives(self):
        result = gradient_checks()
        self.assertTrue(result["all_exact_derivative_checks_passed"])
        self.assertGreater(result["regularized_surrogate_relative_bias"], 1e-3)
        restarted = next(row for row in result["nonlinear"] if row["z"] > 0)
        self.assertGreater(restarted["parameter_dependent_initial_gradient_norm"], 0)
        self.assertGreater(restarted["missing_restart_factors_relative_error"], 0.01)

    def test_forward_failure_is_retained(self):
        _, info = solve_fixed_point(lambda h: 1 - h, np.array([0.0]), max_iterations=20)
        self.assertFalse(info["converged"])
        self.assertEqual(info["iterations"], 20)
        self.assertEqual(info["residual_linf"], 1.0)

    def test_restart_resolves_periodic_scalar_map(self):
        state, info = solve_fixed_point(lambda h: 1 - h, np.array([0.0]), z=0.2)
        self.assertTrue(info["converged"])
        self.assertAlmostEqual(state[0], 0.8 / 1.8, places=9)

    def test_matrix_free_non_normal_solve_and_budget(self):
        matrix = np.array([[0.7, 1.3], [0.0, 0.7]])
        g = np.array([0.4, 0.8])
        ledger = WorkLedger()
        v, info = solve_adjoint(lambda v: matrix.T @ v, g, ledger=ledger)
        np.testing.assert_allclose((np.eye(2) - matrix.T) @ v, g, rtol=1e-9, atol=1e-12)
        self.assertTrue(info["converged"])
        self.assertGreater(ledger.gmres_iterations, 0)
        self.assertEqual(ledger.linear_systems, 1)

    def test_norm_probe_tracks_singular_amplification(self):
        matrix = np.array([[0.1, 2.0], [0.0, 0.1]])
        result = matrix_free_norm_probe(lambda v: matrix @ v, lambda v: matrix.T @ v, 2)
        self.assertAlmostEqual(result["singular_value_estimate"], np.linalg.norm(matrix, 2), places=9)
        self.assertFalse(result["is_global_bound"])
        self.assertEqual(result["jvp_evaluations"], result["vjp_evaluations"] + 1)


if __name__ == "__main__":
    unittest.main()
