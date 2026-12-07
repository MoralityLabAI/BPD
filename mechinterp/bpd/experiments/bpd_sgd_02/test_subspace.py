import unittest

import numpy as np

from subspace import delivered_edit, enrich, fit_enrichment, leakage, signed_descent


class SubspaceTests(unittest.TestCase):
    def setUp(self):
        self.eye = np.eye(8)
        self.p = self.eye[:, :2]

    def test_undefined_zero_action_and_zero_projected_descent(self):
        self.assertIsNone(leakage(self.p, np.zeros((8, 1))))
        self.assertIsNone(signed_descent(self.p, np.zeros(8), 0.5))
        self.assertIsNone(signed_descent(self.p, self.eye[:, 3], 0.5))
        with self.assertRaises(ValueError):
            leakage(2 * self.p, self.p)

    def test_rank_deficiency_and_physical_orthogonality(self):
        action = self.p + self.eye[:, [4, 4]]
        result, singular = enrich(self.p, action)
        self.assertEqual(result.shape, (8, 3))
        self.assertEqual(np.count_nonzero(singular > 1e-8), 1)
        np.testing.assert_allclose(result.T @ result, np.eye(3), atol=1e-12)
        np.testing.assert_array_equal(result[:, :2], self.p)
        self.assertEqual(enrich(self.p, self.p)[0].shape, (8, 2))

    def test_fit_only_and_rectangular_audit_leakage(self):
        fit_actions = np.stack([self.p + self.eye[:, 2:4], self.p + 3 * self.eye[:, 2:4]])
        g = np.stack([self.eye[:, 3], self.eye[:, 4]])
        e, _, avg, mean_g = fit_enrichment(self.p, fit_actions, g)
        original = e.copy()
        audit_seed_action = self.eye[:, [2, 4]]
        self.assertAlmostEqual(leakage(self.p, audit_seed_action), 1.0)
        self.assertAlmostEqual(leakage(e, audit_seed_action), 2**-0.5)
        audit_full_action = np.column_stack((audit_seed_action, self.eye[:, [5, 6]]))
        self.assertAlmostEqual(leakage(e, audit_full_action), (3 / 4)**0.5)
        np.testing.assert_array_equal(e, original)
        np.testing.assert_allclose(avg, self.p + 2 * self.eye[:, 2:4])
        np.testing.assert_allclose(mean_g, g.mean(axis=0))

    def test_signed_physical_dose_in_both_signs(self):
        weight = np.ones(8, dtype=np.float32)
        grad = np.arange(8, dtype=np.float64) + 1
        dose = 0.005 * np.linalg.norm(weight)
        delta = signed_descent(self.p, grad, dose)
        self.assertAlmostEqual(grad @ delta, -dose * np.linalg.norm(self.p.T @ grad))
        for sign in (-1, 1):
            edited, actual, passed = delivered_edit(weight, sign * delta, dose)
            self.assertEqual(edited.dtype, np.float32)
            self.assertTrue(passed)
            self.assertAlmostEqual(actual, dose, places=6)
        self.assertFalse(delivered_edit(weight, delta / 2, dose)[2])
        self.assertTrue(delivered_edit(weight, np.zeros_like(weight), 0)[2])


if __name__ == "__main__":
    unittest.main()
