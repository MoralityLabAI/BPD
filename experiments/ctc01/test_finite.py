"""Behavioral numerical checks against independent analytic answers."""
from __future__ import annotations

import unittest

import numpy as np

from .finite import FiniteCase, deterministic_limit, make_case, make_suite, transition_matrix
from .learned import RidgePredictor, features
from .solvers import ARMS, score, solve


class FiniteChecks(unittest.TestCase):
    def test_two_cycle_has_distribution_fixed_point(self):
        successor = np.array([1, 0])
        p0 = np.array([1.0, 0.0])
        target, reads = deterministic_limit(successor, p0)
        np.testing.assert_allclose(target, [0.5, 0.5])
        case = FiniteCase("cycle", "cycle", "development", transition_matrix(successor),
                          p0, target, np.ones(2))
        forward = score(case, solve(case, "A_forward", 100))
        averaged = score(case, solve(case, "B_cesaro", 100))
        self.assertAlmostEqual(forward["tv_to_selected_limit"], 0.5)
        self.assertTrue(averaged["selected_limit_recovered"])
        self.assertEqual(reads, 2)

    def test_resolvent_matches_slow_absorption_formula(self):
        epsilon, z = 1e-10, 1e-3
        P = np.array([[1.0, epsilon], [0.0, 1 - epsilon]])
        case = FiniteCase("slow", "slow", "development", P, np.array([0.0, 1.0]),
                          np.array([1.0, 0.0]), np.array([1.0, 0.0]))
        result = solve(case, "D_resolvent", 256, z)
        expected = np.array([(1 - z) * epsilon, z]) / (z + (1 - z) * epsilon)
        np.testing.assert_allclose(result.state, expected, atol=2e-13, rtol=1e-12)
        row = score(case, result, z)
        self.assertTrue(row["low_residual_wrong"])
        self.assertGreater(row["tv_to_selected_limit"], 0.999)
        self.assertLess(row["restart_l1_residual"], 1e-12)

    def test_abel_tail_mass_is_preserved_as_deficit(self):
        case = make_case("periodic_boolean", "development", 0)
        z, budget = 0.02, 13
        result = solve(case, "C_abel_truncated", budget, z)
        tail = (1 - z) ** budget
        self.assertAlmostEqual(float(result.state.sum()), 1 - tail, places=13)
        self.assertAlmostEqual(result.details["omitted_tail_mass"], tail)
        self.assertFalse(score(case, result, z)["distribution_valid"])
        direct = solve(case, "D_resolvent", budget, z)
        self.assertLessEqual(float(np.linalg.norm(direct.state - result.state, 1)), tail + 1e-12)

    def test_restart_carries_omitted_tail_without_biasing_mass(self):
        case = make_case("periodic_boolean", "development", 0)
        z, budget = 0.02, 13
        restarted = solve(case, "C_abel_restart", budget, z)
        truncated = solve(case, "C0_abel_truncated", budget, z)
        terminal = solve(case, "A_forward", budget, z).state
        np.testing.assert_allclose(restarted.state, truncated.state + (1 - z) ** budget * terminal, atol=1e-13)
        self.assertTrue(score(case, restarted, z)["distribution_valid"])

    def test_wrong_attractor_is_exact_stationary(self):
        case = make_case("multiple_attractors", "development", 0)
        row = score(case, solve(case, "A_forward", 64))
        self.assertTrue(row["selected_limit_recovered"])
        self.assertTrue(row["low_residual_wrong"])
        self.assertFalse(row["selected_limit_task_correct"])

    def test_anderson_budget_includes_rejected_trials(self):
        for family in ("pointer_chain", "periodic_boolean", "near_degenerate"):
            case = make_case(family, "development", 3)
            result = solve(case, "E_anderson", 17)
            self.assertLessEqual(result.work.operator_evaluations, 17)
            self.assertTrue(np.isfinite(result.state).all())

    def test_dense_solver_has_nonzero_cubic_cost(self):
        case = make_case("pointer_chain", "development", 0)
        work = solve(case, "D_resolvent").work.record()
        self.assertEqual(work["operator_evaluations"], 0)
        self.assertEqual(work["linear_solve_dimensions"], [32])
        self.assertGreater(work["total_flops_estimate"], 32 ** 3 / 2)

    def test_fit_rejects_evaluation_and_declared_heldout_family(self):
        with self.assertRaises(ValueError):
            RidgePredictor.fit([make_case("pointer_chain", "evaluation", 0)])
        with self.assertRaises(ValueError):
            RidgePredictor.fit([make_case("algorithmic_program", "train", 0)])

    def test_features_do_not_read_target_or_readout(self):
        case = make_case("pointer_chain", "train", 1)
        a, _ = features(case)
        case.target = np.full(32, np.nan)
        case.correct_mask = np.full(32, np.nan)
        b, _ = features(case)
        np.testing.assert_array_equal(a, b)

    def test_root_splits_are_disjoint(self):
        suites = [make_suite(split, 2, include_sudoku=False) for split in ("train", "development", "evaluation")]
        ids = [c.case_id for suite in suites for c in suite]
        seeds = [c.metadata["seed"] for suite in suites for c in suite]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(seeds), len(set(seeds)))

    def test_case_identity_excludes_runtime_receipt_fields(self):
        case = make_case("pointer_chain", "development", 0)
        case.metadata["preprocessing_seconds"] = 0.1
        first = case.record()["case_sha256"]
        case.metadata["preprocessing_seconds"] = 9.9
        self.assertEqual(first, case.record()["case_sha256"])
        case.metadata["path_edges"] += 1
        self.assertNotEqual(first, case.record()["case_sha256"])

    def test_algorithmic_control_register_readout(self):
        for root in range(8):
            case = make_case("algorithmic_program", "evaluation", root)
            self.assertAlmostEqual(float(case.correct_mask @ case.target), 1)
            self.assertEqual(np.count_nonzero(case.target), 8)
            for arm in ("A_forward", "B_cesaro"):
                row = score(case, solve(case, arm, 256))
                self.assertTrue(row["task_correct"])


if __name__ == "__main__":
    unittest.main()
