"""Independent ground truth and task/readout regression checks."""
import unittest

import numpy as np

from .sudoku import all_solutions4, make_sudoku_cases, valid4


class SudokuTests(unittest.TestCase):
    def test_exhaustive_4x4_domain(self):
        solutions = all_solutions4()
        self.assertEqual(len(solutions), 288)
        self.assertEqual(len(set(solutions)), 288)
        self.assertTrue(all(valid4(s, (0,) * 16) for s in solutions))

    def test_stationary_stall_and_solution_are_distinct(self):
        cases = make_sudoku_cases("dev", 8, 32)
        self.assertTrue(any(c.metadata["terminal_solved"] for c in cases))
        self.assertTrue(any(not c.metadata["terminal_solved"] for c in cases))
        for c in cases:
            np.testing.assert_array_equal(c.P @ c.target, c.target)
            self.assertEqual(bool(c.correct_mask @ c.target), c.metadata["terminal_solved"])
            self.assertTrue(c.metadata["matrix_materialization_includes_full_trajectory"])

    def test_content_disjoint_splits(self):
        seen = set()
        for split in ("train", "dev", "test"):
            cases = make_sudoku_cases(split, 12, 32)
            hashes = {c.metadata["puzzle_sha256"] for c in cases}
            self.assertEqual(len(hashes), 12)
            self.assertFalse(seen & hashes)
            seen.update(hashes)


if __name__ == "__main__":
    unittest.main()
