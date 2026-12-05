import unittest

from .witnesses import quantum_witnesses, rational_witnesses


class WitnessTests(unittest.TestCase):
    def test_exact_small_residual_wrong_answer(self):
        row = rational_witnesses()["slow_absorption"]
        self.assertGreater(row["selected_target_tv"], .999)
        self.assertLess(row["stationary_residual_l1"], 2e-9)
        self.assertEqual(row["restart_residual_exact"], "0")

    def test_quantum_density_and_own_equation(self):
        rows = quantum_witnesses()
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(x["valid_density_matrix"] for x in rows))
        self.assertLess(max(x["restart_residual_frobenius"] for x in rows), 1e-12)
        slow = [x for x in rows if x["channel"] == "amplitude_damping_1e-08"]
        self.assertTrue(all(x["target_trace_distance"] > .75 for x in slow))


if __name__ == "__main__":
    unittest.main()
