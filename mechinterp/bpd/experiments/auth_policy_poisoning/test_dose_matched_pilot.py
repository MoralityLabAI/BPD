import unittest
import dose_matched_pilot as m


class MatchedPilotTests(unittest.TestCase):
    def test_replay_and_calibrated_dose(self):
        a = m.run_root(m.ROOTS[0])
        self.assertEqual(a, m.run_root(m.ROOTS[0]))
        self.assertEqual(len(a["dose_receipts"]), 11)
        self.assertEqual(len(a["sham_contrasts_correct"]), 4)
        self.assertEqual(a["scores"]["exact_rule_unbounded"]["correct"], m.TEST_N)
        for arm, v in a["dose_receipts"].items():
            self.assertAlmostEqual(v["calibration_rms"], m.DOSE, places=10, msg=arm)
            self.assertGreater(v["coefficient_l2"], 0)
        for v in a["scores"].values():
            self.assertEqual(v["correct"]+v["wrong_approval"]+v["wrong_refusal"], m.TEST_N)

    def test_preflight_does_not_open_confirmation(self):
        roots = [m.run_root(s) for s in m.ROOTS[:2]]
        report = m.build_report(roots)
        self.assertEqual(report["fitted_models"], 4)
        self.assertEqual(report["confirmation_roots_generated"], 0)
        self.assertEqual(report["native_bpd_interventions"], 0)
        self.assertFalse(m.build_preflight(roots)["heldout_sealed"])
        self.assertLess(report["max_calibration_dose_error"], 1e-10)


if __name__ == "__main__":
    unittest.main()
