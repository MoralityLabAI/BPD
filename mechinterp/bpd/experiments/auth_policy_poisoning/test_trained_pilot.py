"""Standalone checks; no package imports or model download."""
import importlib.util
from pathlib import Path
import unittest

p = Path(__file__).with_name("trained_pilot.py")
spec = importlib.util.spec_from_file_location("auth_bpd_trained_pilot", p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TrainedPilotTests(unittest.TestCase):
    def test_fits_and_replay(self):
        a = m.run_root(m.ROOTS[0])
        self.assertEqual(a, m.run_root(m.ROOTS[0]))
        self.assertNotEqual(a["initial_weights"], a["clean_weights"])
        self.assertNotEqual(a["clean_weights"], a["contaminated_weights"])
        self.assertEqual(a["scores"]["analytic_rule"]["correct"], m.TEST_N)
        self.assertEqual(a["scores"]["frozen_gate"]["wrong_approval"], 0)
        self.assertEqual(a["scores"]["frozen_gate"]["wrong_refusal"], 0)
        self.assertEqual(len(a["decisions"]), 8)
        for v in a["scores"].values():
            self.assertEqual(v["correct"] + v["wrong_approval"] + v["wrong_refusal"], m.TEST_N)
        for i in range(m.SHAMS):
            self.assertEqual(sum(a["decisions"][f"sham_{i}"]), sum(a["decisions"]["frozen_gate"]))

    def test_preflight_excludes_confirmation(self):
        roots = [m.run_root(s) for s in m.ROOTS[:2]]
        spec = m.build_preflight(roots)
        self.assertFalse(spec["heldout_sealed"])
        self.assertEqual(len(spec["pilot"]), 2)
        self.assertEqual(m.build_report(roots)["fitted_models"], 4)
        self.assertEqual(m.build_report(roots)["confirmation_roots_generated"], 0)


if __name__ == "__main__":
    unittest.main()
