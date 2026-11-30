"""Standalone unittest runner avoids importing torch-heavy mechinterp package."""
import importlib.util
from pathlib import Path
import sys
import unittest

path = Path(__file__).with_name("paired_analysis.py")
spec = importlib.util.spec_from_file_location("auth_bpd_analysis", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def rows():
    return [
        {"root": root, "arm": arm, "case_id": c, "correct": correct}
        for root in range(4)
        for c in ("risk-reduce", "withdraw")
        for arm, correct in (("frozen_policy", True), ("learned_policy", c == "withdraw"),
                             ("matched_sham", c == "withdraw"), ("analytic_rule", True))
    ]


class PairedAnalysisTest(unittest.TestCase):
    def test_rootwise_effect_and_sham(self):
        report = module.analyze(rows())
        self.assertEqual(report["matched_sham"]["mean_delta"], 0.5)
        self.assertEqual(report["matched_sham"]["positive_roots"], 4)
        self.assertEqual(report["analytic_control"]["mean_delta"], 0)
        self.assertEqual(report["analytic_control"]["tied_roots"], 4)

    def test_rejects_missing_arms_or_bad_pairing(self):
        with self.assertRaisesRegex(ValueError, "missing matched arm"):
            module.analyze([r for r in rows() if r["arm"] != "matched_sham"])
        bad = rows()
        bad[0]["case_id"] = "foreign-case"
        with self.assertRaisesRegex(ValueError, "unmatched"):
            module.analyze(bad)
        with self.assertRaisesRegex(ValueError, "duplicated"):
            module.analyze(rows() + [rows()[0]])


if __name__ == "__main__":
    unittest.main()
