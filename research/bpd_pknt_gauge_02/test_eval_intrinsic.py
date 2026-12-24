"""Tests verifying GAUGE-02 64-fresh-root EvalMath study, uncollapsed gates, and live replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

from eval_intrinsic import PREREG_PATH, run_study

HERE = Path(__file__).resolve().parent


class EvalIntrinsicTests(unittest.TestCase):
    def test_saved_64_root_eval_results_pass_all_uncollapsed_gates(self) -> None:
        res_path = HERE / "eval_results.json"
        self.assertTrue(res_path.exists(), "Run eval_intrinsic.py first")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(res["preregistration_sha256"], hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest())
        self.assertEqual(res["independent_roots_count"], 64)
        self.assertEqual(res["total_certificates_evaluated"], 448)

        g = res["uncollapsed_gates"]
        self.assertTrue(g["false_acceptance"]["gate_pass"])
        self.assertEqual(g["false_acceptance"]["count"], 0)
        self.assertEqual(g["false_acceptance"]["denominator"], 384)

        self.assertTrue(g["false_rejection"]["gate_pass"])
        self.assertEqual(g["false_rejection"]["count"], 0)
        self.assertEqual(g["false_rejection"]["denominator"], 64)

        self.assertTrue(g["unknown_outcomes"]["gate_pass"])
        self.assertEqual(g["unknown_outcomes"]["on_decidable_arms_count"], 0)
        self.assertEqual(g["unknown_outcomes"]["on_uncertain_arms_count"], 128)

        self.assertTrue(g["exact_replay_enclosure_audit"]["gate_pass"])
        self.assertEqual(g["exact_replay_enclosure_audit"]["roots_contained_in_certified_enclosure"], 64)

        self.assertTrue(g["intrinsic_vs_euclidean_gauge_stability"]["gate_pass"])
        self.assertLess(g["intrinsic_vs_euclidean_gauge_stability"]["intrinsic_max_rel_err"], 1e-9)
        self.assertGreater(g["intrinsic_vs_euclidean_gauge_stability"]["euclidean_median_rel_err"], 0.5)

    def test_official_evalmath_preflight_report_present_and_ready(self) -> None:
        pf_path = HERE / "evalmath_preflight_output.json"
        self.assertTrue(pf_path.exists(), "Run EvalMath preflight.py first")
        pf = json.loads(pf_path.read_text(encoding="utf-8"))
        self.assertEqual(pf["schema"], "EvalMath/mechinterp-power-report/v2")
        self.assertEqual(pf["statistical_gate"], "READY_FOR_REVIEW")
        self.assertEqual(pf["verdict"], "READY_FOR_CONFIRMATION")
        self.assertEqual(pf["pilot_worlds"], 64)


if __name__ == "__main__":
    unittest.main()
