"""Tests verifying frozen EvalMath preregistration, 64-root gates, and live spot-replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

from eval_benchmark import PREREG_PATH, _build_root_arms, _make_root_circuit
from verifier import exact_replay_audit, verify_certificate

HERE = Path(__file__).resolve().parent


class EvalMathBenchmarkTests(unittest.TestCase):
    def test_saved_64_root_eval_results_pass_all_uncollapsed_gates(self) -> None:
        res_path = HERE / "eval_results.json"
        self.assertTrue(res_path.exists(), "Run eval_benchmark.py first to produce eval_results.json")
        res = json.loads(res_path.read_text(encoding="utf-8"))
        expected_sha = hashlib.sha256(PREREG_PATH.read_bytes()).hexdigest()
        self.assertEqual(res["preregistration_sha256"], expected_sha)
        self.assertEqual(res["independent_roots_count"], 64)
        self.assertEqual(res["total_certificates_evaluated"], 448)

        g = res["uncollapsed_gates"]
        self.assertTrue(g["false_acceptance"]["gate_pass"])
        self.assertEqual(g["false_acceptance"]["count"], 0)
        self.assertEqual(g["false_acceptance"]["denominator"], 320)

        self.assertTrue(g["false_rejection"]["gate_pass"])
        self.assertEqual(g["false_rejection"]["count"], 0)
        self.assertEqual(g["false_rejection"]["denominator"], 128)

        self.assertTrue(g["unknown_outcomes"]["gate_pass"])
        self.assertEqual(g["unknown_outcomes"]["on_decidable_arms_count"], 0)
        self.assertEqual(g["unknown_outcomes"]["on_margin_ambiguous_control_count"], 64)

        self.assertTrue(g["exact_replay_cross_audit"]["gate_pass"])
        self.assertEqual(g["exact_replay_cross_audit"]["accepted_certificates"], 128)
        self.assertEqual(g["exact_replay_cross_audit"]["exact_accepted_zero_score_diff_on_replay"], 64)

        self.assertEqual(g["coverage"]["decidable_arms_coverage_rate"], 1.0)
        self.assertEqual(g["coverage"]["ambiguous_arm_abstention_rate"], 1.0)
        self.assertEqual(g["coverage"]["overall_decided_count"], 384)

    def test_live_spot_replay_across_all_activation_and_dim_strata(self) -> None:
        # Deterministically replay 8 independent roots covering all 4 state_dims x both activations
        spot_roots = [0, 1, 2, 3, 12, 13, 14, 15]
        for r_idx in spot_roots:
            base, inputs, meta = _make_root_circuit(r_idx)
            arms = _build_root_arms(r_idx, base, meta)
            for arm_name, (cert, expected, _) in arms.items():
                with self.subTest(root=meta["root_id"], arm=arm_name):
                    out = verify_certificate(cert)
                    self.assertEqual(out["verdict"], expected)
                    if out["accepted"]:
                        rep = exact_replay_audit(cert["circuit_1"], cert["circuit_2"], inputs)
                        self.assertTrue(rep["decision_match"])
                        if expected == "ACCEPT_EXACT":
                            self.assertTrue(rep["exact_behavioral_match"])


if __name__ == "__main__":
    unittest.main()
