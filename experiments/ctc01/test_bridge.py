"""Bridge checks cover callback behavior and evidence-boundary failures."""
import copy
import unittest

import numpy as np

from .bridge import LoopAdapter, commit_predictions, demo, effect_row, validate_provenance


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = demo()

    def test_trace_task_verifier_and_callback_counts(self):
        clean, edited, wrong, cycle = self.result["traces"]
        self.assertTrue(clean["task_correct"])
        self.assertTrue(clean["converged"])
        self.assertEqual(clean["ledger"]["forward_calls"], 33)
        self.assertEqual(clean["ledger"]["readout_calls"], 1)
        self.assertGreater(clean["ledger"]["vjp_calls"], 0)
        self.assertEqual(clean["ledger"]["jvp_calls"], 13)
        self.assertTrue(edited["task_correct"])
        self.assertTrue(wrong["converged"])
        self.assertTrue(wrong["low_residual_wrong_answer"])
        self.assertFalse(cycle["converged"])
        self.assertFalse(cycle["task_correct"])
        self.assertEqual(cycle["ledger"]["forward_calls"], 9)

    def test_native_missing_provenance_fails(self):
        metadata = copy.deepcopy(self.result["traces"][0]["provenance"])
        metadata["evidence_class"] = "native_development_trace"
        with self.assertRaisesRegex(ValueError, "checkpoint_path"):
            validate_provenance(metadata)

    def test_prediction_mutation_is_rejected(self):
        clean, edited = self.result["traces"][:2]
        commitment = copy.deepcopy(self.result["prediction_commitment"])
        commitment["rows"][0]["predicted_effect"] = [0.1, -0.1]
        with self.assertRaisesRegex(ValueError, "commitment has changed"):
            effect_row(clean, edited, commitment)

    def test_effect_receipt_and_physical_patch(self):
        row = self.result["tournament_receipt_fixture"]["rows"][0]
        self.assertAlmostEqual(row["ctc_diagnostics"]["initial_patch_l2"], 0.1)
        self.assertEqual(row["predicted_effect"], [0.0, 0.0])
        self.assertLess(max(abs(v) for v in row["target_effect"]), 1e-12)
        self.assertEqual(self.result["tournament_receipt_fixture"]["evidence_class"], "source_fixture")

    def test_unverified_task_readout_fails(self):
        provenance = self.result["traces"][0]["provenance"]
        adapter = LoopAdapter(lambda h, x: h, lambda h, x: {"probabilities": [1.0, 0.0]}, provenance)
        with self.assertRaisesRegex(ValueError, "Boolean task_correct"):
            adapter.trace(np.zeros(1), np.zeros(1), root_id="test-root", case_id="test-case")

    def test_out_of_bounds_prediction_fails(self):
        with self.assertRaisesRegex(ValueError, "vectors in"):
            commit_predictions([{"root_id": "r", "case_id": "c", "predicted_effect": [2.0]}])


if __name__ == "__main__":
    unittest.main()
