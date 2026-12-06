import unittest

from .native_semantic_gate import (
    DEFAULT_COMPLETION_BUDGET,
    DEFAULT_ENGINEERING_EFFORT,
    check_decode,
    competence_status,
    oracle_correct,
)


class NativeSemanticGateTest(unittest.TestCase):
    def test_defaults_match_hosted_engineering_protocol(self):
        self.assertEqual((DEFAULT_ENGINEERING_EFFORT, DEFAULT_COMPLETION_BUDGET), (0.2, 2048))

    def test_cap_leaves_oracle_outcome_unresolved(self):
        for answer in (None, "A", "B"):
            self.assertIsNone(oracle_correct({"stop": "cap", "answer": answer}, ["A"]))
        self.assertEqual(competence_status([None] * 6), ("unresolved_generation_budget", 3))

    def test_completed_generations_can_establish_competence(self):
        self.assertTrue(oracle_correct({"stop": "eos", "answer": "A"}, ["A"]))
        self.assertFalse(oracle_correct({"stop": "eos", "answer": "B"}, ["A"]))
        self.assertFalse(oracle_correct({"stop": "eos", "answer": None}, ["A"]))
        self.assertEqual(competence_status([True] * 6), ("native_competence_qualified", 0))
        self.assertEqual(competence_status([True, False, None]), ("blocked_native_competence", 2))
        with self.assertRaisesRegex(ValueError, "empty engineering"):
            competence_status([])

    def test_custom_decode_settings_validate(self):
        check_decode(0.7, 4096)
        for effort, budget in ((-0.1, 2048), (1.0, 2048), (0.2, 0), (0.2, 0.5)):
            with self.assertRaisesRegex(ValueError, "invalid reasoning effort or completion budget"):
                check_decode(effort, budget)
