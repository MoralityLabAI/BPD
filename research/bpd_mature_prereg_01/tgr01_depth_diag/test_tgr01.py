"""Unit tests for BPD-TGR-01 synthetic witnesses, exact gamma/tau certification, and parsers."""
from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_tgr01 as at  # noqa: E402
import gamma_tau_cert as gtc  # noqa: E402
import synthetic_witnesses as sw  # noqa: E402
import tasks  # noqa: E402


class TestTGR01(unittest.TestCase):
    def test_synthetic_witnesses_separate_all_mechanisms(self) -> None:
        w = sw.run_all_witnesses()
        tr = w["delta_witness"]["transient_nonnormal"]
        ch = w["delta_witness"]["logistic_chaos_r395"]
        dr = w["delta_witness"]["bounded_depth_shift_drift"]
        self.assertTrue(tr["classified_as_transient_expansion"])
        self.assertFalse(tr["classified_as_chaos"])
        self.assertTrue(ch["classified_as_chaos"])
        self.assertTrue(dr["classified_as_bounded_drift"])
        self.assertTrue(w["sqrt2_witness"]["classified_as_memory_limited"])
        self.assertTrue(w["c2_witness"]["classified_as_c2_shortcut"])
        self.assertTrue(w["mixed_nonexclusive_witness"]["all_three_simultaneously_detected"])

    def test_gamma_tau_four_toy_circuits(self) -> None:
        c = gtc.test_four_toy_circuits()
        self.assertTrue(c["circuit1_contractive_quantized"]["certified"])
        self.assertEqual(c["circuit1_contractive_quantized"]["empirical_flips"], 0)
        self.assertFalse(c["circuit2_gamma_boundary_contact"]["under_eta_1_10"]["certified"])
        self.assertFalse(c["circuit2_gamma_boundary_contact"]["exact_equality_contact_eps_1_20"]["certified"])
        self.assertTrue(c["circuit2_gamma_boundary_contact"]["actual_quantized_flip_observed"])
        self.assertTrue(c["circuit3_expansive_depth_shift_L2_vs_L3"]["L2"]["certified"])
        self.assertEqual(c["circuit3_expansive_depth_shift_L2_vs_L3"]["worst_case_adv_flip_L2"], 0)
        self.assertFalse(c["circuit3_expansive_depth_shift_L2_vs_L3"]["L3"]["certified"])
        self.assertEqual(c["circuit3_expansive_depth_shift_L2_vs_L3"]["worst_case_adv_flip_L3"], 1)
        self.assertTrue(c["circuit4_tau_depth_gamma_accumulation"]["by_L"]["10"]["certified"])
        self.assertFalse(c["circuit4_tau_depth_gamma_accumulation"]["by_L"]["11"]["certified"])

    def test_exact_contact_strict_inequality(self) -> None:
        W = [[Fraction(1, 1)], [Fraction(-1, 1)]]
        # margin = 2*(1/2) = 1, ||w0 - w1|| = 2 -> exact equality at E = 1/2 MUST fail strict '>'
        res = gtc.certify_label_preservation_iv(W, [Fraction(1, 2)], 0, [Fraction(1, 1)], [Fraction(0, 1)], Fraction(1, 2))
        self.assertFalse(res["certified"])
        res_ok = gtc.certify_label_preservation_iv(W, [Fraction(1, 2)], 0, [Fraction(1, 1)], [Fraction(0, 1)], Fraction(49, 100))
        self.assertTrue(res_ok["certified"])

    def test_complexity_parser_prompt_only(self) -> None:
        items = [it for it in tasks.generate_split_items("dev_pilot", allow_sealed=False) if it.seed == 42001]
        for it in items:
            vec, d = at.parse_complexity_features(it)
            self.assertGreaterEqual(len(vec), 1)
            self.assertEqual(len(vec), len(d))


if __name__ == "__main__":
    unittest.main()
