"""Unit tests for intrinsic_math.py, intrinsic_verifier.py, and all 14 public fixtures."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from fixtures import build_all_fixtures
from intrinsic_verifier import verify_intrinsic_certificate

HERE = Path(__file__).resolve().parent


class IntrinsicVerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = build_all_fixtures()

    def test_all_14_fixtures_match_expected_verdicts(self) -> None:
        self.assertEqual(len(self.fixtures), 14)
        for name, item in self.fixtures.items():
            with self.subTest(fixture=name):
                res = verify_intrinsic_certificate(item["certificate"])
                self.assertEqual(
                    res["verdict"],
                    item["expected_verdict"],
                    f"{name}: expected {item['expected_verdict']}, got {res['verdict']} ({res['reasons']})",
                )

    def test_intrinsic_generalized_spectrum_invariant_while_euclidean_drifts_under_shear(self) -> None:
        res = verify_intrinsic_certificate(self.fixtures["pos_linear_input_anchored_shear"]["certificate"])
        self.assertEqual(res["verdict"], "ACCEPT_INTRINSIC_EXACT")
        m = res["metrics"]
        # Exact rational trace & generalized eigenvalues match to machine precision!
        self.assertEqual(m["intrinsic_exact_trace_c1"], m["intrinsic_exact_trace_c2"])
        self.assertLess(m["intrinsic_full_eig_max_diff"], 1e-12)
        self.assertLess(m["intrinsic_dark_eig_max_diff"], 1e-12)
        # Ordinary Euclidean eigenvalues drift dramatically under GL_3 shear!
        self.assertGreater(m["euclidean_full_eig_max_diff"], 0.1)
        self.assertGreater(m["euclidean_dark_eig_max_diff"], 0.01)

    def test_nonlinear_enclosure_parameters_are_strictly_gauge_invariant(self) -> None:
        for name in ("pos_nonlinear_bounded_contractive", "pos_nonlinear_tanh_task_cov_metric"):
            with self.subTest(fixture=name):
                res = verify_intrinsic_certificate(self.fixtures[name]["certificate"])
                self.assertEqual(res["verdict"], "ACCEPT_INTRINSIC_NONLINEAR")
                nl = res["metrics"]["nonlinear_enclosure"]
                # L_M, H_M, and R_k computed in M-whitened coordinates are strictly GL_3-invariant!
                self.assertLess(nl["L_M_gauge_diff"], 1e-10)
                self.assertLess(nl["H_M_gauge_diff"], 1e-10)
                self.assertLess(nl["R_k_gauge_diff"], 1e-10)
                self.assertGreater(nl["certified_gain_lower"], nl["obs_threshold"])

    def test_mandatory_whir_interface_negative_vectors_all_covered(self) -> None:
        spec = json.loads((HERE / "whir_interface_spec.json").read_text(encoding="utf-8"))
        for fname in spec["mandatory_negative_test_vectors"]:
            stem = fname.removesuffix(".json")
            self.assertIn(stem, self.fixtures)
            res = verify_intrinsic_certificate(self.fixtures[stem]["certificate"])
            self.assertFalse(res["accepted"], f"mandatory negative/unknown vector {stem} must NEVER be accepted")

    def test_fail_closed_on_malformed_input(self) -> None:
        for bad in (None, [], {}, {"schema_version": "bad"}):
            res = verify_intrinsic_certificate(bad)
            self.assertEqual(res["verdict"], "REJECT_INCOMPLETE_EVIDENCE")
            self.assertFalse(res["accepted"])


if __name__ == "__main__":
    unittest.main()
