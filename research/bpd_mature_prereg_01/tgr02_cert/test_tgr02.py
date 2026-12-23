"""Unit tests for BPD-TGR-02 independent checker, counterexamples, 280-circuit suite & Nanbeige replay."""
from __future__ import annotations

import sys
import unittest
from fractions import Fraction
from pathlib import Path

import mpmath

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cert_checker as cc  # noqa: E402
import counterexamples_and_bench as cb  # noqa: E402
import replay_nanbeige_receipts as rn  # noqa: E402


class TestTGR02(unittest.TestCase):
    def _base_valid_payload(self) -> dict:
        return {
            "mode": "finite_circuit",
            "num_visits": 2,
            "y_gold": 0,
            "W_head": [["1", "0"], ["-1", "0"], ["0", "1"]],
            "reference_trajectory": [["2", "0"], ["3/2", "0"], ["3/2", "0"]],
            "eps0": "1/10",
            "visit_lipschitz_bounds": ["1/2", "1/2"],
            "visit_eta_bounds": ["1/20", "1/20"],
            "lipschitz_is_certified": True,
            "eta_is_certified": True,
            "visit_domains": [
                {"kind": "l2_ball", "center": ["2", "0"], "radius": "1/2"},
                {"kind": "box", "lo": ["0", "-1"], "hi": ["3", "1"]},
            ],
        }

    def test_valid_certified_and_mpmath_iv_parity(self) -> None:
        p = self._base_valid_payload()
        res = cc.check_certificate(p)
        self.assertEqual(res.verdict, cc.Verdict.CERTIFIED)
        # Cross-check exact Fraction E_L and pairwise slack against 128-bit outward-rounded mpmath.iv
        mpmath.iv.prec = 128
        E_q = Fraction(res.p1_numerical_error["E_L_exact"])
        self.assertEqual(E_q, Fraction(1, 10) * Fraction(1, 4) + Fraction(1, 20) * Fraction(3, 2))
        E_iv = mpmath.iv.mpf(E_q.numerator) / mpmath.iv.mpf(E_q.denominator)
        # Competitor class 2: margin = 3/2, ||w0 - w2|| = sqrt(2)
        slack_iv = mpmath.iv.mpf(3) / 2 - mpmath.iv.sqrt(2) * E_iv
        self.assertGreater(float(slack_iv.a), 0.0)

    def test_tamper_and_prerequisite_rejections(self) -> None:
        # 1. Empirical-only Lipschitz must NEVER certify -> UNKNOWN
        p1 = self._base_valid_payload()
        p1["lipschitz_is_certified"] = False
        r1 = cc.check_certificate(p1)
        self.assertEqual(r1.verdict, cc.Verdict.UNKNOWN)
        self.assertIn("EMPIRICAL_OR_UNCERTIFIED_LIPSCHITZ", r1.reasons)

        # 2. IEEE float instead of exact int/str must be rejected -> UNKNOWN
        p2 = self._base_valid_payload()
        p2["eps0"] = 0.1  # float rejected!
        r2 = cc.check_certificate(p2)
        self.assertEqual(r2.verdict, cc.Verdict.UNKNOWN)

        # 3. Ball domain escape must NEVER certify -> UNKNOWN
        p3 = self._base_valid_payload()
        p3["visit_domains"][0] = {"kind": "l2_ball", "center": ["2", "0"], "radius": "1/20"}  # < eps0=1/10
        r3 = cc.check_certificate(p3)
        self.assertEqual(r3.verdict, cc.Verdict.UNKNOWN)

        # 4. Exact equality contact on class 1 (margin=3, ||w0-w1||=2 -> E_L=3/2) must NOT certify -> UNKNOWN
        p4 = self._base_valid_payload()
        p4["visit_domains"] = [{"kind": "global_unrestricted", "certified_global": True}] * 2
        p4["eps0"] = "6"  # E_2 = 6/4 = 3/2 (with eta=0)
        p4["visit_eta_bounds"] = ["0", "0"]
        r4 = cc.check_certificate(p4)
        self.assertEqual(r4.verdict, cc.Verdict.UNKNOWN)

        # 5. Wrong y_gold -> VIOLATED despite contractive / high-margin reference!
        p5 = self._base_valid_payload()
        p5["y_gold"] = 1
        r5 = cc.check_certificate(p5)
        self.assertEqual(r5.verdict, cc.Verdict.VIOLATED)

    def test_five_counterexamples(self) -> None:
        ces = cb.build_five_counterexamples()
        self.assertEqual(len(ces), 5)
        by_id = {c["id"]: c for c in ces}
        for cid in ("CE-1", "CE-2", "CE-3", "CE-4", "CE-5"):
            self.assertEqual(by_id[cid]["checker"]["verdict"], "VIOLATED")
        # CE-2 transitions CERTIFIED (L=2) -> VIOLATED (L=3) while ordinary norm+cos+contraction falsely accepts L=3!
        self.assertEqual(by_id["CE-2"]["checker_L2"]["verdict"], "CERTIFIED")
        self.assertTrue(by_id["CE-2"]["ordinary_baselines_accept"]["ordinary_norm_cos_contraction"])
        # CE-4 and CE-5 without witness emit UNKNOWN (never CERTIFIED!)
        self.assertEqual(by_id["CE-4"]["checker_without_witness"]["verdict"], "UNKNOWN")
        self.assertEqual(by_id["CE-5"]["checker_without_witness"]["verdict"], "UNKNOWN")
        # Naive Gronwall (without domain check) falsely certifies CE-5!
        self.assertTrue(by_id["CE-5"]["ordinary_baselines_accept"]["naive_gronwall_no_oracle_domain"])

    def test_fresh_280_circuit_zero_false_certification(self) -> None:
        bench = cb.run_fresh_280_circuit_benchmark(per_family=40, seed=20261223)
        s = bench["summary"]
        self.assertEqual(s["gamma_tau_checker"]["false_certification_count"], 0)
        self.assertEqual(s["gamma_tau_checker"]["false_certification_rate"], 0.0)
        self.assertEqual(s["gamma_tau_checker"]["true_certification_rate_tight_safe"], 1.0)
        self.assertEqual(s["gamma_tau_checker"]["unknown_abstention_rate_loose_safe"], 1.0)
        self.assertGreaterEqual(s["ordinary_baselines_false_certification_rate"]["ordinary_norm_cos_contraction"]["count"], 160)
        self.assertGreaterEqual(s["ordinary_baselines_false_certification_rate"]["naive_gronwall_no_oracle_domain"]["count"], 160)

    def test_nanbeige_receipt_replay_integrity_and_zero_false_cert(self) -> None:
        res = rn.replay_all(HERE.parent / "tgr01_depth_diag", HERE.parent / "results" / "phase1b_nanbeige_receipt.json")
        self.assertTrue(res["all_input_digests_matched"])
        self.assertFalse(res["proxy_vs_bf16_separation"]["equivalence_assumed"])
        for nl in ("1", "2", "3", "4"):
            self.assertEqual(res["npu_proxy_replay_by_depth"][nl]["checker_false_certifications"], 0)
        self.assertEqual(res["npu_proxy_replay_by_depth"]["3"]["checker_verdicts"], {"VIOLATED": 32})
        self.assertEqual(res["npu_proxy_replay_by_depth"]["4"]["checker_verdicts"], {"VIOLATED": 32})
        self.assertEqual(res["npu_proxy_replay_by_depth"]["2"]["checker_verdicts"], {"UNKNOWN": 19, "VIOLATED": 13})
        for arm, av in res["phase1b_bf16_replay_by_arm"].items():
            self.assertEqual(av["checker_L3_aggregate"]["verdict"], "VIOLATED", msg=arm)
            self.assertEqual(av["checker_L2_aggregate"]["verdict"], "UNKNOWN", msg=arm)


if __name__ == "__main__":
    unittest.main()
