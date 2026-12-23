"""Independent unit & soundness tests for BPD-TGR-03.

Covers:
  1. AST-verified strict separation (independent_checker_v3.py imports pure stdlib ONLY).
  2. Exact ceil_sqrt_frac soundness vs 128-bit mpmath.iv across 500 rationals.
  3. Exact LDL^T PSD spectral-norm verification vs true singular values.
  4. 128-bit mpmath.iv parity across M0..M3 on S1..S4 and U3 boundary contact.
  5. 10 adversarial/tampered generator attacks (all rejected as UNKNOWN).
  6. 2,000-trial empirical MVT soundness stress check on M3-certified nonlinear circuits.
  7. Full benchmark receipt invariants (TGR-02 40/40 recovery, 0/160 FCR, M3>M2>M0>M1, S5 honest UNKNOWN).
"""
from __future__ import annotations

import ast
import copy
import json
import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import benchmark_tgr03 as bm  # noqa: E402
import bound_generators as bg  # noqa: E402
import independent_checker_v3 as ic  # noqa: E402


class TestBPDTGR03(unittest.TestCase):
    def test_strict_module_separation_ast(self) -> None:
        src = (HERE / "independent_checker_v3.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        allowed = {"__future__", "dataclasses", "enum", "fractions", "math", "time", "typing"}
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
        self.assertTrue(found.issubset(allowed), f"Disallowed imports in independent_checker_v3.py: {found - allowed}")
        self.assertNotIn("bound_generators", found)
        self.assertNotIn("benchmark_tgr03", found)
        self.assertNotIn("numpy", found)
        self.assertNotIn("torch", found)

    def test_ceil_sqrt_frac_soundness_500_rationals(self) -> None:
        rng = random.Random(314159)
        mp.mp.dps = 40
        mp.iv.dps = 40
        samples = [Fraction(0, 1), Fraction(1, 1), Fraction(4, 9), Fraction(25, 16), Fraction(1, 10**12), Fraction(10**12, 7)]
        for _ in range(494):
            num = rng.randint(1, 10**9)
            den = rng.randint(1, 10**9)
            samples.append(Fraction(num, den))
        for q in samples:
            u = ic.ceil_sqrt_frac(q)
            self.assertGreaterEqual(u * u, q)
            q_iv = mp.iv.mpf(q.numerator) / mp.iv.mpf(q.denominator)
            sq_iv = mp.iv.sqrt(q_iv)
            u_iv = mp.iv.mpf(u.numerator) / mp.iv.mpf(u.denominator)
            # u_iv.b >= sq_iv.a and u >= sqrt(q) up to 128-bit outward interval width
            self.assertGreaterEqual(u_iv.b, sq_iv.a)
            self.assertLessEqual(u_iv.a - sq_iv.b, mp.mpf(1) / mp.mpf(ic.SQRT_SCALE_DEN) + mp.mpf("1e-30"))

    def test_exact_ldlt_psd_spectral_norm(self) -> None:
        # Scaled orthogonal rotation: ||(7/8) * (1/5)[[3,-4],[4,3]]||_2 == 7/8 exactly
        c, s = Fraction(21, 40), Fraction(28, 40)
        R = [[c, -s], [s, c]]
        self.assertTrue(ic._verify_spectral_upper_claim(R, Fraction(7, 8)))
        self.assertFalse(ic._verify_spectral_upper_claim(R, Fraction(7, 8) - Fraction(1, 10000)))
        # Non-normal shear [[1/2, 2], [0, 1/2]]: exact ||S||_2 = (2 + sqrt(5)) / 2 = 2.1180339887...
        S = [[Fraction(1, 2), Fraction(2, 1)], [Fraction(0, 1), Fraction(1, 2)]]
        self.assertTrue(ic._verify_spectral_upper_claim(S, Fraction(212, 100)))
        self.assertFalse(ic._verify_spectral_upper_claim(S, Fraction(211, 100)))
        self.assertFalse(ic._verify_spectral_upper_claim(S, Fraction(2, 1)))
        self.assertFalse(ic._verify_spectral_upper_claim(S, Fraction(1, 2)))

    def test_128bit_mpmath_iv_parity_all_methods(self) -> None:
        mp.mp.dps = 40
        mp.iv.dps = 40
        rng = random.Random(77)
        # Verify S1 (M2/M3), S2 (M1/M2/M3), S3 (M0/M2/M3), S4 (M3), and U3 (exact zero-slack contact -> UNKNOWN!)
        # 1. Exact S3 damped rotation: true ||Phi_{L,0}^T dw||_2 = (7/8)^4 * sqrt(2)
        spec_s3, _ = bm._make_circuit("S3_damped_rotation_wrapping", d=4, L=4, seed_idx=0, rng=rng)
        for m, expected in (
            ("scalar_gronwall", ic.Verdict.CERTIFIED),
            ("interval_box", ic.Verdict.UNKNOWN),
            ("compositional_directional", ic.Verdict.CERTIFIED),
            ("local_jacobian_compositional", ic.Verdict.CERTIFIED),
        ):
            p, _, _, _ = bg.build_certificate_payload(spec_s3, m)
            r = ic.verify_certificate(p)
            self.assertEqual(r.verdict, expected, f"S3 d=4 L=4 {m}: {r}")
            if m in ("compositional_directional", "local_jacobian_compositional"):
                # Cross-check exact rational bound req_02 against 128-bit mpmath.iv closed form!
                rho = mp.iv.mpf(7) / 8
                sq2 = mp.iv.sqrt(mp.iv.mpf(2))
                eps0 = mp.iv.mpf(3) / 8
                eta = mp.iv.mpf(1) / 64
                req_iv = (rho**4) * sq2 * eps0 + sum((rho**k) * sq2 * eta for k in range(4))
                req_frac = Fraction(p["certificate_proof"]["pairwise_margin_bounds"]["2"])
                req_mp = mp.mpf(req_frac.numerator) / mp.mpf(req_frac.denominator)
                self.assertGreaterEqual(req_mp, req_iv.a)
                self.assertLessEqual(req_mp - req_iv.b, mp.mpf("1e-7"))

        # 2. Exact U3 zero-slack boundary contact (seed_idx=0): margin == req_02 EXACTLY -> MUST be UNKNOWN!
        spec_u3, _ = bm._make_circuit("U3_boundary_contact", d=4, L=4, seed_idx=0, rng=rng)
        for m in bg.METHODS:
            p, _, _, _ = bg.build_certificate_payload(spec_u3, m)
            r = ic.verify_certificate(p)
            self.assertEqual(r.verdict, ic.Verdict.UNKNOWN, f"U3 exact contact must abstain on {m}: {r}")
            self.assertEqual(r.min_slack_float, 0.0 if m != "interval_box" else r.min_slack_float)

    def test_tampered_and_malicious_generator_rejections(self) -> None:
        rng = random.Random(123)
        spec_s4, _ = bm._make_circuit("S4_nonlinear_local_lock", d=4, L=4, seed_idx=0, rng=rng)
        spec_lin, _ = bm._make_circuit("S3_damped_rotation_wrapping", d=2, L=2, seed_idx=0, rng=rng)

        # Attack 1: IEEE float in eps0
        p1, _, _, _ = bg.build_certificate_payload(spec_lin, "scalar_gronwall")
        p1["circuit_spec"] = copy.deepcopy(p1["circuit_spec"])
        p1["circuit_spec"]["eps0"] = 0.375
        r1 = ic.verify_certificate(p1)
        self.assertEqual(r1.verdict, ic.Verdict.UNKNOWN)
        self.assertTrue(any("PARSE_OR_SPEC_ERROR" in s for s in r1.reasons))

        # Attack 2: bounds_are_certified = False
        p2, _, _, _ = bg.build_certificate_payload(spec_lin, "local_jacobian_compositional")
        p2["circuit_spec"] = copy.deepcopy(p2["circuit_spec"])
        p2["circuit_spec"]["bounds_are_certified"] = False
        r2 = ic.verify_certificate(p2)
        self.assertEqual(r2.verdict, ic.Verdict.UNKNOWN)
        self.assertIn("UNCERTIFIED_OR_EMPIRICAL_BOUNDS", r2.reasons)

        # Attack 3: Lying claimed_xL in certificate_proof
        p3, _, _, _ = bg.build_certificate_payload(spec_lin, "compositional_directional")
        p3["certificate_proof"]["claimed_xL"] = ["99", "0"]
        r3 = ic.verify_certificate(p3)
        self.assertEqual(r3.verdict, ic.Verdict.UNKNOWN)
        self.assertIn("TAMPERED_CLAIMED_XL_PROOF", r3.reasons)

        # Attack 4: Lying scalar_L_bound < true spectral norm ||A||_2 = 7/8
        p4, _, _, _ = bg.build_certificate_payload(spec_lin, "scalar_gronwall")
        p4["circuit_spec"] = copy.deepcopy(p4["circuit_spec"])
        p4["circuit_spec"]["visits"][0]["scalar_L_bound"] = "1/2"
        r4 = ic.verify_certificate(p4)
        self.assertEqual(r4.verdict, ic.Verdict.UNKNOWN)
        self.assertTrue(any("UNSOUND_OR_UNVERIFIED_SCALAR_L" in s for s in r4.reasons))

        # Attack 5: Understated E_seq in M0 proof
        p5, _, _, _ = bg.build_certificate_payload(spec_lin, "scalar_gronwall")
        p5["certificate_proof"]["E_seq"][-1] = "0"
        r5 = ic.verify_certificate(p5)
        self.assertEqual(r5.verdict, ic.Verdict.UNKNOWN)
        self.assertIn("TAMPERED_PROOF_E_SEQ_UNDERSTATED", r5.reasons)

        # Attack 6: Understated h_seq in M1 proof
        spec_s2, _ = bm._make_circuit("S2_anisotropic_nuisance", d=2, L=2, seed_idx=0, rng=rng)
        p6, _, _, _ = bg.build_certificate_payload(spec_s2, "interval_box")
        p6["certificate_proof"]["h_seq"][-1][0] = "0"
        r6 = ic.verify_certificate(p6)
        self.assertEqual(r6.verdict, ic.Verdict.UNKNOWN)
        self.assertTrue(any("TAMPERED_PROOF_H_SEQ" in s for s in r6.reasons))

        # Attack 7: Understated beta_seq in M2 proof
        p7, _, _, _ = bg.build_certificate_payload(spec_lin, "compositional_directional")
        p7["certificate_proof"]["beta_seq"][0] = "0"
        r7 = ic.verify_certificate(p7)
        self.assertEqual(r7.verdict, ic.Verdict.UNKNOWN)
        self.assertIn("TAMPERED_PROOF_BETA_SEQ_UNDERSTATED", r7.reasons)

        # Attack 8: Forged locked local slope [0, 0] on a straddling unit in M3
        spec_s5, _ = bm._make_circuit("S5_correlated_kink_straddle", d=2, L=2, seed_idx=0, rng=rng)
        p8, _, _, _ = bg.build_certificate_payload(spec_s5, "local_jacobian_compositional")
        p8["certificate_proof"]["local_slope_intervals"][0][0] = ["0", "0"]
        r8 = ic.verify_certificate(p8)
        self.assertEqual(r8.verdict, ic.Verdict.UNKNOWN)
        self.assertTrue(any("TAMPERED_LOCAL_SLOPE" in s for s in r8.reasons))

        # Attack 9: Understated pairwise_margin_bounds
        p9, _, _, _ = bg.build_certificate_payload(spec_s4, "local_jacobian_compositional")
        p9["certificate_proof"]["pairwise_margin_bounds"]["2"] = "0"
        r9 = ic.verify_certificate(p9)
        self.assertEqual(r9.verdict, ic.Verdict.UNKNOWN)
        self.assertTrue(any("TAMPERED_PROOF_MARGIN_BOUND" in s for s in r9.reasons))

        # Attack 10: Black-box loose-only passed to M1/M2/M3
        bb_spec = {
            "num_visits": 2, "y_gold": 0, "W_head": [["1", "0"], ["-1", "0"], ["0", "1"]],
            "eps0": "1/5", "bounds_are_certified": True, "black_box_scalar_only": True,
            "reference_trajectory": [["1", "0"]] * 3,
            "visits": [{"eta": "1/50", "scalar_L_bound": "2", "domain": {"kind": "global_unrestricted", "certified_global": True}}] * 2,
        }
        for m in ("interval_box", "compositional_directional", "local_jacobian_compositional"):
            p10, _, _, _ = bg.build_certificate_payload(bb_spec, m)
            r10 = ic.verify_certificate(p10)
            self.assertEqual(r10.verdict, ic.Verdict.UNKNOWN)
            self.assertIn("OPERATOR_MATRICES_UNAVAILABLE_BLACK_BOX", r10.reasons)

    def test_nonlinear_mvt_empirical_soundness_2000_trials(self) -> None:
        rng = random.Random(2026)
        # Test both saturated clip_1 (seed 0) and active-cancellation relu (seed 1) at d=4, L=8
        for s_idx in (0, 1):
            spec, _ = bm._make_circuit("S4_nonlinear_local_lock", d=4, L=8, seed_idx=s_idx, rng=rng)
            p, _, _, _ = bg.build_certificate_payload(spec, "local_jacobian_compositional")
            res = ic.verify_certificate(p)
            self.assertEqual(res.verdict, ic.Verdict.CERTIFIED)
            flips = bm._empirical_safety_probe(spec, n_trials=1000, rng_seed=4000 + s_idx)
            self.assertEqual(flips, 0, f"M3-certified nonlinear circuit flipped {flips}/1000 times!")

    def test_benchmark_receipt_invariants(self) -> None:
        rec_path = HERE / "tgr03_benchmark_receipt.json"
        self.assertTrue(rec_path.exists(), "Run benchmark_tgr03.py first")
        data = json.loads(rec_path.read_text(encoding="utf-8"))

        # Experiment A: TGR-02 40/40 loose-safe recovery + black-box soundness control
        ea = data["experiment_a_tgr02_recovery"]["regimes"]
        self.assertEqual(ea["A1_tgr02_loose_scalar"]["scalar_gronwall"]["verdicts"]["CERTIFIED"], 0)
        self.assertEqual(ea["A1_tgr02_loose_scalar"]["scalar_gronwall"]["verdicts"]["UNKNOWN"], 40)
        for m in ("interval_box", "compositional_directional", "local_jacobian_compositional"):
            self.assertEqual(ea["A1_tgr02_loose_scalar"][m]["verdicts"]["CERTIFIED"], 40)
        for m in bg.METHODS:
            self.assertEqual(ea["A2_operator_auto_scalar"][m]["verdicts"]["CERTIFIED"], 40)
            self.assertEqual(ea["A3_black_box_loose_only"][m]["verdicts"]["CERTIFIED"], 0)
            self.assertEqual(ea["A3_black_box_loose_only"][m]["verdicts"]["UNKNOWN"], 40)

        # Experiment B: 320-circuit multi-scale invariants
        eb = data["experiment_b_multiscale"]
        self.assertEqual(eb["total_circuits"], 320)
        self.assertEqual(eb["empirical_safe_flips"], 0)
        om = eb["overall_by_method"]
        for m in bg.METHODS:
            self.assertEqual(om[m]["false_certification_count"], 0, f"Nonzero FCR on {m}")
            self.assertEqual(om[m]["unsafe_160"]["VIOLATED"], 112)
            self.assertEqual(om[m]["unsafe_160"]["UNKNOWN"], 48)
        # Strict coverage hierarchy on safe circuits: M3 (128) > M2 (100) > M0 (48) > M1 (44)
        self.assertEqual(om["local_jacobian_compositional"]["safe_all_160"]["CERTIFIED"], 128)
        self.assertEqual(om["local_jacobian_compositional"]["safe_non_straddle_128"]["CERTIFIED"], 128)
        self.assertEqual(om["compositional_directional"]["safe_all_160"]["CERTIFIED"], 100)
        self.assertEqual(om["scalar_gronwall"]["safe_all_160"]["CERTIFIED"], 48)
        self.assertEqual(om["interval_box"]["safe_all_160"]["CERTIFIED"], 44)
        # Honest residual UNKNOWN on S5 correlated kink straddle
        for m in bg.METHODS:
            self.assertEqual(eb["by_family"]["S5_correlated_kink_straddle"]["methods"][m]["CERTIFIED"], 0)
            self.assertEqual(eb["by_family"]["S5_correlated_kink_straddle"]["methods"][m]["UNKNOWN"], 32)


if __name__ == "__main__":
    unittest.main(verbosity=2)
