"""Deterministic CPU-only verification suite for NK-PCURVATURE-GLN-01.

Tests:
  1. Regime 1: Flat / trivializable gauge-shifted loop & exact p-curvature gauge equivariance.
  2. Regime 2: Finite-order periodic covers (m = 2, 3, 4) under non-orthogonal gauge shifts.
  3. Regime 3: Non-flat 2-cell / unipotent shear drift (single-cycle coboundary & trace blindness vs linear p-curvature explosion).
  4. Regime 4: Near-singular contraction (sigma_min ~ 1e-3, matching NK-COHOMOLOGY-02) fail-closed rejection.
  5. Regime 5: Quantized INT4 / INT8 mod-p chart reduction (resonant collapse vs coprime preservation & INT4 blindness).
  6. Covering-tower H^1 outer-conjugacy trace invariance, trace-blind unipotent separation, and C_12 -> C_4 -> C_1 descent.
  7. COHOM-COV-SPEC/v1 Gate G5 non-compensatory semantics alongside G0-G4.
  8. Receipt parity, Lean 4.35.0 axiom audit integrity, and repository hygiene (zero host paths / secrets / external handles).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent.parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from src.pcurvature_holonomy import (
    cycle_holonomy,
    discrete_p_curvature,
    evaluate_gate_g5,
    gauge_conjugate,
    mod_p_is_zero,
    mod_p_multiplicative_order,
    mod_p_unital_p_curvature,
    naive_cycle_coboundary_sum,
    normalized_p_curvature,
    run_five_regimes_and_tower,
    vertex_gauge_transform_cycle,
)


class TestNKPCurvatureGLN01(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.receipt_path = STUDY_DIR / "receipts" / "nk_pcurvature_gln_01_receipt.json"
        cls.receipt = json.loads(cls.receipt_path.read_text(encoding="utf-8"))
        cls.recomputed = run_five_regimes_and_tower(seed=20261229)

    def test_01_regime_1_flat_gauge_equivariance(self) -> None:
        r1 = self.recomputed["regimes"]["regime_1_flat_gauge_shifted"]
        self.assertLessEqual(r1["cycle_holonomy_equivariance_err"], 1e-12)
        self.assertLessEqual(r1["max_unital_p_curv"], 1e-12)
        self.assertLessEqual(r1["max_general_p_curv_equivariance_err"], 1e-12)
        self.assertLessEqual(r1["max_general_p_curv_trace_invariance_err"], 1e-13)
        self.assertEqual(r1["gate_g5"]["status"], "PASS_FINITE_COVER_TRIVIALIZABLE")
        self.assertEqual(r1["gate_g5"]["detected_cover_order"], 1)
        self.assertTrue(r1["gate_g5"]["g5_passed"])

    def test_02_regime_2_finite_order_periodic_covers(self) -> None:
        r2 = self.recomputed["regimes"]["regime_2_finite_order_covers"]["orders"]
        for m in (2, 3, 4):
            rec = r2[f"order_{m}"]
            self.assertEqual(rec["detected_cover_order"], m)
            self.assertLessEqual(rec["psi_at_m"], 1e-12)
            self.assertLessEqual(rec["psi_at_2m"], 1e-12)
            self.assertGreater(rec["psi_at_non_div"], 0.5)
            self.assertEqual(rec["gate_g5_status"], "PASS_FINITE_COVER_TRIVIALIZABLE")
            self.assertTrue(rec["g5_passed"])

    def test_03_regime_3_unipotent_shear_and_nonflat_2cell(self) -> None:
        r3 = self.recomputed["regimes"]["regime_3_unipotent_shear_nonflat"]
        # Naive 1-step coboundary and power traces are both completely blind
        self.assertLessEqual(abs(r3["naive_1step_cycle_sum"]), 1e-14)
        self.assertLessEqual(r3["max_power_trace_diff_from_identity"], 1e-12)
        # 1-step wall non-flatness slips below G4's 0.25 threshold, while iterated p=11 exceeds it
        self.assertLess(r3["latent_2cell_wall_nonflatness_1step"], 0.25)
        self.assertGreater(r3["latent_2cell_wall_nonflatness_iterated_p11"], 0.25)
        # Exact linear growth ||Phi^p - I||_F == p * ||Phi - I||_F
        self.assertLessEqual(r3["max_linear_growth_err"], 1e-11)
        self.assertAlmostEqual(r3["gate_g5"]["shear_growth_ratio"], 13.0, places=9)
        self.assertIsNone(r3["gate_g5"]["detected_cover_order"])
        self.assertEqual(r3["gate_g5"]["status"], "FAIL_NONFINITE_MONODROMY_UNIPOTENT_OR_DRIFT")
        self.assertFalse(r3["gate_g5"]["g5_passed"])

    def test_04_regime_4_near_singular_contraction(self) -> None:
        r4 = self.recomputed["regimes"]["regime_4_near_singular_contraction"]
        self.assertAlmostEqual(r4["gate_g5"]["sigma_min"], 1e-3, delta=1e-6)
        self.assertLess(r4["sigma_min_of_powers"]["5"], 1e-14)
        # Unital p-curvature remains strictly bounded away from zero across all primes
        for p_str, val in r4["gate_g5"]["prime_unital_p_curv"].items():
            self.assertGreater(val, 0.3, msg=f"Unexpectedly small psi_{p_str} on singular contraction")
        self.assertEqual(r4["gate_g5"]["status"], "FAIL_SINGULAR_CONTRACTION_DARK_FIBER")
        self.assertFalse(r4["gate_g5"]["g5_passed"])

    def test_05_regime_5_quantized_int4_int8_mod_p_collapse_vs_preservation(self) -> None:
        r5 = self.recomputed["regimes"]["regime_5_quantized_int4_int8_mod_p"]
        # 5a: Exact integer unipotent shear mod p
        for p_str, rec in r5["subcase_5a_exact_int_shear_mod_p"].items():
            p = int(p_str)
            self.assertEqual(rec["mod_order"], p)
            self.assertTrue(rec["psi_p_zero_resonant_collapse"])
            self.assertFalse(rec["psi_q_zero_coprime"])

        # 5b: Exact integer order-4 rotation mod p
        rot = r5["subcase_5b_exact_int_rot4_mod_p"]
        self.assertEqual(rot["2"]["mod_order"], 2)
        self.assertTrue(rot["2"]["order_collapsed"])
        self.assertTrue(rot["2"]["psi_2_zero"])
        for p_str in ("3", "5", "7", "13"):
            self.assertEqual(rot[p_str]["mod_order"], 4)
            self.assertFalse(rot[p_str]["order_collapsed"])
            self.assertFalse(rot[p_str]["psi_2_zero"])
            self.assertTrue(rot[p_str]["psi_4_zero"])

        # 5c: Real small shear eps=0.05 under INT4 vs INT8 fixed-point reduction
        s5c = r5["subcase_5c_small_real_shear_eps_0p05"]
        int4_per_p = s5c["int4_gate_g5"]["modular_audit"]["per_prime"]
        int8_per_p = s5c["int8_gate_g5"]["modular_audit"]["per_prime"]
        # INT4 rounds eps=0.05 -> 0, causing total trivialization (order 1) at every prime
        for p_str, rec in int4_per_p.items():
            self.assertEqual(rec["mod_order"], 1, msg=f"Expected INT4 collapse at p={p_str}")
            self.assertTrue(rec["psi_q_zero_mod_p"])
            self.assertTrue(rec["modular_collapse"])
        # INT8 rounds 64*0.05 -> 3: collapses at p=3 (3 | 3), preserves non-zero coprime p-curv at p in {5,7,11,13}
        self.assertEqual(int8_per_p["3"]["mod_order"], 1)
        self.assertTrue(int8_per_p["3"]["psi_q_zero_mod_p"])
        for p_str in ("5", "7", "11", "13"):
            self.assertEqual(int8_per_p[p_str]["mod_order"], int(p_str))
            self.assertFalse(int8_per_p[p_str]["psi_q_zero_mod_p"])
            self.assertTrue(int8_per_p[p_str]["psi_p_zero_mod_p"])

    def test_06_covering_tower_h1_outer_conjugacy_and_descent(self) -> None:
        ct = self.recomputed["covering_tower_h1_audit"]
        self.assertLessEqual(ct["isomorphic_lift_max_h1_trace_diff"], 1e-13)
        self.assertLessEqual(ct["isomorphic_lift_max_pcurv_equiv_err"], 1e-12)
        # Trace-blind pair separation
        tb = ct["trace_blind_pair"]
        self.assertLessEqual(tb["max_power_trace_diff_k1_to_13"], 1e-13)
        self.assertEqual(tb["flat_psi_7"], 0.0)
        self.assertGreater(tb["unipotent_psi_7"], 0.1)
        # Two-level cyclic tower C_12 -> C_4 -> C_1
        tw = ct["two_level_cyclic_tower_C12_to_C4_to_C1"]
        self.assertLessEqual(tw["level1_order4_psi_4"], 1e-13)
        self.assertLessEqual(tw["level1_order4_psi_12"], 1e-13)
        self.assertGreater(tw["level2_order12_psi_4"], 1.0)
        self.assertLessEqual(tw["level2_order12_psi_12"], 1e-13)

    def test_07_gate_g5_non_compensatory_semantics(self) -> None:
        # Even when Phi = I (passes G5 trivially), failing G0-G4 must keep combined gate False.
        res_blocked = evaluate_gate_g5(np.eye(4), g0_g4_passed=False)
        self.assertTrue(res_blocked.g5_passed)
        self.assertFalse(res_blocked.combined_g0_g5_passed)
        # Conversely, passing G0-G4 cannot rescue a unipotent shear failing G5.
        Phi_shear = np.array([[1.0, 0.1], [0.0, 1.0]])
        res_shear = evaluate_gate_g5(Phi_shear, g0_g4_passed=True)
        self.assertFalse(res_shear.g5_passed)
        self.assertFalse(res_shear.combined_g0_g5_passed)
        # Vertex gauge shift preserves exact cycle holonomy and G5 status
        edges = [np.array([[0.0, -1.0], [1.0, 0.0]]), np.eye(2), np.eye(2)]
        gauges = [
            np.array([[2.0, 1.0], [0.5, 3.0]]),
            np.array([[1.0, -4.0], [0.2, 2.0]]),
            np.array([[5.0, 0.3], [-0.7, 1.5]]),
        ]
        shifted = vertex_gauge_transform_cycle(edges, gauges)
        H0 = cycle_holonomy(edges)
        H1 = cycle_holonomy(shifted)
        self.assertLessEqual(np.linalg.norm(H1 - gauge_conjugate(gauges[0], H0), "fro"), 1e-13)
        self.assertEqual(evaluate_gate_g5(H0).detected_cover_order, 4)
        self.assertEqual(evaluate_gate_g5(H1).detected_cover_order, 4)
        self.assertLessEqual(abs(naive_cycle_coboundary_sum([1.2, -3.4, 5.6, 0.7])), 1e-14)
        # Direct modular helper sanity check
        self.assertTrue(mod_p_is_zero(mod_p_unital_p_curvature([[1, 1], [0, 1]], 7, 7), 7))
        self.assertEqual(mod_p_multiplicative_order([[0, -1], [1, 0]], 5), 4)
        self.assertLessEqual(normalized_p_curvature(H1, 4), 1e-13)
        self.assertLessEqual(np.linalg.norm(discrete_p_curvature(H1, 4), "fro"), 1e-13)

    def test_08_receipt_parity_and_lean_axiom_audit(self) -> None:
        self.assertEqual(self.receipt["synthetic_benchmark"], self.recomputed)
        lv = self.receipt["lean_verification"]
        self.assertEqual(lv["exit_code"], 0)
        self.assertEqual(lv["warnings_count"], 0)
        self.assertEqual(lv["theorem_count"], 20)
        self.assertTrue(lv["sorry_free_verified"])
        self.assertTrue(lv["standard_axioms_only"])
        self.assertTrue(lv["constructive_axioms_only"])
        self.assertIn("4.35.0", lv["lean_version"])
        lean_src = STUDY_DIR / lv["source_file"]
        actual_sha = hashlib.sha256(lean_src.read_bytes()).hexdigest()
        self.assertEqual(lv["source_sha256"], actual_sha)
        lean_text = lean_src.read_text(encoding="utf-8")
        # Strip block comments (/- ... -/) and line comments (-- ...) before keyword audit
        stripped = re.sub(r"/-.*?-/", "", lean_text, flags=re.DOTALL)
        code_lines = [
            re.sub(r"--.*$", "", line)
            for line in stripped.splitlines()
            if not line.strip().startswith("#print axioms")
        ]
        code_body = "\n".join(code_lines)
        self.assertIsNone(re.search(r"\bsorry\b", code_body))
        self.assertIsNone(re.search(r"\badmit\b", code_body))
        self.assertIsNone(re.search(r"^\s*axiom\b", code_body, flags=re.MULTILINE))

    def test_09_hygiene_no_host_paths_or_secrets(self) -> None:
        # Check every committed text artifact under research/nk-pcurvature-gln-01/
        forbidden_patterns = [
            re.compile(r"[A-Za-z]:\\Users\\", re.IGNORECASE),
            re.compile(r"[A-Za-z]:\\BPD-", re.IGNORECASE),
            re.compile("ghp" + r"_[A-Za-z0-9]{20,}"),
            re.compile("hf" + r"_[A-Za-z0-9]{20,}"),
        ]
        checked = 0
        for p in STUDY_DIR.rglob("*"):
            if not p.is_file():
                continue
            if p.suffix not in {".lean", ".py", ".md", ".json", ".txt"} and p.name != "lean-toolchain":
                continue
            if p.resolve() == Path(__file__).resolve():
                continue
            text = p.read_text(encoding="utf-8")
            checked += 1
            for pat in forbidden_patterns:
                self.assertIsNone(
                    pat.search(text),
                    msg=f"Forbidden pattern {pat.pattern!r} found in {p.relative_to(STUDY_DIR)}",
                )
        self.assertGreaterEqual(checked, 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
