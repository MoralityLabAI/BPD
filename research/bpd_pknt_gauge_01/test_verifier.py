"""Unit tests for circuits.py, verifier.py, and all 16 public counterexample fixtures."""

from __future__ import annotations

from fractions import Fraction
import unittest

from circuits import (
    apply_tied_gauge_to_mlp_circuit,
    eye_q,
    mat_det_and_inv,
    parse_mlp_circuit,
    replay_mlp_exact,
)
from fixtures import build_all_fixtures
from verifier import exact_replay_audit, verify_certificate


class VerifierFixtureSuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = build_all_fixtures()

    def test_all_16_fixtures_match_expected_verdicts(self) -> None:
        self.assertEqual(len(self.fixtures), 16)
        for name, item in self.fixtures.items():
            with self.subTest(fixture=name):
                res = verify_certificate(item["certificate"])
                self.assertEqual(
                    res["verdict"],
                    item["expected_verdict"],
                    f"{name}: expected {item['expected_verdict']}, got {res['verdict']} ({res['reasons']})",
                )

    def test_commitment_integrity_separated_from_semantic_validity(self) -> None:
        # Valid commitment over semantically invalid witness: commitment passes, semantics reject!
        res_bad_sem = verify_certificate(self.fixtures["neg_valid_commitment_invalid_semantics"]["certificate"])
        self.assertTrue(res_bad_sem["commitment_integrity"]["all_ok"])
        self.assertTrue(res_bad_sem["rejected"])
        self.assertEqual(res_bad_sem["verdict"], "REJECT_DIAGONAL_CONSISTENCY")

        # Tampered commitment over mathematically valid witness: semantics pass, commitment rejects!
        res_bad_comm = verify_certificate(self.fixtures["neg_tampered_commitment_valid_math"]["certificate"])
        self.assertFalse(res_bad_comm["commitment_integrity"]["all_ok"])
        self.assertTrue(res_bad_comm["semantic_checks"]["reconstruction_ok"])
        self.assertEqual(res_bad_comm["verdict"], "REJECT_COMMITMENT_MISMATCH")

    def test_cx1_behavioral_equality_confirmed_by_exact_replay_yet_rejected_as_iso(self) -> None:
        cert = self.fixtures["neg_behaviorally_equal_not_isomorphic"]["certificate"]
        inputs = [[Fraction(a, 2), Fraction(b, 2)] for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)]
        replay = exact_replay_audit(cert["circuit_1"], cert["circuit_2"], inputs)
        self.assertTrue(replay["exact_behavioral_match"])
        self.assertEqual(replay["sign_flips"], 0)
        res = verify_certificate(cert)
        self.assertEqual(res["verdict"], "REJECT_RECONSTRUCTION_MISMATCH")

    def test_cx2_structurally_similar_actually_flips_decision_on_replay(self) -> None:
        cert = self.fixtures["neg_structurally_similar_behaviorally_different"]["certificate"]
        inputs = [[Fraction(a, 4), Fraction(b, 4)] for a in (-2, -1, 0, 1, 2) for b in (-2, -1, 0, 1, 2)]
        replay = exact_replay_audit(cert["circuit_1"], cert["circuit_2"], inputs)
        self.assertGreater(replay["sign_flips"], 0)
        res = verify_certificate(cert)
        self.assertTrue(res["rejected"])

    def test_exact_positive_matches_replay_identically_under_shear(self) -> None:
        cert = self.fixtures["pos_exact_tied_b4_gl2"]["certificate"]
        inputs = [[Fraction(a, 2), Fraction(b, 2)] for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2)]
        replay = exact_replay_audit(cert["circuit_1"], cert["circuit_2"], inputs)
        self.assertTrue(replay["exact_behavioral_match"])
        self.assertEqual(replay["sign_flips"], 0)
        # Also verify exact state transport h2_t == G h1_t at every visit
        c1 = parse_mlp_circuit(cert["circuit_1"])
        c2 = parse_mlp_circuit(cert["circuit_2"])
        G = [[Fraction(1), Fraction(2)], [Fraction(0), Fraction(1)]]
        for u in inputs:
            st1, sc1 = replay_mlp_exact(c1, u)
            st2, sc2 = replay_mlp_exact(c2, u)
            self.assertEqual(sc1, sc2)
            for h1, h2 in zip(st1, st2, strict=True):
                self.assertEqual(h2, [G[0][0] * h1[0] + G[0][1] * h1[1], G[1][0] * h1[0] + G[1][1] * h1[1]])

    def test_fail_closed_on_malformed_inputs(self) -> None:
        for bad in (None, [], "not-a-dict", {}, {"schema_version": "wrong"}, {"schema_version": "bpd-pknt-gauge-cert/v1"}):
            res = verify_certificate(bad)
            self.assertTrue(res["rejected"])
            self.assertFalse(res["accepted"])
            self.assertEqual(res["verdict"], "REJECT_INCOMPLETE_EVIDENCE")

    def test_unknown_margin_crossing_abstains_cleanly(self) -> None:
        res = verify_certificate(self.fixtures["unknown_margin_crossing_approx"]["certificate"])
        self.assertEqual(res["verdict"], "UNKNOWN_MARGIN_UNRESOLVED")
        self.assertTrue(res["unknown"])
        self.assertFalse(res["accepted"])
        self.assertFalse(res["rejected"])


if __name__ == "__main__":
    unittest.main()
