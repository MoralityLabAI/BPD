"""Unit tests for the WHIR / LogUp / BLAKE3 proof-system interface evaluator."""

from __future__ import annotations

import unittest

from proof_interface import (
    evaluate_proof_system_interface,
    logup_permutation_check_fp,
    blake3_merkle_tree,
    merkle_open_and_verify,
)


class ProofInterfaceTests(unittest.TestCase):
    def test_merkle_open_verify_and_tamper_detection(self) -> None:
        leaves = [i * 17 + 3 for i in range(64)]
        root, levels, _ = blake3_merkle_tree(leaves)
        self.assertEqual(len(root), 64)
        ok, auth_bytes, _ = merkle_open_and_verify(levels, 13, leaves[13])
        self.assertTrue(ok)
        self.assertEqual(auth_bytes, 6 * 32)
        bad_ok, _, _ = merkle_open_and_verify(levels, 13, leaves[13] + 1)
        self.assertFalse(bad_ok)

    def test_logup_accepts_valid_perm_and_rejects_duplicate(self) -> None:
        root = "ab" * 32
        ok = logup_permutation_check_fp([3, 5, 0, 4, 1, 2], 6, root)
        self.assertTrue(ok["logup_ok"])
        self.assertEqual(ok["discrepancy_fp"], 0)
        bad = logup_permutation_check_fp([0, 1, 1, 3], 4, root)
        self.assertFalse(bad["logup_ok"])
        self.assertNotEqual(bad["discrepancy_fp"], 0)

    def test_three_layer_separation_on_public_fixtures(self) -> None:
        res = evaluate_proof_system_interface()
        fe = res["fixture_evaluations"]

        # Exact positive passes all 3 layers
        pos = fe["pos_exact_tied_b4_gl2"]
        self.assertTrue(pos["layer1_blake3_commitment_ok"])
        self.assertTrue(pos["layer2_logup_perm_ok"])
        self.assertTrue(pos["layer3_semantic_accepted"])

        # Duplicate permutation: Layer 1 commitment passes, Layer 2 LogUp FAILS, Layer 3 FAILS
        dup = fe["neg_invalid_permutation_dup"]
        self.assertTrue(dup["layer1_blake3_commitment_ok"])
        self.assertFalse(dup["layer2_logup_perm_ok"])
        self.assertFalse(dup["layer3_semantic_accepted"])

        # Inconsistent tied visit: Layer 1 passes, Layer 2 per-visit perm LogUp passes, Layer 3 diagonal check FAILS!
        inc = fe["neg_valid_commitment_invalid_semantics"]
        self.assertTrue(inc["layer1_blake3_commitment_ok"])
        self.assertTrue(inc["layer2_logup_perm_ok"])
        self.assertFalse(inc["layer3_semantic_accepted"])

        # Tampered commitment: Layer 1 FAILS while Layer 2 LogUp passes!
        tamp = fe["neg_tampered_commitment_valid_math"]
        self.assertFalse(tamp["layer1_blake3_commitment_ok"])
        self.assertTrue(tamp["layer2_logup_perm_ok"])
        self.assertFalse(tamp["layer3_semantic_accepted"])

        # Numerical error strictly increases with quantization coarseness (Q16 > Q32 > float64)
        for row in res["numerical_error_horizon_sweep"]:
            self.assertGreater(row["max_q16_lut_abs_err"], row["max_q32_field_abs_err"])
            self.assertGreater(row["max_q32_field_abs_err"], row["max_float64_abs_err"])


if __name__ == "__main__":
    unittest.main()
