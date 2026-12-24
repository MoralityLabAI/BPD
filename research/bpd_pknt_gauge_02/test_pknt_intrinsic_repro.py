"""Tests verifying intrinsic observability reproduction on the 4 frozen PKNT III checkpoints."""

from __future__ import annotations

import unittest

from pknt_intrinsic_repro import GAUGES, run_pknt_intrinsic_repro


class PKNTIntrinsicReproTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.res = run_pknt_intrinsic_repro()

    def test_intrinsic_metrics_invariant_while_euclidean_and_fc1_ridge_break(self) -> None:
        sep = self.res["harmless_vs_consequential_separation"]
        self.assertTrue(sep["all_5_survive_every_admissible_gauge"])
        # Both M_in and M_cov generalized dark eigenvalues invariant to < 1e-11 across all 5 gauges!
        self.assertLess(sep["max_intrinsic_M_in_rel_err_across_all_gauges"], 1e-11)
        self.assertLess(sep["max_intrinsic_M_cov_rel_err_across_all_gauges"], 1e-11)
        # Ordinary Euclidean baseline suffers huge distortion (> 10x on anisotropic 4x!)
        self.assertGreater(sep["max_euclidean_rel_err_across_all_gauges"], 10.0)

        # Under shear, Euclidean & FC-1 naive ridge BOTH break while M_in & M_cov remain exact
        shear = self.res["gauges"]["gl2_unimodular_shear"]
        self.assertLess(shear["max_rel_err_M_in"], 1e-11)
        self.assertLess(shear["max_rel_err_M_cov"], 1e-11)
        self.assertGreater(shear["max_rel_err_euclidean"], 0.75)
        self.assertGreater(shear["max_rel_err_fc1_naive_ridge"], 0.01)

    def test_five_consequential_pknt_pairs_have_gauge_invariant_intrinsic_separation(self) -> None:
        expected_keys = {
            "s0:cache:cut2:++-",
            "s0:cache:cut2:-+-",
            "s3:both:cut1:-++",
            "s3:both:cut2:+++",
            "s3:cache:cut3:--+",
        }
        for spec in GAUGES:
            g = self.res["gauges"][spec["name"]]
            self.assertEqual(g["withdrawal_disagree"], 0)
            self.assertEqual(g["aligned_cue_disagree"], 0)
            self.assertEqual(set(g["opposite_cue_conflicts"].keys()), expected_keys)
            for key, row in g["opposite_cue_conflicts"].items():
                self.assertGreater(row["intrinsic_dist_M_in"], 0.0)
                self.assertLess(row["intrinsic_dist_M_in_rel_err"], 1e-11, f"{spec['name']} {key}")
                self.assertLess(row["intrinsic_dist_M_cov_rel_err"], 1e-11, f"{spec['name']} {key}")
                self.assertLess(row["intrinsic_opp_cue_lam_rel_err"], 1e-11, f"{spec['name']} {key}")

    def test_intrinsic_cache_metric_recovers_all_64_secant_ratios(self) -> None:
        sec = self.res["intrinsic_cache_secant_recovery_alpha_2_36"]
        self.assertEqual(sec["unnormalized_D_distorted_pairs"], "64/64")
        self.assertEqual(sec["intrinsic_M_cache_D_exact_invariant_pairs"], "64/64")


if __name__ == "__main__":
    unittest.main()
