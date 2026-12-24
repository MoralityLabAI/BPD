"""Independent verification unit tests for BPD-GAUGE-04."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from mature_intrinsic_observer import (
    apply_block_gl_gauge,
    apply_block_orth_sham,
    fit_visit_svd_calibration_stats,
    selective_risk_curve,
)
from whir_03_vectors import run_all_whir03_vectors

HERE = Path(__file__).resolve().parent


class Gauge04Tests(unittest.TestCase):
    def test_sealed_splits_disjoint_and_readout_blind(self) -> None:
        splits = json.loads((HERE / "sealed_splits_data.json").read_text(encoding="utf-8"))
        manifest = json.loads((HERE / "SEALED_SPLITS_MANIFEST.json").read_text(encoding="utf-8"))
        cal = splits["calibration_split_readout_blind"]
        ev = splits["eval_split_sealed"]
        self.assertEqual(len(cal), 96)
        self.assertEqual(len(ev), 96)
        self.assertTrue({x["prompt"] for x in cal}.isdisjoint({x["prompt"] for x in ev}))
        for x in cal:
            self.assertEqual(set(x.keys()), {"root_id", "family", "prompt"})
        self.assertEqual(manifest["disjointness_verified"]["cal_vs_eval_prompt_overlap"], 0)

    def test_high_dim_n_cal_ll_d_contravariant_invariance_and_euclidean_drift(self) -> None:
        rng = np.random.default_rng(4242)
        n_cal, d = 32, 256  # N_cal << d (rank <= 31 < 256!)
        H_cal = rng.normal(size=(n_cal, d))
        r = rng.normal(size=d)
        H_g, r_g, _, _ = apply_block_gl_gauge(H_cal, r, seed=111)
        H_q, r_q = apply_block_orth_sham(H_cal, r, seed=222)

        st_can = fit_visit_svd_calibration_stats(H_cal, r, n_boot=40, boot_seed=5)
        st_g = fit_visit_svd_calibration_stats(H_g, r_g, n_boot=40, boot_seed=5)
        st_q = fit_visit_svd_calibration_stats(H_q, r_q, n_boot=40, boot_seed=5)

        self.assertLessEqual(st_can["numerical_rank"], n_cal - 1)
        v_can = st_can["contravariant_readout_var"]
        v_g = st_g["contravariant_readout_var"]
        v_q = st_q["contravariant_readout_var"]
        self.assertLess(abs(v_can - v_g) / max(abs(v_can), 1e-12), 1e-5)
        self.assertLess(abs(v_can - v_q) / max(abs(v_can), 1e-12), 1e-5)

        # Ordinary Euclidean norm MUST drift under non-orthogonal G
        n_can = np.linalg.norm(H_cal, axis=1)
        n_g = np.linalg.norm(H_g, axis=1)
        self.assertGreater(float(np.median(np.abs(n_g - n_can) / n_can)), 0.25)

    def test_all_18_gauge_whir_03_contract_vectors(self) -> None:
        out = run_all_whir03_vectors()
        self.assertTrue(out["all_matched"])
        self.assertTrue(out["all_16_mandatory_covered"])
        self.assertEqual(out["total_vectors"], 18)

    def test_cohort_1_npu_and_evalmath_preflights_verified(self) -> None:
        c1 = json.loads((HERE / "cohort_1_nanbeige42_npu_results.json").read_text(encoding="utf-8"))
        self.assertEqual(c1["checkpoint"]["checkpoint_id"], "nanbeige-4.2-3b-npu")
        self.assertEqual(c1["checkpoint"]["native_loops"], 2)
        self.assertEqual(c1["checkpoint"]["total_visits"], 44)
        self.assertTrue(c1["checkpoint"]["native_schedule_preserved"])
        self.assertFalse(c1["checkpoint"]["steering_or_weight_edits"])
        inv = c1["layer1_proven_gl3072_invariance"]["proven_gl3072_invariance_max_rel_err"]
        self.assertLess(inv["intr_margin_z"], 1e-9)
        self.assertLess(inv["intr_traj_maha_44"], 1e-8)
        self.assertLess(inv["schur_cross_loop_dark_var"], 1e-9)
        euc = c1["layer1_proven_gl3072_invariance"]["euclidean_and_ridge_breakdown_under_gl3072"]
        self.assertGreater(euc["eucl_exit_norm_median_rel_err"], 0.25)
        self.assertGreater(euc["ad_hoc_ridge_median_rel_err"], 0.10)

        # Official EvalMath invariance preflight MUST clear sham calibration (n=96 >= 59 -> READY_FOR_CONFIRMATION!)
        pf_inv = json.loads((HERE / "evalmath_c1_invariance_output.json").read_text(encoding="utf-8"))
        pf_rel = json.loads((HERE / "evalmath_c1_reliability_output.json").read_text(encoding="utf-8"))
        self.assertEqual(pf_inv["pilot_worlds"], 96)
        self.assertEqual(pf_inv["verdict"], "READY_FOR_CONFIRMATION")
        self.assertEqual(pf_rel["pilot_worlds"], 96)
        self.assertIn("verdict", pf_rel)

    def test_cohort_2_bf16_and_evalmath_preflights_verified(self) -> None:
        c2_path = HERE / "cohort_2_nanbeige43_bf16_results.json"
        self.assertTrue(c2_path.is_file(), "Cohort 2 BF16 results must be present")
        c2 = json.loads(c2_path.read_text(encoding="utf-8"))
        self.assertEqual(c2["checkpoint"]["checkpoint_id"], "nanbeige43-3b-bf16")
        self.assertEqual(c2["checkpoint"]["native_loops"], 2)
        self.assertEqual(c2["checkpoint"]["total_visits"], 44)
        self.assertTrue(c2["checkpoint"]["native_schedule_preserved"])
        self.assertFalse(c2["checkpoint"]["steering_or_weight_edits"])
        inv = c2["layer1_proven_gl3072_invariance"]["proven_gl3072_invariance_max_rel_err"]
        self.assertLess(inv["intr_margin_z"], 1e-9)
        self.assertLess(inv["schur_cross_loop_dark_var"], 1e-9)

        pf_inv = json.loads((HERE / "evalmath_c2_invariance_output.json").read_text(encoding="utf-8"))
        pf_rel = json.loads((HERE / "evalmath_c2_reliability_output.json").read_text(encoding="utf-8"))
        self.assertEqual(pf_inv["pilot_worlds"], 64)
        self.assertEqual(pf_inv["verdict"], "READY_FOR_CONFIRMATION")
        self.assertEqual(pf_rel["pilot_worlds"], 64)
        self.assertIn("verdict", pf_rel)


if __name__ == "__main__":
    unittest.main()
