"""Comprehensive independent unit tests for BPD-PKNT-GAUGE-03."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.linalg import eigh

from cohort_b_eval import FrozenCell
from learned_metric_core import (
    compute_contravariant_dark_observability_ci,
    compute_schur_dark_covariance,
    fit_readout_blind_visit_metric,
    intrinsic_supported_distance_and_leakage,
    random_nonorthogonal_gauge,
    symmetrize,
)
from whir_02_vectors import run_vectors

HERE = Path(__file__).resolve().parent


class Gauge03CoreAndCohortTests(unittest.TestCase):
    def test_sealed_splits_strictly_disjoint_and_readout_blind(self) -> None:
        splits = json.loads((HERE / "sealed_splits_data.json").read_text(encoding="utf-8"))
        manifest = json.loads((HERE / "SEALED_SPLITS_MANIFEST.json").read_text(encoding="utf-8"))
        train_set = {tuple(x["seq"]) for x in splits["train_split"]}
        cal_set = {tuple(x["seq"]) for x in splits["calibration_split_readout_blind"]}
        eval_set = {
            tuple(r["horizons"][str(h)]["seq"])
            for r in splits["eval_split_fresh_roots"]
            for h in (4, 6, 8, 10)
        }
        self.assertTrue(train_set.isdisjoint(cal_set))
        self.assertTrue(train_set.isdisjoint(eval_set))
        self.assertTrue(cal_set.isdisjoint(eval_set))
        self.assertEqual(len(splits["calibration_split_readout_blind"]), 128)
        self.assertEqual(len(splits["eval_split_fresh_roots"]), 64)
        for item in splits["calibration_split_readout_blind"]:
            self.assertEqual(set(item.keys()), {"root_id", "horizon", "seq"})
        self.assertEqual(manifest["disjointness_verified"]["cal_vs_eval_overlap"], 0)

    def test_analytical_jacobians_match_finite_differences_for_rnn_and_gru(self) -> None:
        rng = np.random.default_rng(1234)
        eps = 1e-6
        for fname in ("rnn_s00.json", "gru_s00.json"):
            ckpt = json.loads((HERE / "checkpoints" / fname).read_text(encoding="utf-8"))
            cell = FrozenCell(ckpt["weights"])
            h = rng.normal(scale=0.5, size=8)
            h_next, Jh, _ = cell.step(h, 3)
            Jh_fd = np.zeros_like(Jh)
            for j in range(8):
                e = np.zeros(8)
                e[j] = eps
                hp, _, _ = cell.step(h + e, 3)
                hm, _, _ = cell.step(h - e, 3)
                Jh_fd[:, j] = (hp - hm) / (2.0 * eps)
            self.assertLess(float(np.max(np.abs(Jh - Jh_fd))), 1e-7, msg=f"Jacobian mismatch on {fname}")

            # Verify exact GL_8 coordinate conjugation preserves rollout logits to < 1e-11
            G, G_inv = random_nonorthogonal_gauge(rng, 8)
            cell_g = FrozenCell(ckpt["weights"], G=G, G_inv=G_inv)
            seq = [1, 4, 2, 3, 0, 4]
            ro1 = cell.rollout(seq)
            ro2 = cell_g.rollout(seq)
            self.assertLess(abs(ro1["del_logit"] - ro2["del_logit"]), 1e-11)
            for l1, l2 in zip(ro1["vis_logits"], ro2["vis_logits"]):
                self.assertLess(abs(l1 - l2), 1e-11)

    def test_direct_weight_space_symmetry_b8_rnn_and_s8_gru(self) -> None:
        # Direct weight-tensor permutation/sign symmetry without wrapper conjugation!
        perm = [3, 0, 7, 2, 5, 1, 6, 4]
        P = np.zeros((8, 8))
        for new_i, old_i in enumerate(perm):
            P[new_i, old_i] = 1.0

        # TanhRNN: signed permutation B_8
        signs = np.array([1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0])
        D_b8 = np.diag(signs) @ P
        ckpt_r = json.loads((HERE / "checkpoints" / "rnn_s00.json").read_text(encoding="utf-8"))
        w = ckpt_r["weights"]
        w_sym = dict(w)
        w_sym["W_ih"] = (D_b8 @ np.array(w["W_ih"])).tolist()
        w_sym["W_hh"] = (D_b8 @ np.array(w["W_hh"]) @ D_b8.T).tolist()
        w_sym["b_h"] = (D_b8 @ np.array(w["b_h"])).tolist()
        w_sym["w_vis"] = (D_b8 @ np.array(w["w_vis"])).tolist()
        w_sym["w_del"] = (D_b8 @ np.array(w["w_del"])).tolist()
        ro1 = FrozenCell(w).rollout([1, 2, 3, 4, 0, 3])
        ro2 = FrozenCell(w_sym).rollout([1, 2, 3, 4, 0, 3])
        self.assertLess(abs(ro1["del_logit"] - ro2["del_logit"]), 1e-12)

        # GRU: permutation S_8 on each of the 3 gate blocks [r, z, n]
        ckpt_g = json.loads((HERE / "checkpoints" / "gru_s00.json").read_text(encoding="utf-8"))
        wg = ckpt_g["weights"]
        P3 = np.kron(np.eye(3), P)
        wg_sym = dict(wg)
        wg_sym["W_ih"] = (P3 @ np.array(wg["W_ih"])).tolist()
        wg_sym["W_hh"] = (P3 @ np.array(wg["W_hh"]) @ P.T).tolist()
        wg_sym["b_ih"] = (P3 @ np.array(wg["b_ih"])).tolist()
        wg_sym["b_hh"] = (P3 @ np.array(wg["b_hh"])).tolist()
        wg_sym["w_vis"] = (P @ np.array(wg["w_vis"])).tolist()
        wg_sym["w_del"] = (P @ np.array(wg["w_del"])).tolist()
        rog1 = FrozenCell(wg).rollout([1, 2, 3, 4, 0, 3])
        rog2 = FrozenCell(wg_sym).rollout([1, 2, 3, 4, 0, 3])
        self.assertLess(abs(rog1["del_logit"] - rog2["del_logit"]), 1e-12)

    def test_rank_deficient_schur_covariant_support_and_fc5_fc1_traps(self) -> None:
        rng = np.random.default_rng(777)
        d = 6
        # Rank-3 learned calibration manifold (strictly rank deficient: 3 < 6!)
        Z = rng.normal(size=(64, 3))
        B_true = rng.normal(size=(3, d))
        H_cal = Z @ B_true
        A_r = rng.normal(size=(d, d))
        C_reach = symmetrize(A_r @ A_r.T + 0.5 * np.eye(d))

        G, G_inv = random_nonorthogonal_gauge(rng, d)
        H_cal_g = H_cal @ G.T
        C_reach_g = symmetrize(G @ C_reach @ G.T)

        fit1 = fit_readout_blind_visit_metric(H_cal, C_reach=C_reach, rel_support_tol=1e-4, n_boot=100, boot_seed=99)
        fit2 = fit_readout_blind_visit_metric(H_cal_g, C_reach=C_reach_g, rel_support_tol=1e-4, n_boot=100, boot_seed=99)
        self.assertEqual(fit1["supported_rank"], 3)
        self.assertEqual(fit2["supported_rank"], 3)

        # Schur dark-fiber observability & bootstrap CI must be GL_6-invariant to < 1e-11!
        C_vis = rng.normal(size=(1, d))
        O_del = rng.normal(size=(3, d))
        C_vis_g = C_vis @ G_inv
        O_del_g = O_del @ G_inv

        schur1 = compute_schur_dark_covariance(fit1["Sigma_supp"], C_vis)
        self.assertLess(schur1["annihilation_err"], 1e-11)

        o1 = compute_contravariant_dark_observability_ci(O_del, C_vis, fit1["Xc"], fit1["Sigma_supp"], fit1["boot_indices"])
        o2 = compute_contravariant_dark_observability_ci(O_del_g, C_vis_g, fit2["Xc"], fit2["Sigma_supp"], fit2["boot_indices"])
        self.assertLess(abs(o1["lam_dark_top"] - o2["lam_dark_top"]) / o1["lam_dark_top"], 1e-11)
        self.assertLess(abs(o1["boot_ci95"][0] - o2["boot_ci95"][0]) / max(o1["boot_ci95"][0], 1e-12), 1e-11)

        # Covariant regularization control must also be GL_6-invariant to < 1e-11!
        cr1 = compute_contravariant_dark_observability_ci(O_del, C_vis, fit1["Xc"], fit1["Sigma"], fit1["boot_indices"], extra_cov_term=C_reach, blend_alpha=0.1)
        cr2 = compute_contravariant_dark_observability_ci(O_del_g, C_vis_g, fit2["Xc"], fit2["Sigma"], fit2["boot_indices"], extra_cov_term=C_reach_g, blend_alpha=0.1)
        self.assertLess(abs(cr1["lam_dark_top"] - cr2["lam_dark_top"]) / cr1["lam_dark_top"], 1e-11)

        # Supported-subspace Mahalanobis distance & leakage must be GL_6-invariant!
        dh = rng.normal(size=d)
        d1 = intrinsic_supported_distance_and_leakage(dh, fit1, O_probe=O_del, C_reach=C_reach)
        d2 = intrinsic_supported_distance_and_leakage(G @ dh, fit2, O_probe=O_del_g, C_reach=C_reach_g)
        self.assertLess(abs(d1["intrinsic_dist"] - d2["intrinsic_dist"]) / max(d1["intrinsic_dist"], 1e-12), 1e-11)
        self.assertLess(abs(d1["unsupported_leakage_rel"] - d2["unsupported_leakage_rel"]), 1e-11)

        # FC-5 trap: Moore-Penrose pseudoinverse MUST fail GL_6 covariance on rank-3 Sigma!
        pinv1 = np.linalg.pinv(fit1["Sigma_supp"], rcond=1e-10)
        pinv2 = np.linalg.pinv(fit2["Sigma_supp"], rcond=1e-10)
        expected_cov_pinv = G_inv.T @ pinv1 @ G_inv
        rel_fc5 = float(np.linalg.norm(pinv2 - expected_cov_pinv) / np.linalg.norm(expected_cov_pinv))
        self.assertGreater(rel_fc5, 0.25)

    def test_all_17_gauge_whir_02_statement_vectors(self) -> None:
        summary = run_vectors()
        self.assertTrue(summary["all_matched"])
        self.assertTrue(summary["all_15_mandatory_covered"])
        self.assertEqual(summary["total_vectors"], 17)

    def test_saved_cohorts_a_b_c_and_evalmath_preflights_valid(self) -> None:
        # Cohort A (PKNT III)
        ca = json.loads((HERE / "cohort_a_pknt3_results.json").read_text(encoding="utf-8"))
        self.assertEqual(ca["independent_model_seeds"], 4)
        self.assertLess(ca["four_strategy_gauge_audit"]["gl2_unimodular_shear"]["max_rel_err_supported_subspace"], 1e-11)
        self.assertLess(ca["four_strategy_gauge_audit"]["gl2_unimodular_shear"]["max_rel_err_covariant_reg"], 1e-11)
        self.assertGreater(ca["four_strategy_gauge_audit"]["gl2_unimodular_shear"]["max_rel_err_ad_hoc_ridge"], 1.0)
        self.assertEqual(ca["predictive_opposite_cue_conflict_audit"]["identity_ref"]["total_pairs"], 192)
        self.assertEqual(ca["predictive_opposite_cue_conflict_audit"]["identity_ref"]["total_verified_conflicts"], 5)

        # Cohort B (16 trained RNN/GRU seeds)
        cb = json.loads((HERE / "cohort_b_eval_results.json").read_text(encoding="utf-8"))
        s16 = cb["summary_all_16_seeds"]
        self.assertEqual(s16["n_independent_model_seeds"], 16)
        self.assertEqual(s16["visit_calibration_summary"]["visit_1"]["seeds_rank_deficient_full"], 16)
        self.assertLess(s16["gauge_invariance_across_seeds"]["intrinsic_max_rel_err"], 1e-9)
        self.assertLess(s16["gauge_invariance_across_seeds"]["intrinsic_ci95_lower_max_rel_err"], 1e-9)
        self.assertLess(s16["gauge_invariance_across_seeds"]["covariant_reg_max_rel_err"], 1e-9)
        self.assertGreater(s16["gauge_invariance_across_seeds"]["euclidean_max_rel_err"], 50.0)
        self.assertGreater(s16["gauge_invariance_across_seeds"]["ad_hoc_ridge_max_rel_err"], 20.0)
        self.assertGreater(s16["gauge_invariance_across_seeds"]["fc5_moore_penrose_median_rel_err"], 0.5)

        # Official EvalMath preflight outputs present and well-formed
        pf_s16 = json.loads((HERE / "evalmath_seed16_preflight_output.json").read_text(encoding="utf-8"))
        pf_r64 = json.loads((HERE / "evalmath_root64_preflight_output.json").read_text(encoding="utf-8"))
        self.assertEqual(pf_s16["schema"], "EvalMath/mechinterp-power-report/v2")
        self.assertEqual(pf_s16["pilot_worlds"], 16)
        self.assertEqual(pf_r64["schema"], "EvalMath/mechinterp-power-report/v2")
        self.assertEqual(pf_r64["pilot_worlds"], 64)

        # Cohort C (read-only mature Nanbeige looped-model receipts)
        cc = json.loads((HERE / "cohort_c_mature_receipt_results.json").read_text(encoding="utf-8"))
        self.assertTrue(cc["read_only_replication"])
        self.assertFalse(cc["retraining_or_new_inference"])
        self.assertEqual(cc["intrinsic_observer_verdict_n11_roots"]["false_acceptance_roots"], 0)
        self.assertEqual(cc["intrinsic_observer_verdict_n11_roots"]["calibrated_unknown_roots"], 11)
        self.assertEqual(cc["intrinsic_observer_verdict_n11_roots"]["verdict_code"], "UNKNOWN_MISSING_CALIBRATION_METRIC_TENSOR")
        self.assertLess(cc["sensitivity_tangent_breakdown_n8_roots"]["median_tangent_linearity_ratio_L4"], 0.35)


if __name__ == "__main__":
    unittest.main()
