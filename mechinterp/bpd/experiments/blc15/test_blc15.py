#!/usr/bin/env python3
"""BLC-15 regression, anti-leakage, Theorem 1 identity, counterexample, receipt-integrity & hygiene tests."""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import torch

torch.set_num_threads(1)

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mechinterp.bpd.experiments.blc15.compute_accounting import budgeted_sudoku9_mrv_solve  # noqa: E402
from mechinterp.bpd.experiments.blc15.cpu_suites import (  # noqa: E402
    evaluate_five_arms_projection,
    graph_3color_1hop_mask,
    latin6_1hop_mask,
    logic_csp_1hop_mask,
    sudoku9_fast_m1_mask,
)
from mechinterp.bpd.experiments.blc15.evaluate_analytical_gate import route_analytical_th12  # noqa: E402
from mechinterp.bpd.experiments.blc15.generate_manifest import audit_hygiene, iter_tracked_files  # noqa: E402


class TestBLC15Contracts(unittest.TestCase):
    def test_pinned_evalmath_blob_sha1(self) -> None:
        blob_sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "hash-object", str(THIS_DIR / "evalmath_preflight.py")],
            text=True,
        ).strip()
        self.assertEqual(blob_sha, "bc45006d675378ab963aae42dd3270939e25e150")

    def test_zero_gold_leakage_signatures(self) -> None:
        for fn in (
            sudoku9_fast_m1_mask,
            logic_csp_1hop_mask,
            latin6_1hop_mask,
            graph_3color_1hop_mask,
            budgeted_sudoku9_mrv_solve,
            route_analytical_th12,
        ):
            params = list(inspect.signature(fn).parameters.keys())
            for bad in ("solution", "gold", "y_true", "target", "label", "answer"):
                self.assertNotIn(bad, params, f"{fn.__name__} must not accept {bad}")

    def test_theorem1_identities_and_zero_harm(self) -> None:
        rng = np.random.default_rng(12345)
        probs_s, probs_n, masks, ys = [], [], [], []
        for _ in range(8):
            m = np.zeros((10, 6), dtype=np.float64)
            y = np.zeros(10, dtype=np.int64)
            for i in range(10):
                cands = rng.choice(6, size=3, replace=False)
                m[i, cands] = 1.0
                y[i] = int(cands[0])
            l1 = rng.normal(0.0, 1.0, size=(10, 6))
            l2 = rng.normal(0.0, 1.0, size=(10, 6))
            p1 = np.exp(l1 - l1.max(axis=1, keepdims=True))
            p1 /= p1.sum(axis=1, keepdims=True)
            p2 = np.exp(l2 - l2.max(axis=1, keepdims=True))
            p2 /= p2.sum(axis=1, keepdims=True)
            probs_s.append(p1)
            probs_n.append(p2)
            masks.append(m)
            ys.append(y)
        res = evaluate_five_arms_projection(
            probs_s, probs_n, masks, ys, [0.5] * 8, [1.0] * 8, seed=99
        )
        self.assertTrue(res["diagnostics"]["zero_harm_monotonicity_verified"])
        self.assertLess(res["diagnostics"]["delta_nll_abs_err"], 1e-12)
        self.assertGreaterEqual(res["diagnostics"]["delta_same"], 0.0)
        self.assertLessEqual(res["diagnostics"]["delta_same"], res["gold_free_observables"]["v_c"] + 1e-12)

    def test_analytical_gate_abstains_at_zero_violation(self) -> None:
        self.assertEqual(route_analytical_th12(0.0, 0.99), "forward_only")
        self.assertEqual(route_analytical_th12(0.02, 0.50), "forward_only")
        self.assertEqual(route_analytical_th12(0.25, 0.35), "joint")

    def test_counterexamples_and_compute_accounting_receipts(self) -> None:
        ce = json.loads((THIS_DIR / "receipts" / "counterexamples_verified.json").read_text(encoding="utf-8"))
        self.assertTrue(ce["all_assertions_passed"])
        self.assertTrue(ce["ce1_consistency_insufficient"]["ce1c_sudoku9_s4_stalled"]["passes_1round_g_prop_without_conflict"])
        self.assertEqual(ce["ce1_consistency_insufficient"]["ce1c_sudoku9_s4_stalled"]["global_solution_count_if_committed"], 0)
        self.assertEqual(ce["ce2_redundancy_and_theorem1"]["redundant_internalized_case"]["v_c"], 0.0)
        self.assertEqual(ce["ce2_redundancy_and_theorem1"]["redundant_internalized_case"]["delta_same_empirical"], 0.0)
        self.assertTrue(ce["ce3_soft_prior_harm_and_substitution"]["ce3a_pointwise_soft_prior_harm"]["ratio_check_w_over_p"]["theorem3_flip_condition_holds"])
        self.assertEqual(ce["ce3_soft_prior_harm_and_substitution"]["ce3b_weak_model_substitution"]["winner"], "backward_only")
        for row in ce["ce4_cold_vs_amortized_inverse_table"]["benchmarks"]:
            self.assertEqual(row["cold_winner_single_query"], "forward_only")
            self.assertGreater(row["q_star_composed_beats_fwd"], 1)

        ca = json.loads((THIS_DIR / "receipts" / "compute_accounting.json").read_text(encoding="utf-8"))
        self.assertTrue(ca["sudoku9_cpu_costs"]["mrv_exact_wbprop"]["solved_exact"])
        self.assertFalse(ca["sudoku9_cpu_costs"]["mrv_cap50_s4_inkala"]["solved_exact"])
        self.assertGreater(ca["perm_s64_d8_amortization_curve"]["q_star_break_even"], 10)

    def test_cpu_suite_and_analytical_gate_receipts(self) -> None:
        cs = json.loads((THIS_DIR / "receipts" / "cpu_suite" / "cpu_suite_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(cs["total_independent_roots"], 384)
        self.assertEqual(cs["n_roots_per_family"], 64)
        for fname in ("sudoku9_unseen", "logic_csp_unseen", "heldout_latin6_csp", "heldout_graph_3color"):
            f = cs["families"][fname]
            op = f["oos_competence_deficit_prediction"]
            self.assertTrue(op["theorem1_zero_harm_all_roots"])
            self.assertLess(op["theorem1_delta_nll_max_abs_err"], 1e-12)
            self.assertGreater(op["vc_vs_delta_same"]["spearman_rho"], 0.85)
            self.assertGreater(op["vc_vs_delta_joint_minus_fwd"]["spearman_rho"], 0.70)
            self.assertFalse(f["evalmath"]["conditional_policy_vs_fwd"]["confirmation_authorized"])

        ag = json.loads((THIS_DIR / "receipts" / "cpu_suite" / "analytical_vs_ridge_gate.json").read_text(encoding="utf-8"))
        self.assertEqual(ag["fitted_parameters"], 0)
        for fname in ("sudoku9_unseen", "heldout_latin6_csp", "heldout_graph_3color"):
            fx = ag["families"][fname]
            self.assertGreater(fx["means"]["analytical_th12_policy"], fx["means"]["always_forward"])
            self.assertGreater(fx["means"]["analytical_th12_policy"], fx["means"]["always_joint"])

    def test_trm_heldout_receipts_and_hygiene(self) -> None:
        issues = audit_hygiene(iter_tracked_files(THIS_DIR), THIS_DIR)
        self.assertEqual(issues, [], f"Hygiene violations: {issues}")

        trm = json.loads((THIS_DIR / "receipts" / "trm_heldout" / "trm_heldout_summary.json").read_text(encoding="utf-8"))
        self.assertFalse(trm["confirmation_authorized"])
        self.assertEqual(trm["roster_summary"]["start_row"], 15000)
        self.assertTrue(trm["roster_summary"]["full_automorphism_disjoint_verified"])
        self.assertTrue(trm["roster_summary"]["exact_unique_solution_verified"])
        for tag in ("gaoxin492", "yagizdevre"):
            md = trm["models"][tag]
            self.assertTrue(md["checkpoint"]["weights_strictly_frozen"])
            self.assertEqual(md["checkpoint"]["state_dict_sha256_before"], md["checkpoint"]["state_dict_sha256_after"])
            for s in (1, 2, 4):
                m1r = md["regimes"][f"m1_s{s}"]
                self.assertEqual(m1r["mean_v_c"], 0.0)
                self.assertGreaterEqual(m1r["abstention_rate"], 0.95)
                self.assertLess(m1r["zeroshot_prediction"]["theorem1_delta_nll_max_abs_err"], 1e-12)
                self.assertEqual(m1r["evalmath"]["joint_vs_forward_only"]["pilot_observation"], "NO_POSITIVE_PILOT_SIGNAL")
                self.assertFalse(m1r["evalmath"]["joint_vs_forward_only"]["confirmation_authorized"])


if __name__ == "__main__":
    unittest.main()
