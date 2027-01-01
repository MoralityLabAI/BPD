#!/usr/bin/env python3
"""Unit tests for BD-EXIT-01 cohort firewall, compute billing, non-triviality gates, and statistics."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from evaluate_confirm import (  # noqa: E402
    check_non_triviality,
    fixed_depth_interpolated_metrics,
    holm_bonferroni,
    paired_root_bootstrap_and_wilcoxon,
)
from extract_trajectories_and_jvp import ARM_LADDERS  # noqa: E402
from fit_and_freeze_policies import clopper_pearson_ucb, simulate_threshold_policy  # noqa: E402
from tasks import FAMILIES, FALSE_CONVERGENCE_FAMILIES, generate_bd_exit_cohorts  # noqa: E402


class TestBDExit01(unittest.TestCase):
    def test_cohort_disjointness_and_firewall(self) -> None:
        out = generate_bd_exit_cohorts()
        man = out["manifest"]
        self.assertEqual(man["firewall"]["sealed_reads"], 0)
        self.assertTrue(man["disjoint_entity_pools_per_split"])
        self.assertEqual(len(man["families"]), 5)
        self.assertEqual(set(FALSE_CONVERGENCE_FAMILIES), {
            "F2_kv_late_overwrite",
            "F4_lineage_revocation_override",
            "F5_kv_double_flip",
        })
        seen_hashes: set[str] = set()
        for sp, rlist in out["splits"].items():
            for r in rlist:
                p0, p1 = r["plays"]["orig"], r["plays"]["cf"]
                self.assertNotEqual(p0["gt_label"], p1["gt_label"], f"CF polarity failed on {r['root_id']}")
                self.assertNotIn(p0["prompt_sha256"], seen_hashes)
                self.assertNotIn(p1["prompt_sha256"], seen_hashes)
                seen_hashes.add(p0["prompt_sha256"])
                seen_hashes.add(p1["prompt_sha256"])

    def test_non_triviality_gates_disqualify_trivial_policies(self) -> None:
        gates = {
            "min_mean_net_saved_visits": 2.0,
            "max_early_exit_rate": 0.95,
            "min_early_exit_rate": 0.05,
            "min_exit_visit_std": 1.0,
        }
        # All-continue (trivial!) -> MUST be disqualified
        all_cont = {"mean_net_saved": 0.0, "early_exit_rate": 0.0, "exit_visit_std": 0.0}
        self.assertFalse(check_non_triviality(all_cont, gates)["passed"])
        # All-exit (trivial!) -> MUST be disqualified
        all_exit = {"mean_net_saved": 20.0, "early_exit_rate": 1.0, "exit_visit_std": 0.0}
        self.assertFalse(check_non_triviality(all_exit, gates)["passed"])
        # Genuine adaptive -> MUST pass
        adaptive = {"mean_net_saved": 8.4, "early_exit_rate": 0.55, "exit_visit_std": 6.2}
        self.assertTrue(check_non_triviality(adaptive, gates)["passed"])

    def test_exact_jvp_compute_billing(self) -> None:
        ladder = ARM_LADDERS["30m_q1_ord"]
        n_plays = 4
        n_steps = len(ladder)
        # Play 0 exits at step 0 (1 eval, gross=20), Play 1 at step 2 (3 evals, gross=12),
        # Play 2 at full depth (5 evals, gross=0), Play 3 at step 4 (5 evals, gross=4)
        scores = np.array([
            [0.9, 0.9, 0.9, 0.9, 0.9],
            [0.1, 0.2, 0.8, 0.9, 0.9],
            [0.1, 0.1, 0.1, 0.1, 0.1],
            [0.1, 0.1, 0.1, 0.1, 0.7],
        ], dtype=np.float64)
        data = {
            "pred_exit": np.ones((n_plays, n_steps), dtype=np.int32),
            "gt_label": np.ones((n_plays,), dtype=np.int32),
            "seq_len": np.array([160, 160, 160, 160], dtype=np.int32),
        }
        sim = simulate_threshold_policy(scores, tau=0.5, data=data, ladder=ladder, jvp_dirs=3)
        # 24 / 160 = 0.15 visits per eval!
        expected_ovh = np.array([1 * 0.15, 3 * 0.15, 5 * 0.15, 5 * 0.15])
        expected_gross = np.array([20.0, 12.0, 0.0, 4.0])
        np.testing.assert_allclose(sim["overhead"], expected_ovh, atol=1e-9)
        np.testing.assert_allclose(sim["net_saved"], expected_gross - expected_ovh, atol=1e-9)

    def test_clopper_pearson_ucb(self) -> None:
        # Exact analytic value for k=0, n=60, delta=0.10: 1 - 0.10^(1/60)
        expected = 1.0 - (0.10 ** (1.0 / 60.0))
        self.assertAlmostEqual(clopper_pearson_ucb(0, 60, delta=0.10), expected, places=6)
        self.assertEqual(clopper_pearson_ucb(60, 60, delta=0.10), 1.0)
        self.assertLess(clopper_pearson_ucb(1, 60, delta=0.10), clopper_pearson_ucb(3, 60, delta=0.10))

    def test_fixed_depth_interpolation_and_holm(self) -> None:
        ladder = ARM_LADDERS["30m_q1_ord"]
        n_plays = 10
        pred_exit = np.zeros((n_plays, len(ladder)), dtype=np.int32)
        pred_exit[:, -1] = 1
        pred_exit[:, -2] = 1  # step 4 (gross_saved=4) has 100% match
        # step 3 (gross_saved=8) has 0% match -> midpoint target=6.0 MUST yield 50% match!
        data = {
            "pred_exit": pred_exit,
            "gt_label": np.ones(n_plays, dtype=np.int32),
            "plays": [{"family": FAMILIES[i % 5]} for i in range(n_plays)],
        }
        fd = fixed_depth_interpolated_metrics(6.0, data, ladder)
        self.assertAlmostEqual(fd["exact_preservation"], 0.5, places=6)

        adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.20})
        self.assertAlmostEqual(adj["a"], 0.03, places=6)
        self.assertAlmostEqual(adj["b"], 0.08, places=6)
        self.assertAlmostEqual(adj["c"], 0.20, places=6)

        st = paired_root_bootstrap_and_wilcoxon(np.ones(20), np.zeros(20), n_boot=500)
        self.assertEqual(st["mean_delta"], 1.0)
        self.assertEqual(st["ci95_lo"], 1.0)

    def test_preregistration_exists_and_clean(self) -> None:
        prereg_p = HERE / "PREREGISTRATION.json"
        self.assertTrue(prereg_p.is_file())
        pr = json.loads(prereg_p.read_text(encoding="utf-8"))
        self.assertFalse(pr["confirm_split_touched_before_lock"])
        self.assertEqual(pr["cohort_manifest"]["firewall"]["sealed_reads"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
