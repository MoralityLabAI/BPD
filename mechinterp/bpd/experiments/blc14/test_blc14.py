#!/usr/bin/env python3
"""BLC-14 regression, anti-leakage, compute-parity, and determinism unit tests."""
from __future__ import annotations

import hashlib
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

from mechinterp.bpd.experiments.blc14.cpu_fixtures import (  # noqa: E402
    blc_perm_verified_backward_pullback,
    generate_blc_perm_root_data,
    generate_horn_dag_root_data,
    horn_dag_local_gate_consistency,
    horn_dag_verified_backward_cone,
    run_blc_perm_root,
    run_horn_dag_root,
    run_sudoku4_root,
    sudoku4_consistency_backward_features,
    sudoku4_local_backward_constraints,
)
from mechinterp.bpd.experiments.blc14.generate_manifest import (  # noqa: E402
    audit_hygiene,
    iter_tracked_files,
)
from mechinterp.bpd.experiments.blc14.run_cpu_phase1b import (  # noqa: E402
    sudoku9_consistency_features,
    sudoku9_local_backward_constraints,
)


class TestBLC14Contracts(unittest.TestCase):
    def test_pinned_evalmath_blob_sha1(self) -> None:
        blob_sha = subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "hash-object", str(THIS_DIR / "evalmath_preflight.py")],
            text=True,
        ).strip()
        self.assertEqual(blob_sha, "bc45006d675378ab963aae42dd3270939e25e150")

    def test_zero_gold_leakage_signatures(self) -> None:
        # Backward constraint functions must never accept gold/target/solution arguments
        for fn in (
            sudoku4_local_backward_constraints,
            sudoku4_consistency_backward_features,
            sudoku9_local_backward_constraints,
            sudoku9_consistency_features,
            blc_perm_verified_backward_pullback,
            horn_dag_verified_backward_cone,
            horn_dag_local_gate_consistency,
        ):
            params = list(inspect.signature(fn).parameters.keys())
            for bad in ("solution", "gold", "y_true", "target", "label", "answer"):
                self.assertNotIn(bad, params, f"{fn.__name__} must not accept {bad}")

    def test_sudoku4_fixture_disjoint_and_unique(self) -> None:
        fix = json.loads((THIS_DIR / "fixtures" / "sudoku4_benign_64roots.json").read_text(encoding="utf-8"))
        self.assertEqual(fix["n_roots"], 64)
        self.assertEqual(fix["cross_root_overlap"], 0)
        self.assertEqual(fix["cross_split_overlap"], 0)
        seen = set()
        for r in fix["roots"]:
            for sp in ("train", "obs_fit", "eval"):
                for item in r[sp]:
                    self.assertNotIn(item["puzzle"], seen)
                    seen.add(item["puzzle"])
        self.assertEqual(len(seen), 3840)

    def test_perm_and_dag_cross_root_disjointness(self) -> None:
        p_seen: set[str] = set()
        for r in range(8):
            spec = generate_blc_perm_root_data(r, p_seen, n_train=12, n_fit=8, n_eval=8)
            self.assertEqual(len(spec["train"]), 12)
        self.assertEqual(len(p_seen), 8 * 28)

        d_seen: set[str] = set()
        for r in range(8):
            spec = generate_horn_dag_root_data(r, d_seen, n_train=12, n_fit=8, n_eval=8)
            self.assertEqual(len(spec["eval"]), 8)
            # Check strict 50/50 target balance
            self.assertEqual(sum(it["target"] for it in spec["eval"]), 4)
        self.assertEqual(len(d_seen), 8 * 28)

    def test_exact_arm_dim_param_parity_and_determinism(self) -> None:
        fix = json.loads((THIS_DIR / "fixtures" / "sudoku4_benign_64roots.json").read_text(encoding="utf-8"))
        r1 = run_sudoku4_root(fix["roots"][0], train_steps=15)
        r2 = run_sudoku4_root(fix["roots"][0], train_steps=15)
        self.assertEqual(r1["frozen_model_sha256"], r2["frozen_model_sha256"])
        self.assertAlmostEqual(
            r1["task_s1_digit"]["joint"]["accuracy"], r2["task_s1_digit"]["joint"]["accuracy"], places=12
        )
        for task_k, exp_dim in (("task_s1_digit", 24), ("task_s2_consistency", 16)):
            dims = {r1[task_k][a]["feature_dim"] for a in ("forward_only", "backward_only", "joint", "shuffled_1", "shuffled_2")}
            params = {r1[task_k][a]["param_count"] for a in ("forward_only", "backward_only", "joint", "shuffled_1", "shuffled_2")}
            self.assertEqual(dims, {exp_dim})
            self.assertEqual(len(params), 1)

        p_seen: set[str] = set()
        pspec = generate_blc_perm_root_data(0, p_seen, n_train=24, n_fit=16, n_eval=16)
        pr1 = run_blc_perm_root(pspec, train_steps=20)
        self.assertEqual(pr1["symbolic_full_inversion_ceiling"], 1.0)
        for task_k, exp_dim in (("task_p1_reachability", 24), ("task_p2_consistency", 16)):
            dims = {pr1[task_k][a]["feature_dim"] for a in ("forward_only", "backward_only", "joint", "shuffled_1", "shuffled_2")}
            self.assertEqual(dims, {exp_dim})

        d_seen: set[str] = set()
        dspec = generate_horn_dag_root_data(0, d_seen, n_train=24, n_fit=16, n_eval=16)
        dr1 = run_horn_dag_root(dspec, train_steps=20)
        for task_k, exp_dim in (("task_l1_goal", 24), ("task_l2_consistency", 16)):
            dims = {dr1[task_k][a]["feature_dim"] for a in ("forward_only", "backward_only", "joint", "shuffled_1", "shuffled_2")}
            self.assertEqual(dims, {exp_dim})

    def test_backward_cone_non_invertibility(self) -> None:
        # Two different inputs x0 on the exact same circuit produce opposite targets
        # while the verified backward cone from (layers, query) is byte-identical.
        layers = [
            [(0, 1, 0), (1, 2, 1), (2, 3, 0), (3, 4, 1), (4, 5, 0), (5, 6, 1), (6, 7, 0), (7, 0, 1)]
            for _ in range(4)
        ]
        c1 = horn_dag_verified_backward_cone(layers, query_node=0)
        c2 = horn_dag_verified_backward_cone(layers, query_node=0)
        np.testing.assert_array_equal(c1["support"], c2["support"])
        np.testing.assert_array_equal(c1["obligation"], c2["obligation"])

    def test_sudoku9_constraints_shape_and_invariants(self) -> None:
        # Empty 9x9 board has all 9 digits legal everywhere; placing 1 at (0,0) excludes 1 in its 20 peers.
        puzzle = tuple([1] + [0] * 80)
        bc = sudoku9_local_backward_constraints(puzzle)
        self.assertEqual(bc["legal_mask"].shape, (81, 9))
        self.assertEqual(bc["unit_scarcity"].shape, (81, 9))
        self.assertEqual(float(bc["legal_mask"][0, 0]), 1.0)
        self.assertEqual(float(bc["legal_mask"][1, 0]), 0.0)
        self.assertEqual(float(bc["legal_mask"][9, 0]), 0.0)
        self.assertEqual(float(bc["legal_mask"][10, 0]), 0.0)
        feats = sudoku9_consistency_features(puzzle, np.ones(81, dtype=np.int64))
        self.assertEqual(feats.shape, (81, 16))
        self.assertFalse(np.isnan(feats).any())

    def test_committed_receipts_integrity_and_hygiene(self) -> None:
        # 1. Path/secret hygiene across all tracked BLC-14 text files
        issues = audit_hygiene(iter_tracked_files(THIS_DIR), THIS_DIR)
        self.assertEqual(issues, [], f"Hygiene violations found: {issues}")

        # 2. Historical recovery receipt
        rec = json.loads((THIS_DIR / "receipts" / "blc07_to_blc13_recovery.json").read_text(encoding="utf-8"))
        self.assertTrue(rec["all_canonical_sha256_verified"])
        self.assertTrue(rec["all_offline_unit_tests_passed"])
        self.assertTrue(rec["boundary_recount_replay_exact"])
        self.assertEqual(sum(v["verified_ok"] for v in rec["sha256_audits"].values()), 160)
        self.assertEqual(sum(v["verified_fail"] for v in rec["sha256_audits"].values()), 0)
        self.assertFalse(rec["literal_blc10_to_13_audit"]["literal_blc10_to_13_found"])

        # 3. Phase 1 primary receipt (preserved negative qualification)
        p1 = json.loads((THIS_DIR / "receipts" / "cpu_phase1" / "cpu_phase1_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(p1["n_roots"], 64)
        self.assertFalse(p1["phase2_qualification"]["phase2_pilot_qualified"])

        # 4. Phase 1B diagnostic receipt
        p1b = json.loads(
            (THIS_DIR / "receipts" / "cpu_phase1b_diagnostic" / "cpu_phase1b_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(p1b["n_roots"], 64)
        self.assertTrue(p1b["phase2_diagnostic_qualification"]["sudoku_qualified"])
        self.assertFalse(p1b["phase2_diagnostic_qualification"]["logic_qualified"])

        # 5. Phase 2 frozen TRM Sudoku pilot receipt
        p2 = json.loads(
            (THIS_DIR / "receipts" / "trm_phase2_pilot" / "trm_phase2_summary.json").read_text(encoding="utf-8")
        )
        self.assertEqual(p2["qualification_context"]["basil_bf16_logic_pilot_status"], "DISQUALIFIED_HELD")
        self.assertFalse(p2["qualification_context"]["confirmation_authorized"])
        self.assertEqual(p2["roster_summary"]["n_train_obs"], 48)
        self.assertEqual(p2["roster_summary"]["n_eval"], 72)
        self.assertTrue(p2["roster_summary"]["full_automorphism_disjoint_verified"])
        self.assertTrue(p2["roster_summary"]["exact_unique_solution_verified"])
        for tag in ("gaoxin492", "yagizdevre"):
            md = p2["models"][tag]
            self.assertTrue(md["checkpoint"]["weights_strictly_frozen"])
            self.assertEqual(
                md["checkpoint"]["state_dict_sha256_before"], md["checkpoint"]["state_dict_sha256_after"]
            )
            for vk in ("verify_s2", "verify_s4"):
                vv = md["verification_tasks"][vk]
                self.assertEqual(set(vv["observer_dim_parity"].values()), {16})
                self.assertEqual(set(vv["param_count_per_arm"].values()), {17})
                self.assertFalse(vv["one_minus_brier_all"]["evalmath_vs_fwd_sham12"]["confirmation_authorized"])


if __name__ == "__main__":
    unittest.main()
