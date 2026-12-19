"""Hygiene, non-isomorphism, zero-leakage, and pinned-EvalMath unit tests for BPD-CYBORG-03."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parents[1]
REPO_ROOT = HERE.parents[1]
LVMI02_DIR = REPO_ROOT / "research" / "lean_mechinterp" / "lvmi02"
CYBORG01_DIR = REPO_ROOT / "research" / "bpd-cyborg-01"
CYBORG02_DIR = REPO_ROOT / "research" / "bpd-cyborg-02"
for p in (str(HERE), str(LVMI02_DIR), str(CYBORG01_DIR), str(CYBORG02_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import calibration as cyb2_cal  # noqa: E402
import evaluate_cyborg as cyb1_eval  # noqa: E402
import interface_24d as io24  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402
import transport as lvmi_transport  # noqa: E402


class Cyborg03HygieneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = io24.load_frozen_cyborg01_tied_bundle()
        cls.frozen_fsm = programs.BoundedFSMProgram(cls.bundle["bounded_fsm"])
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / "seed_101" / "final" / "model.json"
        cls.sample_mdl = json.loads(mp.read_text(encoding="utf-8"))

    def test_01_disjoint_calibration_prefixes_and_balanced_buckets(self) -> None:
        dev_ops = set(lvmi_task.DEV_OPS)
        fit_ops = set(lvmi_task.TRANSPORT_FIT_OPS)
        primary_set = set(cyb1_eval.PRIMARY_PREFIXES_32)
        for bank, expected_count in ((io24.CAL_PREFIXES_8, 2), (io24.CAL_PREFIXES_16, 4), (io24.CAL_PREFIXES_32, 8)):
            io24.assert_disjoint_calibration_prefixes(bank)
            for p in bank:
                self.assertNotIn(p, primary_set)
                self.assertNotIn(p[2], dev_ops)
                self.assertNotIn(p[3], dev_ops)
                self.assertIn(p[2], fit_ops)
                self.assertIn(p[3], fit_ops)
            _, meta = io24.calibrate_24d_io(self.sample_mdl, self.frozen_fsm, bank)
            self.assertFalse(meta["empty_bucket_fallback"])
            self.assertEqual(meta["bucket_counts_v2"], [expected_count] * 4)
            self.assertEqual(meta["bucket_counts_v3"], [expected_count] * 4)

    def test_02_calibration_freezes_rules_and_never_queries_head(self) -> None:
        cal_clean, meta_clean = io24.calibrate_24d_io(self.sample_mdl, self.frozen_fsm, io24.CAL_PREFIXES_16)
        corrupted = copy.deepcopy(self.sample_mdl)
        corrupted["head_weight"] = [[999999 * ((-1) ** (i + j)) for j in range(len(row))] for i, row in enumerate(corrupted["head_weight"])]
        corrupted["head_bias"] = [-999999 for _ in corrupted["head_bias"]]
        cal_corrupt, meta_corrupt = io24.calibrate_24d_io(corrupted, self.frozen_fsm, io24.CAL_PREFIXES_16)
        self.assertEqual(cal_clean.centroids_v1_2d, self.frozen_fsm.centroids_2d)
        self.assertEqual(cal_clean.transition_table, self.frozen_fsm.transition_table)
        self.assertEqual(cal_clean.prototypes_v2_24d, cal_corrupt.prototypes_v2_24d)
        self.assertEqual(cal_clean.prototypes_v3_24d, cal_corrupt.prototypes_v3_24d)
        self.assertEqual(cal_clean.v3_input_centroids_24d, cal_clean.prototypes_v2_24d)
        self.assertFalse(meta_clean["oracle_labels_used"])
        self.assertFalse(meta_clean["readout_head_queried"])
        self.assertFalse(meta_corrupt["readout_head_queried"])

    def test_03_full_24d_replacement_zero_complement_leakage_both_visits(self) -> None:
        cal_io, _ = io24.calibrate_24d_io(self.sample_mdl, self.frozen_fsm, io24.CAL_PREFIXES_16)
        p = cyb1_eval.PRIMARY_PREFIXES_32[0]
        h1 = lvmi_model.visit1_state(self.sample_mdl, p[:3])
        h2 = lvmi_model.step_visit(self.sample_mdl, h1, p[3], 1)

        # Destroy the native block completely for replaced Visit 3 -> logits must remain bit-identical!
        destroyed = copy.deepcopy(self.sample_mdl)
        for k in ("attention_weight", "mlp_in_weight", "mlp_out_weight"):
            destroyed["blocks"][0][k] = [[0 for _ in row] for row in destroyed["blocks"][0][k]]
        for k in ("attention_bias", "mlp_in_bias", "mlp_out_bias"):
            destroyed["blocks"][0][k] = [0 for _ in destroyed["blocks"][0][k]]

        v2_24 = lvmi_transport.flatten_persistent(h2)
        for op3 in lvmi_task.DEV_OPS:
            op3_i = lvmi_task.OP_INDEX[op3]
            h3_rep = programs.unflatten_persistent(cal_io.predict_v3_24d(v2_24, op3_i))
            self.assertEqual(lvmi_model.head_logits(self.sample_mdl, h3_rep), lvmi_model.head_logits(destroyed, h3_rep))
            # Token 2 must be zeroed (0% non-persistent leakage)
            self.assertEqual(h3_rep[2], [0] * lvmi_task.D_MODEL)

    def test_04_wrong_rules_mathematically_non_isomorphic(self) -> None:
        t_true = self.frozen_fsm.transition_table
        # Confirm CYBORG-02's old (T+1)%4 WAS output-relabel-isomorphic
        t_old = cyb2_cal.make_wrong_rules_fsm(self.frozen_fsm).transition_table
        self.assertTrue(io24.is_output_relabel_isomorphic(t_true, t_old))

        # Prove BOTH CYBORG-03 wrong-rule tables are NOT output-relabel NOR joint-state-relabel isomorphic!
        t_swap = io24.make_wrong_rules_swap_ops_fsm(self.frozen_fsm).transition_table
        t_shift = io24.make_wrong_rules_row_shift_fsm(self.frozen_fsm).transition_table
        self.assertFalse(io24.is_output_relabel_isomorphic(t_true, t_swap))
        self.assertFalse(io24.is_joint_state_relabel_isomorphic(t_true, t_swap))
        self.assertFalse(io24.is_output_relabel_isomorphic(t_true, t_shift))
        self.assertFalse(io24.is_joint_state_relabel_isomorphic(t_true, t_shift))

    def test_05_pinned_evalmath_sha256_and_strict_cohort_disjointness(self) -> None:
        planner = LVMI02_DIR / "vendor" / "evalmath_preflight.py"
        got_sha = hashlib.sha256(planner.read_bytes()).hexdigest()
        self.assertEqual(got_sha, "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602")
        reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
        fresh = set(reg["fresh_tied_roots"]["seeds"])
        self.assertEqual(len(fresh), 64)
        prior = set(range(10, 18)) | set(range(101, 113)) | set(range(301, 365))
        self.assertTrue(fresh.isdisjoint(prior))

    def test_06_single_exposed_root_eval_smoke(self) -> None:
        import run_cyborg03
        c2o = list(self.bundle["diagnostic_only_oracle_alignment"]["cluster_to_oracle_state"])
        rec = run_cyborg03.evaluate_one_tied_root(
            self.sample_mdl,
            self.frozen_fsm,
            io24.make_wrong_rules_swap_ops_fsm(self.frozen_fsm),
            io24.make_wrong_rules_row_shift_fsm(self.frozen_fsm),
            c2o,
            programs.generate_sham_permutations_24d(),
            seed=101,
        )
        self.assertTrue(rec["visit2_full_24d"]["all_sham_doses_exactly_matched"])
        self.assertTrue(rec["visit3_direct_full_24d"]["all_sham_doses_exactly_matched"])
        self.assertEqual(rec["visit2_full_24d"]["fsm_cal_24d_io_n16"]["rev_sim_correct"], 32)
        self.assertEqual(rec["visit3_direct_full_24d"]["fsm_cal_24d_io_n16"]["rev_sim_correct"], 32)
        self.assertEqual(rec["visit3_direct_full_24d"]["fsm_both_v2_v3_n16"]["rev_sim_correct"], 32)


if __name__ == "__main__":
    unittest.main()
