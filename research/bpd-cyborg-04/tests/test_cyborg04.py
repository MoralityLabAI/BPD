"""Pre-readout hygiene, disjointness, non-isomorphism, zero-leakage, and smoke tests for BPD-CYBORG-04."""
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
CYBORG03_DIR = REPO_ROOT / "research" / "bpd-cyborg-03"
for p in (str(CYBORG02_DIR), str(CYBORG01_DIR), str(LVMI02_DIR), str(CYBORG03_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate_cyborg as cyb1_eval  # noqa: E402
import interface_24d as io24  # noqa: E402
import programs  # noqa: E402
import run_cyborg03 as cyb3  # noqa: E402
import run_preflight  # noqa: E402
import task as lvmi_task  # noqa: E402


class Cyborg04HygieneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
        cls.bundle = io24.load_frozen_cyborg01_tied_bundle()
        cls.frozen_fsm = programs.BoundedFSMProgram(cls.bundle["bounded_fsm"])
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / "seed_101" / "final" / "model.json"
        cls.exposed_mdl = json.loads(mp.read_text(encoding="utf-8"))

    def test_01_seed_disjointness_and_registration_flags(self) -> None:
        self.assertEqual(self.reg["evidence_status"], "sealed_confirmation_cohort")
        self.assertTrue(self.reg["heldout_sealed"])
        self.assertTrue(self.reg["confirmation_authorized"])
        lo, hi = self.reg["confirmation_tied_roots"]["seed_range_inclusive"]
        self.assertEqual((lo, hi), (501, 756))
        seeds = set(range(lo, hi + 1))
        self.assertEqual(len(seeds), 256)
        self.assertEqual(self.reg["confirmation_tied_roots"]["n_roots"], 256)
        for label, (plo, phi) in self.reg["confirmation_tied_roots"]["disjoint_from_inclusive"].items():
            self.assertTrue(seeds.isdisjoint(range(plo, phi + 1)), f"Overlap with {label}")
        self.assertEqual(self.reg["confirmation_gates"]["C3_max_v3_exact_zero_roots"], 8)
        self.assertEqual(self.reg["confirmation_gates"]["C3_secondary_strict_max_v3_exact_zero_roots"], 5)

    def test_02_frozen_artifact_and_evalmath_shas(self) -> None:
        tied_p = CYBORG01_DIR / "results" / "fitted_artifacts" / "tied_artifacts.json"
        io24_p = CYBORG03_DIR / "interface_24d.py"
        evalmath_p = LVMI02_DIR / "vendor" / "evalmath_preflight.py"
        self.assertEqual(hashlib.sha256(tied_p.read_bytes()).hexdigest(), "448175396891866861938b526a6c58aad7571c75bb7931dad7c58bee50aec04b")
        self.assertEqual(self.bundle["bounded_fsm"]["artifact_sha256"], "b6b39ae062d851b2166162658f1844dc549071594b7452b77ae22532a91f6535")
        self.assertEqual(hashlib.sha256(io24_p.read_bytes()).hexdigest(), self.reg["reused_cyborg03_interface_24d_sha256"])
        self.assertEqual(hashlib.sha256(evalmath_p.read_bytes()).hexdigest(), "9b6ce098facb1265b067866a8b9d42902f2f6f85993e23963db9d362016af602")

    def test_03_zero_leakage_calibration_and_no_head_query(self) -> None:
        dev_ops = set(lvmi_task.DEV_OPS)
        fit_ops = set(lvmi_task.TRANSPORT_FIT_OPS)
        primary_set = set(cyb1_eval.PRIMARY_PREFIXES_32)
        for bank, expected_cnt in ((io24.CAL_PREFIXES_8, 2), (io24.CAL_PREFIXES_16, 4), (io24.CAL_PREFIXES_32, 8)):
            io24.assert_disjoint_calibration_prefixes(bank)
            for p in bank:
                self.assertNotIn(p, primary_set)
                self.assertNotIn(p[2], dev_ops)
                self.assertNotIn(p[3], dev_ops)
                self.assertIn(p[2], fit_ops)
                self.assertIn(p[3], fit_ops)
            _, meta = io24.calibrate_24d_io(self.exposed_mdl, self.frozen_fsm, bank)
            self.assertFalse(meta["empty_bucket_fallback"])
            self.assertEqual(meta["bucket_counts_v2"], [expected_cnt] * 4)
            self.assertEqual(meta["bucket_counts_v3"], [expected_cnt] * 4)

        cal_clean, meta_clean = io24.calibrate_24d_io(self.exposed_mdl, self.frozen_fsm, io24.CAL_PREFIXES_16)
        corrupted = copy.deepcopy(self.exposed_mdl)
        corrupted["head_weight"] = [[999999 * ((-1) ** (i + j)) for j in range(len(row))] for i, row in enumerate(corrupted["head_weight"])]
        corrupted["head_bias"] = [-999999 for _ in corrupted["head_bias"]]
        cal_corrupt, meta_corrupt = io24.calibrate_24d_io(corrupted, self.frozen_fsm, io24.CAL_PREFIXES_16)
        self.assertEqual(cal_clean.prototypes_v2_24d, cal_corrupt.prototypes_v2_24d)
        self.assertEqual(cal_clean.prototypes_v3_24d, cal_corrupt.prototypes_v3_24d)
        self.assertFalse(meta_clean["oracle_labels_used"])
        self.assertFalse(meta_clean["readout_head_queried"])
        self.assertFalse(meta_corrupt["readout_head_queried"])

    def test_04_wrong_rules_mathematically_non_isomorphic(self) -> None:
        t_true = self.frozen_fsm.transition_table
        t_swap = io24.make_wrong_rules_swap_ops_fsm(self.frozen_fsm).transition_table
        t_shift = io24.make_wrong_rules_row_shift_fsm(self.frozen_fsm).transition_table
        self.assertFalse(io24.is_output_relabel_isomorphic(t_true, t_swap))
        self.assertFalse(io24.is_joint_state_relabel_isomorphic(t_true, t_swap))
        self.assertFalse(io24.is_output_relabel_isomorphic(t_true, t_shift))
        self.assertFalse(io24.is_joint_state_relabel_isomorphic(t_true, t_shift))

    def test_05_evalmath_spec_truthfulness(self) -> None:
        cyb3_roots = json.loads((CYBORG03_DIR / "results" / "fresh_evaluation.json").read_text(encoding="utf-8"))["roots"]
        s_conf = run_preflight.build_spec(cyb3_roots[:2], "test", "visit2_full_24d", "shared", "0.10", mode="confirmation")
        self.assertTrue(s_conf["heldout_sealed"])
        self.assertFalse(s_conf["pilot_from_development_only"])
        self.assertEqual(s_conf["confirm_units_planned"], 256)
        s_plan = run_preflight.build_spec(cyb3_roots[:2], "test", "visit2_full_24d", "shared", "0.10", mode="planning-from-cyborg03-dev")
        self.assertTrue(s_plan["heldout_sealed"])
        self.assertTrue(s_plan["pilot_from_development_only"])
        self.assertEqual(s_plan["confirm_units_planned"], 256)

    def test_06_single_exposed_root_101_smoke(self) -> None:
        c2o = list(self.bundle["diagnostic_only_oracle_alignment"]["cluster_to_oracle_state"])
        rec = cyb3.evaluate_one_tied_root(
            self.exposed_mdl,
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
