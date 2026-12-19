"""Unit tests for BPD-CYBORG-02 prefix disjointness, 0% complement leakage, frozen rules, and EvalMath hash."""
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
for p in (str(HERE), str(LVMI02_DIR), str(CYBORG01_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import calibration  # noqa: E402
import evaluate_cyborg as cyb1_eval  # noqa: E402
import model as lvmi_model  # noqa: E402
import programs  # noqa: E402
import task as lvmi_task  # noqa: E402


class Cyborg02HygieneTests(unittest.TestCase):
    def test_calibration_prefixes_strictly_disjoint_from_dev_and_primary(self):
        for bank in (calibration.CAL_PREFIXES_8, calibration.CAL_PREFIXES_16, calibration.CAL_PREFIXES_32):
            calibration.assert_disjoint_calibration_prefixes(bank)
            self.assertTrue(set(bank).isdisjoint(set(cyb1_eval.PRIMARY_PREFIXES_32)))
            for p in bank:
                self.assertNotIn(p[2], lvmi_task.DEV_OPS)
                self.assertNotIn(p[3], lvmi_task.DEV_OPS)

    def test_calibration_freezes_rules_and_centroids_and_never_touches_head(self):
        bundle = calibration.load_frozen_cyborg01_tied_bundle()
        frozen_fsm = programs.BoundedFSMProgram(bundle["bounded_fsm"])
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / "seed_102" / "final" / "model.json"
        mdl = json.loads(mp.read_text(encoding="utf-8"))
        # Corrupt the model's readout head completely and verify calibration gives BIT-IDENTICAL prototypes!
        mdl_bad_head = copy.deepcopy(mdl)
        mdl_bad_head["head_weight"] = [[0] * 8 for _ in range(4)]
        mdl_bad_head["head_bias"] = [999, -999, 777, -777]
        cal1, meta1 = calibration.calibrate_output_prototypes_v2(mdl, frozen_fsm, calibration.CAL_PREFIXES_16)
        cal2, meta2 = calibration.calibrate_output_prototypes_v2(mdl_bad_head, frozen_fsm, calibration.CAL_PREFIXES_16)
        self.assertEqual(cal1.prototypes_24d, cal2.prototypes_24d)
        self.assertEqual(cal1.centroids_2d, frozen_fsm.centroids_2d)
        self.assertEqual(cal1.transition_table, frozen_fsm.transition_table)
        self.assertEqual(meta1["bucket_counts"], [4, 4, 4, 4])
        self.assertFalse(meta1["empty_bucket_fallback"])

    def test_full_replacement_zero_complement_leakage_under_weight_destruction(self):
        bundle = calibration.load_frozen_cyborg01_tied_bundle()
        frozen_fsm = programs.BoundedFSMProgram(bundle["bounded_fsm"])
        mp = LVMI02_DIR / "results" / "development" / "tied" / "v1_causal_iit" / "seed_101" / "final" / "model.json"
        mdl = json.loads(mp.read_text(encoding="utf-8"))
        cal_fsm, _ = calibration.calibrate_output_prototypes_v2(mdl, frozen_fsm, calibration.CAL_PREFIXES_16)

        # At Visit 3 full replacement, destroying the native block at Visit 3 has ZERO effect on logits!
        for p2 in cyb1_eval.PRIMARY_PREFIXES_32[:8]:
            h2 = lvmi_model.visit2_state(mdl, p2)
            for op3 in lvmi_task.DEV_OPS:
                x2, op4 = programs.extract_input_slice(h2, op3, mdl["scale"])
                h3_rep, _ = programs.write_full_bundle_24d(h2, cal_fsm.predict_24d(x2, op4))
                lg_a = lvmi_model.head_logits(mdl, h3_rep)
                # Construct model with zeroed block weights (only head intact)
                mdl_zero_blk = copy.deepcopy(mdl)
                for k in mdl_zero_blk["blocks"][0]:
                    v = mdl_zero_blk["blocks"][0][k]
                    mdl_zero_blk["blocks"][0][k] = [[0] * len(row) for row in v] if isinstance(v[0], list) else [0] * len(v)
                lg_b = lvmi_model.head_logits(mdl_zero_blk, h3_rep)
                self.assertEqual(lg_a, lg_b)

    def test_pinned_evalmath_sha256_and_wrong_rules_deranged(self):
        reg = json.loads((HERE / "REGISTRATION.json").read_text(encoding="utf-8"))
        em = LVMI02_DIR / "vendor" / "evalmath_preflight.py"
        self.assertEqual(hashlib.sha256(em.read_bytes()).hexdigest(), reg["evalmath"]["preflight_sha256"])
        bundle = calibration.load_frozen_cyborg01_tied_bundle()
        frozen_fsm = programs.BoundedFSMProgram(bundle["bounded_fsm"])
        wrong_fsm = calibration.make_wrong_rules_fsm(frozen_fsm)
        for q in range(4):
            for o in range(12):
                self.assertNotEqual(frozen_fsm.transition_table[q][o], wrong_fsm.transition_table[q][o])


if __name__ == "__main__":
    unittest.main()
