"""Unit tests for BPD-MATURE-PREREG-01 frozen preregistration locks."""
from __future__ import annotations

import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import validate_prereg as vp

HERE = Path(__file__).resolve().parent


class MaturePreregTests(unittest.TestCase):
    def test_committed_bundle_passes(self):
        out = vp.validate_bundle(HERE, check_sums=(HERE / "SHA256SUMS.json").exists())
        self.assertTrue(out["ok"])
        self.assertEqual(out["n_arms"], 4)
        self.assertEqual(out["n_axes"], 5)
        self.assertEqual(out["n_contrasts"], 6)
        self.assertGreaterEqual(out["dev_roots"], 59)
        self.assertGreaterEqual(out["dev_roots_with_reserve"], 93)

    def test_rejects_gpu_unlock_or_floodgates_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for name in ("REGISTRATION.json", "evalmath_preflight_template.json", "evalmath_confirm_template.json"):
                shutil.copy2(HERE / name, td / name)
            reg_p = td / "REGISTRATION.json"
            orig = json.loads(reg_p.read_text(encoding="utf-8"))

            for mutate in (
                lambda d: d.__setitem__("gpu_launch_authorized", True),
                lambda d: d["independent_tracks"]["floodgates"].__setitem__("writes_enabled", True),
                lambda d: d["independent_tracks"]["fuse"].__setitem__("enabled_in_scientific_arms", True),
                lambda d: d["independent_tracks"]["cyborg_functional_equiv_probe"].__setitem__("neural_transfer_claim_allowed", True),
                lambda d: d["preserved_negatives_and_caveats"]["aleph_scope_binding"].__setitem__("held_out_test_sealed", False),
            ):
                bad = copy.deepcopy(orig)
                mutate(bad)
                reg_p.write_text(json.dumps(bad), encoding="utf-8")
                with self.assertRaises(AssertionError):
                    vp.validate_bundle(td)

    def test_rejects_split_overlap_and_zero_preflight_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for name in ("REGISTRATION.json", "evalmath_preflight_template.json", "evalmath_confirm_template.json"):
                shutil.copy2(HERE / name, td / name)
            reg_p = td / "REGISTRATION.json"
            orig = json.loads(reg_p.read_text(encoding="utf-8"))

            bad = copy.deepcopy(orig)
            bad["splits"]["confirm"] = [42050, 42100]
            reg_p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(AssertionError):
                vp.validate_bundle(td)

            bad2 = copy.deepcopy(orig)
            bad2["planned_comparisons"]["contrasts"][0]["preflight_target_effect"] = "0.02"
            reg_p.write_text(json.dumps(bad2), encoding="utf-8")
            with self.assertRaises(AssertionError):
                vp.validate_bundle(td)


if __name__ == "__main__":
    unittest.main()
