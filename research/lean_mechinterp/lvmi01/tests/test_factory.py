import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from preflight import build_spec
from replay import make_manifest, verify_manifest
from model import write_json


class FactoryGateTests(unittest.TestCase):
    def test_manifest_detects_changed_and_extra_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.json").write_text("{\"weight\": 1}\n")
            write_json(root / "SHA256SUMS.json", make_manifest(root))
            self.assertEqual(verify_manifest(root)["files_checked"], 1)
            (root / "model.json").write_text("{\"weight\": 2}\n")
            with self.assertRaisesRegex(ValueError, "changed"):
                verify_manifest(root)
            write_json(root / "SHA256SUMS.json", make_manifest(root))
            (root / "extra.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "extra"):
                verify_manifest(root)

    def test_preflight_counts_seeds_and_retains_shams(self):
        summary = {"roots": [
            {"architecture": "tied", "seed": 101, "arm": "state_aux", "kernel_checked": True,
             "interchange_correct": 48, "sham_label_change_correct": [10, 11, 12]},
            {"architecture": "tied", "seed": 101, "arm": "causal_iit", "kernel_checked": True,
             "interchange_correct": 60, "sham_label_change_correct": [16, 18, 20]},
        ]}
        spec = build_spec(summary, "tied")
        self.assertEqual(len(spec["pilot"]), 1)
        self.assertEqual(spec["pilot"][0]["paired_effect"], "3/16")
        self.assertEqual(spec["pilot"][0]["sham_effects"], ["-1/16", "-1/8", "-1/16"])
        self.assertFalse(spec["heldout_sealed"])
        invalid = copy.deepcopy(summary)
        invalid["roots"][0]["kernel_checked"] = False
        with self.assertRaisesRegex(ValueError, "incomplete"):
            build_spec(invalid, "tied")


if __name__ == "__main__":
    unittest.main()
