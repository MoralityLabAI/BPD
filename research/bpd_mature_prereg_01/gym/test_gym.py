"""CPU unit tests for BPD-MATURE-PREREG-01 gym (tasks, seals, observer, FUSE, end-to-end smoke)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aleph_backbone as ab  # noqa: E402
import runner  # noqa: E402
import tasks  # noqa: E402


class MatureGymTests(unittest.TestCase):
    def test_all_6_families_gold_verifies_and_corruptions_fail(self):
        items = tasks.generate_split_items("smoke_only")
        fams = {it.family for it in items}
        self.assertEqual(fams, set(tasks.ALL_FAMILIES))
        for it in items:
            v = tasks.verify_output(it, it.gold_json + "<|im_end|>")
            self.assertTrue(v["exact_match"], f"gold failed for {it.item_id}: {it.gold_json}")
            self.assertTrue(v["schema_valid"])
            self.assertFalse(v["invalid_action_or_id"])
            self.assertFalse(v["revoked_false_accept"])
            # Malformed JSON must fail schema
            bad = tasks.verify_output(it, "{not json")
            self.assertFalse(bad["schema_valid"])
            self.assertFalse(bad["exact_match"])
            # Revoked ID must trigger revoked_false_accept on strict_json_selection
            if it.family == "strict_json_selection" and it.revoked_ids:
                r = json.dumps({"decision": "allow", "target": it.revoked_ids[0]})
                vr = tasks.verify_output(it, r)
                self.assertTrue(vr["revoked_false_accept"])
                self.assertFalse(vr["exact_match"])

    def test_sealed_splits_fail_closed(self):
        for s in ("heldout_projects", "confirm"):
            with self.assertRaises(PermissionError):
                tasks.generate_split_items(s)
            with self.assertRaises(PermissionError):
                tasks.generate_split_items(s, allow_sealed=True)

    def test_observer_zero_mutation_and_fuse_parity(self):
        torch.manual_seed(7)
        m = ab.TiedAlephModel(vocab_size=64, dim=32, n_heads=2, n_kv_heads=1, shell_ff=64, core_ff=64, max_seq_len=64, adapter_rank=4)
        inp = torch.randint(0, 64, (1, 16))
        obs = ab.ReadOnlyVisitObserver()
        l_ref, _ = m.forward_logits(inp, recurrence_r=2)
        l_obs, _ = m.forward_logits(inp, recurrence_r=2, observer=obs, capture_pos=15)
        self.assertEqual(float((l_ref - l_obs).abs().max().item()), 0.0)
        self.assertFalse(obs.writes_enabled)
        self.assertFalse(obs.in_decision_path)
        self.assertEqual(len(obs.trace_features()), 30)
        fuse_res = ab.check_fuse_parity_step(m, inp)
        self.assertTrue(fuse_res["passed"])
        self.assertFalse(fuse_res["fuse_default_enabled_in_scientific_arms"])

    def test_tiny_cpu_end_to_end_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "smoke_out"
            rc = runner.main([
                "--backend", "tiny_cpu",
                "--out-dir", str(out_dir),
                "--dev-split", "smoke_only",
                "--max-fit-items", "7",
                "--max-dev-items", "7",
                "--bridge-steps", "1",
                "--arm-steps", "1",
                "--max-new-tokens", "2",
                "--bypass-g-comp-for-smoke",
            ])
            self.assertEqual(rc, 0)
            data = json.loads((out_dir / "phase1_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(data["heldout_and_confirm_sealed"])
            self.assertTrue(data["fuse_separate_check"]["passed"])
            self.assertEqual(set(data["arms_evaluation"].keys()), set(runner.ARMS))
            self.assertEqual(data["arms_evaluation"]["A3_bpd_informed"]["axis3_heldout_projects"]["status"], "SEALED_IN_PHASE1")


if __name__ == "__main__":
    unittest.main()
