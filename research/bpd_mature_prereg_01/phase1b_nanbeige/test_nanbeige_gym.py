"""CPU unit tests for Phase 1b Nanbeige4.3-3B recurrent backbone and runner."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
GYM_DIR = HERE.parent / "gym"
for p in (str(HERE), str(GYM_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import nanbeige_backbone as nb  # noqa: E402
import nanbeige_runner as nr  # noqa: E402


class NanbeigeGymTests(unittest.TestCase):
    def test_loop_norm_and_observer_zero_mutation(self):
        torch.manual_seed(11)
        m = nb.TiedNanbeigeModel(
            vocab_size=64, dim=32, num_layers=2, num_loops=2, n_heads=4, n_kv_heads=2,
            head_dim=8, ff_dim=64, max_seq_len=64, dtype=torch.float32, adapter_rank=4,
            skip_loop_final_norm=False, grad_checkpoint=False,
        )
        self.assertEqual(len(nb.all_visits(m.num_layers, m.num_loops)), 4)
        inp = torch.randint(0, 64, (1, 12))
        obs = nb.ReadOnlyVisitObserver(m.num_layers)
        l_ref, _ = m.forward_logits(inp, num_loops=2)
        l_obs, _ = m.forward_logits(inp, num_loops=2, observer=obs, capture_pos=11)
        self.assertEqual(float((l_ref - l_obs).abs().max().item()), 0.0)
        self.assertFalse(obs.writes_enabled)
        self.assertFalse(obs.in_decision_path)
        self.assertEqual(len(obs.trace_features()), 6)
        # Verify skip_loop_final_norm=False actually applies norm after loop 0
        m_skip = nb.TiedNanbeigeModel(
            vocab_size=64, dim=32, num_layers=2, num_loops=2, n_heads=4, n_kv_heads=2,
            head_dim=8, ff_dim=64, max_seq_len=64, dtype=torch.float32, adapter_rank=None,
            skip_loop_final_norm=True, grad_checkpoint=False,
        )
        m_skip.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("loras.")}, strict=False)
        l_skip, _ = m_skip.forward_logits(inp, num_loops=2)
        self.assertGreater(float((l_ref - l_skip).abs().max().item()), 1e-4)

    def test_tiny_cpu_phase1b_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "p1b_smoke"
            rc = nr.main([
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
            data = json.loads((out_dir / "phase1b_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(data["heldout_and_confirm_sealed"])
            self.assertIn("not_enabled", data["fuse_status"])
            self.assertEqual(set(data["arms_evaluation"].keys()), set(nr.ARMS))
            self.assertEqual(data["arms_evaluation"]["A3_bpd_informed"]["axis3_heldout_projects"]["status"], "SEALED_IN_PHASE1B")


if __name__ == "__main__":
    unittest.main()
