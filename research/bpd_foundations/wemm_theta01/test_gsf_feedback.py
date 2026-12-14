"""Regression checks for state and task exposure matching."""

import unittest

import torch

from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as m


class GsfFeedbackTests(unittest.TestCase):
    def test_spherical_write_matches_both_physical_contracts(self):
        states = torch.tensor([[3.0, 4.0, 0.0], [0.0, 0.0, 8.0]])
        proposals = torch.tensor([[3.0, 4.0, 1.0], [1.0, 0.0, 2.0]], requires_grad=True)
        chord = torch.tensor([0.25, 0.25], dtype=torch.float64)
        patched = m.spherical_write(states, proposals, chord)
        torch.testing.assert_close(patched.norm(dim=-1), states.norm(dim=-1), atol=1e-6, rtol=0)
        torch.testing.assert_close((patched - states).norm(dim=-1).double(), chord, atol=1e-6, rtol=0)
        self.assertGreater(float(patched[0, 2].detach()), 0)
        torch.autograd.grad(patched.sum(), proposals)
        with self.assertRaises(ValueError):
            m.spherical_write(states, states, chord)

    def test_delayed_recovery_and_later_corruption_use_clean_early_reference(self):
        bad, good = [-1.0, 1.0], [1.0, -1.0]
        baseline = torch.tensor([[bad, bad, bad, bad], [good, good, good, good]])[:, :, None]
        revised = torch.tensor([[bad, bad, bad, good], [good, good, good, bad]])[:, :, None]
        outcome = m.scores(revised, baseline, torch.zeros(2, dtype=torch.long))
        self.assertEqual(outcome["delayed_recovery"].tolist(), [True, False])
        self.assertEqual(outcome["later_corruption"].tolist(), [False, True])
        self.assertEqual(outcome["recovered"][:, -1].tolist(), [True, False])
        self.assertEqual(outcome["corrupted"][:, -1].tolist(), [False, True])


if __name__ == "__main__":
    unittest.main()
