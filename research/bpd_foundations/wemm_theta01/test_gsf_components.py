"""Regression checks for BPD component masks and Theta step geometry."""

import unittest

import torch

from research.bpd_foundations.wemm_theta01 import run_gsf_components as m


class GsfComponentTests(unittest.TestCase):
    def test_two_sided_projection_preserves_component_span_and_theta_signal(self):
        components = torch.eye(3)[:, :2]
        theta = torch.tensor([[1.0, 0.0], [0.0, 0.6], [0.0, 0.8]])
        gradient = torch.tensor([2.0, 4.0, 5.0])
        constrained = m.project(gradient, components, theta)
        torch.testing.assert_close(constrained, torch.tensor([2.0, 1.44, 0.0]))
        torch.testing.assert_close(m.project(gradient, components, None), torch.tensor([2.0, 4.0, 0.0]))

    def test_late_and_early_selection_use_different_fit_gradients(self):
        early = torch.arange(32, dtype=torch.float32)
        late = early.flip((0,))
        masks, _ = m.select_masks(torch.eye(32), early, late)
        self.assertEqual(masks["early"].tolist(), list(range(31, 23, -1)))
        self.assertEqual(masks["late"].tolist(), list(range(8)))
        self.assertEqual(len(set(masks["random_a"].tolist())), 8)
        self.assertNotEqual(set(masks["random_a"].tolist()), set(masks["random_b"].tolist()))


if __name__ == "__main__":
    unittest.main()
