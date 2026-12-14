"""Check period-preserving pair shuffles and registered mask selection."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from research.bpd_foundations.wemm_theta01 import run_gsf_localization as m


class GsfLocalizationTests(unittest.TestCase):
    def test_paired_mask_uses_damaged_minus_clean_head_probabilities(self):
        clean = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]])
        damaged = clean.flip(-1)
        trace = SimpleNamespace(clean=SimpleNamespace(logits=clean[:, None, None]), logits=damaged[:, None, None])
        weight = torch.tensor([0.3, 0.1])
        labels = clean.argmax(-1)
        periods = torch.tensor([1, 1, 2, 2])
        features = torch.tensor([[1.0, 0.0], [2.0, 0.0], [1.0, 0.0], [3.0, 0.0]])

        def repair(_target, _trace, proposal):
            return (features * proposal)[:, None, None], None

        with patch.object(m.lesion, "dense_repair", side_effect=repair):
            gradients = m.selection_gradients(None, trace, weight, labels, periods)
        expected = (features * (damaged.softmax(-1) - clean.softmax(-1))).mean(0)
        torch.testing.assert_close(gradients["paired"], expected)
        self.assertFalse(torch.equal(gradients["paired"], gradients["shuffle_a"]))

    def test_both_shams_break_pairs_within_each_period(self):
        periods = torch.tensor([1, 2] * 32)
        first = m.rotate_teacher(periods, 1)
        second = m.rotate_teacher(periods, 11)
        for permutation in (first, second):
            self.assertTrue(torch.equal(periods[permutation], periods))
            self.assertTrue(torch.equal(permutation.sort().values, torch.arange(64)))
            self.assertTrue((permutation != torch.arange(64)).all())
        self.assertTrue((first != second).all())

    def test_privileged_support_is_used_only_in_named_known_control(self):
        basis = torch.eye(32)
        gradient = torch.arange(32, dtype=torch.float32)
        masks, _ = m.select_masks(basis, {"task": gradient, "paired": gradient}, [0, 1, 2, 3])
        self.assertEqual(masks["paired"].tolist(), list(range(31, 23, -1)))
        self.assertEqual(masks["task"].tolist(), masks["paired"].tolist())
        self.assertEqual(masks["known"].tolist(), [0, 1, 2, 3, 31, 30, 29, 28])


if __name__ == "__main__":
    unittest.main()
