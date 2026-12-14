"""Verify the paired clean-teacher feedback objective and its negative controls."""

import unittest
from unittest.mock import patch

import torch

from research.bpd_foundations.wemm_theta01 import run_gsf_clean_feedback as m


class CleanFeedbackTests(unittest.TestCase):
    def test_clean_kl_gradient_is_student_minus_teacher(self):
        clean = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        log_teacher = clean.log_softmax(-1)
        proposal = torch.tensor([[0.2, -0.1], [0.5, 0.1]])

        def repair(_target, _trace, weight):
            return weight[:, None, None], None

        with patch.object(m.lesion, "dense_repair", side_effect=repair):
            gradient, _ = m.teacher_feedback(None, None, log_teacher)(proposal)
            rotated, _ = m.teacher_feedback(None, None, log_teacher.flip(0))(proposal)
        torch.testing.assert_close(gradient, (proposal.softmax(-1) - clean.softmax(-1)) / 2)
        self.assertFalse(torch.equal(rotated, gradient))
        torch.testing.assert_close(m.kl_loss(clean, log_teacher), torch.tensor(0.0))

    def test_loss_labels_keep_distillation_separate_from_task_nll(self):
        trajectory = {name: {"fit_nll_after": 0.125, "steps": [{"fit_nll_before": 0.25}]} for name in m.ARMS}
        m.label_fit_objectives(trajectory)
        self.assertEqual(trajectory["wemm_task"]["objective"], "next_token_nll")
        self.assertEqual(trajectory["wemm_clean"]["steps"][0]["fit_kl_before"], 0.25)
        self.assertNotIn("fit_nll_after", trajectory["wemm_clean"])


if __name__ == "__main__":
    unittest.main()
