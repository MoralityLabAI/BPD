"""Check fresh roster construction and separate recovery and corruption counts."""

import unittest
from types import SimpleNamespace

import torch
from torch.func import functional_call

from research.bpd_foundations.wemm_theta01.audit_nan_native_feedback import yes_no
from research.bpd_foundations.wemm_theta01.calibrate_nan_boundary import NAMESPACE as BOUNDARY_NAMESPACE
from research.bpd_foundations.wemm_theta01.calibrate_nan_components import NAMESPACE as COMPONENT_NAMESPACE
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import prompts
from research.bpd_foundations.wemm_theta01.run_nan_boundary_repair import fit_arm, repair_roster, summarize


class BoundaryRepairTests(unittest.TestCase):
    def test_repair_rosters_are_disjoint_and_balanced_by_task_and_answer(self):
        previous = [row["question"] for group in prompts().values() for row in group]
        for namespace, counts in ((BOUNDARY_NAMESPACE, {"calibration": 24}), (COMPONENT_NAMESPACE, {"fit": 32})):
            checked = prompts(namespace, counts, previous)
            previous.extend(row["question"] for group in checked.values() for row in group)
        rows = repair_roster()
        self.assertEqual([len(rows["fit"]), len(rows["development"])], [48, 96])
        for group in rows.values():
            questions = {row["question"] for row in group}
            self.assertEqual(len(questions), len(group))
            self.assertFalse(questions.intersection(previous))
            previous.extend(questions)
            for task in ("compare", "parity"):
                for label in (0, 1):
                    self.assertEqual(sum(row["task"] == task and row["target"] == label for row in group),
                                     len(group) // 4)
            self.assertTrue(all(yes_no(row) == row["target"] for row in group))

    def test_repair_counts_separate_rescues_from_new_errors(self):
        labels = torch.tensor([0, 0, 1, 1])
        choices = torch.tensor([152378, 152400])
        clean = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [1., 0.]])
        lesion = torch.tensor([[0., 1.], [1., 0.], [0., 1.], [1., 0.]])
        repaired = torch.tensor([[1., 0.], [0., 1.], [0., 1.], [0., 1.]])
        top = torch.tensor([152378, 17, 152400, 17])
        result = summarize(repaired, top, labels, choices, clean, lesion)
        self.assertEqual(result["correct_ab"], 3)
        self.assertEqual(result["full_head_exact_token_correct"], 2)
        self.assertEqual(result["retained_clean_correct"], 2)
        self.assertEqual(result["recovered"], 1)
        self.assertEqual(result["corrupted"], 1)
        self.assertEqual(result["net_repair"], 0)

    def test_checkpointed_second_visit_backpropagates_through_first_visit_weight_edit(self):
        layer = torch.nn.Linear(2, 2, bias=False).requires_grad_(False)
        with torch.no_grad():
            layer.weight.copy_(torch.eye(2))
        boundary = SimpleNamespace(
            model=SimpleNamespace(model=SimpleNamespace(layers=[layer])),
            repair=lambda batch, proposal: functional_call(layer, {"weight": proposal}, (batch.inputs,)),
            read_full=lambda _first, state, _attention: layer(state),
        )
        group = SimpleNamespace(inputs=torch.eye(2), labels=torch.tensor([1, 0]), first=None, attention=None)
        initial = layer.weight.detach().clone()
        basis = torch.eye(initial.numel())[:, :2]
        final, history, _ = fit_arm(boundary, [group], torch.tensor([0, 1]), initial, basis, basis, None, 0.01,
                                   SimpleNamespace(check=lambda: None))
        self.assertLess(history[-1]["loss_before"], history[0]["loss_before"])
        self.assertFalse(torch.equal(final, initial))
        torch.testing.assert_close(final[1], initial[1])
        torch.testing.assert_close(layer.weight, initial)


if __name__ == "__main__":
    unittest.main()
