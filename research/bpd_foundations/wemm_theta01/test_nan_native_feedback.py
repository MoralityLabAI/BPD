"""Check frozen prompt balance and arithmetic answer sensitivity accounting."""

import unittest

import torch

from research.bpd_foundations.wemm_theta01.audit_nan_native_feedback import yes_no
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import prompts
from research.bpd_foundations.wemm_theta01.run_nan_native_feedback import teachers


class NativeFeedbackTests(unittest.TestCase):
    def test_all_prompt_world_targets_match_true_arithmetic(self):
        earlier = prompts()
        all_rows = [row for split in earlier.values() for row in split]
        self.assertEqual(len({row["question"] for row in all_rows}), 144)
        for group in earlier.values():
            for task in ("compare", "parity"):
                task_labels = [row["target"] for row in group if row["task"] == task]
                self.assertEqual(len(task_labels), 2 * sum(task_labels))
        self.assertTrue(all(yes_no(row) == row["target"] for row in all_rows))
        additional = prompts("fit-only alternative", {"calibration": 24}, [row["question"] for row in all_rows])
        self.assertFalse({row["question"] for row in additional["calibration"]}
                         & {row["question"] for row in all_rows})

    def test_rotated_teacher_preserves_each_tasks_distribution(self):
        logits = torch.arange(48, dtype=torch.float32).reshape(24, 2).clone()
        logits[:, 1] = logits[:, 1] * 1.4
        strata = torch.arange(24) % 2
        preds = teachers(logits, strata)
        for task in (0, 1):
            for key in ("rotate_a", "rotate_b"):
                clean = preds["clean"][strata == task]
                sham = preds[key][strata == task]
                torch.testing.assert_close(clean[:, 0].sort().values, sham[:, 0].sort().values)
                self.assertGreater(float((clean - sham).abs().mean()), 0)


if __name__ == "__main__":
    unittest.main()
