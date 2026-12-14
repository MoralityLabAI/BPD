import unittest

import numpy as np

from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import registered_inputs


class NanThetaReplayTest(unittest.TestCase):
    def test_fit_and_evaluation_prompts_are_distinct_and_canonical(self):
        registration, keys, rows, targets, prompts = registered_inputs()
        self.assertEqual(len(keys), 8)
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({row["family"] for row in rows}), 8)
        self.assertEqual(set(keys) & {row["key"] for row in rows}, set())
        self.assertEqual(targets.shape, (16, 512))
        self.assertTrue(np.isfinite(targets).all())
        self.assertEqual(prompts["eval_00"].split("\nQuery:", 1)[1], keys[0])
        self.assertEqual(registration["anchor_probe"]["decoder_tokens"], 32)


if __name__ == "__main__":
    unittest.main()
