import unittest

import numpy as np
import torch

from run_theta_baseline import ClassificationHead, make_fixture, ridge_description, score


class ThetaFixtureTest(unittest.TestCase):
    def test_exact_decoded_state_scores_zero_without_mutating_source(self):
        torch.set_num_threads(2)
        source, heldout, labels = make_fixture()
        reference = {key: value.clone() for key, value in source.state_dict().items()}
        self.assertEqual({key: value.shape for key, value in reference.items()},
                         {"fc.weight": (10, 512), "fc.bias": (10,)})
        scorer = ClassificationHead()
        with torch.inference_mode():
            logits = source(heldout)
        exact = score(scorer, reference, reference, heldout, labels, logits)
        self.assertEqual(exact["weight_relative_squared_error"], 0)
        self.assertEqual(exact["functional_relative_squared_error"], 0)
        self.assertEqual(exact["argmax_agreement"], 1)
        zeros = {key: torch.zeros_like(value) for key, value in reference.items()}
        null = score(scorer, reference, zeros, heldout, labels, logits)
        self.assertEqual(null["functional_relative_squared_error"], 1)
        self.assertTrue(all(torch.equal(value, source.state_dict()[key])
                            for key, value in reference.items()))

    def test_ridge_recovers_a_known_coordinate_change_on_unseen_input(self):
        fit = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)
        fit_targets = fit[:, ::-1].copy()
        query = np.array([[2, 1]], dtype=np.float32)
        result = ridge_description(fit, fit_targets, query)
        expected = query[:, ::-1] / np.linalg.norm(query, axis=1, keepdims=True)
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
