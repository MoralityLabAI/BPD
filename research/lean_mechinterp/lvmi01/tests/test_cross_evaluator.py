"""Independent evaluator audit: 48 models, 3,456 task/intervention logits.

Uses only the standard library. Agreement between the Python evaluators is a
regression check; Lean certification remains a separate gate.
"""
import copy
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import certify
import model


def random_model(rng, architecture, scale):
    def vector(size):
        return [rng.randrange(-23, 24) for _ in range(size)]

    def matrix(rows, columns):
        return [vector(columns) for _ in range(rows)]

    blocks = [
        {
            "attention_weight": matrix(4, 4), "attention_bias": vector(4),
            "mlp_in_weight": matrix(8, 4), "mlp_in_bias": vector(8),
            "mlp_out_weight": matrix(4, 8), "mlp_out_bias": vector(4),
        }
        for _ in range(1 if architecture == "tied" else 2)
    ]
    return {
        "schema": model.SCHEMA, "architecture": architecture, "scale": scale,
        "depth": 2, "d_model": 4, "d_ff": 8, "n_tokens": 4,
        "attention": "uniform_qk_zero", "activation": "relu",
        "arithmetic": "unbounded_integer_floor_division", "blocks": blocks,
        "head_weight": vector(4), "head_bias": rng.randrange(-23, 24),
    }


class CrossEvaluatorTests(unittest.TestCase):
    def test_48_models_3456_logits_wrong_sets_and_sham_doses(self):
        rng = random.Random(914732)
        models_checked = logits_checked = 0
        for architecture in ("tied", "untied"):
            for scale in (1, 3, 7, 64):
                for sample in range(6):
                    with self.subTest(architecture=architecture, scale=scale, sample=sample):
                        exported = random_model(rng, architecture, scale)
                        actual = model.evaluate_exact(exported)
                        certificate_tables = certify.exact_tables(exported)
                        self.assertEqual(
                            [row["logit_integer"] for row in actual["clean"]],
                            certificate_tables["clean_logits"],
                        )
                        self.assertEqual(
                            [row["logit_integer"] for row in actual["interchanges"]],
                            certificate_tables["interchange_logits"],
                        )
                        self.assertEqual(actual["task_wrong_indices"],
                                         certificate_tables["task_wrong_indices"])
                        self.assertEqual(actual["interchange_wrong_indices"],
                                         certificate_tables["interchange_wrong_indices"])
                        self.assertEqual(actual["n_label_changing_interchanges"], 32)
                        self.assertTrue(actual["all_sham_doses_exactly_matched"])

                        states = certificate_tables["first_states"]
                        for row in actual["interchanges"]:
                            base, donor = divmod(row["index"], 8)
                            delta = states[donor][3][0] - states[base][3][0]
                            self.assertEqual(row["delta_integer"], delta)
                            self.assertEqual(row["dose_squared_integer"], delta * delta)
                            self.assertEqual(row["base_state_radius_squared_integer"],
                                             sum(v*v for token in states[base] for v in token))
                            for sham in row["shams"]:
                                changed = copy.deepcopy(states[base])
                                changed[3][sham["coordinate"]] += delta
                                measured_dose = sum(
                                    (changed[t][c] - states[base][t][c]) ** 2
                                    for t in range(4) for c in range(4)
                                )
                                self.assertEqual(sham["dose_squared_integer"], measured_dose)
                                self.assertEqual(measured_dose, delta * delta)
                                self.assertEqual(sham["logit_integer"],
                                                 model.resume(exported, changed))
                        models_checked += 1
                        logits_checked += len(actual["clean"]) + len(actual["interchanges"])
        self.assertEqual(models_checked, 48)
        self.assertEqual(logits_checked, 3456)

    def test_negative_affine_division_uses_floor(self):
        for scale in (3, 7, 64):
            with self.subTest(scale=scale):
                self.assertEqual(model.affine([[1]], [0], [-1], scale), [-1])
                self.assertEqual(certify.affine(scale, [[1]], [0], [-1]), [-1])
                self.assertEqual(model.affine([[1]], [0], [-scale-1], scale), [-2])
                self.assertEqual(certify.affine(scale, [[1]], [0], [-scale-1]), [-2])

    def test_zero_logits_select_class_zero_without_strict_margin(self):
        exported = random_model(random.Random(0), "tied", 64)
        exported["head_weight"] = [0] * 4
        exported["head_bias"] = 0
        actual = model.evaluate_exact(exported)
        proposed = certify.exact_tables(exported)
        self.assertEqual(actual["task_correct"], 4)
        self.assertEqual(actual["interchange_correct"], 32)
        self.assertEqual(actual["task_wrong_indices"], [2, 3, 4, 5])
        self.assertEqual(actual["task_strict_margin_min_integer"], 0)
        self.assertTrue(all(row["prediction"] == 0 for row in actual["clean"]))
        self.assertEqual(proposed["clean_logits"], [0] * 8)
        self.assertEqual(proposed["interchange_logits"], [0] * 64)
        self.assertEqual(actual["interchange_wrong_indices"], proposed["interchange_wrong_indices"])


if __name__ == "__main__":
    unittest.main()
