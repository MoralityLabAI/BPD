"""Source checks for adapters around the existing family implementations."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from tournament.trm_ci.surrogates import ACTIONS, NativeCorpus, SurrogateFitError, fit_surrogate
from v2c import OperatorDictionary


def probabilities(state):
    x, y, _ = state
    return np.array((0.5 + 0.1*x, 0.5 - 0.1*x, 0.5 + 0.1*y, 0.5 - 0.1*y))


def transition(state, action):
    x, y, _ = state
    pair = {"clean": (x, y), "component_plus": (-x, y),
            "component_minus": (x, -y), "random_plus": (-y, x),
            "random_minus": (y, -x)}[action]
    return np.array((*pair, 1.0))


def corpus():
    states, following, actions, current_p, next_p, responses = [], [], [], [], [], []
    doses = {"clean": (0., 0.), "component_plus": (0.5, 0.),
             "component_minus": (-0.5, 0.), "random_plus": (0., 0.5), "random_minus": (0., -0.5)}
    for index, state in enumerate(np.array([(x, y, 1.) for x in (-1., 1.) for y in (-1., 1.)])):
        for action in ACTIONS:
            target = transition(state, action)
            states.append(state); following.append(target); actions.append(action)
            current_p.append(probabilities(state)); next_p.append(probabilities(target))
            for horizon in (1, 2, 4):
                responses.append({"root_id": "constructed", "case_id": f"train-{index}",
                                  "initial_features": state, "doses": doses[action], "horizon": horizon,
                                  "response": probabilities(target) - probabilities(state)})
    return NativeCorpus(states, following, actions, current_p, next_p, responses,
                        action_doses=doses, probability_group_size=2)


class SurrogateTests(unittest.TestCase):
    def test_v2_recovers_closed_finite_graph_and_long_compositions(self):
        model = fit_surrogate("v2", corpus(), seed=7)
        self.assertEqual(model.summary["n_prototypes"], 4)
        self.assertEqual(model.summary["quotient_classes"], 4)
        for state in ((-1., 1., 1.), (1., -1., 1.)):
            for action in ACTIONS:
                observed = probabilities(transition(state, action)) - probabilities(state)
                np.testing.assert_allclose(model.predict(state, action, 12), observed, atol=1e-14)
        self.assertEqual(model.summary["transition_quantization_rmse"], 0)

    def test_v2b_predicts_unused_state_and_horizon(self):
        model = fit_surrogate("v2b", corpus(), seed=9)
        state = (0.4, -0.2, 1.)
        for action in ACTIONS:
            observed = probabilities(transition(state, action)) - probabilities(state)
            np.testing.assert_allclose(model.predict(state, action, 3), observed, atol=0.002)
        self.assertEqual(model.summary["reference_kernel"], "v2b.ResponseModel")
        self.assertGreater(model.summary["fit"]["design_rank"], 0)

    def test_v2_applies_one_edit_then_freely_composes_clean_steps(self):
        source = corpus()

        def step(state, action):
            return transition(state, "random_plus" if action == "clean" else action)

        next_states = np.array([step(state, action)
                                for state, action in zip(source.states, source.actions)])
        changed = NativeCorpus(source.states, next_states, source.actions, source.probabilities,
                               [probabilities(state) for state in next_states], (),
                               probability_group_size=2)
        model = fit_surrogate("v2", changed, seed=7)
        for horizon in (1, 2, 3, 6, 11):
            initial = np.array((1., -1., 1.))
            clean = initial.copy()
            edited = initial.copy()
            for index in range(horizon):
                clean = step(clean, "clean")
                edited = step(edited, "component_plus" if index == 0 else "clean")
            np.testing.assert_allclose(model.predict(initial, "component_plus", horizon),
                                       probabilities(edited) - probabilities(clean), atol=1e-14)

    def test_v2c_executes_learning_and_exports_complete_fitted_state(self):
        model = fit_surrogate("v2c", corpus(), seed=4, steps=64)
        summary = model.summary
        self.assertEqual(summary["optimizer_updates"], 64)
        self.assertLess(summary["final_objective"], summary["initial_objective"])
        self.assertGreater(summary["fitted_decoder_parameters"], 0)
        exported = model.export_state()
        self.assertEqual(exported["model"]["updates"], 64)
        self.assertEqual(summary["training_access"]["gradient_evaluations"], 65)
        json.dumps(exported, allow_nan=False)

    def test_clean_action_and_probability_effect_bounds(self):
        for family in ("v2", "v2b", "v2c"):
            model = fit_surrogate(family, corpus(), seed=5, steps=3)
            np.testing.assert_array_equal(model.predict((0.2, -0.3, 1.), "clean", 8), np.zeros(4))
            predicted = model.predict((0.2, -0.3, 1.), "random_plus", 12)
            self.assertTrue(np.isfinite(predicted).all())
            self.assertTrue(np.all(np.abs(predicted) <= 1))
            self.assertEqual(model.summary["teacher_calls_during_fit_or_prediction"], 0)
            self.assertEqual(model.summary["prediction_calls"], 2)

    def test_corpus_copies_inputs_and_rejects_exposed_or_incomplete_data(self):
        source = corpus()
        with self.assertRaises(ValueError):
            source.states[0, 0] = 7
        supplied = [dict(row) for row in source.regression_examples]
        supplied[0]["split"] = "evaluation"
        with self.assertRaises(ValueError):
            NativeCorpus(source.states, source.next_states, source.actions, source.probabilities,
                         source.next_probabilities, supplied, probability_group_size=2)
        with self.assertRaises(ValueError):
            NativeCorpus(source.states, source.next_states, ("clean",)*len(source.states),
                         source.probabilities, source.next_probabilities, (), probability_group_size=2)

    def test_predictions_reject_bad_shape_horizon_and_action(self):
        model = fit_surrogate("v2b", corpus(), seed=1)
        for state, action, horizon in (((0., 1.), "clean", 1), ((0., 0., 0.), "clean", 1),
                                       ((0., 0., 1.), "future", 1), ((0., 0., 1.), "clean", True),
                                       ((0., 0., 1.), "clean", 0)):
            with self.assertRaises(ValueError):
                model.predict(state, action, horizon)

    def test_fits_are_reproducible_and_all_source_state_is_json_serializable(self):
        for family in ("v2", "v2b", "v2c"):
            first = fit_surrogate(family, corpus(), seed=8, steps=3)
            second = fit_surrogate(family, corpus(), seed=8, steps=3)
            self.assertEqual(first.export_state(), second.export_state())
            json.dumps(first.export_state(), allow_nan=False)
            self.assertGreater(first.parameter_count, 0)

    def test_failed_dictionary_fit_retains_attempted_gradient_work(self):
        with patch.object(OperatorDictionary, "_loss_and_gradient",
                          side_effect=FloatingPointError("constructed arithmetic failure")):
            with self.assertRaises(SurrogateFitError) as caught:
                fit_surrogate("v2c", corpus(), seed=8, steps=3)
        summary = caught.exception.summary
        self.assertEqual(summary["optimizer_updates"], 0)
        self.assertEqual(summary["training_access"]["gradient_evaluations"], 1)
        self.assertEqual(summary["training_access"]["transition_row_evaluations"], 20)
        self.assertEqual(summary["decoder_training_rows"], 20)
        self.assertGreater(summary["parameter_count"], 0)


if __name__ == "__main__":
    unittest.main()
