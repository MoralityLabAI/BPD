import unittest

import numpy as np

from v2b import EditDesign, EditExample, ResponseModel


class ResponseTests(unittest.TestCase):
    def test_fits_interactions_and_generalizes_to_unused_doses_and_horizon(self):
        design = EditDesign(("read", "write"), horizon_order=1)

        def truth(a, b, h):
            return 2 * a - b + 3 * a * b + 0.5 * a * a + h * (a - 2 * b)

        rows = [EditExample((a, b), h, (truth(a, b, h),), f"root-{i}")
                for i, (a, b, h) in enumerate(
                    (a, b, h) for a in (-1.0, 0.0, 1.0)
                    for b in (-1.0, 0.0, 1.0) for h in (0, 2))]
        model = ResponseModel.fit(rows, design, ridge=0)
        self.assertEqual(model.design_rank, design.n_features)
        self.assertAlmostEqual(model.predict((0.3, -0.7), 5)[0], truth(0.3, -0.7, 5), places=10)
        report = model.prediction_report((0.3, -0.7), 5)
        self.assertFalse(report["horizon_seen_in_training"])
        self.assertTrue(report["horizon_outside_training_range"])

    def test_zero_edit_has_zero_predicted_effect(self):
        model = ResponseModel.fit([
            EditExample((0.0,), 1, (7.0,), "a"),
            EditExample((1.0,), 1, (2.0,), "b"),
        ], EditDesign(("c",), horizon_order=0))
        np.testing.assert_array_equal(model.predict((0.0,), 20), [0.0])

    def test_context_is_an_explicit_input_and_roots_are_not_row_count(self):
        design = EditDesign(("c",), ("visible_state",), quadratic=False, horizon_order=0)
        rows = [EditExample((a,), 1, ((2 + 3 * x) * a,), "same-root", (x,))
                for a in (-1.0, 1.0) for x in (-2.0, 2.0)]
        model = ResponseModel.fit(rows, design, ridge=0)
        self.assertAlmostEqual(model.predict((0.5,), 1, (4.0,))[0], 7.0)
        self.assertEqual(model.fit_summary()["n_training_roots"], 1)
        self.assertEqual(model.fit_summary()["n_training_rows"], 4)

    def test_fit_rejects_nontraining_data_and_nonfinite_responses(self):
        for row in (
            EditExample((1.0,), 1, (1.0,), "a", split="test"),
            EditExample((1.0,), 1, (float("nan"),), "a"),
            EditExample((1.0,), 1, (1.0,), ""),
        ):
            with self.assertRaises(ValueError):
                ResponseModel.fit([row], EditDesign(("c",)))

    def test_rejects_shape_and_contract_errors(self):
        design = EditDesign(("c",))
        for doses, horizon, context in (((1.0, 2.0), 1, ()), ((1.0,), -1, ()),
                                        ((True,), 1, ()), ((1.0,), True, ()),
                                        ((1.0,), 1, (3.0,))):
            with self.assertRaises(ValueError):
                design.features(doses, horizon, context)
        with self.assertRaises(ValueError):
            EditDesign(("c", "c"))
        with self.assertRaises(ValueError):
            EditDesign(("c",), intervention_kind="unspecified")

    def test_underdetermined_fit_exposes_its_rank(self):
        model = ResponseModel.fit([EditExample((1.0, 0.0), 1, (2.0,), "a")],
                                  EditDesign(("a", "b")))
        self.assertLess(model.design_rank, model.design.n_features)
        self.assertTrue(np.isfinite(model.predict((0.2, 0.3), 4)).all())

    def test_intervention_kinds_match_tournament_contract(self):
        self.assertEqual(EditDesign(("c",)).intervention_kind, "persistent_parameter_edit")
        for kind in ("persistent_parameter_edit", "invocation_edit", "boundary_state_patch"):
            self.assertEqual(EditDesign(("c",), intervention_kind=kind).intervention_kind, kind)


if __name__ == "__main__":
    unittest.main()
