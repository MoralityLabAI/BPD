import unittest

import numpy as np

if __package__:
    from .analysis import crossed_components, exact_mcnemar, holm, paired_analysis
else:
    from analysis import crossed_components, exact_mcnemar, holm, paired_analysis


class PairedAnalysisTests(unittest.TestCase):
    def test_discordances_and_multiplicity(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(7, 0), 0.015625)
        rows = [{"p_exact": p} for p in (0.5, 0.01, 0.015)]
        holm(rows)
        self.assertEqual([row["p_holm"] for row in rows], [0.5, 0.03, 0.03])

    def test_fit_reuse_does_not_create_independent_roots(self):
        out, pilot = paired_analysis([], set())
        self.assertEqual(out["paired_roots"], 0)
        self.assertEqual(pilot, [])
        self.assertIsNone(crossed_components(np.zeros((1, 2))))
        self.assertEqual(crossed_components(np.zeros((12, 2))), {
            "root_variance": 0, "fit_variance": 0, "root_by_fit_variance": 0, "fit_seeds": 2,
        })


if __name__ == "__main__":
    unittest.main()
