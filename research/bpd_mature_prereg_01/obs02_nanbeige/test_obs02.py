"""Unit tests for BPD-NAN-OBS-02 collector helpers and leakage-free analysis math."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_obs02 as ao  # noqa: E402
import collect_npu_obs02 as co  # noqa: E402


class TestObs02(unittest.TestCase):
    def test_first_balanced_json(self) -> None:
        self.assertEqual(co.first_balanced_json('{"keep_count":2}\n</think>\n\n{"keep_count":2}'), '{"keep_count":2}')
        self.assertEqual(co.first_balanced_json('{"pick":"N2"}\n\nReasoning:'), '{"pick":"N2"}')
        self.assertEqual(co.first_balanced_json('{"pick":"J101"}<|im_end|>'), '{"pick":"J101"}')

    def test_value_token_span_excludes_key_and_close_brace(self) -> None:
        toks = ['{"', 'pick', '":"', 'J', '8', '6', '5', '"}']
        margins = [10.0, 9.0, 8.0, 6.0, 0.5, 7.0, 4.0, 12.0]
        stats = [{"margin": m, "p1_topk": 0.9, "entropy_topk": 0.1} for m in margins]
        out = co.extract_value_token_stats(toks, stats, "allocation_feasibility")
        self.assertEqual(out["value_span_matched"], 1)
        self.assertEqual(out["value_n_tokens"], 4)  # J, 8, 6, 5
        self.assertEqual(out["value_first_margin"], 6.0)
        self.assertEqual(out["value_min_margin"], 0.5)

    def test_value_token_span_int_field(self) -> None:
        toks = ['{"', 'state', '":', '2', '}']
        margins = [10.0, 9.0, 8.0, 0.25, 11.0]
        stats = [{"margin": m, "p1_topk": 0.6, "entropy_topk": 0.7} for m in margins]
        out = co.extract_value_token_stats(toks, stats, "state_tracking_counterfactual")
        self.assertEqual(out["value_span_matched"], 1)
        self.assertEqual(out["value_n_tokens"], 1)
        self.assertEqual(out["value_first_margin"], 0.25)
        self.assertEqual(out["value_min_margin"], 0.25)

    def test_make_root_folds_keeps_pairs_together(self) -> None:
        units = ["r0", "r0", "r1", "r1", "r2", "r2", "r3", "r3", "r4", "r4"]
        folds = ao.make_root_folds(units, n_folds=5)
        for f in folds:
            f_units = [units[i] for i in f]
            for u in set(f_units):
                self.assertEqual(f_units.count(u), 2)

    def test_dual_logistic_matches_signal_and_null(self) -> None:
        rng = np.random.default_rng(7)
        n = 60
        d = 256
        y = np.array([0] * 30 + [1] * 30, dtype=np.int64)
        X = rng.normal(0.0, 1.0, size=(n, d))
        X[y == 1, 0] += 3.0
        tr = np.r_[0:20, 30:50]
        va = np.r_[20:30, 50:60]
        _, lv = ao.fit_predict_dual_logistic(X[tr], y[tr], X[va], lam=1.0)
        self.assertGreater(ao.roc_auc(y[va], ao.sigmoid(lv)), 0.85)

    def test_brier_skill_and_ece(self) -> None:
        y = np.array([0, 0, 1, 1], dtype=np.int64)
        p_const = np.full(4, 0.5)
        self.assertAlmostEqual(ao.brier_skill(y, p_const), 0.0, places=7)
        b, e = ao.brier_and_ece(y, np.array([0.0, 0.0, 1.0, 1.0]))
        self.assertAlmostEqual(b, 0.0, places=7)
        self.assertAlmostEqual(e, 0.0, places=7)


if __name__ == "__main__":
    unittest.main()
