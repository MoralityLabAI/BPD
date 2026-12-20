"""Regression tests for matched reachability, row access and inference scope."""

import copy
import inspect
import unittest

import numpy as np
import torch

from branch_gym import PANELS, VIEWS, check, panel, trace
from frontier import Frontier, labels, tensorize
from transfer import metrics


class TestHiddenPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seen = set()
        cls.banks = {role: panel(role, seen) for role in PANELS}
        cls.size = len(seen)
        torch.set_num_threads(1)

    def test_all_graphs_matched_and_disjoint(self):
        self.assertEqual(self.size, 1536)
        for role, cases in self.banks.items():
            self.assertEqual(len(cases), PANELS[role][0])
            for c in cases:
                check(c, role)
                for name in VIEWS:
                    g = c[name]
                    self.assertEqual(g[0], c["base"][0])
                    self.assertEqual(g[-1], c["base"][-1])
                    # Independent reachability by matrix multiplication.
                    path, b, m = trace(g, c["start"])
                    self.assertTrue(b and m)
                    state = np.eye(8)[c["start"]]
                    for t, layer in enumerate(g):
                        matrix = np.array(
                            [[i in row for i in range(8)] for row in layer], int
                        )
                        state = (state @ matrix) > 0
                        self.assertEqual(set(state.nonzero()[0]), path[t + 1])

    def test_modified_endpoint_and_mislabeled_pairs_rejected(self):
        c = copy.deepcopy(self.banks["long"][5])
        c["flip"][0] = list(reversed(c["base"][0]))
        with self.assertRaises(ValueError):
            check(c, "long")
        c = copy.deepcopy(self.banks["same"][0])
        c["lost"] = c["gained"]
        with self.assertRaises(ValueError):
            check(c, "same")
        c = copy.deepcopy(self.banks["train"][0])
        c["off"] = c["flip"]
        with self.assertRaises(ValueError):
            check(c, "train")

    def test_no_candidate_or_hidden_view_in_forward(self):
        c = self.banks["train"][12]
        g, s, _, _ = tensorize([(c[k], c["start"]) for k in VIEWS])
        net = Frontier("rlt")
        self.assertEqual(
            list(inspect.signature(net.forward).parameters), ["graph", "start"]
        )
        self.assertEqual(tuple(net.scores().shape), (8, 8))
        whole = net(g, s)
        torch.testing.assert_close(whole[1], net(g[1:2], s[1:2])[0])
        torch.testing.assert_close(whole[:, :2], net(g[:, :2], s))
        self.assertTrue(torch.equal(whole[0, : c["layer"]], whole[1, : c["layer"]]))

    def test_control_marginals(self):
        probes = [[i % 8, (i + 1) % 8, (i + 2) % 8] for i in range(128)]
        _, p = labels("patch", probes)
        _, a = labels("shuffle1", probes)
        _, b = labels("shuffle2", probes)
        _, u = labels("uniform", None)
        self.assertFalse(torch.equal(a, b))
        self.assertTrue(torch.equal(a.sum(0), p.sum(0)))
        self.assertTrue(torch.equal(b.sum(0), p.sum(0)))
        self.assertTrue(torch.all(u == 0.125))
        with self.assertRaises(ValueError):
            labels("patch", probes[:64])

    def test_endpoint_ceiling_and_strictness(self):
        cases = self.banks["long"][:10]
        _, _, y, _ = tensorize([(c[k], c["start"]) for c in cases for k in VIEWS])
        y = y.numpy().astype(bool).reshape(10, 3, 6, 8)
        pred = np.repeat(y[:, :1], 3, axis=1)
        counts, _ = metrics(cases, pred, y)
        self.assertEqual(counts["questions"], 20)
        self.assertEqual(counts["both"], 0)
        self.assertEqual(counts["complete"], 0)
        pred = y.copy()
        pred[0, 2, -1, 1] ^= True
        pred[1, 1, 1, 0] ^= True
        counts, _ = metrics(cases, pred, y)
        self.assertEqual(counts["both"], 10)
        self.assertEqual(counts["complete"], 9)
        self.assertEqual(counts["trace"], 8)

    def test_short_anchor_ignores_padding(self):
        c = self.banks["train"][0]
        g, s, y, lengths = tensorize(
            [(c["base"][:2], c["start"]), (c["base"], c["start"])]
        )
        self.assertEqual(lengths.tolist(), [2, 4])
        self.assertTrue((y[0, 2:] == -1).all())
        net = Frontier("rlt")
        torch.testing.assert_close(net(g, s)[0, 1], net(g[:1, :2], s[:1])[0, 1])


if __name__ == "__main__":
    unittest.main()
