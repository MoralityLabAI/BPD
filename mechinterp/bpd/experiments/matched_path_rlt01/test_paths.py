"""Small CPU tests with no network, teacher or hidden data."""

from __future__ import annotations

import unittest
from copy import deepcopy

import torch

from evaluate import score_net
from path_gym import FIELDS, check, double_swaps, native, sample
from train import SCHEDULE, Reader, assignments, locate, tensorize


class MatchedPaths(unittest.TestCase):
    def test_endpoints_and_dose(self):
        saved = set()
        for split in ("train", "dev", "depth_dev"):
            for c in sample(207, split, 8, saved):
                base = c["graph"]
                for k in FIELDS:
                    self.assertEqual(c[k][0], base[0])
                    self.assertEqual(c[k][-1], base[-1])
                    self.assertTrue(all(sorted(row) == list(range(8)) for row in c[k]))
                y = native.gold(c)
                self.assertNotEqual(y["answer"], y["causal_answer"])
                self.assertEqual(y["answer"], y["nuisance_answer"])
                bad = deepcopy(c)
                bad["causal"] = bad["nuisance"]
                with self.assertRaises(ValueError):
                    check(bad, split)
        self.assertEqual(72, len(saved))

    def test_reconnection(self):
        for c in double_swaps(8, set()):
            original, cut, restored, other = (
                native.trace(c[k], c["start"])[-1]
                for k in ("base", "broken", "restore", "divert")
            )
            self.assertEqual(original, restored)
            self.assertEqual(len({cut, restored, other}), 3)
            self.assertEqual(c["restore"][0], c["divert"][0])
            self.assertEqual(c["restore"][-1], c["divert"][-1])

    def test_mixed_depth_reconnection_ignores_padding(self):
        torch.set_num_threads(1)
        net = Reader("rlt")
        cases = double_swaps(8, set())
        with torch.inference_mode():
            _, mixed, _ = score_net(net, cases, "double", None)
            for i, c in enumerate(cases):
                _, alone, _ = score_net(net, [c], "double", None)
                for field in ("answers", "gold"):
                    self.assertEqual(mixed[field][i].tolist(), alone[field][0].tolist())
                self.assertTrue((mixed["gold"][i] >= 0).all())

    def test_readout_cannot_access_targets_or_future_rows(self):
        torch.set_num_threads(1)
        torch.manual_seed(21)
        cases = sample(72, "train", 8, set())
        (g, s), _, _ = tensorize([(c[k], c["start"]) for c in cases for k in FIELDS])
        b = torch.tensor([c["boundary"] - 1 for c in cases])
        for mode in SCHEDULE:
            net = Reader(mode)
            reads = []
            pred = net(g, s, reads=reads)
            torch.testing.assert_close(pred, net(g, s))
            for i, t in enumerate(b):
                torch.testing.assert_close(pred[3 * i, :t], pred[3 * i + 1, :t])
                torch.testing.assert_close(reads[t][3 * i], reads[t][3 * i + 1])
            net.zero_grad()
            pred.square().sum().backward()
            self.assertTrue(all(w.grad.abs().sum() > 0 for w in net.parameters()))

    def test_location_control_uses_no_answer(self):
        cases = sample(811, "train", 8, set())
        z = torch.zeros(len(cases), 8)
        uniform = locate(cases, z)
        self.assertTrue(torch.equal((uniform == 0.5).sum(1), torch.full((8,), 2)))
        for i, c in enumerate(cases):
            z[i, c["donor"]] = 1.0
        y = locate(cases, z).argmax(-1).tolist()
        self.assertEqual(
            y, [native.trace(c["graph"], c["start"])[c["boundary"] - 1] for c in cases]
        )
        for arm in ("shuffle1", "shuffle2"):
            p = assignments(7, arm, len(cases))
            self.assertFalse((p == torch.arange(len(cases))).any())
            self.assertEqual(sorted(p.tolist()), list(range(len(cases))))


if __name__ == "__main__":
    unittest.main()
