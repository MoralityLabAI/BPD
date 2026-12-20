"""Routing and dose regression tests, no checkpoints or hosted calls."""

import tempfile
import unittest
from pathlib import Path

import torch

from cluster import Reader, generate, panel
from measure import trials
from regulate import gain


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        generate(cls.root / "bank")
        cls.data = panel(cls.root, "long", "shift")

    def test_matched(self):
        for _, (q, k, g, s), slots, y in [
            self.data,
            panel(self.root, "dense", "shift"),
        ]:
            self.assertTrue(torch.equal((q @ k.transpose(-1, -2)).argmax(-1), slots))
            self.assertTrue(torch.equal(g, g[::3].repeat_interleave(3, 0)))
            swaps = (
                (k != k[::3].repeat_interleave(3, 0)).any(-1).sum((1, 2)).view(-1, 3)
            )
            self.assertTrue((swaps == torch.tensor([0, 2, 2])).all())
            self.assertTrue((y[:, 0] == y[:, 2]).all())
            self.assertTrue(((y[:, 0, -1] ^ y[:, 1, -1]).sum(1) == 2).all())
            sim = q @ q.transpose(-1, -2) / 24
            nz = sim[(sim > 0.01) & (sim < 0.99)]
            self.assertTrue(
                nz.min() >= 0.5499 and nz.max() <= 0.8901 and nz.std() > 0.01
            )

    def test_transport(self):
        _, (q, k, g, s), slots, _ = self.data
        _, (q2, k2, g2, s2), slots2, _ = panel(self.root, "long", "extreme")
        self.assertTrue(torch.equal(slots, slots2))
        self.assertTrue(torch.equal(s, s2))
        self.assertFalse(torch.equal(k, k2))
        self.assertTrue(torch.equal(g, g2))
        self.assertFalse(torch.equal(q, q2))

    def test_control_dose(self):
        torch.manual_seed(7)
        net = Reader("rlt")
        inputs = tuple(x[:12] for x in self.data[1])
        with torch.no_grad():
            settings = list(
                trials(
                    net,
                    inputs,
                    {"adaptive": [0.2, 0.5, 0.1, 0.8], "scalar": [0.3], "mean": 4.0},
                )
            )
            one = next(x[1] for x in settings if x[0] == "one")
            self.assertTrue((one == (net(*inputs) >= 0).numpy()).all())
            gains = settings[0][2]
            for m, _, bs, _, _ in settings:
                if m.startswith("roll"):
                    for j, v in enumerate(bs):
                        self.assertTrue(torch.equal(v, gains[j].roll(int(m[-1]), 2)))
                        self.assertFalse(torch.equal(v, gains[j]))

    def test_temperature(self):
        x = torch.randn(16, 8)
        self.assertTrue(
            torch.allclose(gain(x, torch.zeros(4), 0), torch.full((16, 1), 2.0))
        )
        scaled = x * gain(x, torch.ones(4), 1)
        self.assertTrue(torch.equal(scaled.argmax(-1), x.argmax(-1)))
