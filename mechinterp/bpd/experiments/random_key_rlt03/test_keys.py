"""Check label transport, information boundaries and intervention delivery."""

import tempfile
import unittest
from pathlib import Path

import torch

from fit import Reader
from keys import generate, layout, matched, read, reorder


class Keys(unittest.TestCase):
    def test_transport(self):
        q, p = layout(72, 1, torch.Generator().manual_seed(27))
        keys = reorder(q, p)
        truth = p.argsort(2)
        torch.testing.assert_close((q @ keys.transpose(2, 3)).argmax(3), truth)
        source = torch.arange(72) % 8
        one = torch.nn.functional.one_hot(source, 8)
        self.assertTrue(
            torch.equal(
                one.gather(1, p[:, 0]).argmax(1), truth[torch.arange(72), 0, source]
            )
        )
        self.assertFalse(torch.equal(p[0], p[1]))

    def test_joint_permutation(self):
        q, p = layout(6, 3, torch.Generator().manual_seed(12))
        k = reorder(q, p)
        g = torch.randn(6, 3, 8, 8)
        s = torch.arange(6)
        net = Reader("rlt")
        net.bias.data.zero_()
        torch.testing.assert_close(
            net(q, k, g, s), net(q, k.roll(1, 2), g.roll(1, 2), s)
        )
        torch.testing.assert_close(
            net(q, k, g, s)[:, :2], net(q[:, :2], k[:, :2], g[:, :2], s)
        )

    def test_delivery_and_no_position_leak(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "bank"
        generate(root)
        torch.set_num_threads(1)
        seen = set()
        for name in ("train", "same", "long", "dense"):
            cases = read(root, name)
            for c in cases:
                for view in ("base", "flip", "off"):
                    self.assertNotIn(str(c[view]), seen)
                    seen.add(str(c[view]))
            data, y, slots = matched(cases, 124, name == "dense")
            q, k, g, _s = data
            self.assertTrue(torch.equal((q @ k.transpose(-1, -2)).argmax(-1), slots))
            self.assertTrue(torch.equal(g, g[::3].repeat_interleave(3, 0)))
            self.assertTrue(torch.equal(q, q[::3].repeat_interleave(3, 0)))
            diff = (
                (k != k[::3].repeat_interleave(3, 0)).any(-1).sum((1, 2)).reshape(-1, 3)
            )
            self.assertTrue((diff == torch.tensor([0, 2, 2])).all())
            self.assertTrue((y[::3] == y[2::3]).all())
            self.assertTrue(((y[::3, -1] ^ y[1::3, -1]).sum(-1) == 2).all())
            with torch.no_grad():
                h = Reader("rlt", True)(*data)
            torch.testing.assert_close(h, h[::3].repeat_interleave(3, 0))
        self.assertEqual(len(seen), 1536)


if __name__ == "__main__":
    unittest.main()
