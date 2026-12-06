import unittest
import torch
from torch import nn

from Manifold.gym.looptrace07_native.tinylora import TinyLoRA, normalize_delta


class TinyLoRATest(unittest.TestCase):
    def test_shared_coordinates_and_formula(self):
        torch.manual_seed(12)
        coords = nn.Parameter(torch.tensor([.1, -.2, .3, .4]))
        a = TinyLoRA(torch.randn(7, 5), coords, rank=2, seed=4)
        b = TinyLoRA(torch.randn(6, 5), coords, rank=2, seed=5)
        self.assertIs(a.coordinates, b.coordinates)
        self.assertEqual(sum(p.numel() for p in nn.ModuleList([a, b]).parameters()), 4)
        expected = sum(coords[i] * a.u_sigma @ a.projection[i] @ a.vh for i in range(4))
        torch.testing.assert_close(a.delta(), expected)
        self.assertLessEqual(int(torch.linalg.matrix_rank(a.delta(), tol=1e-5)), 2)
        x = torch.randn(3, 5)
        (a(x).square().sum() + b(x).square().sum()).backward()
        self.assertTrue(torch.isfinite(coords.grad).all())
        self.assertGreater(coords.grad.norm().item(), 0)
        self.assertEqual(sum(p.numel() for p in a.parameters()), 4)

    def test_zero_and_determinism(self):
        w = torch.randn(6, 5)
        v = nn.Parameter(torch.zeros(2))
        a, b = TinyLoRA(w, v, 2, 9), TinyLoRA(w, v, 2, 9)
        self.assertTrue(torch.equal(a.projection, b.projection))
        self.assertEqual(a.delta().count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            TinyLoRA(w, v, 7, 9)

    def test_fixed_dose(self):
        torch.manual_seed(31)
        w = torch.randn(7, 5)
        coords = nn.Parameter(torch.tensor([.1, -.2, .3, .4]))
        adapter = TinyLoRA(w, coords, rank=2, seed=4)
        d = adapter.delta().detach()
        for scale in (.001, 1., 32.):
            z = normalize_delta(scale*d, w, .01)
            self.assertAlmostEqual(float(z.norm()/w.norm()), .01, places=6)
            torch.testing.assert_close(z, normalize_delta(d, w, .01))
        with self.assertRaises(ValueError):
            normalize_delta(torch.zeros_like(w), w, .01)


if __name__ == '__main__':
    unittest.main()
