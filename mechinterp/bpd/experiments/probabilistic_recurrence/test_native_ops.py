import math
import unittest
import torch
from mechinterp.bpd.experiments.probabilistic_recurrence.native_ops import hadamard_factor, transition_jvp, transition_vjp

class NativeOpsTest(unittest.TestCase):
    def test_sketch_dense_reference_and_nonpower(self):
        for n in (8, 11, 32):
            for rank in (4, 8):
                q = hadamard_factor(n, rank, 31)
                self.assertEqual(q.shape, (n, rank))
                self.assertTrue(torch.all(q.abs() == 1 / math.sqrt(rank)))
                self.assertTrue(torch.equal(q, hadamard_factor(n, rank, 31)))
        q = hadamard_factor(32, 32)
        self.assertTrue(torch.allclose(q @ q.T, torch.eye(32, dtype=q.dtype), atol=1e-12))
        self.assertEqual(hadamard_factor(100003, 16).shape, (100003, 16))

    def test_coupled_residual_adjoint_and_finite_difference(self):
        torch.manual_seed(2)
        a, b = torch.randn(5, dtype=torch.float64), torch.randn(5, dtype=torch.float64)
        u, v, c, d = (torch.randn(5, dtype=torch.float64) for _ in range(4))
        def step(x, y):
            return x + torch.sin(y), y + x * y
        out, tangent = transition_jvp(step, (a, b), (u, v))
        _, adjoint = transition_vjp(step, (a, b), (c, d))
        lhs = sum((x*y).sum() for x,y in zip(tangent,(c,d)))
        rhs = sum((x*y).sum() for x,y in zip((u,v),adjoint))
        self.assertTrue(torch.allclose(lhs, rhs, atol=1e-12))
        eps = 1e-6
        plus, minus = step(a+eps*u,b+eps*v), step(a-eps*u,b-eps*v)
        for t, p, m in zip(tangent, plus, minus):
            self.assertTrue(torch.allclose(t, (p-m)/(2*eps), atol=1e-9))

if __name__ == '__main__': unittest.main()
