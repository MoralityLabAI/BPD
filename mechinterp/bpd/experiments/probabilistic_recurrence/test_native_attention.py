import unittest

import torch
from torch.nn.functional import scaled_dot_product_attention

from .native_attention import NativeAttentionJVP


class NativeAttentionJVPTest(unittest.TestCase):
    def test_fused_primal_and_native_adjoint_with_batched_tangents(self):
        rng = torch.Generator().manual_seed(167)
        # Match the transpose and head dimension used by the frozen model.
        state = tuple(torch.randn(1, 17, 2, 64, generator=rng).transpose(1, 2)
                      for _ in range(3))
        tangents = tuple(torch.randn(3, *v.shape, generator=rng) for v in state)
        cotangent = torch.randn(state[0].shape, generator=rng)
        primal, back = torch.func.vjp(scaled_dot_product_attention, *state)
        with NativeAttentionJVP():
            fused, derivative = torch.vmap(
                lambda *tangent: torch.func.jvp(scaled_dot_product_attention, state, tangent),
                out_dims=(None, 0))(*tangents)
        self.assertTrue(torch.equal(primal, fused))
        expected = sum((value * tangent).flatten(1).sum(-1)
                       for value, tangent in zip(back(cotangent), tangents, strict=True))
        actual = (derivative * cotangent).flatten(1).sum(-1)
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-6)


if __name__ == "__main__":
    unittest.main()
