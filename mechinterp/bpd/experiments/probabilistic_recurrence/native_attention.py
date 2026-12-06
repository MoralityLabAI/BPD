"""Forward-mode derivative for the unmasked CPU flash attention used by Sudoku TRM."""

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode


class _FlashJVP(torch.autograd.Function):
    # A mapped nesting is used only for tangents. The fused primal stays unbatched.
    generate_vmap_rule = True

    @staticmethod
    def forward(q, k, v):
        return torch.ops.aten._scaled_dot_product_flash_attention_for_cpu(q, k, v)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_forward(*inputs, *output)
        ctx.mark_non_differentiable(output[1])

    @staticmethod
    def jvp(ctx, dq, dk, dv):
        q, k, v, value, logsumexp = ctx.saved_tensors
        scale = q.shape[-1] ** -0.5
        kt = k.transpose(-2, -1)
        logits = (q @ kt) * scale
        prob = (logits - logsumexp.unsqueeze(-1)).exp()
        dlogits = (dq @ kt + q @ dk.transpose(-2, -1)) * scale
        weighted = prob * dlogits
        return weighted @ v - weighted.sum(-1, keepdim=True) * value + prob @ dv, None


class NativeAttentionJVP(TorchFunctionMode):
    """Override only attention while evaluating a state JVP, keeping the fused primal."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is not F.scaled_dot_product_attention:
            return func(*args, **(kwargs or {}))
        if len(args) != 3 or kwargs or args[0].device.type != "cpu":
            raise ValueError("expected native unmasked, noncausal CPU attention")
        return _FlashJVP.apply(*args)[0]
