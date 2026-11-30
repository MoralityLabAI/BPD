"""Checkpoint-bound causal estimates for a live shared-core update."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor, nn

from .credit import causal_policy_loss


def model_digest(model: nn.Module) -> str:
    """Hash all model state, including buffers, not just the decomposed site."""
    h = sha256()
    for name, value in sorted(model.state_dict().items()):
        t = value.detach().cpu().contiguous()
        h.update(repr((name, str(t.dtype), tuple(t.shape))).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class CreditBank:
    checkpoint: str
    root_ids: tuple[str, ...]
    qhat: Tensor
    rewards: Tensor

    def validate(self, core: nn.Module, ids: tuple[str, ...]) -> None:
        if self.checkpoint != model_digest(core):
            raise ValueError("stale causal estimates: refresh factors and rollouts")
        if ids != self.root_ids or len(ids) != len(set(ids)):
            raise ValueError("root ordering or uniqueness mismatch")
        if self.qhat.ndim != 2 or self.qhat.shape != self.rewards.shape:
            raise ValueError("causal estimate and reward shapes differ")
        if self.qhat.shape[0] != len(ids) or not ids:
            raise ValueError("invalid root count")
        if not bool(torch.isfinite(self.qhat).all() and torch.isfinite(self.rewards).all()):
            raise ValueError("nonfinite estimate or reward")


def one_core_step(
    core: nn.Module,
    gate: nn.Module,
    bank: CreditBank,
    ids: tuple[str, ...],
    prefix: Tensor,
    sft_loss: Tensor,
    optimizer: torch.optim.Optimizer,
    generator: torch.Generator,
    *,
    beta: float = 0.2,
) -> dict:
    """Perform one on-policy gate/SFT update at exactly the bank's checkpoint.

    Prefix is the live differentiable pre-action state in root order. Caller
    must compute it and the independently verified response SFT loss at this
    checkpoint; no cached or detached core features may be used here.
    The discrete action return is obtained from the matching frozen rollout
    bank. No gradients through counterfactual returns or causal estimates.
    This is a one-step synchronous on-policy experiment, not reusable PPO data.
    """
    bank.validate(core, ids)
    if not prefix.requires_grad or sft_loss.ndim != 0 or not sft_loss.requires_grad:
        raise ValueError("prefix and scalar SFT must carry live gradients")
    if not 0 < beta <= 1 or not torch.isfinite(sft_loss):
        raise ValueError("invalid SFT or gate coefficient")
    z = gate(prefix)
    if z.shape != bank.qhat.shape:
        raise ValueError("gate action space does not match credit bank")
    p = z.detach().softmax(-1)
    a = torch.multinomial(p, 1, generator=generator).squeeze(1)
    q = bank.qhat.to(z)
    rewards = bank.rewards.to(z).gather(1, a[:, None]).squeeze(1)
    loss_gate = causal_policy_loss(z, a, rewards, q)
    params = tuple(p for p in core.parameters() if p.requires_grad)
    grads = torch.autograd.grad(loss_gate, params, allow_unused=True, retain_graph=True)
    norm = sum(float(g.detach().double().square().sum()) for g in grads if g is not None) ** 0.5
    if not norm > 0:
        raise ValueError("no nonzero gate gradient into shared core")
    optimizer.zero_grad(set_to_none=True)
    loss = sft_loss + beta * loss_gate
    loss.backward()
    optimizer.step()
    after = model_digest(core)
    if after == bank.checkpoint:
        raise ValueError("optimizer did not change core state")
    # A changed model must fail validation before another update can use the bank.
    try:
        bank.validate(core, ids)
    except ValueError as exc:
        if "stale causal estimates" not in str(exc):
            raise
    else:
        raise AssertionError("stale checkpoint accepted")
    return {
        "before": bank.checkpoint,
        "after": after,
        "gate_gradient_core_norm": norm,
        "sft_loss": float(sft_loss.detach()),
        "gate_loss": float(loss_gate.detach()),
        "sampled_return": float(rewards.mean()),
        "sampled_actions": a.detach().cpu().tolist(),
        "stale_bank_rejected": True,
    }
