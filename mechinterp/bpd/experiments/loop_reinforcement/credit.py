"""Detached causal credit for finite stochastic gates; verified SFT root weights."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def causal_policy_loss(
    logits: Tensor,
    actions: Tensor,
    returns: Tensor,
    qhat: Tensor,
    *,
    legal: Tensor | None = None,
) -> Tensor:
    """On-policy score-function loss with exact action-dependent correction.

    Rows are actual sampled decisions (no padding). qhat must be fixed conditional
    on each pre-action state; neither qhat nor verifier returns receive gradients.
    The action list must include all legal choices. This is not PPO/off-policy.
    """
    if logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] < 2:
        raise ValueError("logits must have shape [nonempty decisions, actions>=2]")
    n, k = logits.shape
    if actions.shape != (n,) or returns.shape != (n,) or qhat.shape != (n, k):
        raise ValueError("incompatible decision shapes")
    if actions.dtype != torch.long or not logits.is_floating_point():
        raise ValueError("actions must be int64 and logits floating point")
    if any(t.device != logits.device for t in (actions, returns, qhat)):
        raise ValueError("all decision tensors must share a device")
    if legal is None:
        legal = torch.ones_like(logits, dtype=torch.bool)
    if legal.shape != logits.shape or legal.dtype != torch.bool or legal.device != logits.device:
        raise ValueError("invalid legal-action mask")
    if not bool(legal.any(dim=1).all()) or bool(((actions < 0) | (actions >= k)).any()):
        raise ValueError("empty action support or out-of-range action")
    if not bool(legal.gather(1, actions[:, None]).all()):
        raise ValueError("sampled illegal action")
    work = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    q = qhat.detach().to(work.dtype).masked_fill(~legal, 0)
    r = returns.detach().to(work.dtype)
    if not bool(torch.isfinite(work[legal]).all() and torch.isfinite(q).all() and torch.isfinite(r).all()):
        raise ValueError("nonfinite legal logit, return or causal baseline")
    logp = torch.log_softmax(work.masked_fill(~legal, -torch.inf), dim=-1)
    p = logp.exp()
    selected_logp = logp.gather(1, actions[:, None]).squeeze(1)
    selected_q = q.gather(1, actions[:, None]).squeeze(1)
    correction = (p * q).sum(dim=1)
    return -((r - selected_q) * selected_logp + correction).mean()


def verified_root_sft(
    row_nll: Tensor,
    root_ids: Sequence[str],
    verified: Tensor,
    root_weight: Tensor,
) -> Tensor:
    """Root-balanced SFT on train-only, verified, response-masked per-row NLL.

    Verification/split custody and cross-batch exposure caps are caller duties.
    Root weights must be detached, constant within each root and in [0.5, 2].
    Normalize across roots, so repeated views in a batch do not increase mass.
    """
    if row_nll.ndim != 1 or row_nll.numel() == 0 or not row_nll.is_floating_point():
        raise ValueError("expected a nonempty vector of response NLL values")
    if len(root_ids) != row_nll.numel() or verified.shape != row_nll.shape:
        raise ValueError("incompatible root or verification shapes")
    if root_weight.shape != row_nll.shape or root_weight.device != row_nll.device:
        raise ValueError("incompatible root weight")
    if verified.dtype != torch.bool or not bool(verified.all()):
        raise ValueError("every SFT row requires independent verification")
    w = root_weight.detach().to(row_nll.dtype)
    if not bool(torch.isfinite(row_nll).all() and (row_nll >= 0).all()):
        raise ValueError("invalid response NLL")
    if not bool(torch.isfinite(w).all() and ((w >= 0.5) & (w <= 2)).all()):
        raise ValueError("invalid root weights")
    by_root: dict[str, list[int]] = {}
    for i, root in enumerate(root_ids):
        if not isinstance(root, str) or not root.strip():
            raise ValueError("invalid root id")
        by_root.setdefault(root, []).append(i)
    losses, weights = [], []
    for indices in by_root.values():
        index = torch.tensor(indices, device=row_nll.device)
        selected = w[index]
        if not bool((selected == selected[0]).all()):
            raise ValueError("all views of a root must have one weight")
        losses.append(row_nll[index].mean())
        weights.append(selected[0])
    mass = torch.stack(weights)
    return (torch.stack(losses) * mass).sum() / mass.sum()
