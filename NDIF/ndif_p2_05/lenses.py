"""NDIF-P2-05 strictly Phase-2 compliant single-visit lens candidates (0 B external weights).

Both lenses obey the exact official Looped Lens Challenge Phase 2 contract:
    lens(model, h, block_states, layer) -> torch.Tensor[10] (int64 token ids, best first)

  - Single read position only (`h: [2304]`, `block_states: [m, 2304]`, `layer: int`).
  - Zero prompt access, zero cross-position state, zero cross-visit state.
  - Zero raw weight reading (calls only `model`'s own modules).
  - Zero external weights (0 B on Hugging Face Hub), multi-GPU device-safe.
"""

from __future__ import annotations

import torch
from nnsight import TransformersModel


def _unweighted_rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)


def _orthogonalize_against_rows(vec: torch.Tensor, basis_rows: torch.Tensor) -> torch.Tensor:
    """Gram-Schmidt orthogonalization of 1D float32 vector against rows of basis_rows [K, D]."""
    out = vec.float().clone()
    if basis_rows.numel() == 0:
        return out
    qs: list[torch.Tensor] = []
    for k in range(basis_rows.shape[0]):
        u = basis_rows[k].to(device=out.device, dtype=torch.float32)
        for q in qs:
            u = u - (u @ q) * q
        norm = u.norm()
        if norm > 1e-6:
            q = u / norm
            qs.append(q)
            out = out - (out @ q) * q
    return out


def ilb_core_orth01(
    model: TransformersModel,
    h: torch.Tensor,
    block_states: torch.Tensor,
    layer: int,
) -> torch.Tensor:
    """Arm 0 — Banked zero-weight baseline (6/10 on official practice, 0 B external weights)."""
    _ = layer
    m = int(block_states.shape[0])
    if m >= 2:
        core = torch.cat([block_states[2:].to(h.device), h.unsqueeze(0)], dim=0)
    elif m == 1:
        core = torch.cat([block_states.to(h.device), h.unsqueeze(0)], dim=0)
    else:
        core = h.unsqueeze(0)

    mixed = _unweighted_rms_norm(core).mean(dim=0)
    if m > 0:
        b_pre = block_states[: min(2, m)].to(h.device)
        mixed = _orthogonalize_against_rows(mixed, b_pre)

    llm = model.model.language_model
    scores = model.lm_head(llm.norm(mixed.to(torch.bfloat16)))
    return scores.float().topk(10).indices


def coda_self_decode_19(
    model: TransformersModel,
    h: torch.Tensor,
    block_states: torch.Tensor,
    layer: int,
) -> torch.Tensor:
    """Arm 1 — Prespecified general-purpose block-state-aware single-visit self-decoder (0 B weights).

    Transports any single-visit activation pair `(h, block_states)` onto Inkling-2-Mini's
    canonical early-Coda decoding plane (entry to physical layer L20 / Visit 44) by executing
    only the model's own token-local (`seq_len = 1`) early Coda layers L18..L19:
      - For pre-Coda visits `layer < 42`: executes `L18` (which natively mixes `[block_states, h]`
        through learned `BlockAttentionResidual`, archives `h` onto `block_states` at the
        6-layer block boundary, and applies L18's token-local MoE FFN) followed by `L19`.
      - For `layer == 42`: executes `L18` then `L19`.
      - For `layer == 43`: executes `L19` alone (1 layer).
      - For `layer >= 44`: identity (0 extra layers) into `llm.norm` -> `model.lm_head`.

    Uses zero other token positions (`seq_len = 1`, zero KV cache, zero prompt text), zero
    external weights, zero raw weight reading, and zero task-specific fitting.
    """
    llm = model.model.language_model
    x_cur = h.unsqueeze(0).unsqueeze(0)                         # [1, 1, D]
    bs_cur = block_states.to(h.device).unsqueeze(0).unsqueeze(0)  # [1, 1, m, D]

    start_l = 18 if int(layer) < 42 else (int(layer) - 24)
    for lay_idx in range(start_l, 20):
        layer_mod = llm.layers[lay_idx]
        rd = torch.zeros((1, 1), dtype=torch.long, device=x_cur.device)
        new_x = layer_mod(x_cur, bs_cur, relative_distance=rd, position_ids=rd)
        if lay_idx % 6 == 0:
            bs_cur = torch.cat([bs_cur.to(x_cur.device), x_cur.unsqueeze(-2)], dim=-2)
        x_cur = new_x
        bs_cur = bs_cur.to(x_cur.device)

    out_vec = x_cur[0, 0]
    scores = model.lm_head(llm.norm(out_vec.to(torch.bfloat16)))
    return scores.float().topk(10).indices
