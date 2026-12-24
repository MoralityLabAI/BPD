"""NDIF-P2-05 strictly Phase-2 compliant single-visit candidate: coda_self_decode_19.

Zero external weights (0 B on Hugging Face Hub), strictly single-visit, single-position
(`seq_len = 1`), multi-GPU device-safe, zero prompt access, zero raw weight reading.

Interface contract (strictly Phase 2 compliant):
    coda_self_decode_19(model, h, block_states, layer) -> torch.Tensor[10] (int64 token ids, best first)
"""

from __future__ import annotations

import torch
from nnsight import TransformersModel


def coda_self_decode_19(
    model: TransformersModel,
    h: torch.Tensor,
    block_states: torch.Tensor,
    layer: int,
) -> torch.Tensor:
    """Native single-token early-Coda (L18..L19) block-state-aware self-decoder.

    Transports `(h, block_states)` from any layer visit `layer in 0..47` onto
    Inkling-2-Mini's canonical early-Coda decoding plane (entry to L20 / Visit 44)
    using only the model's own token-local (`seq_len = 1`) Coda layers L18..L19,
    then unembeds via `model.model.language_model.norm` and `model.lm_head`.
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
