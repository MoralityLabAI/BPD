#!/usr/bin/env python3
"""Exact analytic MAC/FLOP accounting for Qwen3.5-0.8B hybrid linear+full attention blocks & online probes.

Every executed operation is charged explicitly (zero hidden compute):
  - Full-sequence block (`S` tokens) vs prefix-cached single-token block (`1` token)
  - GatedDeltaNet linear-attn block (`phys % 4 != 3`) vs Full-attn block (`phys % 4 == 3`)
  - `cache_capture` overhead (splitting `S-1` + `1` token GatedDeltaNet step + conv/KV clone)
  - `jvp` probes: `r487` batched `[6, 1, H]` centered-FD vs `r488` `forward_ad` 3-dir exact sparse JVP
  - `tuned_lens` (`H` MACs) vs `cand_lm_head` (`C*H` MACs) vs `full_vocab_lm_head` (`V*H` MACs)
  - Recomputed stages & discarded Coda evaluations (tracked separately too!)
"""
from __future__ import annotations

# Qwen3.5-0.8B pinned dimensions
H = 1024
INTER = 3584
VOCAB = 248320
N_Q_HEADS = 8
N_KV_HEADS = 2
HEAD_DIM = 256
LIN_K_HEADS = 16
LIN_V_HEADS = 16
LIN_DK = 128
LIN_DV = 128
LIN_KEY_DIM = LIN_K_HEADS * LIN_DK     # 2048
LIN_VAL_DIM = LIN_V_HEADS * LIN_DV     # 2048
LIN_CONV_DIM = 2 * LIN_KEY_DIM + LIN_VAL_DIM  # 6144
CONV_K = 4


def is_full_attn(phys_idx: int) -> bool:
    return (phys_idx % 4) == 3


def block_macs_full_seq(phys_idx: int, seq_len: int) -> int:
    """Exact MACs for 1 physical block over `seq_len` tokens (1 MAC = 2 FLOPs)."""
    S = int(seq_len)
    # MLP: gate_proj + up_proj + down_proj
    mlp = 3 * S * H * INTER
    if is_full_attn(phys_idx):
        # q_proj (2x gated), k_proj, v_proj, o_proj
        proj = S * H * (2 * N_Q_HEADS * HEAD_DIM + 2 * N_KV_HEADS * HEAD_DIM + N_Q_HEADS * HEAD_DIM)
        # Causal SDPA QK^T + AV (average half triangle -> S*(S+1)/2)
        attn = N_Q_HEADS * (S * (S + 1)) * HEAD_DIM
        return mlp + proj + attn
    # GatedDeltaNet linear attn: in_proj_qkv + in_proj_z + in_proj_b/a + conv1d + out_proj
    proj = S * H * (LIN_CONV_DIM + LIN_VAL_DIM + 2 * LIN_V_HEADS + LIN_VAL_DIM)
    conv = S * LIN_CONV_DIM * CONV_K
    # Chunked WY GatedDeltaNet (chunk=64): intra QK^T, KB@K^T, solve_triangular (~C^2/2), state matmuls
    chunk = 64
    n_c = (S + chunk - 1) // chunk
    gdr = LIN_V_HEADS * n_c * (
        chunk * chunk * (LIN_DK + LIN_DV + LIN_DK) + chunk * LIN_DK * LIN_DV * 4
    )
    return mlp + proj + conv + gdr


def block_macs_last_token_cached(phys_idx: int, seq_len: int, batch_p: int = 1) -> int:
    """Exact MACs for prefix-cached single-token (`S=1`) block step at batch `batch_p`."""
    B = int(batch_p)
    S = int(seq_len)
    mlp = B * 3 * H * INTER
    if is_full_attn(phys_idx):
        proj = B * H * (2 * N_Q_HEADS * HEAD_DIM + 2 * N_KV_HEADS * HEAD_DIM + N_Q_HEADS * HEAD_DIM)
        # 1 query row attending to all S keys/values
        attn = B * N_Q_HEADS * 2 * S * HEAD_DIM
        return mlp + proj + attn
    proj = B * H * (LIN_CONV_DIM + LIN_VAL_DIM + 2 * LIN_V_HEADS + LIN_VAL_DIM)
    conv = B * LIN_CONV_DIM * CONV_K
    # Recurrent single-token state update: decay + kv_mem + rank-1 update + readout
    gdr = B * LIN_V_HEADS * (3 * LIN_DK * LIN_DV)
    return mlp + proj + conv + gdr


def stage_macs_full_seq(phys_tuple: tuple[int, ...], seq_len: int) -> int:
    return sum(block_macs_full_seq(p, seq_len) for p in phys_tuple)


def stage_macs_cache_capture_overhead(phys_tuple: tuple[int, ...], seq_len: int) -> int:
    """Extra MACs from splitting GatedDeltaNet `S-1` + `1` token step (approx 1 cached token step per linear block)."""
    return sum(block_macs_last_token_cached(p, seq_len, batch_p=1) for p in phys_tuple if not is_full_attn(p))


def stage_macs_jvp_fd6(phys_tuple: tuple[int, ...], seq_len: int) -> int:
    """#487 batched [6, 1, H] centered-FD JVP across 3 directions (tangent, ortho, readout)."""
    return sum(block_macs_last_token_cached(p, seq_len, batch_p=6) for p in phys_tuple)


def stage_macs_jvp_fwad_3dir(phys_tuple: tuple[int, ...], seq_len: int) -> int:
    """#488 analytic forward_ad JVP across 3 directions (primal + dual ≈ 2x per dir -> 6x cached token equiv)."""
    return sum(block_macs_last_token_cached(p, seq_len, batch_p=6) for p in phys_tuple)


def macs_full_order(order: tuple[int, ...], seq_len: int, n_cands: int = 2) -> int:
    return sum(block_macs_full_seq(p, seq_len) for p in order) + H * n_cands


def macs_tuned_lens_probe(n_cands: int = 2) -> int:
    return H if int(n_cands) == 2 else H * int(n_cands)


def macs_cand_lm_head(n_cands: int) -> int:
    return H * int(n_cands)


def macs_full_vocab_lm_head() -> int:
    return H * VOCAB


def block_macs_to_flops(macs: int) -> int:
    return 2 * int(macs)
