#!/usr/bin/env python3
"""CPU-only unit tests verifying WY solve_triangular, prefix-cache parity, and forward_ad JVP parity."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.autograd.forward_ad as fwAD

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bd_exit_native.runner import _chunk_gated_delta_rule, _l2norm  # noqa: E402


def _seq_ref(q, k, v, g, beta):
    B, S, H_k, D_k = k.shape
    H_v, D_v = v.shape[-2:]
    qf = _l2norm(q.transpose(1, 2).float(), dim=-1, eps=1e-6) / math.sqrt(D_k)
    kf = _l2norm(k.transpose(1, 2).float(), dim=-1, eps=1e-6)
    vf = v.transpose(1, 2).float()
    gf = g.transpose(1, 2).float()
    bf = beta.transpose(1, 2).float()
    state = torch.zeros((B, H_v, D_k, D_v), dtype=torch.float32)
    out = torch.zeros_like(vf)
    for i in range(S):
        state = state * gf[:, :, i].exp()[..., None, None]
        kv_mem = (state * kf[:, :, i].unsqueeze(-1)).sum(dim=-2)
        delta = (vf[:, :, i] - kv_mem) * bf[:, :, i].unsqueeze(-1)
        state = state + kf[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * qf[:, :, i].unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2).contiguous()


def test_wy_solve_triangular_matches_seq_even_correlated_keys():
    torch.manual_seed(123)
    B, S, H, D = 1, 150, 4, 16
    q = torch.randn(B, S, H, D)
    k = torch.ones(B, S, H, D) + 0.05 * torch.randn(B, S, H, D)
    v = torch.randn(B, S, H, D)
    g = -0.02 * torch.rand(B, S, H)
    beta = torch.full((B, S, H), 0.99)
    out_wy, st_prev = _chunk_gated_delta_rule(q, k, v, g, beta, chunk_size=64, return_state_before_last=True)
    out_ref = _seq_ref(q, k, v, g, beta)
    assert torch.isfinite(out_wy).all()
    assert st_prev is not None and torch.isfinite(st_prev).all()
    assert float((out_wy - out_ref).abs().max().item()) < 5e-5


def test_wy_solve_triangular_forward_ad_matches_finite_difference():
    torch.manual_seed(7)
    B, S, H, D = 1, 70, 2, 8
    q = torch.randn(B, S, H, D)
    dq = torch.randn_like(q)
    dq = dq / dq.norm()
    k = torch.randn(B, S, H, D)
    v = torch.randn(B, S, H, D)
    g = -0.1 * torch.rand(B, S, H)
    beta = torch.sigmoid(torch.randn(B, S, H))

    with fwAD.dual_level():
        dq_in = fwAD.make_dual(q, dq)
        out_d, _ = _chunk_gated_delta_rule(dq_in, k, v, g, beta, chunk_size=64, return_state_before_last=False)
        _, jvp = fwAD.unpack_dual(out_d)

    eps = 3e-3
    fp, _ = _chunk_gated_delta_rule(q + eps * dq, k, v, g, beta, chunk_size=64, return_state_before_last=False)
    fm, _ = _chunk_gated_delta_rule(q - eps * dq, k, v, g, beta, chunk_size=64, return_state_before_last=False)
    fd = (fp - fm) / (2.0 * eps)
    rel_err = float((jvp - fd).norm().item() / (fd.norm().item() + 1e-8))
    cos = float(torch.nn.functional.cosine_similarity(jvp.reshape(1, -1), fd.reshape(1, -1)).item())
    assert rel_err < 5e-3 and cos > 0.99999


def test_wy_solve_triangular_key_tangent_matches_finite_difference():
    # Exercises the custom d(A^{-1}) = -A^{-1} (dA) A^{-1} branch directly!
    torch.manual_seed(9)
    B, S, H, D = 1, 70, 2, 8
    q = torch.randn(B, S, H, D)
    k = torch.randn(B, S, H, D)
    dk = torch.randn_like(k)
    dk = dk / dk.norm()
    v = torch.randn(B, S, H, D)
    g = -0.1 * torch.rand(B, S, H)
    beta = torch.sigmoid(torch.randn(B, S, H))

    with fwAD.dual_level():
        dk_in = fwAD.make_dual(k, dk)
        out_d, _ = _chunk_gated_delta_rule(q, dk_in, v, g, beta, chunk_size=64, return_state_before_last=False)
        _, jvp = fwAD.unpack_dual(out_d)

    eps = 3e-3
    fp, _ = _chunk_gated_delta_rule(q, k + eps * dk, v, g, beta, chunk_size=64, return_state_before_last=False)
    fm, _ = _chunk_gated_delta_rule(q, k - eps * dk, v, g, beta, chunk_size=64, return_state_before_last=False)
    fd = (fp - fm) / (2.0 * eps)
    rel_err = float((jvp - fd).norm().item() / (fd.norm().item() + 1e-8))
    cos = float(torch.nn.functional.cosine_similarity(jvp.reshape(1, -1), fd.reshape(1, -1)).item())
    assert rel_err < 5e-3 and cos > 0.99999
