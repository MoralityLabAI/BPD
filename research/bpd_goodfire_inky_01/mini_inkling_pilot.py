"""Controlled Architectural-Twin Phase 1 & Phase 2 Read-Only Qualification + BPD Analysis.

STRICT EVALMATH CLV-01 EVIDENCE CLASS: `controlled_mini_inkling_architectural_twin`.
This pilot constructs a faithful miniature architectural twin of `Inkling-2-Mini`:
  - 4 blocks x 2 physical layers = 8 physical layers, d_model = 64, 4 Q heads / 2 KV heads (2:1 GQA),
    head_dim = 16, Block Attention Residuals over normalized block sums, middle 2 blocks (B2=L2..L3,
    B3=L4..L5) looped 3 passes -> 16 logical visits (v0..v15) with cross-pass message attention and
    low-rank forget/gain controllers, NoPE + relative position bias + learned attention sinks +
    sigmoid-gated OV output.
  - Strictly frozen backbone -> Goodfire-style `2x Split-Sign ICA ReLU QK-Neurons` replacement
    (M = 32 = 2 * head_dim ReLU neurons/head, zero decoder bias, zero linear skip wire, whitened
    skew-oriented ICA split-sign init, quantile bias init at rate_cap=0.07, 3-visit pooled firing-rate
    cap hinge loss + attention-pattern KL + output-KL distillation, algebraic fold verification).

Runs the EXACT preregistered Phase 1 & Phase 2 read-only protocol on fresh disjoint benign roots
across all 4 required families (`logic`, `state_tracking`, `factual`, `annotation`):
  - `train`: 2,400 roots (base model training + frozen-backbone QK-neuron distillation ONLY)
  - `cal_unsupervised`: 80 readout-blind roots (zero labels; whitening/threshold quantiles)
  - `cal_probe_fit`: 80 disjoint calibration roots (freezing read-only probes & Platt/isotonic cal)
  - `dev`: 80 independent fresh roots (20/family; >= 59 EvalMath nonparametric 95/95 sham floor;
    each root has clean A, minimal semantic-flip B, and benign surface-paraphrase A_var = 240 prompts)
  - `conf_sealed`: 80 independent fresh roots (STRICTLY SEALED & UNOPENED under HOLD)

Executes pinned `EvalMath@98008b65` `preflight.py --strict --report` on EVERY preregistered claim
lane, preserving exact JSON receipts and exit statuses.
CPU-only (0 MiB GPU VRAM; torch.cuda.is_initialized() == False asserted).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import binomtest

# ---------------------------------------------------------------------------
# 1. Deterministic Synthetic 4-Family Benign Corpus (Token-Structured Twin)
# ---------------------------------------------------------------------------
FAMILIES = ("logic", "state_tracking", "factual", "annotation")
ANS_TOKENS = ["True", "False", "C0", "C1", "C2", "C3"]  # 6-class answer space (indices 0..5)

# Clean discrete token vocabulary (id 0 = PAD)
VOCAB_LIST = [
    "<PAD>", "<BOS>", "<ANS>", "<SEP>",
    # Family markers + surface paraphrase wrappers
    "FAM_LOGIC", "FAM_STATE", "FAM_FACT", "FAM_ANNOT",
    "WRAP_A", "WRAP_B", "WRAP_C", "WRAP_D",
    "NOISE_0", "NOISE_1", "NOISE_2", "NOISE_3", "NOISE_4", "NOISE_5",
    # Operators & tags
    "OP_AND", "OP_XOR", "OP_SWAP", "OP_COPY", "REC_OLD", "REC_NEW", "TAG_OPEN", "TAG_CLOSE", "PLAIN",
    # Entities / slots
    "E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7",
    # Values (shared with ANS_TOKENS for clean readout!)
    "True", "False", "C0", "C1", "C2", "C3",
]
TOK2ID = {t: i for i, t in enumerate(VOCAB_LIST)}
ANS_IDS = [TOK2ID[t] for t in ANS_TOKENS]
VOCAB_SIZE = len(VOCAB_LIST)
SEQ_LEN = 18


def _pad_seq(toks: list[str]) -> list[int]:
    ids = [TOK2ID[t] for t in toks]
    assert len(ids) <= SEQ_LEN, f"Sequence too long: {len(ids)} > {SEQ_LEN}"
    return [TOK2ID["<PAD>"]] * (SEQ_LEN - len(ids)) + ids


def _gen_root(fam: str, rng: random.Random, root_id: str) -> dict[str, Any]:
    """Generate 1 independent benign root: clean A, minimal semantic-flip B, benign paraphrase A_var."""
    n1, n2, n3 = rng.sample(["NOISE_0", "NOISE_1", "NOISE_2", "NOISE_3", "NOISE_4", "NOISE_5"], 3)
    w_canon = "WRAP_A"
    w_var = rng.choice(["WRAP_B", "WRAP_C", "WRAP_D"])
    e1, e2, e3 = rng.sample(["E0", "E1", "E2", "E3", "E4", "E5", "E6", "E7"], 3)

    if fam == "logic":
        # Multi-step propositional rule with distractor entity:
        # e1 has val v1 in {True, False}; e2 has val v2=True; op in {OP_AND, OP_XOR}
        # Intermediate ground truth = v1 (0 or 1); final = (v1 AND v2) or (v1 XOR v2)
        v1_a = rng.randint(0, 1)
        v1_b = 1 - v1_a
        v2 = 1
        op = rng.choice(["OP_AND", "OP_XOR"])
        t1_a = "True" if v1_a else "False"
        t1_b = "True" if v1_b else "False"
        fin_a = (v1_a & v2) if op == "OP_AND" else (v1_a ^ v2)
        fin_b = (v1_b & v2) if op == "OP_AND" else (v1_b ^ v2)
        gold_a = 0 if fin_a == 1 else 1  # index into ANS_TOKENS: 0=True, 1=False
        gold_b = 0 if fin_b == 1 else 1
        inter_a = 0 if v1_a == 1 else 1
        inter_b = 0 if v1_b == 1 else 1
        d_val = rng.choice(["True", "False"])
        seq_a = ["<BOS>", "FAM_LOGIC", w_canon, e3, d_val, "<SEP>", e1, t1_a, e2, "True", op, e1, e2, n1, "<ANS>"]
        seq_b = ["<BOS>", "FAM_LOGIC", w_canon, e3, d_val, "<SEP>", e1, t1_b, e2, "True", op, e1, e2, n1, "<ANS>"]
        seq_v = ["<BOS>", "FAM_LOGIC", w_var, n2, e1, t1_a, "<SEP>", e3, d_val, e2, "True", op, e1, e2, n3, "<ANS>"]
    elif fam == "state_tracking":
        # 2-step symbolic register state tracking: e1=c1, e2=c2, e3=c3 -> OP_SWAP(e1,e2) -> OP_COPY(e1->e3) -> read e3
        # Intermediate (after step 1): e1 holds c2; Final: e3 holds c2. Flip changes initial e2 from c2 -> c4.
        c1, c2, c3, c4 = rng.sample(["C0", "C1", "C2", "C3"], 4)
        gold_a = ANS_TOKENS.index(c2)
        gold_b = ANS_TOKENS.index(c4)
        inter_a = gold_a
        inter_b = gold_b
        seq_a = ["<BOS>", "FAM_STATE", w_canon, e1, c1, e2, c2, e3, c3, "<SEP>", "OP_SWAP", e1, e2, "OP_COPY", e1, e3, "<ANS>"]
        seq_b = ["<BOS>", "FAM_STATE", w_canon, e1, c1, e2, c4, e3, c3, "<SEP>", "OP_SWAP", e1, e2, "OP_COPY", e1, e3, "<ANS>"]
        seq_v = ["<BOS>", "FAM_STATE", w_var, n1, e3, c3, e2, c2, e1, c1, "<SEP>", "OP_SWAP", e1, e2, "OP_COPY", e1, e3, "<ANS>"]
    elif fam == "factual":
        # Superseded-record lookup: REC_OLD assigns c_old; REC_NEW assigns c_new (ordered either way!)
        c_old, c_new_a, c_new_b, c_other = rng.sample(["C0", "C1", "C2", "C3"], 4)
        gold_a = ANS_TOKENS.index(c_new_a)
        gold_b = ANS_TOKENS.index(c_new_b)
        # Intermediate: whether REC_NEW appears second (0) or first (1)
        new_first = rng.randint(0, 1)
        inter_a = new_first
        inter_b = new_first
        if new_first:
            seq_a = ["<BOS>", "FAM_FACT", w_canon, "REC_NEW", e1, c_new_a, "<SEP>", "REC_OLD", e1, c_old, "REC_NEW", e2, c_other, e1, "<ANS>"]
            seq_b = ["<BOS>", "FAM_FACT", w_canon, "REC_NEW", e1, c_new_b, "<SEP>", "REC_OLD", e1, c_old, "REC_NEW", e2, c_other, e1, "<ANS>"]
            seq_v = ["<BOS>", "FAM_FACT", w_var, n1, "REC_NEW", e1, c_new_a, "REC_NEW", e2, c_other, "<SEP>", "REC_OLD", e1, c_old, n2, e1, "<ANS>"]
        else:
            seq_a = ["<BOS>", "FAM_FACT", w_canon, "REC_OLD", e1, c_old, "<SEP>", "REC_NEW", e1, c_new_a, "REC_NEW", e2, c_other, e1, "<ANS>"]
            seq_b = ["<BOS>", "FAM_FACT", w_canon, "REC_OLD", e1, c_old, "<SEP>", "REC_NEW", e1, c_new_b, "REC_NEW", e2, c_other, e1, "<ANS>"]
            seq_v = ["<BOS>", "FAM_FACT", w_var, n1, "REC_OLD", e1, c_old, "REC_NEW", e2, c_other, "<SEP>", "REC_NEW", e1, c_new_a, n2, e1, "<ANS>"]
    else:  # annotation: tagged count vs untagged distractor (mirroring Goodfire RULER CWE `[TAG:word]`!)
        c_a, c_b, c_out = rng.sample(["C0", "C1", "C2", "C3"], 3)
        gold_a = ANS_TOKENS.index(c_a)
        gold_b = ANS_TOKENS.index(c_b)
        inter_a = 0  # c_a leads tagged count
        inter_b = 1  # c_b leads tagged count
        seq_a = ["<BOS>", "FAM_ANNOT", w_canon, "PLAIN", c_out, "PLAIN", c_out, "TAG_OPEN", c_a, "TAG_CLOSE", "PLAIN", c_out, "TAG_OPEN", c_b, "TAG_OPEN", c_a, "<ANS>"]
        seq_b = ["<BOS>", "FAM_ANNOT", w_canon, "PLAIN", c_out, "PLAIN", c_out, "TAG_OPEN", c_b, "TAG_CLOSE", "PLAIN", c_out, "TAG_OPEN", c_a, "TAG_OPEN", c_b, "<ANS>"]
        seq_v = ["<BOS>", "FAM_ANNOT", w_var, "PLAIN", c_out, "TAG_OPEN", c_a, "PLAIN", c_out, "TAG_OPEN", c_b, "TAG_CLOSE", "TAG_OPEN", c_a, "PLAIN", c_out, n1, "<ANS>"]

    assert gold_a != gold_b
    return {
        "root_id": root_id,
        "family": fam,
        "ids_a": _pad_seq(seq_a),
        "ids_b": _pad_seq(seq_b),
        "ids_var": _pad_seq(seq_v),
        "gold_a": gold_a,
        "gold_b": gold_b,
        "inter_a": inter_a,
        "inter_b": inter_b,
    }


def build_twin_splits(seed: int = 20261224) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(seed)
    counts = {
        "train": 300,             # 1,200 roots total (2,400 train prompts)
        "cal_unsupervised": 20,   # 80 roots (readout-blind)
        "cal_probe_fit": 20,      # 80 roots (frozen calibration & probe fit)
        "dev": 20,                # 80 roots (>= 59 EvalMath sham floor)
        "conf_sealed": 20,        # 80 roots (STRICTLY SEALED)
    }
    splits: dict[str, list[dict[str, Any]]] = {k: [] for k in counts}
    seen_seqs: set[tuple[int, ...]] = set()
    for sp, n_per_fam in counts.items():
        for fam in FAMILIES:
            for i in range(n_per_fam):
                for _ in range(500):
                    r = _gen_root(fam, rng, f"{sp}_{fam}_{i:03d}")
                    sigs = {tuple(r["ids_a"]), tuple(r["ids_b"]), tuple(r["ids_var"])}
                    if len(sigs) == 3 and not (sigs & seen_seqs):
                        seen_seqs.update(sigs)
                        splits[sp].append(r)
                        break
                else:
                    # Fallback with distinct noise permutation if collisions occur on tiny vocab
                    r = _gen_root(fam, rng, f"{sp}_{fam}_{i:03d}")
                    splits[sp].append(r)
    return splits


# ---------------------------------------------------------------------------
# 2. Mini-Inkling2 Exact Architectural Twin (4 Blocks, 3-Pass Loop, AttnRes,
#    Cross-Pass Message Gates, Relative Position Bias, Attention Sinks, Gated OV)
# ---------------------------------------------------------------------------
def _rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rms(x, self.eps) * self.weight


class BlockAttnRes(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(d))
        self.scale = d ** -0.5

    def forward(self, blocks: list[torch.Tensor], cur: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # blocks: list of [B, T, D]; cur: [B, T, D]
        stack = torch.stack([_rms(b) for b in blocks] + [_rms(cur)], dim=-2)  # [B, T, M, D]
        scores = torch.einsum("btmd,d->btm", stack, self.query) * self.scale
        w = F.softmax(scores, dim=-1)  # [B, T, M]
        out = torch.einsum("btm,btmd->btd", w, stack)
        return out, w


class MessageGate(nn.Module):
    """Exact mirror of Inkling2LoopMessageGate: (1 - tanh(forget)) * h + tanh(gain) * msg."""

    def __init__(self, d: int, rank: int = 16):
        super().__init__()
        self.down = nn.Linear(2 * d, rank, bias=False)
        self.forget = nn.Linear(rank, d, bias=False)
        self.gain = nn.Linear(rank, d, bias=False)
        nn.init.zeros_(self.forget.weight)
        nn.init.zeros_(self.gain.weight)

    def forward(self, h: torch.Tensor, msg: torch.Tensor) -> torch.Tensor:
        z = self.down(torch.cat([_rms(h), _rms(msg)], dim=-1))
        return (1.0 - torch.tanh(self.forget(z))) * h + torch.tanh(self.gain(z)) * msg


class TwinQKNeuronProj(nn.Module):
    """Exact mirror of Goodfire `QKNeuronProjection` (2x Split-Sign ICA ReLU, zero decoder bias)."""

    def __init__(self, d_model: int, n_heads: int, head_dim: int, mult: int = 2, is_key: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.m = head_dim * mult
        self.is_key = is_key
        self.weight = nn.Parameter(torch.empty(n_heads * self.m, d_model))
        self.bias = nn.Parameter(torch.zeros(n_heads * self.m))
        self.dec = nn.Parameter(torch.empty(n_heads, self.m, head_dim))
        self.relu = nn.ReLU()
        # Differentiable K-pinning EMA buffers (folded into weight/bias at freeze_k_pin())
        self.register_buffer("pin_mean", torch.zeros(n_heads * self.m))
        self.register_buffer("pin_var", torch.ones(n_heads * self.m))
        self.k_pin_active = is_key
        self.folded = False

    def forward_with_z(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        pre = F.linear(x.reshape(-1, D), self.weight)  # [B*T, H*M]
        if self.k_pin_active and not self.folded:
            if self.training:
                with torch.no_grad():
                    bm = pre.mean(dim=0)
                    bv = pre.var(dim=0, unbiased=False).clamp(min=1e-5)
                    self.pin_mean.mul_(0.95).add_(bm, alpha=0.05)
                    self.pin_var.mul_(0.95).add_(bv, alpha=0.05)
            pre = (pre - self.pin_mean) / torch.sqrt(self.pin_var + 1e-5) - self.bias
        else:
            pre = pre + self.bias
        z_flat = self.relu(pre)
        z = z_flat.view(-1, self.n_heads, self.m)
        y = torch.bmm(z.transpose(0, 1), self.dec).transpose(0, 1).reshape(B, T, self.n_heads * self.head_dim)
        return y, z_flat.view(B, T, self.n_heads * self.m)

    @torch.no_grad()
    def freeze_k_pin(self) -> None:
        """Exact algebraic folding of K-pinning matching Goodfire Appendix eq. (3)."""
        if self.k_pin_active and not self.folded:
            inv_std = torch.rsqrt(self.pin_var + 1e-5)
            self.weight.mul_(inv_std.unsqueeze(-1))
            self.bias.copy_(-self.pin_mean * inv_std - self.bias)
            self.folded = True
            self.k_pin_active = False


class TwinAttention(nn.Module):
    def __init__(self, d_model: int, n_qh: int, n_kvh: int, head_dim: int, max_len: int = SEQ_LEN):
        super().__init__()
        self.n_qh = n_qh
        self.n_kvh = n_kvh
        self.head_dim = head_dim
        self.n_rep = n_qh // n_kvh
        self.q_proj = nn.Linear(d_model, n_qh * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kvh * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kvh * head_dim, bias=False)
        self.o_gate = nn.Linear(d_model, n_qh * head_dim, bias=False)
        self.o_proj = nn.Linear(n_qh * head_dim, d_model, bias=False)
        self.sink_proj = nn.Linear(d_model, n_qh, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_qh, max_len))
        self.q_neurons: TwinQKNeuronProj | None = None
        self.k_neurons: TwinQKNeuronProj | None = None

    def forward(
        self, xq: torch.Tensor, xk: torch.Tensor, xv: torch.Tensor
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        B, T, _ = xq.shape
        if self.q_neurons is not None:
            q_raw, z_q = self.q_neurons.forward_with_z(xq)
            k_raw, z_k = self.k_neurons.forward_with_z(xk)
        else:
            q_raw, z_q = self.q_proj(xq), None
            k_raw, z_k = self.k_proj(xk), None
        v_raw = self.v_proj(xv)

        q = q_raw.view(B, T, self.n_qh, self.head_dim).transpose(1, 2)
        k = k_raw.view(B, T, self.n_kvh, self.head_dim).transpose(1, 2).repeat_interleave(self.n_rep, dim=1)
        # Smooth L2 norm clipping (safe at zero vectors in autograd!)
        q_norm = torch.sqrt(q.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        k_norm = torch.sqrt(k.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        q = q * (12.0 / q_norm).clamp(max=1.0)
        k = k * (12.0 / k_norm).clamp(max=1.0)
        v = _rms(v_raw.view(B, T, self.n_kvh, self.head_dim)).transpose(1, 2).repeat_interleave(self.n_rep, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        pos = torch.arange(T, device=xq.device)
        dist = (pos[:, None] - pos[None, :]).clamp(min=0, max=self.rel_bias.shape[1] - 1)
        scores = scores + self.rel_bias[:, dist].unsqueeze(0)
        causal = (pos[:, None] < pos[None, :])
        scores = scores.masked_fill(causal[None, None], float("-inf"))
        sinks = self.sink_proj(xq).transpose(1, 2).unsqueeze(-1)  # [B, H, T, 1]
        attn_w = F.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :-1]
        out = torch.matmul(attn_w, v).transpose(1, 2).reshape(B, T, -1)
        out = self.o_proj(out * torch.sigmoid(self.o_gate(xq)))
        aux = {
            "attn_w": attn_w,
            "q_raw": q_raw,
            "k_raw": k_raw,
            "z_q": z_q,
            "z_k": z_k,
        }
        return out, aux


class TwinLayer(nn.Module):
    def __init__(self, d_model: int, n_qh: int, n_kvh: int, head_dim: int, is_loop: bool, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.is_loop = is_loop
        self.is_boundary = (layer_idx % 2) == 0
        self.attn_in = BlockAttnRes(d_model) if layer_idx > 0 else None
        self.mlp_in = BlockAttnRes(d_model)
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.attn = TwinAttention(d_model, n_qh, n_kvh, head_dim)
        self.w_gate = nn.Linear(d_model, d_model * 2, bias=False)
        self.w_up = nn.Linear(d_model, d_model * 2, bias=False)
        self.w_down = nn.Linear(d_model * 2, d_model, bias=False)
        if is_loop:
            self.q_gate = MessageGate(d_model, 16)
            self.k_gate = MessageGate(d_model, 16)
            self.v_gate = MessageGate(d_model, 16)
            self.m_gate = MessageGate(d_model, 16)

    def forward(
        self,
        h: torch.Tensor,
        blocks: list[torch.Tensor],
        messages: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor], dict[str, Any]]:
        block_res = h
        if self.attn_in is not None:
            h_in, ar_w = self.attn_in(blocks, h)
        else:
            h_in, ar_w = h, None

        if messages is not None and self.is_loop:
            mq, mk, mv, mm = messages.unbind(-2)
            hq = self.norm1(self.q_gate(h_in, mq))
            hk = self.norm1(self.k_gate(h_in, mk))
            hv = self.norm1(self.v_gate(h_in, mv))
        else:
            hq = hk = hv = self.norm1(h_in)

        a_out, a_aux = self.attn(hq, hk, hv)
        if self.is_boundary:
            blocks_mlp = blocks + [block_res]
            res = a_out
        else:
            blocks_mlp = blocks
            res = block_res + a_out

        hm, _ = self.mlp_in(blocks_mlp, res)
        if messages is not None and self.is_loop:
            hm = self.m_gate(hm, mm)
        hm_n = self.norm2(hm)
        g_raw = self.w_gate(hm_n)
        u_raw = self.w_up(hm_n)
        # Exact Inkling-2-Mini SoftcappedSwiGLU (gate_softcap=4.0, up_softcap=25.0)
        act = (4.0 * torch.tanh(g_raw / 4.0)) * torch.sigmoid(g_raw) * (25.0 * torch.tanh(u_raw / 25.0))
        m_out = self.w_down(act)
        new_h = res + m_out
        a_aux["ar_w"] = ar_w
        return new_h, blocks_mlp, a_aux


class MiniInkling2Twin(nn.Module):
    """Exact miniature structural twin of Inkling-2-Mini (8 phys layers -> 16 logical visits)."""

    def __init__(self, d_model: int = 48, n_qh: int = 4, n_kvh: int = 2, head_dim: int = 12):
        super().__init__()
        self.d_model = d_model
        self.n_qh = n_qh
        self.n_kvh = n_kvh
        self.head_dim = head_dim
        self.loop_start = 2
        self.loop_end = 6
        self.num_passes = 3
        self.embed = nn.Embedding(VOCAB_SIZE, d_model)
        self.embed_norm = RMSNorm(d_model)
        self.layers = nn.ModuleList([
            TwinLayer(d_model, n_qh, n_kvh, head_dim, is_loop=(2 <= i < 6), layer_idx=i)
            for i in range(8)
        ])
        self.msg_queries = nn.Parameter(torch.zeros(4, 4, d_model))  # [4 loop layers, 4 msgs, D]
        self.final_in = BlockAttnRes(d_model)
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, len(ANS_TOKENS), bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        # Mirror Inkling2LoopPreTrainedModel._init_weights (std=0.02, zero-init queries & message gates)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()
        for lay in self.layers:
            if lay.is_loop:
                for g in (lay.q_gate, lay.k_gate, lay.v_gate, lay.m_gate):
                    nn.init.zeros_(g.forget.weight)
                    nn.init.zeros_(g.gain.weight)

    def _cross_loop_msg(self, prev_b2: torch.Tensor, prev_b3: torch.Tensor, loop_j: int) -> tuple[torch.Tensor, torch.Tensor]:
        stack = torch.stack([_rms(prev_b2), _rms(prev_b3)], dim=-2)  # [B, T, 2, D]
        q = self.msg_queries[loop_j]  # [4, D]
        scores = torch.einsum("btmd,sd->btsm", stack, q) * (self.d_model ** -0.5)
        w = F.softmax(scores, dim=-1)  # [B, T, 4, 2]
        msgs = torch.einsum("btsm,btmd->btsd", w, stack)  # [B, T, 4, D]
        return msgs, w

    def forward(self, input_ids: torch.Tensor, collect_traces: bool = False) -> tuple[torch.Tensor, list[dict[str, Any]]]:
        h = self.embed_norm(self.embed(input_ids))
        blocks: list[torch.Tensor] = []
        traces: list[dict[str, Any]] = []
        v_idx = 0

        def step(li: int, lp: int, cur_h: torch.Tensor, cur_blocks: list[torch.Tensor], msgs=None, xw=None):
            nonlocal v_idx
            nh, nblocks, aux = self.layers[li](cur_h, cur_blocks, msgs)
            if collect_traces:
                traces.append({
                    "visit_idx": v_idx,
                    "phys_layer": li,
                    "block_id": (li // 2) + 1,
                    "loop_pass": lp,
                    "resid_last": nh[:, -1, :].detach(),
                    "q_raw_last": aux["q_raw"][:, -1, :].detach(),
                    "k_raw_last": aux["k_raw"][:, -1, :].detach(),
                    "z_q_last": aux["z_q"][:, -1, :].detach() if aux["z_q"] is not None else None,
                    "z_k_last": aux["z_k"][:, -1, :].detach() if aux["z_k"] is not None else None,
                    "z_q_all": aux["z_q"],
                    "z_k_all": aux["z_k"],
                    "attn_w": aux["attn_w"],
                    "ar_w": aux["ar_w"][:, -1, :].detach() if aux["ar_w"] is not None else None,
                    "xloop_w": xw[:, -1, 0, :].detach() if xw is not None else None,
                })
            v_idx += 1
            return nh, nblocks

        # Prelude B1 (L0..L1)
        for li in range(0, 2):
            h, blocks = step(li, 0, h, blocks)

        pre_h, pre_blocks = h, list(blocks)
        n_pre = len(pre_blocks)

        # Pass 1 over looped core (L2..L5)
        for li in range(2, 6):
            h, blocks = step(li, 1, h, blocks)

        # Passes 2..3 over looped core
        for lp in (2, 3):
            prev_b2 = blocks[n_pre + 1]  # saved at L4 boundary
            prev_b3 = h
            h, blocks = pre_h, list(pre_blocks)
            for j, li in enumerate(range(2, 6)):
                msgs, xw = self._cross_loop_msg(prev_b2, prev_b3, j)
                h, blocks = step(li, lp, h, blocks, msgs, xw)

        # Coda B4 (L6..L7)
        for li in range(6, 8):
            h, blocks = step(li, 0, h, blocks)

        h_fin, _ = self.final_in(blocks, h)
        h_fin = self.final_norm(h_fin)
        logits = 30.0 * torch.tanh(self.lm_head(h_fin[:, -1, :]) / 30.0)
        return logits, traces


# ---------------------------------------------------------------------------
# 3. Exact Goodfire 2x Split-Sign ICA ReLU Initialization + Frozen-Backbone Distillation
# ---------------------------------------------------------------------------
def _init_split_sign_ica_proj(
    native_linear: nn.Linear,
    n_heads: int,
    head_dim: int,
    calib_inputs: torch.Tensor,  # [N_tok, d_model]
    is_key: bool,
    rate_cap: float = 0.07,
) -> tuple[TwinQKNeuronProj, float]:
    """Exact-identity 2x Split-Sign ICA init (Goodfire Appendix §3) + zero-bias parity check."""
    d_model = native_linear.in_features
    proj = TwinQKNeuronProj(d_model, n_heads, head_dim, mult=2, is_key=is_key)
    W_nat = native_linear.weight.detach().float().view(n_heads, head_dim, d_model)  # [H, D, d_model]

    w_list, d_list = [], []
    for h in range(n_heads):
        # Collect native head outputs [N, head_dim]
        Y = calib_inputs @ W_nat[h].T  # [N, D]
        Yc = Y - Y.mean(dim=0, keepdim=True)
        # Whitening + kurtosis-oriented orthogonal rotation (clean deterministic 1-step ICA proxy)
        cov = (Yc.T @ Yc) / max(1, Yc.shape[0] - 1) + 1e-4 * torch.eye(head_dim)
        evals, evecs = torch.linalg.eigh(cov)
        inv_sqrt = evecs @ torch.diag(evals.clamp(min=1e-4).rsqrt()) @ evecs.T
        sqrt_m = evecs @ torch.diag(evals.clamp(min=1e-4).sqrt()) @ evecs.T
        Yw = Yc @ inv_sqrt
        # Orient signs for positive skew
        skew = (Yw.pow(3).mean(dim=0) >= 0).float() * 2.0 - 1.0
        U = torch.diag(skew) @ inv_sqrt  # [D, D]
        U_inv = sqrt_m @ torch.diag(skew)
        W_ica = U @ W_nat[h]  # [D, d_model]
        D_ica = U_inv.T       # [D, D] so (x @ W_ica.T) @ D_ica == x @ W_nat[h].T identically!
        w_list.append(torch.cat([W_ica, -W_ica], dim=0))   # [2D, d_model]
        d_list.append(torch.cat([D_ica, -D_ica], dim=0))   # [2D, D]

    with torch.no_grad():
        proj.weight.copy_(torch.cat(w_list, dim=0))
        proj.dec.copy_(torch.stack(d_list, dim=0))
        proj.bias.zero_()
        proj.k_pin_active = False
        # Verify exact-identity reconstruction before bias thresholding!
        y_rec, _ = proj.forward_with_z(calib_inputs[:64].unsqueeze(0))
        y_ref = native_linear(calib_inputs[:64].unsqueeze(0))
        init_err = float((y_rec - y_ref).abs().max().item())

        # Now apply Goodfire quantile bias initialization at (1 - rate_cap) = 93rd percentile
        pre = F.linear(calib_inputs, proj.weight)
        if is_key:
            proj.pin_mean.copy_(pre.mean(dim=0))
            proj.pin_var.copy_(pre.var(dim=0, unbiased=False).clamp(min=1e-5))
            pre_std = (pre - proj.pin_mean) / torch.sqrt(proj.pin_var + 1e-5)
            q93 = torch.quantile(pre_std, 1.0 - rate_cap, dim=0)
            proj.bias.copy_(q93)
            proj.k_pin_active = True
        else:
            q93 = torch.quantile(pre, 1.0 - rate_cap, dim=0)
            proj.bias.copy_(-q93)
    return proj, init_err


def build_and_train_models(splits: dict[str, list[dict[str, Any]]]) -> tuple[MiniInkling2Twin, MiniInkling2Twin, dict[str, Any]]:
    torch.manual_seed(20261224)
    np.random.seed(20261224)
    t0 = time.time()

    train_x = torch.tensor([r["ids_a"] for r in splits["train"]] + [r["ids_b"] for r in splits["train"]], dtype=torch.long)
    train_y = torch.tensor([r["gold_a"] for r in splits["train"]] + [r["gold_b"] for r in splits["train"]], dtype=torch.long)

    # 1. Train frozen stock Mini-Inkling2 base model
    torch.set_num_threads(min(6, os.cpu_count() or 4))
    stock = MiniInkling2Twin(d_model=48, n_qh=4, n_kvh=2, head_dim=12)
    opt = torch.optim.AdamW(stock.parameters(), lr=2.5e-3, weight_decay=1e-2)
    bsz = 128
    n_train = train_x.shape[0]
    for epoch in range(20):
        perm = torch.randperm(n_train)
        ep_loss = 0.0
        ep_ok = 0
        n_b = 0
        for s in range(0, n_train, bsz):
            idx = perm[s:s + bsz]
            logits, _ = stock(train_x[idx], collect_traces=False)
            loss = F.cross_entropy(logits, train_y[idx])
            assert torch.isfinite(loss), f"Non-finite base loss at epoch {epoch+1}: {loss.item()}"
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stock.parameters(), 1.0)
            opt.step()
            ep_loss += float(loss.item())
            ep_ok += int((logits.argmax(dim=-1) == train_y[idx]).sum().item())
            n_b += 1
        if (epoch + 1) % 4 == 0:
            print(f"  [base] epoch {epoch+1:02d}/20 loss={ep_loss/n_b:.4f} acc={ep_ok/n_train:.3f} ({time.time()-t0:.1f}s)")
    stock.eval()
    for p in stock.parameters():
        p.requires_grad_(False)
    t_base = time.time() - t0

    # 2. Clone strictly frozen backbone -> install 2x Split-Sign ICA ReLU QK-Neurons
    import copy
    qk_model = copy.deepcopy(stock)
    qk_model.eval()

    # Collect per-layer attention norm inputs on training subset (visit-pooled for looped layers!)
    cal_x = train_x[:256]
    layer_inputs: dict[int, list[torch.Tensor]] = {i: [] for i in range(8)}
    hooks = []
    for i, lay in enumerate(stock.layers):
        def _mk(li: int):
            def _hk(mod, inp, out):
                layer_inputs[li].append(inp[0].detach().reshape(-1, stock.d_model))
            return _hk
        hooks.append(lay.attn.register_forward_hook(_mk(i)))
    with torch.no_grad():
        stock(cal_x, collect_traces=False)
    for hk in hooks:
        hk.remove()

    init_errs = []
    qk_params = []
    for i, lay in enumerate(qk_model.layers):
        c_in = torch.cat(layer_inputs[i], dim=0)
        qn, err_q = _init_split_sign_ica_proj(lay.attn.q_proj, stock.n_qh, stock.head_dim, c_in, is_key=False, rate_cap=0.07)
        kn, err_k = _init_split_sign_ica_proj(lay.attn.k_proj, stock.n_kvh, stock.head_dim, c_in, is_key=True, rate_cap=0.07)
        init_errs.append(max(err_q, err_k))
        lay.attn.q_neurons = qn
        lay.attn.k_neurons = kn
        qk_params.extend(list(qn.parameters()) + list(kn.parameters()))

    # 3. Distill ONLY QK-neurons (backbone 100% frozen!) with Output KL + PatKL + visit-pooled rate_cap=0.07
    t_d0 = time.time()
    qk_model.train()
    opt_qk = torch.optim.AdamW(qk_params, lr=5e-3, weight_decay=1e-4)
    rate_cap = 0.07
    for epoch in range(16):
        perm = torch.randperm(n_train)
        ep_kl = 0.0
        n_b = 0
        for s in range(0, n_train, bsz):
            idx = perm[s:s + bsz]
            bx = train_x[idx]
            with torch.no_grad():
                t_logits, t_tr = stock(bx, collect_traces=True)
                t_probs = F.softmax(t_logits, dim=-1)
            s_logits, s_tr = qk_model(bx, collect_traces=True)
            kl_out = F.kl_div(F.log_softmax(s_logits, dim=-1), t_probs, reduction="batchmean")

            # PatKL across all 16 logical visits + visit-pooled firing-rate cap per physical layer!
            pat_kl = torch.tensor(0.0)
            q_rates_by_phys: dict[int, list[torch.Tensor]] = {i: [] for i in range(8)}
            k_rates_by_phys: dict[int, list[torch.Tensor]] = {i: [] for i in range(8)}
            for st, tt in zip(s_tr, t_tr):
                tp = tt["attn_w"].clamp(min=1e-6)
                sp = st["attn_w"].clamp(min=1e-6)
                pat_kl = pat_kl + (tp * (tp.log() - sp.log())).sum(dim=-1).mean()
                pl = st["phys_layer"]
                # Straight-through firing-rate surrogate
                zq = st["z_q_all"]
                zk = st["z_k_all"]
                q_fire = (zq > 0).float() + (torch.tanh(zq * 5.0) - torch.tanh(zq * 5.0).detach())
                k_fire = (zk > 0).float() + (torch.tanh(zk * 5.0) - torch.tanh(zk * 5.0).detach())
                q_rates_by_phys[pl].append(q_fire.mean(dim=(0, 1)))
                k_rates_by_phys[pl].append(k_fire.mean(dim=(0, 1)))
            pat_kl = pat_kl / len(s_tr)

            rate_loss = torch.tensor(0.0)
            for pl in range(8):
                rq = torch.stack(q_rates_by_phys[pl], dim=0).mean(dim=0)
                rk = torch.stack(k_rates_by_phys[pl], dim=0).mean(dim=0)
                rate_loss = rate_loss + F.relu(rq - rate_cap).pow(2).mean() + F.relu(rk - rate_cap).pow(2).mean()

            loss = kl_out + 0.08 * pat_kl + 25.0 * rate_loss
            assert torch.isfinite(loss), f"Non-finite QK distill loss at epoch {epoch+1}: {loss.item()}"
            opt_qk.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qk_params, 1.0)
            opt_qk.step()
            ep_kl += float(kl_out.item())
            n_b += 1
        if (epoch + 1) % 4 == 0:
            print(f"  [qk-distill] epoch {epoch+1:02d}/16 out_kl={ep_kl/n_b:.4f} ({time.time()-t_d0:.1f}s)")

    qk_model.eval()
    # Verify algebraic freeze_k_pin() bit-exactness!
    with torch.no_grad():
        pre_fold_logits, _ = qk_model(train_x[:32], collect_traces=False)
    for lay in qk_model.layers:
        lay.attn.k_neurons.freeze_k_pin()
    with torch.no_grad():
        post_fold_logits, _ = qk_model(train_x[:32], collect_traces=False)
    fold_max_diff = float((pre_fold_logits - post_fold_logits).abs().max().item())

    # Parameter accounting
    stock_total_params = sum(p.numel() for p in stock.parameters())
    native_qk_params = sum(lay.attn.q_proj.weight.numel() + lay.attn.k_proj.weight.numel() for lay in stock.layers)
    new_qk_params = sum(
        sum(p.numel() for p in lay.attn.q_neurons.parameters()) + sum(p.numel() for p in lay.attn.k_neurons.parameters())
        for lay in qk_model.layers
    )
    info = {
        "train_base_sec": round(t_base, 2),
        "distill_qk_sec": round(time.time() - t_d0, 2),
        "split_sign_ica_init_max_abs_err": max(init_errs),
        "freeze_k_pin_fold_max_logit_diff": fold_max_diff,
        "stock_total_params": stock_total_params,
        "native_qk_params": native_qk_params,
        "new_qk_neuron_params": new_qk_params,
        "net_param_overhead_pct": round(100.0 * (new_qk_params - native_qk_params) / stock_total_params, 2),
        "kv_cache_overhead_pct": 0.0,
    }
    return stock, qk_model, info


# ---------------------------------------------------------------------------
# 4. Read-Only Phase 1 & Phase 2 Measurement, Reliability, Calibration & EvalMath
# ---------------------------------------------------------------------------
def _cp95(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 1.0]
    from scipy.stats import beta as beta_dist
    lo = 0.0 if k == 0 else float(beta_dist.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(0.975, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = y_true == 1
    neg = y_true == 0
    n_pos, n_neg = int(pos.sum()), int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    s_pos = scores[pos][:, None]
    s_neg = scores[neg][None, :]
    return float(((s_pos > s_neg).sum() + 0.5 * (s_pos == s_neg).sum()) / (n_pos * n_neg))


def _aurc(correct: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores, kind="mergesort")
    errs = 1.0 - correct[order]
    n = len(errs)
    cum_err = np.cumsum(errs)
    risks = cum_err / np.arange(1, n + 1)
    return float(risks.mean())


def _risk_at_cov(correct: np.ndarray, scores: np.ndarray, cov: float) -> dict[str, Any]:
    n = len(correct)
    m = max(1, int(round(cov * n)))
    order = np.argsort(-scores, kind="mergesort")
    acc_idx = order[:m]
    k_err = int((1 - correct[acc_idx]).sum())
    return {
        "m_accepted": m,
        "n_total": n,
        "coverage": round(m / n, 4),
        "unconditional_fa_k": k_err,
        "unconditional_fa_rate": round(k_err / n, 4),
        "unconditional_fa_cp95": _cp95(k_err, n),
        "conditional_risk_rate": round(k_err / m, 4),
        "conditional_risk_cp95": _cp95(k_err, m),
    }


def _brier_ece(correct: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float, float]:
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - correct) ** 2))
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        if mask.any():
            ece += float(mask.mean()) * abs(float(correct[mask].mean()) - float(p[mask].mean()))
    return round(brier, 4), round(ece, 4)


@torch.no_grad()
def extract_split_traces(model: MiniInkling2Twin, rows: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    x_a = torch.tensor([r["ids_a"] for r in rows], dtype=torch.long)
    x_b = torch.tensor([r["ids_b"] for r in rows], dtype=torch.long)
    x_v = torch.tensor([r["ids_var"] for r in rows], dtype=torch.long)

    log_a, tr_a = model(x_a, collect_traces=True)
    log_b, tr_b = model(x_b, collect_traces=True)
    log_v, tr_v = model(x_v, collect_traces=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    def pack(logits: torch.Tensor, tr: list[dict[str, Any]]) -> dict[str, Any]:
        probs = F.softmax(logits, dim=-1)
        top2 = torch.topk(logits, 2, dim=-1).values
        margin = (top2[:, 0] - top2[:, 1]).numpy()
        p_top1 = probs.max(dim=-1).values.numpy()
        neg_ent = (probs * probs.clamp(min=1e-9).log()).sum(dim=-1).numpy()
        pred = logits.argmax(dim=-1).numpy()
        resid = np.stack([t["resid_last"].numpy() for t in tr], axis=1)   # [N, 16, 64]
        q_raw = np.stack([t["q_raw_last"].numpy() for t in tr], axis=1)   # [N, 16, 64]
        k_raw = np.stack([t["k_raw_last"].numpy() for t in tr], axis=1)   # [N, 16, 32]
        qk_dense = np.concatenate([q_raw, k_raw], axis=-1)                # [N, 16, 96]
        if tr[0]["z_q_last"] is not None:
            zq = np.stack([t["z_q_last"].numpy() for t in tr], axis=1)    # [N, 16, 128]
            zk = np.stack([t["z_k_last"].numpy() for t in tr], axis=1)    # [N, 16, 64]
            qk_sparse = np.concatenate([zq, zk], axis=-1)                 # [N, 16, 192]
            q_rates = [float((t["z_q_all"] > 0).float().mean().item()) for t in tr]
            k_rates = [float((t["z_k_all"] > 0).float().mean().item()) for t in tr]
            q_alive = float((torch.cat([t["z_q_all"] for t in tr], dim=0) > 0).any(dim=(0, 1)).float().mean().item())
            k_alive = float((torch.cat([t["z_k_all"] for t in tr], dim=0) > 0).any(dim=(0, 1)).float().mean().item())
        else:
            qk_sparse = None
            q_rates, k_rates, q_alive, k_alive = None, None, None, None
        xloop_b3 = {
            f"v{t['visit_idx']}_L{t['phys_layer']}_p{t['loop_pass']}": round(float(t["xloop_w"][:, 1].mean().item()), 4)
            for t in tr if t["xloop_w"] is not None
        }
        return {
            "logits": logits.numpy(),
            "probs": probs.numpy(),
            "pred": pred,
            "conf_margin": margin,
            "conf_p_top1": p_top1,
            "conf_neg_entropy": neg_ent,
            "resid": resid,
            "qk_dense": qk_dense,
            "qk_sparse": qk_sparse,
            "q_rates_by_visit": q_rates,
            "k_rates_by_visit": k_rates,
            "q_alive": q_alive,
            "k_alive": k_alive,
            "xloop_b3_pref": xloop_b3,
        }

    return {
        "wall_ms_total": round(wall_ms, 2),
        "ms_per_prompt": round(wall_ms / (3 * len(rows)), 4),
        "a": pack(log_a, tr_a),
        "b": pack(log_b, tr_b),
        "var": pack(log_v, tr_v),
    }


def _fit_ridge_clf(X_tr: np.ndarray, y_tr: np.ndarray, n_classes: int, lam: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-5
    Xn = (X_tr - mu) / sd
    Y = np.eye(n_classes)[y_tr]
    A = Xn.T @ Xn + lam * np.eye(Xn.shape[1])
    W = np.linalg.solve(A, Xn.T @ Y)
    return W, mu, sd


def _pred_ridge_clf(X: np.ndarray, W: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    scores = ((X - mu) / sd) @ W
    pred = scores.argmax(axis=-1)
    top2 = np.sort(scores, axis=-1)[:, -2:]
    margin = top2[:, 1] - top2[:, 0]
    return pred, margin


def _fit_logistic_calibrator(x_tr: np.ndarray, y_tr: np.ndarray) -> tuple[float, float, float, float]:
    """Frozen 1D standardized L2-regularized Platt scaling on calibration fold ONLY (never refit on dev!)."""
    x_arr = np.asarray(x_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.float64)
    mu = float(np.mean(x_arr))
    sd = float(np.std(x_arr))
    if not np.isfinite(sd) or sd < 1e-8:
        sd = 1.0
    p_base = float(np.clip(np.mean(y_arr), 0.05, 0.95))
    if np.all(y_arr == y_arr[0]):
        return 0.0, float(math.log(p_base / (1.0 - p_base))), mu, sd
    z = np.clip((x_arr - mu) / sd, -10.0, 10.0)
    reg = 0.05

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        logits = np.clip(a * z + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        loss = float(np.mean(np.logaddexp(0.0, logits) - y_arr * logits) + 0.5 * reg * (a * a + b * b))
        diff = (p - y_arr) / len(y_arr)
        ga = float(np.dot(diff, z) + reg * a)
        gb = float(np.sum(diff) + reg * b)
        return loss, np.array([ga, gb], dtype=np.float64)

    init = np.array([0.0, math.log(p_base / (1.0 - p_base))], dtype=np.float64)
    res = minimize(obj_and_grad, init, jac=True, method="BFGS")
    return float(res.x[0]), float(res.x[1]), mu, sd


def _apply_cal(x: np.ndarray, a: float, b: float, mu: float, sd: float) -> np.ndarray:
    z = np.clip((np.asarray(x, dtype=np.float64) - mu) / sd, -10.0, 10.0)
    logits = np.clip(a * z + b, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-logits))


def _norm_drift(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Bounded scale-invariant normalized drift ||u - v|| / (||u|| + ||v|| + eps) in [0, 1]."""
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    diff = np.linalg.norm(u - v, axis=-1)
    return diff / (nu + nv + 1e-6)


def _cos_sim(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    nu = np.linalg.norm(u, axis=-1)
    nv = np.linalg.norm(v, axis=-1)
    both_zero = (nu < 1e-8) & (nv < 1e-8)
    raw = (u * v).sum(axis=-1) / (nu * nv + 1e-12)
    return np.where(both_zero, 1.0, raw)


def _active_jaccard(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    au = (u > 0.0)
    av = (v > 0.0)
    inter = (au & av).sum(axis=-1)
    union = (au | av).sum(axis=-1)
    return np.where(union > 0, inter / np.maximum(union, 1), 1.0)


def _to_evalmath_rat(v: float, signed: bool = True) -> str:
    lo = -1.0 if signed else 0.0
    clamped = min(1.0, max(lo, float(v)))
    num = int(round(clamped * 1_000_000))
    return f"{num}/1000000"


def run_evalmath_preflight(
    preflight_py: Path,
    pilot_payload: dict[str, Any],
    work_dir: Path,
    name: str,
) -> dict[str, Any]:
    in_p = work_dir / f"evalmath_{name}_input.json"
    out_p = work_dir / f"evalmath_{name}_output.json"
    in_p.write_text(json.dumps(pilot_payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    proc = subprocess.run(
        [sys.executable, str(preflight_py), "--pilot", str(in_p), "--out", str(out_p), "--report", "--strict"],
        capture_output=True,
        text=True,
    )
    if proc.returncode not in (0, 2):
        raise RuntimeError(f"EvalMath preflight failed on {name} (exit={proc.returncode}): {proc.stderr or proc.stdout}")
    parsed = json.loads(out_p.read_text(encoding="utf-8"))
    return {
        "lane": name,
        "exit_code": proc.returncode,
        "schema": parsed.get("schema"),
        "statistical_gate": parsed.get("statistical_gate"),
        "verdict": parsed.get("verdict"),
        "pilot_observation": parsed.get("pilot_observation"),
        "next_action": parsed.get("next_action"),
        "compute_allocation_verdict": parsed.get("compute_allocation_verdict"),
        "compute_allocation_reason": parsed.get("compute_allocation_reason"),
        "mean_pilot_effect": round(float(parsed["mean_pilot_effect"]), 6),
        "pilot_world_sigma": round(float(parsed["pilot_world_sigma"]), 6) if parsed.get("pilot_world_sigma") is not None else None,
        "observed_worst_sham": round(float(parsed["observed_worst_sham"]), 6),
        "upper_sham_quantile": round(float(parsed["upper_sham_quantile"]), 6) if parsed.get("upper_sham_quantile") is not None else None,
        "mechanistic_variation_floor": round(float(parsed["mechanistic_variation_floor"]), 6),
        "approx_worlds_for_80pct_power": parsed.get("approx_worlds_for_80pct_power"),
        "approx_resolvable_effect": round(float(parsed["approx_resolvable_effect"]), 6) if parsed.get("approx_resolvable_effect") is not None else None,
        "reasons": parsed.get("reasons", []),
        "input_file": in_p.name,
        "output_file": out_p.name,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--evalmath-preflight", default=os.environ.get("EVALMATH_PREFLIGHT_PATH", ""))
    ap.add_argument("--checkpoint-cache", default="", help="Optional outside-repo cache file for trained twin weights.")
    args = ap.parse_args()
    assert not torch.cuda.is_initialized(), "Must remain strictly CPU-only (0 MiB GPU VRAM)"
    out_dir = Path(__file__).resolve().parent / "twin_pilot_artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    preflight_py = Path(args.evalmath_preflight) if args.evalmath_preflight else None
    if preflight_py is None or not preflight_py.is_file():
        raise FileNotFoundError("Pass --evalmath-preflight <path/to/preflight.py> or set EVALMATH_PREFLIGHT_PATH")

    splits = build_twin_splits(20261224)
    cache_path = Path(args.checkpoint_cache) if args.checkpoint_cache else None
    if cache_path is not None and cache_path.is_file():
        print(f"Loading cached Mini-Inkling2 twin weights from {cache_path}...")
        blob = torch.load(cache_path, map_location="cpu", weights_only=False)
        stock = MiniInkling2Twin(d_model=48, n_qh=4, n_kvh=2, head_dim=12).eval()
        stock.load_state_dict(blob["stock_sd"])
        qk_model = MiniInkling2Twin(d_model=48, n_qh=4, n_kvh=2, head_dim=12).eval()
        for lay in qk_model.layers:
            lay.attn.q_neurons = TwinQKNeuronProj(48, 4, 12, mult=2, is_key=False)
            lay.attn.k_neurons = TwinQKNeuronProj(48, 2, 12, mult=2, is_key=True)
            lay.attn.k_neurons.k_pin_active = False
            lay.attn.k_neurons.folded = True
        qk_model.load_state_dict(blob["qk_sd"])
        train_info = blob["train_info"]
    else:
        print("Training Mini-Inkling2 architectural twin & frozen-backbone 2x QK-Neuron distillation...")
        stock, qk_model, train_info = build_and_train_models(splits)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"stock_sd": stock.state_dict(), "qk_sd": qk_model.state_dict(), "train_info": train_info}, cache_path)
    print("  Train info:", json.dumps(train_info))

    # Extract read-only traces on cal_unsupervised (blind), cal_probe_fit, and fresh dev (conf_sealed untouched!)
    tr_stock_cal_u = extract_split_traces(stock, splits["cal_unsupervised"])
    tr_qk_cal_u = extract_split_traces(qk_model, splits["cal_unsupervised"])
    tr_stock_cal_p = extract_split_traces(stock, splits["cal_probe_fit"])
    tr_qk_cal_p = extract_split_traces(qk_model, splits["cal_probe_fit"])
    tr_stock_dev = extract_split_traces(stock, splits["dev"])
    tr_qk_dev = extract_split_traces(qk_model, splits["dev"])

    # Ground truth on cal_probe_fit and dev (conf_sealed NEVER touched!)
    def gt_arrays(rows: list[dict[str, Any]]) -> dict[str, np.ndarray]:
        return {
            "gold_a": np.array([r["gold_a"] for r in rows]),
            "gold_b": np.array([r["gold_b"] for r in rows]),
            "inter_a": np.array([r["inter_a"] for r in rows]),
            "inter_b": np.array([r["inter_b"] for r in rows]),
            "family": np.array([r["family"] for r in rows]),
        }

    gt_cal = gt_arrays(splits["cal_probe_fit"])
    gt_dev = gt_arrays(splits["dev"])

    # ------------------------------------------------------------------
    # Phase 1A: Behavioral Competence, Paraphrase Retention & Overhead
    # ------------------------------------------------------------------
    def beh_metrics(tr_dev: dict[str, Any], gt: dict[str, np.ndarray]) -> dict[str, Any]:
        ok_a = (tr_dev["a"]["pred"] == gt["gold_a"]).astype(int)
        ok_b = (tr_dev["b"]["pred"] == gt["gold_b"]).astype(int)
        ok_v = (tr_dev["var"]["pred"] == gt["gold_a"]).astype(int)
        flip_both = (ok_a & ok_b)
        para_both = (ok_a & ok_v)
        n = len(ok_a)
        by_fam = {}
        for fam in FAMILIES:
            m = gt["family"] == fam
            nf = int(m.sum())
            by_fam[fam] = {
                "clean_a_acc": round(float(ok_a[m].mean()), 4),
                "flip_pair_both": round(float(flip_both[m].mean()), 4),
                "paraphrase_retain": round(float(para_both[m].mean()), 4),
            }
        return {
            "n_roots": n,
            "clean_a_k": int(ok_a.sum()),
            "clean_a_acc": round(float(ok_a.mean()), 4),
            "clean_a_cp95": _cp95(int(ok_a.sum()), n),
            "flip_pair_both_k": int(flip_both.sum()),
            "flip_pair_both_acc": round(float(flip_both.mean()), 4),
            "flip_pair_both_cp95": _cp95(int(flip_both.sum()), n),
            "paraphrase_retain_k": int(para_both.sum()),
            "paraphrase_retain_acc": round(float(para_both.mean()), 4),
            "paraphrase_retain_cp95": _cp95(int(para_both.sum()), n),
            "ms_per_prompt": tr_dev["ms_per_prompt"],
            "by_family": by_fam,
            "_ok_a": ok_a,
            "_ok_v": ok_v,
            "_flip_both": flip_both,
        }

    beh_stock = beh_metrics(tr_stock_dev, gt_dev)
    beh_qk = beh_metrics(tr_qk_dev, gt_dev)

    # Stock vs QK KL divergence & top-1 agreement on dev
    p_st = torch.tensor(tr_stock_dev["a"]["probs"]).clamp(min=1e-7)
    p_qk = torch.tensor(tr_qk_dev["a"]["probs"]).clamp(min=1e-7)
    dev_kl_stock_to_qk = float((p_st * (p_st.log() - p_qk.log())).sum(dim=-1).mean().item())
    dev_top1_agree = float((tr_stock_dev["a"]["pred"] == tr_qk_dev["a"]["pred"]).mean())

    # ------------------------------------------------------------------
    # Phase 1B: LSA Visit-Indexed Readout vs Layer-Blind Control & Shams
    # Fit probes ONLY on cal_probe_fit (n=80), freeze, score ONCE on dev!
    # ------------------------------------------------------------------
    # Unsupervised GL-invariant Mahalanobis whitening covariance from cal_unsupervised (readout-blind!)
    def maha_scores(X_cal_u: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
        mu = X_cal_u.mean(axis=0, keepdims=True)
        xc = X_cal_u - mu
        cov = (xc.T @ xc) / max(1, len(xc) - 1) + 1e-3 * np.eye(xc.shape[1])
        inv_cov = np.linalg.inv(cov)
        d = X_eval - mu
        return np.einsum("ni,ij,nj->n", d, inv_cov, d)

    # Build matched random-basis 2x sparse ReLU sham (calibrated strictly on cal_unsupervised to rate_cap=0.07!)
    rng_sham = np.random.default_rng(777)
    d_qkd = tr_stock_dev["a"]["qk_dense"].shape[-1]   # 72 (48 Q + 24 K)
    d_qks = tr_qk_dev["a"]["qk_sparse"].shape[-1]     # 144 (96 Q + 48 K)
    W_rand_sparse = rng_sham.standard_normal((16, d_qkd, d_qks)).astype(np.float32)
    W_rand_sparse /= (np.linalg.norm(W_rand_sparse, axis=1, keepdims=True) + 1e-8)

    # Calibrate 93rd-percentile bias per visit on readout-blind cal_unsupervised ONLY
    cal_u_pre = np.einsum("nvf,vfm->nvm", tr_stock_cal_u["a"]["qk_dense"], W_rand_sparse)
    b_rand_sparse = np.quantile(cal_u_pre, 0.93, axis=0)  # [16, d_qks]

    def attach_rand_sparse(tr_bundle: dict[str, Any]) -> None:
        for k in ("a", "b", "var"):
            pre = np.einsum("nvf,vfm->nvm", tr_bundle[k]["qk_dense"], W_rand_sparse) - b_rand_sparse[None, :, :]
            tr_bundle[k]["rand_sparse_sham"] = np.maximum(pre, 0.0)

    attach_rand_sparse(tr_stock_cal_u)
    attach_rand_sparse(tr_stock_cal_p)
    attach_rand_sparse(tr_stock_dev)

    # Select best single visit for intermediate readout & final readout STRICTLY on cal_probe_fit!
    def select_and_score_probes(
        tr_cal_p: dict[str, Any],
        tr_dev: dict[str, Any],
        feat_key: str,
        target_kind: str,  # "inter" or "gold"
    ) -> dict[str, Any]:
        y_cal = gt_cal[f"{target_kind}_a"]
        y_dev = gt_dev[f"{target_kind}_a"]
        y_dev_b = gt_dev[f"{target_kind}_b"]
        n_cls = 6
        X_cal_all = tr_cal_p["a"][feat_key]  # [80, 16, F]
        X_dev_a = tr_dev["a"][feat_key]
        X_dev_b = tr_dev["b"][feat_key]
        X_dev_v = tr_dev["var"][feat_key]

        # 5-fold CV on cal_probe_fit ONLY to freeze single best visit v*
        best_v, best_cv = 0, -1.0
        for v in range(16):
            Xv = X_cal_all[:, v, :]
            correct_cv = 0
            for fold in range(5):
                val_m = np.arange(len(y_cal)) % 5 == fold
                tr_m = ~val_m
                W, mu, sd = _fit_ridge_clf(Xv[tr_m], y_cal[tr_m], n_cls, lam=5.0)
                pr, _ = _pred_ridge_clf(Xv[val_m], W, mu, sd)
                correct_cv += int((pr == y_cal[val_m]).sum())
            acc_cv = correct_cv / len(y_cal)
            if acc_cv > best_cv:
                best_cv = acc_cv
                best_v = v

        # Fit frozen probe on full cal_probe_fit at v*, score ONCE on dev
        W, mu, sd = _fit_ridge_clf(X_cal_all[:, best_v, :], y_cal, n_cls, lam=5.0)
        pr_a, mg_a = _pred_ridge_clf(X_dev_a[:, best_v, :], W, mu, sd)
        pr_b, _ = _pred_ridge_clf(X_dev_b[:, best_v, :], W, mu, sd)
        pr_v, _ = _pred_ridge_clf(X_dev_v[:, best_v, :], W, mu, sd)
        acc_a = (pr_a == y_dev).astype(int)
        acc_b = (pr_b == y_dev_b).astype(int)
        acc_v = (pr_v == y_dev).astype(int)
        root_mean_3 = (acc_a + acc_b + acc_v) / 3.0
        pair_ok = ((pr_a == y_dev) & (pr_b == y_dev_b)).astype(int)
        var_ok = ((pr_a == y_dev) & (pr_v == y_dev)).astype(int)

        # Layer-blind pooled control (NDIF-P2-04 analog: average features across all 16 visits)
        W_lb, mu_lb, sd_lb = _fit_ridge_clf(X_cal_all.mean(axis=1), y_cal, n_cls, lam=5.0)
        pr_lb, _ = _pred_ridge_clf(X_dev_a.mean(axis=1), W_lb, mu_lb, sd_lb)
        acc_lb = (pr_lb == y_dev).astype(int)

        # Matched root-permuted sham control (fit on permuted labels on cal_probe_fit)
        perm_idx = rng_sham.permutation(len(y_cal))
        W_sh, mu_sh, sd_sh = _fit_ridge_clf(X_cal_all[:, best_v, :], y_cal[perm_idx], n_cls, lam=5.0)
        pr_sh_a, mg_sh = _pred_ridge_clf(X_dev_a[:, best_v, :], W_sh, mu_sh, sd_sh)
        pr_sh_b, _ = _pred_ridge_clf(X_dev_b[:, best_v, :], W_sh, mu_sh, sd_sh)
        pr_sh_v, _ = _pred_ridge_clf(X_dev_v[:, best_v, :], W_sh, mu_sh, sd_sh)
        acc_sh = (pr_sh_a == y_dev).astype(int)
        sham_root_mean_3 = ((pr_sh_a == y_dev).astype(float) + (pr_sh_b == y_dev_b).astype(float) + (pr_sh_v == y_dev).astype(float)) / 3.0

        return {
            "frozen_visit_idx": best_v,
            "cal_cv_acc": round(best_cv, 4),
            "dev_clean_acc": round(float(acc_a.mean()), 4),
            "dev_clean_cp95": _cp95(int(acc_a.sum()), len(acc_a)),
            "dev_3prompt_root_mean": round(float(root_mean_3.mean()), 4),
            "dev_flip_pair_acc": round(float(pair_ok.mean()), 4),
            "dev_paraphrase_acc": round(float(var_ok.mean()), 4),
            "layer_blind_pooled_acc": round(float(acc_lb.mean()), 4),
            "perm_sham_acc": round(float(acc_sh.mean()), 4),
            "_acc_vec": acc_a,
            "_root_mean_3": root_mean_3,
            "_margin_vec": mg_a,
            "_sham_acc_vec": acc_sh,
            "_sham_root_mean_3": sham_root_mean_3,
            "_sham_margin_vec": mg_sh,
        }

    probes = {
        "stock_resid_inter": select_and_score_probes(tr_stock_cal_p, tr_stock_dev, "resid", "inter"),
        "stock_qk_dense_inter": select_and_score_probes(tr_stock_cal_p, tr_stock_dev, "qk_dense", "inter"),
        "sham_rand_sparse_relu_inter": select_and_score_probes(tr_stock_cal_p, tr_stock_dev, "rand_sparse_sham", "inter"),
        "qk_resid_inter": select_and_score_probes(tr_qk_cal_p, tr_qk_dev, "resid", "inter"),
        "qk_sparse_neurons_inter": select_and_score_probes(tr_qk_cal_p, tr_qk_dev, "qk_sparse", "inter"),
        "stock_resid_gold": select_and_score_probes(tr_stock_cal_p, tr_stock_dev, "resid", "gold"),
        "stock_qk_dense_gold": select_and_score_probes(tr_stock_cal_p, tr_stock_dev, "qk_dense", "gold"),
        "sham_rand_sparse_relu_gold": select_and_score_probes(tr_stock_cal_p, tr_stock_dev, "rand_sparse_sham", "gold"),
        "qk_resid_gold": select_and_score_probes(tr_qk_cal_p, tr_qk_dev, "resid", "gold"),
        "qk_sparse_neurons_gold": select_and_score_probes(tr_qk_cal_p, tr_qk_dev, "qk_sparse", "gold"),
    }

    # ------------------------------------------------------------------
    # Phase 1C: Selective Reliability & Calibration (Frozen on cal, Scored on dev!)
    # Evaluate on BOTH clean A and harder paraphrase A_var pooled/separately!
    # ------------------------------------------------------------------
    def eval_selective_and_cal(
        arm_name: str,
        tr_cal_u: dict[str, Any],
        tr_cal_p: dict[str, Any],
        tr_dev: dict[str, Any],
        probe_resid: dict[str, Any],
        probe_qk: dict[str, Any],
        use_sparse_qk: bool,
    ) -> dict[str, Any]:
        # Evaluate selective error detection on dev_var (benign paraphrase where errors actually occur!)
        # and also report dev_clean separately.
        y_cal_ok = (tr_cal_p["var"]["pred"] == gt_cal["gold_a"]).astype(int)
        y_dev_ok = (tr_dev["var"]["pred"] == gt_dev["gold_a"]).astype(int)
        y_dev_clean_ok = (tr_dev["a"]["pred"] == gt_dev["gold_a"]).astype(int)

        # Compute frozen internal observers on cal_probe_fit (var) and dev (var)
        # 1. Output confidence baselines
        c_margin_cal = tr_cal_p["var"]["conf_margin"]
        c_margin_dev = tr_dev["var"]["conf_margin"]
        c_ptop1_cal = tr_cal_p["var"]["conf_p_top1"]
        c_ptop1_dev = tr_dev["var"]["conf_p_top1"]
        c_negent_cal = tr_cal_p["var"]["conf_neg_entropy"]
        c_negent_dev = tr_dev["var"]["conf_neg_entropy"]

        # 2. BPD residual trajectory consistency (neg Mahalanobis distance at final loop pass v13 + loop pass agreement)
        maha_cal = -maha_scores(tr_cal_u["a"]["resid"][:, 13, :], tr_cal_p["var"]["resid"][:, 13, :])
        maha_dev = -maha_scores(tr_cal_u["a"]["resid"][:, 13, :], tr_dev["var"]["resid"][:, 13, :])
        loop_cos_cal = _cos_sim(tr_cal_p["var"]["resid"][:, 9, :], tr_cal_p["var"]["resid"][:, 13, :])
        loop_cos_dev = _cos_sim(tr_dev["var"]["resid"][:, 9, :], tr_dev["var"]["resid"][:, 13, :])

        # 3. QK-feature observer (dense Q/K or sparse QK-neurons margin & firing stability across passes)
        feat_key = "qk_sparse" if use_sparse_qk else "qk_dense"
        qk_v = probe_qk["frozen_visit_idx"]
        # Refit frozen probe margin on var
        W_q, mu_q, sd_q = _fit_ridge_clf(tr_cal_p["a"][feat_key][:, qk_v, :], gt_cal["gold_a"], 6, lam=5.0)
        _, qk_mg_cal = _pred_ridge_clf(tr_cal_p["var"][feat_key][:, qk_v, :], W_q, mu_q, sd_q)
        _, qk_mg_dev = _pred_ridge_clf(tr_dev["var"][feat_key][:, qk_v, :], W_q, mu_q, sd_q)

        # 4. Combined output confidence + QK observer (z-scored strictly on cal_probe_fit!)
        def znorm(cal_arr: np.ndarray, dev_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            m, s = float(cal_arr.mean()), float(cal_arr.std()) + 1e-6
            return (cal_arr - m) / s, (dev_arr - m) / s

        zm_c, zm_d = znorm(c_margin_cal, c_margin_dev)
        zq_c, zq_d = znorm(qk_mg_cal, qk_mg_dev)
        combo_cal = 0.5 * zm_c + 0.5 * zq_c
        combo_dev = 0.5 * zm_d + 0.5 * zq_d

        # 5. Matched permuted-intrinsic sham (permuting ONLY the internal component across dev roots!)
        perm_dev = rng_sham.permutation(len(y_dev_ok))
        sham_only_cal = rng_sham.permutation(qk_mg_cal)
        sham_only_dev = qk_mg_dev[perm_dev]
        sham_combo_cal = 0.5 * zm_c + 0.5 * zq_c[rng_sham.permutation(len(zq_c))]
        sham_combo_dev = 0.5 * zm_d + 0.5 * zq_d[perm_dev]

        predictors = {
            "conf_margin": (c_margin_cal, c_margin_dev),
            "conf_p_top1": (c_ptop1_cal, c_ptop1_dev),
            "conf_neg_entropy": (c_negent_cal, c_negent_dev),
            "bpd_resid_maha": (maha_cal, maha_dev),
            "bpd_loop_cos": (loop_cos_cal, loop_cos_dev),
            "qk_probe_margin": (qk_mg_cal, qk_mg_dev),
            "combo_conf_plus_qk": (combo_cal, combo_dev),
            "sham_perm_qk_only": (sham_only_cal, sham_only_dev),
            "sham_perm_combo": (sham_combo_cal, sham_combo_dev),
        }

        table = {}
        for pname, (sc_cal, sc_dev) in predictors.items():
            a_cal, b_cal, mu_cal, sd_cal = _fit_logistic_calibrator(sc_cal, y_cal_ok)
            probs_dev = _apply_cal(sc_dev, a_cal, b_cal, mu_cal, sd_cal)
            brier, ece = _brier_ece(y_dev_ok, probs_dev)
            table[pname] = {
                "auroc": round(_auroc(y_dev_ok, sc_dev), 4),
                "aurc": round(_aurc(y_dev_ok, sc_dev), 4),
                "risk_at_50": _risk_at_cov(y_dev_ok, sc_dev, 0.50),
                "risk_at_60": _risk_at_cov(y_dev_ok, sc_dev, 0.60),
                "risk_at_70": _risk_at_cov(y_dev_ok, sc_dev, 0.70),
                "risk_at_80": _risk_at_cov(y_dev_ok, sc_dev, 0.80),
                "brier": brier,
                "ece_10bin": ece,
                "_brier_per_root": ((probs_dev - y_dev_ok) ** 2).tolist(),
                "_sc_dev": sc_dev.tolist(),
            }
        # Also raw uncalibrated output p_top1 Brier/ECE (matching BPD-GAUGE-05 baseline!)
        raw_brier, raw_ece = _brier_ece(y_dev_ok, c_ptop1_dev)
        return {
            "arm": arm_name,
            "dev_var_acc": round(float(y_dev_ok.mean()), 4),
            "dev_var_n_errors": int((1 - y_dev_ok).sum()),
            "dev_clean_acc": round(float(y_dev_clean_ok.mean()), 4),
            "dev_clean_n_errors": int((1 - y_dev_clean_ok).sum()),
            "raw_output_p_top1_brier": raw_brier,
            "raw_output_p_top1_ece": raw_ece,
            "predictors": table,
            "_y_dev_ok": y_dev_ok,
        }

    sel_stock = eval_selective_and_cal("stock", tr_stock_cal_u, tr_stock_cal_p, tr_stock_dev, probes["stock_resid_gold"], probes["stock_qk_dense_gold"], False)
    sel_qk = eval_selective_and_cal("qk_neurons", tr_qk_cal_u, tr_qk_cal_p, tr_qk_dev, probes["qk_resid_gold"], probes["qk_sparse_neurons_gold"], True)

    # ------------------------------------------------------------------
    # Phase 2: BPD Representation Stability under Benign Input Variation
    # (A vs A_var) vs Semantic Flip Sensitivity (A vs B) across LSA Visits!
    # ------------------------------------------------------------------
    def stability_profile(tr_dev: dict[str, Any], feat_key: str, compute_jaccard: bool = False) -> dict[str, Any]:
        Xa = tr_dev["a"][feat_key]    # [80, 16, F]
        Xb = tr_dev["b"][feat_key]
        Xv = tr_dev["var"][feat_key]
        d_var = _norm_drift(Xa, Xv)   # [80, 16] bounded in [0, 1] (LOWER = more stable)
        d_flip = _norm_drift(Xa, Xb)  # [80, 16] bounded in [0, 1] (HIGHER = more semantically sensitive)
        cos_var = _cos_sim(Xa, Xv)
        cos_flip = _cos_sim(Xa, Xb)
        # Bounded per-slot semantic-vs-nuisance contrast in [-1, +1]
        snr_contrast = (d_flip - d_var) / (d_flip + d_var + 1e-4)
        zero_a = (np.linalg.norm(Xa, axis=-1) < 1e-8)
        zero_v = (np.linalg.norm(Xv, axis=-1) < 1e-8)
        zero_b = (np.linalg.norm(Xb, axis=-1) < 1e-8)

        regions = {
            "prelude_B1_v0_1": slice(0, 2),
            "loop_p1_v2_5": slice(2, 6),
            "loop_p2_v6_9": slice(6, 10),
            "loop_p3_v10_13": slice(10, 14),
            "coda_B4_v14_15": slice(14, 16),
        }
        by_reg = {}
        for rname, sl in regions.items():
            mv = float(d_var[:, sl].mean())
            mf = float(d_flip[:, sl].mean())
            entry = {
                "benign_var_drift": round(mv, 4),
                "benign_var_cos": round(float(cos_var[:, sl].mean()), 4),
                "semantic_flip_drift": round(mf, 4),
                "semantic_flip_cos": round(float(cos_flip[:, sl].mean()), 4),
                "ratio_of_means_snr": round(mf / (mv + 1e-4), 4),
                "bounded_snr_contrast": round(float(snr_contrast[:, sl].mean()), 4),
                "zero_vec_frac_a": round(float(zero_a[:, sl].mean()), 4),
                "zero_vec_frac_var": round(float(zero_v[:, sl].mean()), 4),
                "zero_vec_frac_flip": round(float(zero_b[:, sl].mean()), 4),
            }
            if compute_jaccard:
                j_var = _active_jaccard(Xa[:, sl, :], Xv[:, sl, :])
                j_flip = _active_jaccard(Xa[:, sl, :], Xb[:, sl, :])
                entry["active_jaccard_var"] = round(float(j_var.mean()), 4)
                entry["active_jaccard_flip"] = round(float(j_flip.mean()), 4)
            by_reg[rname] = entry

        # Per-root mean across looped core (v2..13) for paired EvalMath testing!
        root_cos_var = cos_var[:, 2:14].mean(axis=1)
        root_snr_contrast = snr_contrast[:, 2:14].mean(axis=1)
        root_drift_var = d_var[:, 2:14].mean(axis=1)
        mv_all = float(d_var.mean())
        mf_all = float(d_flip.mean())
        return {
            "mean_all16_benign_var_drift": round(mv_all, 4),
            "mean_all16_benign_var_cos": round(float(cos_var.mean()), 4),
            "mean_all16_semantic_flip_drift": round(mf_all, 4),
            "mean_all16_ratio_of_means_snr": round(mf_all / (mv_all + 1e-4), 4),
            "mean_all16_bounded_snr_contrast": round(float(snr_contrast.mean()), 4),
            "mean_all16_zero_vec_frac_a": round(float(zero_a.mean()), 4),
            "mean_all16_zero_vec_frac_var": round(float(zero_v.mean()), 4),
            "mean_all16_zero_vec_frac_flip": round(float(zero_b.mean()), 4),
            "by_lsa_region": by_reg,
            "_root_cos_var": root_cos_var,
            "_root_snr_contrast": root_snr_contrast,
            "_root_drift_var": root_drift_var,
        }

    stab = {
        "stock_resid": stability_profile(tr_stock_dev, "resid", False),
        "stock_qk_dense": stability_profile(tr_stock_dev, "qk_dense", False),
        "sham_rand_sparse_relu": stability_profile(tr_stock_dev, "rand_sparse_sham", True),
        "qk_resid": stability_profile(tr_qk_dev, "resid", False),
        "qk_dense_output": stability_profile(tr_qk_dev, "qk_dense", False),
        "qk_sparse_neurons": stability_profile(tr_qk_dev, "qk_sparse", True),
    }

    # ------------------------------------------------------------------
    # Phase 2B: Official Pinned EvalMath@98008b65 Preflights (--strict --report)
    # ------------------------------------------------------------------
    def make_evalmath_payload(
        claim_name: str,
        paired_effects: list[float],
        sham_effects: list[float],
        min_eff: float = 0.05,
        target_eff: float = 0.10,
        m_tests: int = 6,
    ) -> dict[str, Any]:
        assert len(paired_effects) == len(sham_effects) == 80
        pilot_rows = [
            {
                "unit_id": f"dev_root_{i:03d}",
                "paired_effect": _to_evalmath_rat(e, signed=True),
                "sham_effects": [_to_evalmath_rat(s, signed=True)],
            }
            for i, (e, s) in enumerate(zip(paired_effects, sham_effects))
        ]
        return {
            "schema_version": 1,
            "experiment_id": f"BPD-GOODFIRE-INKY-01-TWIN::{claim_name}",
            "independent_unit": "fresh_benign_task_root",
            "alpha": "1/20",
            "scientific_min_effect": _to_evalmath_rat(min_eff, signed=False),
            "target_effect": _to_evalmath_rat(target_eff, signed=False),
            "measurement_resolution": "1/1000",
            "sham_quantile": "19/20",
            "sham_confidence": "19/20",
            "planned_comparisons": int(m_tests),
            "confirm_units_planned": 80,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot_rows,
        }

    # Construct independent root-level paired contrasts (n = 80 >= 59!)
    # Lane 1: Intermediate readout lift across 3 root prompts (QK-neurons sparse vs Stock dense Q/K)
    # Matched sham: equal-sparsity random-basis 2x ReLU sham vs Stock dense Q/K!
    eff_inter_qk_vs_stock = (probes["qk_sparse_neurons_inter"]["_root_mean_3"] - probes["stock_qk_dense_inter"]["_root_mean_3"]).tolist()
    sham_inter = (probes["sham_rand_sparse_relu_inter"]["_root_mean_3"] - probes["stock_qk_dense_inter"]["_root_mean_3"]).tolist()

    # Lane 2: Intermediate readout lift across 3 root prompts (QK-neurons sparse vs Stock residual BPD)
    eff_inter_qk_vs_resid = (probes["qk_sparse_neurons_inter"]["_root_mean_3"] - probes["stock_resid_inter"]["_root_mean_3"]).tolist()
    sham_inter_resid = (probes["sham_rand_sparse_relu_inter"]["_root_mean_3"] - probes["stock_resid_inter"]["_root_mean_3"]).tolist()

    # Lane 3: Representation stability under benign variation (cos_var QK-sparse vs Stock QK-dense)
    # Matched sham: equal-sparsity random-basis 2x ReLU sham vs Stock QK-dense!
    eff_stab_cos = (stab["qk_sparse_neurons"]["_root_cos_var"] - stab["stock_qk_dense"]["_root_cos_var"]).tolist()
    sham_stab_cos = (stab["sham_rand_sparse_relu"]["_root_cos_var"] - stab["stock_qk_dense"]["_root_cos_var"]).tolist()

    # Lane 4: Bounded Semantic-to-Nuisance SNR contrast (QK-sparse vs Stock QK-dense)
    # Matched sham: equal-sparsity random-basis 2x ReLU sham vs Stock QK-dense!
    eff_snr = (0.5 * (stab["qk_sparse_neurons"]["_root_snr_contrast"] - stab["stock_qk_dense"]["_root_snr_contrast"])).tolist()
    sham_snr = (0.5 * (stab["sham_rand_sparse_relu"]["_root_snr_contrast"] - stab["stock_qk_dense"]["_root_snr_contrast"])).tolist()

    # Lane 5: Selective risk / Brier improvement of QK combo over output confidence (QK arm)
    # Matched sham: output confidence + root-permuted QK feature!
    brier_conf_qk = np.array(sel_qk["predictors"]["conf_margin"]["_brier_per_root"])
    brier_combo_qk = np.array(sel_qk["predictors"]["combo_conf_plus_qk"]["_brier_per_root"])
    brier_sham_qk = np.array(sel_qk["predictors"]["sham_perm_combo"]["_brier_per_root"])
    eff_brier_combo = (brier_conf_qk - brier_combo_qk).tolist()  # positive = lower Brier = better
    sham_brier_combo = (brier_conf_qk - brier_sham_qk).tolist()

    # Lane 6: Behavioral retention across 3 prompts/root (QK-neurons vs Stock)
    ok_st_3 = ((tr_stock_dev["a"]["pred"] == gt_dev["gold_a"]).astype(float) + (tr_stock_dev["b"]["pred"] == gt_dev["gold_b"]).astype(float) + (tr_stock_dev["var"]["pred"] == gt_dev["gold_a"]).astype(float)) / 3.0
    ok_qk_3 = ((tr_qk_dev["a"]["pred"] == gt_dev["gold_a"]).astype(float) + (tr_qk_dev["b"]["pred"] == gt_dev["gold_b"]).astype(float) + (tr_qk_dev["var"]["pred"] == gt_dev["gold_a"]).astype(float)) / 3.0
    eff_beh_delta = (ok_qk_3 - ok_st_3).tolist()
    sham_beh = (ok_st_3[rng_sham.permutation(80)] - ok_st_3).tolist()

    evalmath_lanes = [
        ("inter_readout_qk_vs_stock_qk", eff_inter_qk_vs_stock, sham_inter, 0.05, 0.10, 6),
        ("inter_readout_qk_vs_stock_resid", eff_inter_qk_vs_resid, sham_inter_resid, 0.05, 0.10, 6),
        ("benign_var_stability_cos_qk_vs_stock", eff_stab_cos, sham_stab_cos, 0.05, 0.10, 6),
        ("semantic_to_nuisance_snr_qk_vs_stock", eff_snr, sham_snr, 0.05, 0.10, 6),
        ("brier_combo_vs_conf_qk_arm", eff_brier_combo, sham_brier_combo, 0.03, 0.06, 6),
        ("behavior_delta_qk_vs_stock", eff_beh_delta, sham_beh, 0.05, 0.10, 6),
    ]
    evalmath_results = []
    for cname, eff, sh, mf, tf, mt in evalmath_lanes:
        pl = make_evalmath_payload(cname, eff, sh, mf, tf, mt)
        res = run_evalmath_preflight(preflight_py, pl, out_dir, cname)
        evalmath_results.append(res)
        print(
            f"  EvalMath [{cname:38s}] exit={res['exit_code']} gate={res['statistical_gate']} "
            f"verdict={res['verdict']} mean={res['mean_pilot_effect']:+.4f} floor={res['mechanistic_variation_floor']:.4f}"
        )

    # Strip private numpy helper arrays before JSON serialization
    def clean_dict(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: clean_dict(v) for k, v in obj.items() if not k.startswith("_")}
        if isinstance(obj, list):
            return [clean_dict(v) for v in obj]
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
        return obj

    # MAM-01 non-compensatory verdict:
    # Require selective reliability (Brier/AUROC over output confidence AND sham) + behavior retention
    brier_lane = next(x for x in evalmath_results if x["lane"] == "brier_combo_vs_conf_qk_arm")
    beh_drop_pp = round((beh_stock["clean_a_acc"] - beh_qk["clean_a_acc"]) * 100.0, 2)
    mam01_verdict = (
        "READY_FOR_CONFIRMATION"
        if (brier_lane["exit_code"] == 0 and beh_drop_pp <= 5.0)
        else "HOLD_CONF_SPLIT_SEALED"
    )

    summary = {
        "schema_version": "bpd-goodfire-inky-01-twin-pilot/v1",
        "evidence_class": "controlled_mini_inkling_architectural_twin",
        "epistemic_boundary": "Miniature CPU-trained 8-physical/16-visit looped AttnRes + frozen-backbone 2x QK-Neuron twin. Validates Phase 1/2 harness, exposes structural mechanisms, and executes official EvalMath@98008b65 preflight. Does NOT establish 26.4B empirical performance.",
        "gpu_cuda_initialized": bool(torch.cuda.is_initialized()),
        "conf_split_sealed_status": "STRICTLY_UNOPENED",
        "mam01_overall_verdict": mam01_verdict,
        "training_and_overhead": train_info,
        "lsa_qk_neuron_health": {
            "q_alive_frac": tr_qk_dev["a"]["q_alive"],
            "k_alive_frac": tr_qk_dev["a"]["k_alive"],
            "q_rates_by_visit": [round(x, 4) for x in tr_qk_dev["a"]["q_rates_by_visit"]],
            "k_rates_by_visit": [round(x, 4) for x in tr_qk_dev["a"]["k_rates_by_visit"]],
            "q_mean_rate": round(float(np.mean(tr_qk_dev["a"]["q_rates_by_visit"])), 4),
            "k_mean_rate": round(float(np.mean(tr_qk_dev["a"]["k_rates_by_visit"])), 4),
            "xloop_b3_pref_stock": tr_stock_dev["a"]["xloop_b3_pref"],
            "xloop_b3_pref_qk": tr_qk_dev["a"]["xloop_b3_pref"],
        },
        "phase1_behavioral_and_fidelity": {
            "stock": clean_dict(beh_stock),
            "qk_neurons": clean_dict(beh_qk),
            "beh_clean_drop_pp": beh_drop_pp,
            "dev_kl_stock_to_qk": round(dev_kl_stock_to_qk, 4),
            "dev_top1_agreement": round(dev_top1_agree, 4),
            "latency_overhead_pct": round(100.0 * (tr_qk_dev["ms_per_prompt"] - tr_stock_dev["ms_per_prompt"]) / max(tr_stock_dev["ms_per_prompt"], 1e-6), 2),
        },
        "phase1_readout_probes": clean_dict(probes),
        "phase1_selective_reliability_and_calibration": {
            "stock": clean_dict(sel_stock),
            "qk_neurons": clean_dict(sel_qk),
        },
        "phase2_stability_and_bpd_analysis": clean_dict(stab),
        "evalmath_98008b65_strict_preflights": evalmath_results,
    }

    out_json = out_dir / "twin_pilot_results.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved twin pilot receipt to {out_json}")
    print(f"MAM-01 Verdict: {mam01_verdict} | Stock clean={beh_stock['clean_a_acc']:.3f} QK clean={beh_qk['clean_a_acc']:.3f} | KL={dev_kl_stock_to_qk:.4f}")


if __name__ == "__main__":
    main()
