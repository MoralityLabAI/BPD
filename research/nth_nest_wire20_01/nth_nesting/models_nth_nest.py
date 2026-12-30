#!/usr/bin/env python3
"""Exact Parameter-Matched & Visit-Matched Nth-Degree Nesting Architectures (`N = 1, 2, 3, 4`).

Exact Matched-Budget Invariants across ALL nesting degrees `N in {1, 2, 3, 4}`:
  - Identical 4 FULL-RANK physical recurrent blocks `(A, B, M, K)` owned by every model!
  - Fixed total logical recurrent visits `V_tot = 30` (+ 1 prelude `P` + 1 coda `C` = `32` total visits)
    AND **IDENTICAL block-visit histogram `(A:16, B:8, M:4, K:2)`** across ALL 4 degrees,
    isolating the PURE effect of nesting degree `N = 1, 2, 3, 4` (exact generalization of
    `DataGoblin/Bet` flattened control `P1 A^16 B^8 M^4 K^2 C` -> full 4th-degree nesting!):
      * `D1_flat` (N=1, 0 nested loops): `P -> A^16 -> B^8 -> M^4 -> K^2 -> C`
      * `D2_nest` (N=2, 1 nested loop):  `P -> (A^2 -> B)^8 -> M^4 -> K^2 -> C`
      * `D3_nest` (N=3, 2 nested loops): `P -> ((A^2 -> B)^2 -> M)^4 -> K^2 -> C`
      * `D4_nest` (N=4, 3 nested loops): `P -> (((A^2 -> B)^2 -> M)^2 -> K)^2 -> C`
  - `output_only_baseline`: `P -> A -> B -> C` (`4` visits, identical physical parameters, pooling
    32 slots into 4 windows).
  - Exact parameter & FLOP parity across ALL `N = 1, 2, 3, 4`:
      * `0.0000%` unique parameter diff across `D1, D2, D3, D4` (bitwise-identical step-0 weights!)
      * `< 0.25%` global parameter diff even comparing scalar positive vs vector signed boundary gates!
      * `0.0000%` forward FLOP diff across ALL `D1, D2, D3, D4`!

Mathematical Mechanism Arms:
  - Boundary gate geometry (`NB-EBR-GLN-TRANSIENT-01`):
      * `signed_per_channel_gate`: `tanh(gamma_k)` per channel (breaks normality -> Schur shear!)
      * `positive_isotropic_gate`: `sigmoid(g_k) * I` strictly positive scalar gate at every boundary!
  - Non-normal shear regularization (`TGR-RAMANUJAN-REAL-02`):
      * `unconstrained` vs `henrici_reg`: `(lambda_H / (4*4)) * sum_k ||M_k^T M_k - M_k M_k^T||_F^2`
        on each level's effective linear transition operator `M_k = lin_scale * diag(G_k) @ W_k`.
  - Custom `TGR-OMEGA-20` visit schedules supported directly on `(A, B, M, K)` (`V_tot = 30`).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stagecraft_nth import (
    CORE_VISITS,
    NUM_CLASSES,
    NUM_GAUGES,
    NUM_LEVELS,
    NUM_LEVEL_IDS,
    NUM_METAS,
    NUM_TAGS,
    NUM_VALS,
    SEQ_SLOTS,
)

ALL_BLOCK_NAMES: tuple[str, ...] = ("A", "B", "M", "K")
LEVEL_BLOCK_NAMES: dict[int, tuple[str, ...]] = {
    1: ALL_BLOCK_NAMES,
    2: ALL_BLOCK_NAMES,
    3: ALL_BLOCK_NAMES,
    4: ALL_BLOCK_NAMES,
}


def build_nested_core_schedule(degree: int) -> tuple[str, ...]:
    """Return exact length-30 core schedule with identical histogram `(A:16, B:8, M:4, K:2)` for N=1..4."""
    if degree == 1:
        # Flat control (0 nested loops): A^16 B^8 M^4 K^2
        sched = ("A",) * 16 + ("B",) * 8 + ("M",) * 4 + ("K",) * 2
    elif degree == 2:
        # 2nd-degree nesting (A inside B): (A^2 B)^8 M^4 K^2
        sched = (("A", "A", "B") * 8) + ("M",) * 4 + ("K",) * 2
    elif degree == 3:
        # 3rd-degree nesting (A inside B inside M): ((A^2 B)^2 M)^4 K^2
        sched = (((("A", "A", "B") * 2) + ("M",)) * 4) + ("K",) * 2
    elif degree == 4:
        # 4th-degree nesting (full recursive tower): (((A^2 B)^2 M)^2 K)^2
        sched = (((((("A", "A", "B") * 2) + ("M",)) * 2) + ("K",)) * 2)
    else:
        raise ValueError(f"Unsupported nesting degree={degree}; expected 1..4")
    assert len(sched) == CORE_VISITS
    assert tuple(sched.count(b) for b in ALL_BLOCK_NAMES) == (16, 8, 4, 2)
    return sched


def build_tree_schedule_from_branching(r_tuple: tuple[int, ...]) -> tuple[str, ...]:
    """Expand an N-level branching tuple `(r_1, ..., r_N)` into its exact core visit schedule."""
    n = len(r_tuple)
    names = ALL_BLOCK_NAMES[:n]
    seq: tuple[str, ...] = ()
    for lvl_idx, r_k in enumerate(r_tuple):
        if lvl_idx == 0:
            seq = (names[0],) * r_k
        else:
            seq = (seq + (names[lvl_idx],)) * r_k
    return seq


def core_levels_to_d4_blocks(core_levels: tuple[int, ...]) -> tuple[str, ...]:
    """Map level IDs {1, 2, 3, 4} directly to block names ('A', 'B', 'M', 'K')."""
    mapping = {1: "A", 2: "B", 3: "M", 4: "K"}
    return tuple(mapping[lv] for lv in core_levels)


@dataclass(frozen=True)
class NthModelConfig:
    d_model: int = 20
    num_registers: int = NUM_LEVELS   # 4 registers: [R_L1, R_L2, R_L3, R_L4] -> state_dim = 80
    d_clause_hidden: int = 112
    d_ff: int = 144
    rms_eps: float = 1e-5
    gate_init_val: float = 0.5        # Matched step-0 gate magnitude
    state_decay: float = 0.95         # Gentle contraction across 30 visits (0.95^15 = 0.46 retains outer L4 memory!)
    lin_scale: float = 0.15           # Linear transition contribution scale for spectral/Schur dynamics

    @property
    def state_dim(self) -> int:
        return self.num_registers * self.d_model


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv * self.weight.float()).to(x.dtype)


class FixedResidualBlock(nn.Module):
    """Fixed prelude (P) or coda (C) residual MLP block (identical across all degrees N=1..4)."""

    def __init__(self, cfg: NthModelConfig) -> None:
        super().__init__()
        s = cfg.state_dim
        d = cfg.d_model
        self.h_norm = RMSNorm(s, cfg.rms_eps)
        self.inp_norm = RMSNorm(d, cfg.rms_eps)
        self.fc1 = nn.Linear(s + d, cfg.d_ff, bias=True)
        self.fc2 = nn.Linear(cfg.d_ff, s, bias=True)
        self.ls = nn.Parameter(torch.full((s,), cfg.gate_init_val))

    def forward(self, h: torch.Tensor, inp: torch.Tensor) -> torch.Tensor:
        z = torch.cat((self.h_norm(h), self.inp_norm(inp)), dim=-1)
        delta = self.fc2(F.gelu(self.fc1(z)))
        return self.cfg_decay_step(h, delta)

    def cfg_decay_step(self, h: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        return 0.95 * h + self.ls * delta


class StagecraftNthModel(nn.Module):
    """Exact matched-parameter full-rank Nth-degree nested recurrent model (`N in {1, 2, 3, 4}` + `output_only`)."""

    def __init__(
        self,
        degree: int,
        *,
        gate_mode: str = "positive_isotropic_gate",
        output_only: bool = False,
        custom_core_schedule: tuple[str, ...] | None = None,
        cfg: NthModelConfig | None = None,
    ) -> None:
        super().__init__()
        if degree not in (1, 2, 3, 4):
            raise ValueError(f"degree must be 1..4, got {degree}")
        if gate_mode not in ("positive_isotropic_gate", "signed_per_channel_gate"):
            raise ValueError(f"Unknown gate_mode: {gate_mode}")

        self.degree = degree
        self.gate_mode = gate_mode
        self.output_only = output_only
        self.cfg = cfg or NthModelConfig()
        self.block_names = ALL_BLOCK_NAMES
        self.num_blocks = len(self.block_names)  # 4 full-rank physical blocks across ALL N=1..4!
        self.name_to_idx = {name: i for i, name in enumerate(self.block_names)}

        if output_only:
            self.core_schedule: tuple[str, ...] = ("A", "B")
            self.full_schedule: tuple[str, ...] = ("P",) + self.core_schedule + ("C",)
        else:
            core = custom_core_schedule if custom_core_schedule is not None else build_nested_core_schedule(degree)
            if len(core) != CORE_VISITS:
                raise ValueError(f"Core schedule must have length {CORE_VISITS}, got {len(core)}")
            for b in core:
                if b not in self.name_to_idx:
                    raise ValueError(f"Block {b!r} not valid ({self.block_names})")
            self.core_schedule = core
            self.full_schedule = ("P",) + core + ("C",)

        d = self.cfg.d_model
        s = self.cfg.state_dim
        in_dim = s + d
        ff = self.cfg.d_ff
        nb = self.num_blocks

        # Position-invariant ClauseParser (identical across all degrees & arms)
        self.e_level = nn.Embedding(NUM_LEVEL_IDS, 12)
        self.e_gauge = nn.Embedding(NUM_GAUGES, 12)
        self.e_tag0 = nn.Embedding(NUM_TAGS, 12)
        self.e_val0 = nn.Embedding(NUM_VALS, 16)
        self.e_tag1 = nn.Embedding(NUM_TAGS, 12)
        self.e_val1 = nn.Embedding(NUM_VALS, 16)
        self.e_meta = nn.Embedding(NUM_METAS, 8)
        cat_dim = 12 + 12 + 12 + 16 + 12 + 16 + 8  # 88

        self.clause_norm = RMSNorm(cat_dim, self.cfg.rms_eps)
        self.clause_fc1 = nn.Linear(cat_dim, self.cfg.d_clause_hidden)
        self.clause_fc1b = nn.Linear(self.cfg.d_clause_hidden, 96)
        self.clause_fc2 = nn.Linear(96, d)
        self.visit_emb = nn.Embedding(SEQ_SLOTS, d)

        # Prelude P and Coda C (identical across all degrees)
        self.prelude = FixedResidualBlock(self.cfg)
        self.coda = FixedResidualBlock(self.cfg)

        # 4 FULL-RANK physical recurrent blocks (A, B, M, K) — bitwise-identical param count across ALL N=1..4!
        # Separate state & input RMSNorm prevents ||h|| growth from crushing incoming clause signal `inp`.
        self.core_h_norms = nn.ModuleList([RMSNorm(s, self.cfg.rms_eps) for _ in range(nb)])
        self.core_inp_norms = nn.ModuleList([RMSNorm(d, self.cfg.rms_eps) for _ in range(nb)])
        self.W_lin = nn.Parameter(torch.zeros(nb, s, s))
        self.fc1_w = nn.Parameter(torch.zeros(nb, ff, in_dim))
        self.fc1_b = nn.Parameter(torch.zeros(nb, ff))
        self.fc2_w = nn.Parameter(torch.zeros(nb, s, ff))
        self.fc2_b = nn.Parameter(torch.zeros(nb, s))

        # Boundary gate geometry (`positive_isotropic_gate` vs `signed_per_channel_gate`)
        if gate_mode == "positive_isotropic_gate":
            init_logit = math.log(self.cfg.gate_init_val / (1.0 - self.cfg.gate_init_val))
            self.gate_param = nn.Parameter(torch.full((nb, 1), init_logit))
        else:
            self.gate_param = nn.Parameter(torch.zeros(nb, s))

        # Shared zero-extra-param readout head on all 4 semantic registers [R_L1..R_L4]
        self.final_norm = RMSNorm(d, self.cfg.rms_eps)
        self.out_head = nn.Linear(d, NUM_CLASSES, bias=False)

    def reset_parameters_deterministic(self, seed: int) -> str:
        """Bitwise-identical step-0 initialization across ALL nesting degrees N=1..4 for a shared seed."""
        gen = torch.Generator(device="cpu").manual_seed(seed)
        s = self.cfg.state_dim
        ff = self.cfg.d_ff
        in_dim = s + self.cfg.d_model

        with torch.no_grad():
            for name, p in self.named_parameters():
                if name.endswith(".ls"):
                    p.fill_(self.cfg.gate_init_val)
                elif name == "gate_param":
                    if self.gate_mode == "positive_isotropic_gate":
                        init_logit = math.log(self.cfg.gate_init_val / (1.0 - self.cfg.gate_init_val))
                        p.fill_(init_logit)
                    else:
                        # Signed per-channel init (NB-EBR-GRAFT-01 lineage): ~50% negative channels, RMS ~ 0.5
                        p.copy_(torch.randn(p.shape, generator=gen) * 0.65)
                elif name.endswith(".weight") and p.ndim == 1:
                    p.fill_(1.0)
                elif name.endswith(".bias") or name in ("fc1_b", "fc2_b"):
                    p.zero_()
                elif name.startswith("e_"):
                    nn.init.normal_(p, mean=0.0, std=0.30, generator=gen)
                elif name.startswith("visit_emb"):
                    nn.init.normal_(p, mean=0.0, std=0.08, generator=gen)
                elif name == "W_lin":
                    # Small well-conditioned initial linear operator (near-normal symmetric + mild perturbation)
                    raw = torch.randn(p.shape, generator=gen) * (0.40 / math.sqrt(s))
                    p.copy_(0.5 * (raw + raw.transpose(-1, -2)) + 0.15 * raw)
                elif name == "fc1_w":
                    bound = math.sqrt(6.0 / float(in_dim + ff))
                    p.uniform_(-bound, bound, generator=gen)
                elif name == "fc2_w":
                    bound = 0.25 * math.sqrt(6.0 / float(ff + s))
                    p.uniform_(-bound, bound, generator=gen)
                elif p.ndim >= 2:
                    nn.init.xavier_uniform_(p, generator=gen)

        h = hashlib.sha256()
        sd = self.state_dict()
        for k in sorted(sd.keys()):
            h.update(k.encode("utf-8"))
            h.update(sd[k].detach().cpu().numpy().tobytes())
        return h.hexdigest()

    def get_level_gate(self, lvl_idx: int) -> torch.Tensor:
        """Return effective gate vector of shape `[state_dim]`."""
        if self.gate_mode == "positive_isotropic_gate":
            scalar = torch.sigmoid(self.gate_param[lvl_idx, 0])
            return scalar.expand(self.cfg.state_dim)
        return torch.tanh(self.gate_param[lvl_idx])

    def materialize_level_operators(
        self,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        """Return full-rank `(W_k, fc1_k, fc2_k, G_k)` for all 4 physical blocks `(A, B, M, K)`."""
        W_list = [self.W_lin[k] for k in range(self.num_blocks)]
        fc1_list = [self.fc1_w[k] for k in range(self.num_blocks)]
        fc2_list = [self.fc2_w[k] for k in range(self.num_blocks)]
        G_list = [self.get_level_gate(k) for k in range(self.num_blocks)]
        return W_list, fc1_list, fc2_list, G_list

    def effective_linear_operators(self) -> list[torch.Tensor]:
        """Return `M_k = lin_scale * diag(G_k) @ W_k` for each block `k in 0..3`."""
        W_list, _, _, G_list = self.materialize_level_operators()
        return [self.cfg.lin_scale * (G_k.unsqueeze(1) * W_k) for W_k, G_k in zip(W_list, G_list, strict=True)]

    def compute_henrici_commutator_loss(self) -> torch.Tensor:
        """Exact Henrici normality penalty `L_H = (1/(4*4)) * sum_k ||M_k^T M_k - M_k M_k^T||_F^2`."""
        ops = self.effective_linear_operators()
        total = torch.zeros((), device=self.W_lin.device, dtype=self.W_lin.dtype)
        for M_k in ops:
            C = torch.matmul(M_k.t(), M_k) - torch.matmul(M_k, M_k.t())
            total = total + 0.25 * torch.sum(C * C)
        return total / float(len(ops))

    def encode_clauses(self, tokens: torch.Tensor) -> torch.Tensor:
        """Position-invariant encoding of `[B, 32, 8]` discrete tokens into `[B, 32, d_model]`."""
        cat = torch.cat(
            (
                self.e_level(tokens[..., 1]),
                self.e_gauge(tokens[..., 2]),
                self.e_tag0(tokens[..., 3]),
                self.e_val0(tokens[..., 4]),
                self.e_tag1(tokens[..., 5]),
                self.e_val1(tokens[..., 6]),
                self.e_meta(tokens[..., 7]),
            ),
            dim=-1,
        )
        h1 = F.gelu(self.clause_fc1(self.clause_norm(cat)))
        h2 = F.gelu(self.clause_fc1b(h1))
        return self.clause_fc2(h2) + self.visit_emb(tokens[..., 0])

    def core_step(
        self,
        h: torch.Tensor,
        inp: torch.Tensor,
        W_k: torch.Tensor,
        fc1_k: torch.Tensor,
        fc2_k: torch.Tensor,
        G_k: torch.Tensor,
        *,
        lvl_idx: int = 0,
    ) -> torch.Tensor:
        """Single level-k contractive residual update matching Schur-Kreiss T_k = decay*I + lin_scale*diag(G_k)@W_k."""
        h_norm = self.core_h_norms[lvl_idx](h)
        inp_norm = self.core_inp_norms[lvl_idx](inp)
        z = torch.cat((h_norm, inp_norm), dim=-1)
        lin_term = self.cfg.lin_scale * F.linear(h_norm, W_k)
        mlp_hid = F.gelu(F.linear(z, fc1_k, self.fc1_b[lvl_idx]))
        mlp_term = F.linear(mlp_hid, fc2_k, self.fc2_b[lvl_idx])
        return self.cfg.state_decay * h + G_k * (lin_term + mlp_term)

    def readout_registers(self, h: torch.Tensor) -> torch.Tensor:
        """Decode all 4 semantic registers `[R_L1, R_L2, R_L3, R_L4]` -> `[B, 4, NUM_CLASSES]`."""
        bsz = h.shape[0]
        hr = self.final_norm(h.view(bsz, self.cfg.num_registers, self.cfg.d_model))
        return self.out_head(hr)

    def forward(
        self,
        tokens: torch.Tensor,
        *,
        return_all_visits: bool = False,
        return_states: bool = False,
    ) -> dict[str, Any]:
        bsz = tokens.shape[0]
        s = self.cfg.state_dim
        ctx = self.encode_clauses(tokens)  # [B, 32, d]
        h = torch.zeros((bsz, s), device=tokens.device, dtype=ctx.dtype)

        W_list, fc1_list, fc2_list, G_list = self.materialize_level_operators()

        visit_logits: list[torch.Tensor] = []
        visit_states: list[torch.Tensor] = []

        if self.output_only:
            pooled = (
                ctx[:, 0:8, :].mean(dim=1),
                ctx[:, 8:16, :].mean(dim=1),
                ctx[:, 16:24, :].mean(dim=1),
                ctx[:, 24:32, :].mean(dim=1),
            )
            h = self.prelude(h, pooled[0])
            if return_all_visits:
                visit_logits.append(self.readout_registers(h))
            if return_states:
                visit_states.append(h)
            for idx, b_idx in ((1, 0), (2, 1)):
                h = self.core_step(
                    h, pooled[idx], W_list[b_idx], fc1_list[b_idx], fc2_list[b_idx], G_list[b_idx], lvl_idx=b_idx
                )
                if return_all_visits:
                    visit_logits.append(self.readout_registers(h))
                if return_states:
                    visit_states.append(h)
            h = self.coda(h, pooled[3])
            if return_all_visits:
                visit_logits.append(self.readout_registers(h))
            if return_states:
                visit_states.append(h)
        else:
            h = self.prelude(h, ctx[:, 0, :])
            if return_all_visits:
                visit_logits.append(self.readout_registers(h))
            if return_states:
                visit_states.append(h)

            for core_idx, blk_name in enumerate(self.core_schedule):
                v = core_idx + 1
                lvl_idx = self.name_to_idx[blk_name]
                h = self.core_step(
                    h,
                    ctx[:, v, :],
                    W_list[lvl_idx],
                    fc1_list[lvl_idx],
                    fc2_list[lvl_idx],
                    G_list[lvl_idx],
                    lvl_idx=lvl_idx,
                )
                if return_all_visits:
                    visit_logits.append(self.readout_registers(h))
                if return_states:
                    visit_states.append(h)

            h = self.coda(h, ctx[:, 31, :])
            if return_all_visits:
                visit_logits.append(self.readout_registers(h))
            if return_states:
                visit_states.append(h)

        final_reg_logits = visit_logits[-1] if return_all_visits else self.readout_registers(h)
        final_logits = final_reg_logits[:, 3, :]
        return {
            "final_logits": final_logits,
            "final_reg_logits": final_reg_logits,
            "visit_logits": visit_logits,
            "visit_states": visit_states,
        }


def count_unique_parameters(model: nn.Module) -> int:
    return sum(int(p.numel()) for p in model.parameters())


def estimate_forward_flops_per_example(
    degree: int,
    *,
    output_only: bool = False,
    cfg: NthModelConfig | None = None,
) -> int:
    """Exact analytical MAC*2 FLOPs per forward pass for one `(32, 8)` example."""
    c = cfg or NthModelConfig()
    d = c.d_model
    s = c.state_dim
    in_dim = s + d
    ff = c.d_ff

    clause_flops = SEQ_SLOTS * (
        2 * 88 * c.d_clause_hidden + 2 * c.d_clause_hidden * 96 + 2 * 96 * d
    )
    pc_flops = 2 * (2 * in_dim * ff + 2 * ff * s)
    step_flops = 2 * s * s + 2 * in_dim * ff + 2 * ff * s
    n_core = 2 if output_only else CORE_VISITS
    head_flops = 4 * (2 * d * NUM_CLASSES)
    return int(clause_flops + pc_flops + n_core * step_flops + head_flops)


def verify_nth_degree_parity(cfg: NthModelConfig | None = None) -> dict[str, Any]:
    """Verify exact V_tot=30 visit parity, 0.000% within-gate & <0.25% global param parity, 0.0% FLOP parity."""
    c = cfg or NthModelConfig()
    results: dict[str, Any] = {}
    all_params: list[int] = []
    all_flops: list[int] = []

    for gate_mode in ("positive_isotropic_gate", "signed_per_channel_gate"):
        init_hashes: set[str] = set()
        for deg in (1, 2, 3, 4):
            m = StagecraftNthModel(deg, gate_mode=gate_mode, cfg=c)
            h0 = m.reset_parameters_deterministic(14001)
            init_hashes.add(h0)
            n_params = count_unique_parameters(m)
            flops = estimate_forward_flops_per_example(deg, cfg=c)
            hist = {b: m.core_schedule.count(b) for b in ALL_BLOCK_NAMES}
            key = f"D{deg}_{'pos' if gate_mode == 'positive_isotropic_gate' else 'signed'}"
            results[key] = {
                "degree": deg,
                "gate_mode": gate_mode,
                "core_visits": len(m.core_schedule),
                "total_visits": len(m.full_schedule),
                "block_histogram": hist,
                "unique_params": n_params,
                "forward_flops_per_example": flops,
                "step0_sha256_prefix": h0[:16],
            }
            assert len(m.core_schedule) == CORE_VISITS, f"Expected {CORE_VISITS} core visits"
            assert len(m.full_schedule) == SEQ_SLOTS, f"Expected {SEQ_SLOTS} total visits"
            assert hist == {"A": 16, "B": 8, "M": 4, "K": 2}, f"Histogram mismatch: {hist}"
            all_params.append(n_params)
            all_flops.append(flops)
        assert len(init_hashes) == 1, f"Step-0 weights differ across D1..D4 for {gate_mode}!"

    min_p, max_p = min(all_params), max(all_params)
    max_param_diff_pct = 100.0 * (max_p - min_p) / float(min_p)
    min_f, max_f = min(all_flops), max(all_flops)
    max_flop_diff_pct = 100.0 * (max_f - min_f) / float(min_f)

    assert max_param_diff_pct < 0.5, f"Param parity failed: {max_param_diff_pct:.4f}% >= 0.5%"
    assert max_flop_diff_pct == 0.0, f"FLOP parity failed: {max_flop_diff_pct:.4f}% != 0.0%"

    pos_params = [results[f"D{d}_pos"]["unique_params"] for d in (1, 2, 3, 4)]
    sig_params = [results[f"D{d}_signed"]["unique_params"] for d in (1, 2, 3, 4)]
    pos_diff_pct = 100.0 * (max(pos_params) - min(pos_params)) / float(min(pos_params))
    sig_diff_pct = 100.0 * (max(sig_params) - min(sig_params)) / float(min(sig_params))
    assert pos_diff_pct == 0.0 and sig_diff_pct == 0.0

    return {
        "core_visits_all_degrees": CORE_VISITS,
        "total_visits_all_degrees": SEQ_SLOTS,
        "block_histogram_all_degrees": {"A": 16, "B": 8, "M": 4, "K": 2},
        "bitwise_identical_step0_within_gate_mode": True,
        "max_param_diff_pct_global": round(max_param_diff_pct, 6),
        "max_param_diff_pct_positive_gate": round(pos_diff_pct, 6),
        "max_param_diff_pct_signed_gate": round(sig_diff_pct, 6),
        "max_flop_diff_pct": round(max_flop_diff_pct, 6),
        "parity_verified": True,
        "models": results,
    }
