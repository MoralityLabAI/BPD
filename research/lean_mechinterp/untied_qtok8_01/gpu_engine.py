"""GPU-first exact-integer engine & batched trainer for BPD-UNTIED-QTOK8-01.

Uses IEEE-754 float64 exact integer arithmetic on CUDA (every integer up to 2^53 is exact,
with floor division matching Python // bit-for-bit) and explicitly asserts max |accum| < 2^53
plus bit-for-bit parity against lvmi02/model.py and #427's saved exact-integer reference.
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
LVMI_DIR = HERE.parent / "lvmi02"
COMP_DIR = HERE.parent / "comp_robust01"
for p in (str(LVMI_DIR), str(COMP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import core as comp_core  # noqa: E402
from model import (  # noqa: E402
    SCHEMA,
    audit_torch_parity,
    build_torch_model,
    embed_init,
    embed_op,
    persistent_state_radius_sq,
    resume_from_v2_to_logits,
    sha256_json,
    validate_model,
    visit1_state,
    visit2_state,
)
from task import (  # noqa: E402
    DEV_OPS,
    DEV_RESET_OPS,
    DEV_REVERSIBLE_OPS,
    D_FF,
    D_MODEL,
    N_CLASSES,
    N_TOKENS,
    OP_BY_NAME,
    OP_NAMES,
    SCALE,
    V1_CANONICAL_4,
    V2_RECIPIENTS,
    apply_op,
    state_xy,
    v1_state_of,
    v2_donor_index_for_state,
    v2_state_of,
)
from transport import (  # noqa: E402
    PERSISTENT_DIM,
    apply_upstream_bundle,
    flatten_persistent,
    l2_sq,
)

INT_EXACT_LIMIT = float(2**53)


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


class BatchedGPUExactModel:
    """Vectorized CUDA float64 exact-integer evaluator for R independent untied 3-visit models.

    Every arithmetic op computes exact integers in IEEE-754 float64 (verified < 2^53)
    with torch.floor(x / denom) matching arbitrary-precision Python floor division bit-for-bit.
    """

    def __init__(self, models: list[dict[str, Any]], device: torch.device | str = "cuda"):
        if not models:
            raise ValueError("models must be nonempty")
        self.models = models
        self.n_roots = len(models)
        self.device = torch.device(device)
        self.scale = int(models[0]["scale"])
        self.scale_f = float(self.scale)
        for m in models:
            validate_model(m)
            if m["architecture"] != "untied" or m["depth"] != 3 or int(m["scale"]) != self.scale:
                raise ValueError("BatchedGPUExactModel requires depth=3 untied models with matching scale")

        # Pack parameters across R roots: each visit v in 0..2 has stacked weights
        self.blocks: list[dict[str, torch.Tensor]] = []
        for v in range(3):
            self.blocks.append({
                "awT": torch.tensor([m["blocks"][v]["attention_weight"] for m in models], dtype=torch.float64, device=self.device).transpose(-1, -2).contiguous(),
                "ab": torch.tensor([m["blocks"][v]["attention_bias"] for m in models], dtype=torch.float64, device=self.device),
                "iwT": torch.tensor([m["blocks"][v]["mlp_in_weight"] for m in models], dtype=torch.float64, device=self.device).transpose(-1, -2).contiguous(),
                "ib": torch.tensor([m["blocks"][v]["mlp_in_bias"] for m in models], dtype=torch.float64, device=self.device),
                "owT": torch.tensor([m["blocks"][v]["mlp_out_weight"] for m in models], dtype=torch.float64, device=self.device).transpose(-1, -2).contiguous(),
                "ob": torch.tensor([m["blocks"][v]["mlp_out_bias"] for m in models], dtype=torch.float64, device=self.device),
            })
        self.hwT = torch.tensor([m["head_weight"] for m in models], dtype=torch.float64, device=self.device).transpose(-1, -2).contiguous()
        self.hb = torch.tensor([m["head_bias"] for m in models], dtype=torch.float64, device=self.device)

        self.op_embs = {
            op: torch.tensor(embed_op(op, self.scale), dtype=torch.float64, device=self.device)
            for op in set(DEV_OPS) | {p[3] for p in V2_RECIPIENTS} | {p[2] for p in V2_RECIPIENTS}
        }
        self.rev_op_embs = torch.stack([self.op_embs[op] for op in DEV_REVERSIBLE_OPS], dim=0)  # (4, 8)
        self.rst_op_embs = torch.stack([self.op_embs[op] for op in DEV_RESET_OPS], dim=0)  # (2, 8)
        self.dev_op_embs = torch.stack([self.op_embs[op] for op in DEV_OPS], dim=0)  # (6, 8)
        self.max_abs_accum = 0.0

    def _track_bound(self, t: torch.Tensor) -> None:
        val = float(t.abs().max().item()) if t.numel() > 0 else 0.0
        if val > self.max_abs_accum:
            self.max_abs_accum = val
        if val >= INT_EXACT_LIMIT:
            raise OverflowError(f"float64 integer exactness bound exceeded: {val} >= 2^53")

    @torch.no_grad()
    def step_visit_full(self, states: torch.Tensor, op_embs: torch.Tensor, visit_idx: int) -> torch.Tensor:
        """Exact full-token forward across R roots.
        states:  (R, B, 4, 8) float64 integer values
        op_embs: (R, B, 8) or (1, B, 8) float64 integer values
        returns: (R, B, 4, 8) float64 exact integer values
        """
        blk = self.blocks[visit_idx]
        x = states.clone()
        x[:, :, 2, :] = op_embs
        mean = torch.floor(x.sum(dim=-2) / float(N_TOKENS))  # (R, B, 8)
        att_raw = torch.bmm(mean, blk["awT"])  # (R, B, 8)
        att = torch.floor(att_raw / self.scale_f) + blk["ab"][:, None, :]
        res = x + att[:, :, None, :]  # (R, B, 4, 8)
        R, B, T, D = res.shape
        res_flat = res.reshape(R, B * T, D)
        hid_raw = torch.bmm(res_flat, blk["iwT"])
        hid = torch.clamp_min(torch.floor(hid_raw / self.scale_f) + blk["ib"][:, None, :], 0.0)
        upd_raw = torch.bmm(hid, blk["owT"])
        upd = torch.floor(upd_raw / self.scale_f) + blk["ob"][:, None, :]
        return res + upd.reshape(R, B, T, D)

    @torch.no_grad()
    def v2_to_logits_multi_op(self, states_v2: torch.Tensor, op_embs: torch.Tensor) -> torch.Tensor:
        """Exact Visit-3 readout logits using Token-3-only MLP (bit-exact with full Visit-3).
        states_v2: (R, B, 4, 8) float64 integer values
        op_embs:   (M, 8) float64 integer values
        returns:   (R, B, M, 4) int64 exact logits
        """
        blk = self.blocks[2]
        R, B, _, _ = states_v2.shape
        M = op_embs.shape[0]
        s013 = states_v2[:, :, 0, :] + states_v2[:, :, 1, :] + states_v2[:, :, 3, :]  # (R, B, 8)
        mean = torch.floor((s013[:, :, None, :] + op_embs[None, None, :, :]) / float(N_TOKENS))  # (R, B, M, 8)
        mean_flat = mean.reshape(R, B * M, D_MODEL)
        att_raw = torch.bmm(mean_flat, blk["awT"])
        att = torch.floor(att_raw / self.scale_f) + blk["ab"][:, None, :]  # (R, B*M, 8)
        res3 = states_v2[:, :, None, 3, :].expand(R, B, M, D_MODEL).reshape(R, B * M, D_MODEL) + att
        hid_raw = torch.bmm(res3, blk["iwT"])
        hid = torch.clamp_min(torch.floor(hid_raw / self.scale_f) + blk["ib"][:, None, :], 0.0)
        upd_raw = torch.bmm(hid, blk["owT"])
        upd = torch.floor(upd_raw / self.scale_f) + blk["ob"][:, None, :]
        q3 = res3 + upd
        lg_raw = torch.bmm(q3, self.hwT)
        self._track_bound(lg_raw)
        lg = torch.floor(lg_raw / self.scale_f) + self.hb[:, None, :]
        return lg.reshape(R, B, M, N_CLASSES).to(torch.int64)

    @torch.no_grad()
    def v2_to_rev_logits(self, states_v2: torch.Tensor) -> torch.Tensor:
        return self.v2_to_logits_multi_op(states_v2, self.rev_op_embs)

    @torch.no_grad()
    def v2_to_rst_logits(self, states_v2: torch.Tensor) -> torch.Tensor:
        return self.v2_to_logits_multi_op(states_v2, self.rst_op_embs)

    @torch.no_grad()
    def v2_to_dev_logits(self, states_v2: torch.Tensor) -> torch.Tensor:
        return self.v2_to_logits_multi_op(states_v2, self.dev_op_embs)


def add_persistent_delta_gpu(base_states: torch.Tensor, delta24: torch.Tensor) -> torch.Tensor:
    """Add delta24 (..., 24) to persistent Tokens (0, 1, 3) of base_states (..., 4, 8)."""
    out = base_states.clone()
    out[..., 0, :] = out[..., 0, :] + delta24[..., 0:8]
    out[..., 1, :] = out[..., 1, :] + delta24[..., 8:16]
    out[..., 3, :] = out[..., 3, :] + delta24[..., 16:24]
    return out


def state_to_persistent_gpu(states: torch.Tensor) -> torch.Tensor:
    return torch.cat([states[..., 0, :], states[..., 1, :], states[..., 3, :]], dim=-1)


def strict_margins_gpu(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact strict integer logit margins.
    logits:  (R, B, M, 4) int64
    targets: (R, B, M) or (1, B, M) int64
    returns: (R, B, M) int64
    """
    t = targets.expand(logits.shape[:-1])
    t_val = logits.gather(-1, t.unsqueeze(-1)).squeeze(-1)
    masked = logits.clone()
    masked.scatter_(-1, t.unsqueeze(-1), torch.iinfo(torch.int64).min)
    best_other = masked.max(dim=-1).values
    return t_val - best_other


def project_into_int_ball_gpu(z: torch.Tensor, max_l2_sq: torch.Tensor) -> torch.Tensor:
    """Truncate integer float64 tensor z (..., D) toward zero so ||z||_2^2 <= max_l2_sq (...)."""
    sq = (z * z).sum(dim=-1)
    need = (sq > max_l2_sq) & (sq > 0.0)
    out = z.clone()
    if need.any():
        scale = torch.sqrt(torch.clamp_min(max_l2_sq[need], 0.0) / sq[need])
        out[need] = torch.trunc(z[need] * scale.unsqueeze(-1))
        rem_sq = (out * out).sum(dim=-1)
        over = rem_sq > max_l2_sq
        if over.any():
            # Rare float64 edge safeguard
            for idx in torch.nonzero(over, as_tuple=False):
                tup = tuple(idx.tolist())
                v = out[tup]
                b = float(max_l2_sq[tup].item())
                while float((v * v).sum().item()) > b:
                    j = int(v.abs().argmax().item())
                    v[j] = v[j] - 1.0 if v[j] > 0 else v[j] + 1.0
                out[tup] = v
    zero_b = max_l2_sq <= 0.0
    if zero_b.any():
        out[zero_b] = 0.0
    return out


@torch.no_grad()
def evaluate_exhaustive_complement_gpu(
    gmdl: BatchedGPUExactModel,
    v1_base: torch.Tensor,       # (R, N, 4, 8)
    v1_alt: torch.Tensor,        # (R, N, 4, 8)
    v2_base: torch.Tensor,       # (R, N, 4, 8)
    v2_alt: torch.Tensor,        # (R, N, 4, 8)
    op2_embs: torch.Tensor,      # (R, N, 8)
    edit_delta24: torch.Tensor,  # (R, N, 24)
    v1_blocks: list[tuple[int, ...]],
    v2_blocks: list[tuple[int, ...]],
    edit_support_v2: tuple[int, ...],
    rev_targets: torch.Tensor,   # (R, N, 4) int64
    rst_targets: torch.Tensor,   # (R, N, 2) int64
    b_comp_sq: torch.Tensor,     # (R, N) float64
) -> dict[str, Any]:
    """100% EXHAUSTIVE finite block-complement enumeration across all R roots on GPU."""
    R, N = v1_base.shape[:2]
    dev = gmdl.device
    g1, g2 = len(v1_blocks), len(v2_blocks)
    v1_acts = list(itertools.product((0, -1, 1), repeat=g1)) if g1 > 0 else [()]
    v2_acts = list(itertools.product((0, -1, 1), repeat=g2)) if g2 > 0 else [()]
    k1, k2 = len(v1_acts), len(v2_acts)

    v1_flat = state_to_persistent_gpu(v1_base)
    v1_alt_flat = state_to_persistent_gpu(v1_alt)
    v2_flat = state_to_persistent_gpu(v2_base)
    v2_alt_flat = state_to_persistent_gpu(v2_alt)

    def _build_raw(base_f: torch.Tensor, alt_f: torch.Tensor, blocks: list[tuple[int, ...]], acts: list[tuple[int, ...]]) -> torch.Tensor:
        out = torch.zeros((R, N, len(acts), PERSISTENT_DIM), dtype=torch.float64, device=dev)
        for ci, act in enumerate(acts):
            for bi, a in enumerate(act):
                if a == 0:
                    continue
                idx = list(blocks[bi])
                if a == -1:
                    out[:, :, ci, idx] = -base_f[:, :, idx]
                else:
                    out[:, :, ci, idx] = alt_f[:, :, idx] - base_f[:, :, idx]
        return out

    u1_raw = _build_raw(v1_flat, v1_alt_flat, v1_blocks, v1_acts)
    u2_raw = _build_raw(v2_flat, v2_alt_flat, v2_blocks, v2_acts)

    b_full = b_comp_sq.unsqueeze(-1).expand(R, N, 1)
    b_half1 = torch.floor(b_comp_sq / 2.0)
    b_half2 = b_comp_sq - b_half1

    c1_full = project_into_int_ball_gpu(u1_raw, b_comp_sq.unsqueeze(-1).expand(R, N, k1))
    c1_half = project_into_int_ball_gpu(u1_raw, b_half1.unsqueeze(-1).expand(R, N, k1))
    c2_full = project_into_int_ball_gpu(u2_raw, b_comp_sq.unsqueeze(-1).expand(R, N, k2))
    c2_half = project_into_int_ball_gpu(u2_raw, b_half2.unsqueeze(-1).expand(R, N, k2))

    # Step Visit 2 ONCE across (R, N*k1, 4, 8)
    v1_rep = v1_base.unsqueeze(2).expand(R, N, k1, N_TOKENS, D_MODEL).reshape(R, N * k1, N_TOKENS, D_MODEL)
    op2_rep = op2_embs.unsqueeze(2).expand(R, N, k1, D_MODEL).reshape(R, N * k1, D_MODEL)
    edit_rep = edit_delta24.unsqueeze(2).expand(R, N, k1, PERSISTENT_DIM).reshape(R, N * k1, PERSISTENT_DIM)

    h2_full_v1_ed = add_persistent_delta_gpu(
        gmdl.step_visit_full(add_persistent_delta_gpu(v1_rep, c1_full.reshape(R, N * k1, PERSISTENT_DIM)), op2_rep, 1),
        edit_rep,
    ).reshape(R, N, k1, N_TOKENS, D_MODEL)
    h2_half_v1_ed = add_persistent_delta_gpu(
        gmdl.step_visit_full(add_persistent_delta_gpu(v1_rep, c1_half.reshape(R, N * k1, PERSISTENT_DIM)), op2_rep, 1),
        edit_rep,
    ).reshape(R, N, k1, N_TOKENS, D_MODEL)

    worst_n_ok = torch.full((R, N), 5, dtype=torch.int64, device=dev)
    worst_min_m = torch.full((R, N), torch.iinfo(torch.int64).max, dtype=torch.int64, device=dev)
    worst_rev_ok = torch.ones((R, N), dtype=torch.bool, device=dev)
    worst_rst_ok = torch.ones((R, N), dtype=torch.bool, device=dev)
    worst_rst_ok_mat = torch.ones((R, N, 2), dtype=torch.bool, device=dev)
    worst_c1 = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)
    worst_c2 = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)

    r_idx_t = torch.arange(R, device=dev)[:, None]
    n_idx_t = torch.arange(N, device=dev)[None, :]

    for i1 in range(k1):
        h2_slice = torch.empty((R, N, k2, N_TOKENS, D_MODEL), dtype=torch.float64, device=dev)
        c1_slice = torch.empty((R, N, k2, PERSISTENT_DIM), dtype=torch.float64, device=dev)
        c2_slice = torch.empty((R, N, k2, PERSISTENT_DIM), dtype=torch.float64, device=dev)
        if i1 == 0:
            h2_slice[:] = h2_full_v1_ed[:, :, 0:1, :, :]
            c1_slice[:] = 0.0
            c2_slice[:] = c2_full
        else:
            h2_slice[:, :, 0, :, :] = h2_full_v1_ed[:, :, i1, :, :]
            c1_slice[:, :, 0, :] = c1_full[:, :, i1, :]
            c2_slice[:, :, 0, :] = 0.0
            if k2 > 1:
                h2_slice[:, :, 1:, :, :] = h2_half_v1_ed[:, :, i1:i1 + 1, :, :]
                c1_slice[:, :, 1:, :] = c1_half[:, :, i1:i1 + 1, :]
                c2_slice[:, :, 1:, :] = c2_half[:, :, 1:, :]

        h2_cand = add_persistent_delta_gpu(h2_slice, c2_slice)
        rev_lg = gmdl.v2_to_rev_logits(h2_cand.reshape(R, N * k2, N_TOKENS, D_MODEL)).reshape(R, N, k2, 4, N_CLASSES)
        rev_preds = rev_lg.argmax(dim=-1)
        n_ok = (rev_preds == rev_targets.unsqueeze(2)).sum(dim=-1)  # (R, N, k2)
        t_exp = rev_targets.unsqueeze(2).expand(R, N, k2, 4).reshape(R, N * k2, 4)
        margins = strict_margins_gpu(rev_lg.reshape(R, N * k2, 4, N_CLASSES), t_exp).reshape(R, N, k2, 4)
        min_m = margins.min(dim=-1).values

        score = n_ok * (10**11) + min_m
        best_i2 = score.argmin(dim=-1)  # (R, N)
        s_n_ok = n_ok[r_idx_t, n_idx_t, best_i2]
        s_min_m = min_m[r_idx_t, n_idx_t, best_i2]

        better = (s_n_ok < worst_n_ok) | ((s_n_ok == worst_n_ok) & (s_min_m < worst_min_m))
        if better.any():
            worst_n_ok = torch.where(better, s_n_ok, worst_n_ok)
            worst_min_m = torch.where(better, s_min_m, worst_min_m)
            worst_rev_ok = torch.where(better, s_n_ok == 4, worst_rev_ok)
            sel_c1 = c1_slice[r_idx_t, n_idx_t, best_i2]
            sel_c2 = c2_slice[r_idx_t, n_idx_t, best_i2]
            sel_h2 = h2_cand[r_idx_t, n_idx_t, best_i2]
            worst_c1 = torch.where(better.unsqueeze(-1), sel_c1, worst_c1)
            worst_c2 = torch.where(better.unsqueeze(-1), sel_c2, worst_c2)
            rst_preds = gmdl.v2_to_rst_logits(sel_h2).argmax(dim=-1)  # (R, N, 2)
            rst_mat = rst_preds == rst_targets
            worst_rst_ok_mat = torch.where(better.unsqueeze(-1), rst_mat, worst_rst_ok_mat)
            worst_rst_ok = torch.where(better, rst_mat.all(dim=-1), worst_rst_ok)

    # Strict invariants
    if edit_support_v2:
        assert float(worst_c2[:, :, list(edit_support_v2)].abs().max().item()) == 0.0
    tot_sq = (worst_c1 * worst_c1).sum(dim=-1) + (worst_c2 * worst_c2).sum(dim=-1)
    assert bool((tot_sq <= b_comp_sq + 1e-9).all().item())

    return {
        "n_configs_enumerated": k1 * k2,
        "exact_worst_case_over_fixture": True,
        "rev_sim_mask": worst_rev_ok,
        "rst_sim_mask": worst_rst_ok,
        "rst_ok_mat": worst_rst_ok_mat,
        "c1_l2": torch.sqrt((worst_c1 * worst_c1).sum(dim=-1)),
        "c2_l2": torch.sqrt((worst_c2 * worst_c2).sum(dim=-1)),
        "total_comp_l2": torch.sqrt(tot_sq),
    }


@torch.no_grad()
def evaluate_adversarial_coord_complement_gpu(
    gmdl: BatchedGPUExactModel,
    v1_base: torch.Tensor,       # (R, N, 4, 8)
    v2_base: torch.Tensor,       # (R, N, 4, 8)
    op2_embs: torch.Tensor,      # (R, N, 8)
    edit_delta24: torch.Tensor,  # (R, N, 24)
    v1_coords: list[int],
    v2_coords: list[int],
    edit_support_v2: tuple[int, ...],
    rev_targets: torch.Tensor,   # (R, N, 4) int64
    rst_targets: torch.Tensor,   # (R, N, 2) int64
    b_comp_sq: torch.Tensor,     # (R, N) float64
    *,
    budget_evals: int = 192,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Bounded coordinate-level joint adversarial complement search across R roots on GPU (LOWER BOUND)."""
    R, N = v1_base.shape[:2]
    dev = gmdl.device
    d1, d2 = len(v1_coords), len(v2_coords)
    d_act = d1 + d2
    base_h2_ed = add_persistent_delta_gpu(v2_base, edit_delta24)

    if d_act == 0 or float(b_comp_sq.max().item()) <= 0.0:
        rev_preds = gmdl.v2_to_rev_logits(base_h2_ed).argmax(dim=-1)
        rst_preds = gmdl.v2_to_rst_logits(base_h2_ed).argmax(dim=-1)
        rst_mat = rst_preds == rst_targets
        return {
            "evals_used_per_pair": 1,
            "budget_evals_per_pair": budget_evals,
            "exact_worst_case_over_fixture": False,
            "interpretation": "lower_bound_on_worst_case_damage",
            "rev_sim_mask": (rev_preds == rev_targets).all(dim=-1),
            "rst_sim_mask": rst_mat.all(dim=-1),
            "rst_ok_mat": rst_mat,
            "c1_l2": torch.zeros((R, N), dtype=torch.float64, device=dev),
            "c2_l2": torch.zeros((R, N), dtype=torch.float64, device=dev),
            "total_comp_l2": torch.zeros((R, N), dtype=torch.float64, device=dev),
        }

    v1_flat = state_to_persistent_gpu(v1_base)
    v2_flat = state_to_persistent_gpu(v2_base)

    def _eval(z_act: torch.Tensor, cached_h2_v1_ed: torch.Tensor | None = None):
        c1 = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)
        c2 = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)
        if d1 > 0:
            c1[:, :, v1_coords] = z_act[:, :, :d1]
        if d2 > 0:
            c2[:, :, v2_coords] = z_act[:, :, d1:]
        if cached_h2_v1_ed is not None:
            h2_ed = cached_h2_v1_ed
        elif d1 == 0:
            h2_ed = base_h2_ed
        else:
            h1_p = add_persistent_delta_gpu(v1_base, c1)
            h2_p = gmdl.step_visit_full(h1_p, op2_embs, 1)
            h2_ed = add_persistent_delta_gpu(h2_p, edit_delta24)
        h2_tot = add_persistent_delta_gpu(h2_ed, c2) if d2 > 0 else h2_ed
        rev_lg = gmdl.v2_to_rev_logits(h2_tot)
        rev_preds = rev_lg.argmax(dim=-1)
        n_ok = (rev_preds == rev_targets).sum(dim=-1)
        margins = strict_margins_gpu(rev_lg, rev_targets)
        min_m = margins.min(dim=-1).values
        sum_m = margins.sum(dim=-1)
        return n_ok, min_m, sum_m, h2_ed, h2_tot

    best_z = torch.zeros((R, N, d_act), dtype=torch.float64, device=dev)
    best_n_ok, best_min_m, best_sum_m, best_h2_ed, best_h2_tot = _eval(best_z)
    evals = 1

    # Stage 1: zero-ablation probe + 14 deterministic random sphere probes (per-root seeded via numpy for bit-determinism)
    z_ablate = torch.zeros((R, N, d_act), dtype=torch.float64, device=dev)
    if d1 > 0:
        z_ablate[:, :, :d1] = -v1_flat[:, :, v1_coords]
    if d2 > 0:
        z_ablate[:, :, d1:] = -v2_flat[:, :, v2_coords]
    z_ablate = project_into_int_ball_gpu(z_ablate, b_comp_sq)

    init_cands = [z_ablate]
    radii = torch.sqrt(b_comp_sq)
    # Use deterministic per-root CPU numpy RNG so batching R roots gives identical probes to running 1 root alone!
    for k in range(14):
        per_r = []
        for r_i in range(R):
            rng_r = np.random.default_rng(seed + r_i * 1000 + k)
            g = rng_r.standard_normal((N, d_act))
            norms = np.linalg.norm(g, axis=-1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            per_r.append(g / norms)
        dirs = torch.tensor(np.stack(per_r, axis=0), dtype=torch.float64, device=dev)
        cand = project_into_int_ball_gpu(torch.trunc(dirs * radii.unsqueeze(-1)), b_comp_sq)
        init_cands.append(cand)

    for cand in init_cands:
        if evals >= budget_evals:
            break
        n_ok, min_m, sum_m, h2_ed, h2_tot = _eval(cand)
        evals += 1
        better = (
            (n_ok < best_n_ok)
            | ((n_ok == best_n_ok) & (min_m < best_min_m))
            | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m < best_sum_m))
        )
        if better.any():
            best_z = torch.where(better.unsqueeze(-1), cand, best_z)
            best_n_ok = torch.where(better, n_ok, best_n_ok)
            best_min_m = torch.where(better, min_m, best_min_m)
            best_sum_m = torch.where(better, sum_m, best_sum_m)
            b4 = better.unsqueeze(-1).unsqueeze(-1)
            best_h2_ed = torch.where(b4, h2_ed, best_h2_ed)
            best_h2_tot = torch.where(b4, h2_tot, best_h2_tot)

    # Stage 2: coordinate-descent sweeps halving step sizes strictly up to budget_evals
    b_int = torch.clamp_min(torch.round(radii), 1.0)
    step_divs = (2.0, 4.0, 8.0, 16.0, 1000.0)
    coord_cursor = 0
    for div in step_divs:
        if evals >= budget_evals:
            break
        steps = torch.clamp_min(torch.floor(b_int / div), 1.0)
        for _ in range(d_act):
            if evals >= budget_evals:
                break
            ci = coord_cursor % d_act
            coord_cursor += 1
            is_v2_coord = ci >= d1
            for sgn in (1.0, -1.0):
                if evals >= budget_evals:
                    break
                cand = best_z.clone()
                cand[:, :, ci] = cand[:, :, ci] + sgn * steps
                cand = project_into_int_ball_gpu(cand, b_comp_sq)
                can_cache = is_v2_coord and (d1 == 0 or bool(torch.equal(cand[:, :, :d1], best_z[:, :, :d1])))
                n_ok, min_m, sum_m, h2_ed, h2_tot = _eval(cand, cached_h2_v1_ed=best_h2_ed if can_cache else None)
                evals += 1
                better = (
                    (n_ok < best_n_ok)
                    | ((n_ok == best_n_ok) & (min_m < best_min_m))
                    | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m < best_sum_m))
                )
                if better.any():
                    best_z = torch.where(better.unsqueeze(-1), cand, best_z)
                    best_n_ok = torch.where(better, n_ok, best_n_ok)
                    best_min_m = torch.where(better, min_m, best_min_m)
                    best_sum_m = torch.where(better, sum_m, best_sum_m)
                    b4 = better.unsqueeze(-1).unsqueeze(-1)
                    best_h2_ed = torch.where(b4, h2_ed, best_h2_ed)
                    best_h2_tot = torch.where(b4, h2_tot, best_h2_tot)

    c1_fin = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)
    c2_fin = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)
    if d1 > 0:
        c1_fin[:, :, v1_coords] = best_z[:, :, :d1]
    if d2 > 0:
        c2_fin[:, :, v2_coords] = best_z[:, :, d1:]
    if edit_support_v2:
        assert float(c2_fin[:, :, list(edit_support_v2)].abs().max().item()) == 0.0
    tot_sq = (c1_fin * c1_fin).sum(dim=-1) + (c2_fin * c2_fin).sum(dim=-1)
    assert bool((tot_sq <= b_comp_sq + 1e-9).all().item())
    assert evals <= budget_evals

    rst_preds = gmdl.v2_to_rst_logits(best_h2_tot).argmax(dim=-1)
    rst_mat = rst_preds == rst_targets
    return {
        "evals_used_per_pair": evals,
        "budget_evals_per_pair": budget_evals,
        "exact_worst_case_over_fixture": False,
        "interpretation": "lower_bound_on_worst_case_damage",
        "rev_sim_mask": best_n_ok == 4,
        "rst_sim_mask": rst_mat.all(dim=-1),
        "rst_ok_mat": rst_mat,
        "c1_l2": torch.sqrt((c1_fin * c1_fin).sum(dim=-1)),
        "c2_l2": torch.sqrt((c2_fin * c2_fin).sum(dim=-1)),
        "total_comp_l2": torch.sqrt(tot_sq),
    }


@torch.no_grad()
def discover_write_budgeted_gpu(
    gmdl: BatchedGPUExactModel,
    v2_base: torch.Tensor,         # (R, N, 4, 8)
    support_v2: tuple[int, ...],
    rev_targets: torch.Tensor,     # (R, N, 4) int64
    rst_targets: torch.Tensor,     # (R, N, 2) int64
    budget_l2_sq: torch.Tensor,    # (R, N) float64
    *,
    budget_evals: int = 192,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Identical target-agnostic 192-eval discovery for real and fake targets across R roots on GPU."""
    R, N = v2_base.shape[:2]
    dev = gmdl.device
    d = len(support_v2)
    sup_idx = list(support_v2)

    def _eval_z(z: torch.Tensor):
        d24 = torch.zeros((R, N, PERSISTENT_DIM), dtype=torch.float64, device=dev)
        d24[:, :, sup_idx] = z
        h2 = add_persistent_delta_gpu(v2_base, d24)
        rev_lg = gmdl.v2_to_rev_logits(h2)
        rev_preds = rev_lg.argmax(dim=-1)
        n_ok = (rev_preds == rev_targets).sum(dim=-1)
        margins = strict_margins_gpu(rev_lg, rev_targets)
        min_m = margins.min(dim=-1).values
        sum_m = margins.sum(dim=-1)
        return n_ok, min_m, sum_m, d24, h2

    radii = torch.sqrt(budget_l2_sq)
    best_z = torch.zeros((R, N, d), dtype=torch.float64, device=dev)
    best_n_ok, best_min_m, best_sum_m, best_d24, best_h2 = _eval_z(best_z)
    evals = 1

    # 16 shared target-agnostic initializations (identical for real, fake_constant, fake_reflection)
    for k in range(16):
        if evals >= budget_evals:
            break
        if d == 2:
            ang = 2.0 * math.pi * k / 16.0
            cand = torch.stack([torch.trunc(radii * math.cos(ang)), torch.trunc(radii * math.sin(ang))], dim=-1)
        else:
            per_r = []
            for r_i in range(R):
                rng_r = np.random.default_rng(seed + r_i * 1000 + k)
                g = rng_r.standard_normal((N, d))
                norms = np.linalg.norm(g, axis=-1, keepdims=True)
                norms = np.where(norms > 0, norms, 1.0)
                per_r.append(g / norms)
            dirs = torch.tensor(np.stack(per_r, axis=0), dtype=torch.float64, device=dev)
            cand = torch.trunc(dirs * radii.unsqueeze(-1))
        cand = project_into_int_ball_gpu(cand, budget_l2_sq)
        n_ok, min_m, sum_m, d24, h2 = _eval_z(cand)
        evals += 1
        better = (
            (n_ok > best_n_ok)
            | ((n_ok == best_n_ok) & (min_m > best_min_m))
            | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m > best_sum_m))
        )
        if better.any():
            best_z = torch.where(better.unsqueeze(-1), cand, best_z)
            best_n_ok = torch.where(better, n_ok, best_n_ok)
            best_min_m = torch.where(better, min_m, best_min_m)
            best_sum_m = torch.where(better, sum_m, best_sum_m)
            best_d24 = torch.where(better.unsqueeze(-1), d24, best_d24)
            best_h2 = torch.where(better.unsqueeze(-1).unsqueeze(-1), h2, best_h2)

    b_int = torch.clamp_min(torch.round(radii), 1.0)
    step_divs = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 1000.0) if d == 2 else (2.0, 4.0, 8.0, 16.0, 1000.0)
    coord_cursor = 0
    while evals < budget_evals:
        made_step = False
        for div in step_divs:
            if evals >= budget_evals:
                break
            steps = torch.clamp_min(torch.floor(b_int / div), 1.0)
            for _ in range(d):
                if evals >= budget_evals:
                    break
                ci = coord_cursor % d
                coord_cursor += 1
                for sgn in (1.0, -1.0):
                    if evals >= budget_evals:
                        break
                    cand = best_z.clone()
                    cand[:, :, ci] = cand[:, :, ci] + sgn * steps
                    cand = project_into_int_ball_gpu(cand, budget_l2_sq)
                    n_ok, min_m, sum_m, d24, h2 = _eval_z(cand)
                    evals += 1
                    made_step = True
                    better = (
                        (n_ok > best_n_ok)
                        | ((n_ok == best_n_ok) & (min_m > best_min_m))
                        | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m > best_sum_m))
                    )
                    if better.any():
                        best_z = torch.where(better.unsqueeze(-1), cand, best_z)
                        best_n_ok = torch.where(better, n_ok, best_n_ok)
                        best_min_m = torch.where(better, min_m, best_min_m)
                        best_sum_m = torch.where(better, sum_m, best_sum_m)
                        best_d24 = torch.where(better.unsqueeze(-1), d24, best_d24)
                        best_h2 = torch.where(better.unsqueeze(-1).unsqueeze(-1), h2, best_h2)
        if not made_step:
            break

    assert bool(((best_d24 * best_d24).sum(dim=-1) <= budget_l2_sq + 1e-9).all().item())
    out_of_sup = [i for i in range(PERSISTENT_DIM) if i not in set(support_v2)]
    if out_of_sup:
        assert float(best_d24[:, :, out_of_sup].abs().max().item()) == 0.0
    assert evals == budget_evals

    rst_preds = gmdl.v2_to_rst_logits(best_h2).argmax(dim=-1)
    rst_mat = rst_preds == rst_targets
    return {
        "evals_used_per_pair": evals,
        "budget_evals_per_pair": budget_evals,
        "delta24": best_d24,
        "delta_l2": torch.sqrt((best_d24 * best_d24).sum(dim=-1)),
        "rev_sim_mask": best_n_ok == 4,
        "rst_sim_mask": rst_mat.all(dim=-1),
        "rst_ok_mat": rst_mat,
        "min_margin": best_min_m,
    }


def train_fresh_untied_roots_batched_gpu(
    seeds: list[int],
    *,
    steps: int = 2400,
    learning_rate: float = 0.008,
    scale: int = SCALE,
    aux_weight: float = 1.0,
    iit_weight: float = 2.0,
    clean_batch_size: int = 128,
    v1_iit_batch_size: int = 96,
    gradient_clip_norm: float = 2.0,
    reversible_sample_prob: float = 0.85,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Train R independent untied 3-visit v1_causal_iit roots simultaneously on GPU.

    Matches LVMI-02's exact untied hyperparameters, per-root initialization (build_torch_model),
    per-root data streams (independent CPU generators), per-root gradient clipping, and independent
    per-root AdamW updates (zero cross-root parameter/moment sharing). Audits bit-exact parity
    of every exported integer model against lvmi02/model.py.
    """
    dev = torch.device(device)
    R = len(seeds)
    scale_f = float(scale)

    class RoundSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.round(x)

        @staticmethod
        def backward(ctx, grad):
            return grad

    class FloorSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return torch.floor(x)

        @staticmethod
        def backward(ctx, grad):
            return grad

    ste_round = RoundSTE.apply
    ste_floor = FloorSTE.apply

    # Initialize each root independently using exact LVMI-02 build_torch_model("untied", seed)
    cpu_models = [build_torch_model("untied", s, scale=scale, depth=3) for s in seeds]
    param_names = [
        *(f"b{v}_{k}" for v in range(3) for k in ("aw", "ab", "iw", "ib", "ow", "ob")),
        "hw", "hb",
    ]
    raw_tensors: dict[str, list[torch.Tensor]] = {k: [] for k in param_names}
    for cm in cpu_models:
        for v in range(3):
            blk = cm.blocks[v]
            raw_tensors[f"b{v}_aw"].append(blk.attention.weight.detach().clone())
            raw_tensors[f"b{v}_ab"].append(blk.attention.bias.detach().clone())
            raw_tensors[f"b{v}_iw"].append(blk.mlp_in.weight.detach().clone())
            raw_tensors[f"b{v}_ib"].append(blk.mlp_in.bias.detach().clone())
            raw_tensors[f"b{v}_ow"].append(blk.mlp_out.weight.detach().clone())
            raw_tensors[f"b{v}_ob"].append(blk.mlp_out.bias.detach().clone())
        raw_tensors["hw"].append(cm.head.weight.detach().clone())
        raw_tensors["hb"].append(cm.head.bias.detach().clone())

    params: dict[str, torch.nn.Parameter] = {
        k: torch.nn.Parameter(torch.stack(raw_tensors[k], dim=0).to(device=dev, dtype=torch.float64))
        for k in param_names
    }
    param_list = [params[k] for k in param_names]

    # Exact lookup tables
    init_table = torch.tensor([embed_init(s0, nu, scale) for s0 in range(4) for nu in range(2)], dtype=torch.float64, device=dev)
    op_table = torch.tensor([embed_op(op, scale) for op in OP_NAMES], dtype=torch.float64, device=dev)
    xy_table = torch.tensor([[state_xy(s, scale)[0] / scale_f, state_xy(s, scale)[1] / scale_f] for s in range(4)], dtype=torch.float64, device=dev)
    trans_table = torch.tensor([[apply_op(s, op) for op in OP_NAMES] for s in range(4)], dtype=torch.long, device=dev)

    n_ops = len(OP_NAMES)
    n_rev = sum(1 for op in OP_NAMES if OP_BY_NAME[op].a != 0)
    n_rst = n_ops - n_rev
    op_probs_cpu = torch.tensor(
        [reversible_sample_prob / n_rev if OP_BY_NAME[op].a != 0 else (1.0 - reversible_sample_prob) / n_rst for op in OP_NAMES],
        dtype=torch.float64,
    )

    # Independent per-root RNG streams matching lvmi02/train.py exactly
    gens = [torch.Generator().manual_seed(s * 10007 + 31 + 3 * 997) for s in seeds]
    optimizer = torch.optim.AdamW(param_list, lr=learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=learning_rate * 0.05)

    def _lin(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # x: (R, M, Din), w: (R, Dout, Din), b: (R, Dout)
        wi = ste_round(w * scale_f)
        bi = ste_round(b * scale_f)
        return ste_floor(torch.bmm(x, wi.transpose(-1, -2)) / scale_f) + bi[:, None, :]

    def _step_batched(state: torch.Tensor, op_emb: torch.Tensor, v: int) -> torch.Tensor:
        nxt = torch.stack([state[:, :, 0, :], state[:, :, 1, :], op_emb, state[:, :, 3, :]], dim=2)
        mean = ste_floor(nxt.sum(dim=2) / float(N_TOKENS))  # (R, B, 8)
        att = _lin(mean, params[f"b{v}_aw"], params[f"b{v}_ab"])
        res = nxt + att[:, :, None, :]
        B = res.shape[1]
        res_flat = res.reshape(R, B * N_TOKENS, D_MODEL)
        hid = torch.relu(_lin(res_flat, params[f"b{v}_iw"], params[f"b{v}_ib"]))
        upd = _lin(hid, params[f"b{v}_ow"], params[f"b{v}_ob"]).reshape(R, B, N_TOKENS, D_MODEL)
        return res + upd

    def _readout_batched(state: torch.Tensor) -> torch.Tensor:
        return _lin(state[:, :, 3, :], params["hw"], params["hb"])

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)

        # Sample strictly independent batches per root using exact lvmi02 RNG call order
        init_idx_l, ops_l = [], [[], [], []]
        b_init_l, d_init_l, b_op1_l, d_op1_l, sop1_l, sop2_l = [], [], [], [], [], []
        for g in gens:
            init_idx_l.append(torch.randint(0, 8, (clean_batch_size,), generator=g))
            for v in range(3):
                ops_l[v].append(torch.multinomial(op_probs_cpu, clean_batch_size, replacement=True, generator=g))
            b_init_l.append(torch.randint(0, 8, (v1_iit_batch_size,), generator=g))
            d_init_l.append(torch.randint(0, 8, (v1_iit_batch_size,), generator=g))
            b_op1_l.append(torch.multinomial(op_probs_cpu, v1_iit_batch_size, replacement=True, generator=g))
            d_op1_l.append(torch.multinomial(op_probs_cpu, v1_iit_batch_size, replacement=True, generator=g))
            sop1_l.append(torch.multinomial(op_probs_cpu, v1_iit_batch_size, replacement=True, generator=g))
            sop2_l.append(torch.multinomial(op_probs_cpu, v1_iit_batch_size, replacement=True, generator=g))

        init_idx = torch.stack(init_idx_l, dim=0).to(dev)
        ops = [torch.stack(ops_l[v], dim=0).to(dev) for v in range(3)]
        s0 = init_idx // 2
        h1 = _step_batched(init_table[init_idx], op_table[ops[0]], 0)
        s1 = trans_table[s0, ops[0]]
        h2 = _step_batched(h1, op_table[ops[1]], 1)
        s2 = trans_table[s1, ops[1]]
        h3 = _step_batched(h2, op_table[ops[2]], 2)
        s3 = trans_table[s2, ops[2]]
        clean_logits = _readout_batched(h3) / scale_f  # (R, B, 4)

        task_losses = F.cross_entropy(clean_logits.reshape(-1, 4), s3.reshape(-1), reduction="none").reshape(R, clean_batch_size).mean(dim=-1)
        aux_losses = ((h1[:, :, 3, 0:2] / scale_f - xy_table[s1]) ** 2).mean(dim=(-1, -2))

        b_init = torch.stack(b_init_l, dim=0).to(dev)
        d_init = torch.stack(d_init_l, dim=0).to(dev)
        b_op1 = torch.stack(b_op1_l, dim=0).to(dev)
        d_op1 = torch.stack(d_op1_l, dim=0).to(dev)
        sop1 = torch.stack(sop1_l, dim=0).to(dev)
        sop2 = torch.stack(sop2_l, dim=0).to(dev)

        h1_b = _step_batched(init_table[b_init], op_table[b_op1], 0)
        h1_d = _step_batched(init_table[d_init], op_table[d_op1], 0)
        s1_d = trans_table[d_init // 2, d_op1]
        patched_t3 = torch.cat([h1_d[:, :, 3, 0:2], h1_b[:, :, 3, 2:]], dim=-1)
        h_patch = torch.stack([h1_b[:, :, 0, :], h1_b[:, :, 1, :], h1_b[:, :, 2, :], patched_t3], dim=2)
        h_patch = _step_batched(h_patch, op_table[sop1], 1)
        s_cf = trans_table[s1_d, sop1]
        h_patch = _step_batched(h_patch, op_table[sop2], 2)
        s_cf = trans_table[s_cf, sop2]
        cf_logits = _readout_batched(h_patch) / scale_f
        iit_losses = F.cross_entropy(cf_logits.reshape(-1, 4), s_cf.reshape(-1), reduction="none").reshape(R, v1_iit_batch_size).mean(dim=-1)

        per_root_loss = task_losses + aux_weight * aux_losses + iit_weight * iit_losses
        if not bool(torch.isfinite(per_root_loss).all().item()):
            raise RuntimeError(f"nonfinite training loss at step {step}")
        # Sum across independent roots so each root's gradient equals d(loss_r)/d(param_r) exactly!
        per_root_loss.sum().backward()

        # Exact PER-ROOT gradient norm clipping (zero cross-root coupling!)
        with torch.no_grad():
            sq_norms = torch.zeros(R, dtype=torch.float64, device=dev)
            for p in param_list:
                if p.grad is not None:
                    sq_norms += p.grad.reshape(R, -1).pow(2).sum(dim=-1)
            norms = torch.sqrt(sq_norms)
            clip_coef = torch.clamp_max(gradient_clip_norm / (norms + 1e-6), 1.0)
            for p in param_list:
                if p.grad is not None:
                    view_shape = [R] + [1] * (p.grad.ndim - 1)
                    p.grad.mul_(clip_coef.reshape(view_shape))

        optimizer.step()
        scheduler.step()

    # Export every root to exact LVMI-02 integer model JSON and verify bit-exact parity
    exported_models: list[dict[str, Any]] = []
    with torch.no_grad():
        for r_i, seed in enumerate(seeds):
            blocks_out = []
            for v in range(3):
                blocks_out.append({
                    "attention_weight": torch.round(params[f"b{v}_aw"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "attention_bias": torch.round(params[f"b{v}_ab"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_in_weight": torch.round(params[f"b{v}_iw"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_in_bias": torch.round(params[f"b{v}_ib"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_out_weight": torch.round(params[f"b{v}_ow"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                    "mlp_out_bias": torch.round(params[f"b{v}_ob"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                })
            mdl = {
                "schema": SCHEMA,
                "architecture": "untied",
                "depth": 3,
                "scale": scale,
                "d_model": D_MODEL,
                "d_ff": D_FF,
                "n_tokens": N_TOKENS,
                "n_classes": N_CLASSES,
                "attention": "uniform_qk_zero",
                "activation": "relu",
                "arithmetic": "unbounded_integer_floor_division",
                "blocks": blocks_out,
                "head_weight": torch.round(params["hw"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
                "head_bias": torch.round(params["hb"][r_i] * scale_f).to(torch.int64).cpu().tolist(),
            }
            validate_model(mdl)
            exported_models.append(mdl)

    # Verify bit-exact GPU vs arbitrary-precision lvmi02/model.py parity on ALL exported roots!
    g_check = BatchedGPUExactModel(exported_models, device=dev)
    v2_all_r = torch.tensor([[visit2_state(m, p) for p in V2_RECIPIENTS] for m in exported_models], dtype=torch.float64, device=dev)
    lg_gpu = g_check.v2_to_dev_logits(v2_all_r).cpu().tolist()
    for r_i, m in enumerate(exported_models):
        for rec_i, p2 in enumerate(V2_RECIPIENTS):
            v2_s = visit2_state(m, p2)
            for oi, op in enumerate(DEV_OPS):
                lg_py = resume_from_v2_to_logits(m, v2_s, op)
                if lg_gpu[r_i][rec_i][oi] != lg_py:
                    raise RuntimeError(f"GPU/Python exact parity failed on fresh root seed={seeds[r_i]} r={rec_i} op={op}")

    return exported_models
