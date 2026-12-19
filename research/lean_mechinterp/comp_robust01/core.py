"""Core exact-integer engine, dose matching, complement challenges, and fake-target search for BPD-COMP-ROBUST-01.

All forward evaluations use vectorized NumPy int64 arithmetic that is unit-tested
for 100% bit-exact equality with lvmi02/model.py's arbitrary-precision Python integers.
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

LVMI02_DIR = Path(__file__).resolve().parents[1] / "lvmi02"
if str(LVMI02_DIR) not in sys.path:
    sys.path.insert(0, str(LVMI02_DIR))

from model import (  # noqa: E402
    embed_op,
    persistent_state_radius_sq,
    resume_from_v2_to_logits,
    visit1_state,
    visit2_state,
)
from task import (  # noqa: E402
    DEV_OPS,
    DEV_RESET_OPS,
    DEV_REVERSIBLE_OPS,
    D_MODEL,
    N_CLASSES,
    N_TOKENS,
    SCALE,
    V1_ALT_4,
    V1_CANONICAL_4,
    V2_RECIPIENTS,
    apply_op,
    v1_state_of,
    v2_donor_index_for_state,
    v2_state_of,
)
from transport import (  # noqa: E402
    PERSISTENT_DIM,
    _four_squares,
    add_persistent_delta,
    apply_upstream_bundle,
    flatten_persistent,
    l2_sq,
    matched_random_write_delta24,
    raw_shift_delta24,
    transport_int_delta24,
    visit1_narrow_delta,
)

# Frozen nested Visit-2 coordinate supports in Z^24 (Tokens 0, 1, 3 flattened)
SUPPORTS_V2: dict[str, tuple[int, ...]] = {
    "narrow_2d": (16, 17),
    "qtok_8d": tuple(range(16, 24)),
    "mid_16d": tuple(range(0, 8)) + tuple(range(16, 24)),
    "broad_24d": tuple(range(0, 24)),
    "empty": (),
}

REL_L2_TOLERANCE = 0.02
ABS_L2_LATTICE_FLOOR = 1.0
MAX_GREEDY_DOSE_STEPS = 64
COMP_ADV_BUDGET = 192
DISC_BUDGET = 192


def write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    path.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))


def _round_half_away(x: float) -> int:
    if x >= 0.0:
        return int(math.floor(x + 0.5))
    return -int(math.floor(-x + 0.5))


class FastIntModel:
    """Bit-exact vectorized int64 mirror of lvmi02/model.py for fast CPU evaluation."""

    def __init__(self, model: dict[str, Any]):
        self.model = model
        self.arch = model["architecture"]
        self.scale = int(model["scale"])
        self.blocks = []
        for blk in model["blocks"]:
            self.blocks.append({
                "awT": np.asarray(blk["attention_weight"], dtype=np.int64).T.copy(),
                "ab": np.asarray(blk["attention_bias"], dtype=np.int64).copy(),
                "iwT": np.asarray(blk["mlp_in_weight"], dtype=np.int64).T.copy(),
                "ib": np.asarray(blk["mlp_in_bias"], dtype=np.int64).copy(),
                "owT": np.asarray(blk["mlp_out_weight"], dtype=np.int64).T.copy(),
                "ob": np.asarray(blk["mlp_out_bias"], dtype=np.int64).copy(),
            })
        self.hwT = np.asarray(model["head_weight"], dtype=np.int64).T.copy()
        self.hb = np.asarray(model["head_bias"], dtype=np.int64).copy()
        self.op_embs = {
            op: np.asarray(embed_op(op, self.scale), dtype=np.int64)
            for op in set(DEV_OPS) | {p[3] for p in V2_RECIPIENTS}
        }
        self.rev_op_embs = np.stack([self.op_embs[op] for op in DEV_REVERSIBLE_OPS], axis=0)  # (4, 8)
        self.rst_op_embs = np.stack([self.op_embs[op] for op in DEV_RESET_OPS], axis=0)  # (2, 8)
        self.dev_op_embs = np.stack([self.op_embs[op] for op in DEV_OPS], axis=0)  # (6, 8)

    def _blk(self, visit_idx: int) -> dict[str, np.ndarray]:
        return self.blocks[0] if self.arch == "tied" else self.blocks[visit_idx]

    def step_visit_full(self, states: np.ndarray, op_embs: np.ndarray, visit_idx: int) -> np.ndarray:
        """Exact full-token visit forward. states: (..., 4, 8), op_embs: (..., 8)."""
        blk = self._blk(visit_idx)
        x = states.copy()
        x[..., 2, :] = op_embs
        mean = np.floor_divide(np.sum(x, axis=-2), N_TOKENS)
        att = np.floor_divide(mean @ blk["awT"], self.scale) + blk["ab"]
        res = x + att[..., None, :]
        hid = np.maximum(0, np.floor_divide(res @ blk["iwT"], self.scale) + blk["ib"])
        upd = np.floor_divide(hid @ blk["owT"], self.scale) + blk["ob"]
        return res + upd

    def v2_to_logits_multi_op(self, states_v2: np.ndarray, op_embs: np.ndarray) -> np.ndarray:
        """Exact Visit-3 readout logits using Token-3-only MLP (bit-exact with full Visit-3 forward).

        states_v2: (N, 4, 8) int64
        op_embs:   (M, 8) int64
        returns:   (N, M, 4) int64 logits
        """
        blk = self._blk(2)
        # sum of persistent tokens 0, 1, 3 is independent of op_emb
        s013 = states_v2[:, 0, :] + states_v2[:, 1, :] + states_v2[:, 3, :]  # (N, 8)
        mean = np.floor_divide(s013[:, None, :] + op_embs[None, :, :], N_TOKENS)  # (N, M, 8)
        att = np.floor_divide(mean @ blk["awT"], self.scale) + blk["ab"]  # (N, M, 8)
        res3 = states_v2[:, None, 3, :] + att  # (N, M, 8)
        hid3 = np.maximum(0, np.floor_divide(res3 @ blk["iwT"], self.scale) + blk["ib"])
        upd3 = np.floor_divide(hid3 @ blk["owT"], self.scale) + blk["ob"]
        q3 = res3 + upd3
        return np.floor_divide(q3 @ self.hwT, self.scale) + self.hb  # (N, M, 4)

    def v2_to_rev_logits(self, states_v2: np.ndarray) -> np.ndarray:
        return self.v2_to_logits_multi_op(states_v2, self.rev_op_embs)

    def v2_to_rst_logits(self, states_v2: np.ndarray) -> np.ndarray:
        return self.v2_to_logits_multi_op(states_v2, self.rst_op_embs)

    def v2_to_dev_logits(self, states_v2: np.ndarray) -> np.ndarray:
        return self.v2_to_logits_multi_op(states_v2, self.dev_op_embs)


def persistent_to_state_batch(base_states: np.ndarray, delta24: np.ndarray) -> np.ndarray:
    """Add delta24 (N, 24) to Tokens (0, 1, 3) of base_states (N, 4, 8)."""
    out = base_states.copy()
    out[..., 0, :] += delta24[..., 0:8]
    out[..., 1, :] += delta24[..., 8:16]
    out[..., 3, :] += delta24[..., 16:24]
    return out


def state_to_persistent_batch(states: np.ndarray) -> np.ndarray:
    """Extract flattened persistent 24D vectors (..., 24) from (..., 4, 8)."""
    return np.concatenate([states[..., 0, :], states[..., 1, :], states[..., 3, :]], axis=-1)


def strict_margins_batch(logits: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Compute strict integer logit margin for targets.

    logits:  (N, M, 4) int64
    targets: (N, M) int64
    returns: (N, M) int64
    """
    n, m, _ = logits.shape
    rows = np.arange(n)[:, None]
    cols = np.arange(m)[None, :]
    t_val = logits[rows, cols, targets]
    masked = logits.copy()
    masked[rows, cols, targets] = np.iinfo(np.int64).min
    best_other = np.max(masked, axis=-1)
    return t_val - best_other


def match_integer_dose(
    delta24: list[int],
    support: tuple[int, ...],
    target_l2_sq: int,
    *,
    max_steps: int = MAX_GREEDY_DOSE_STEPS,
) -> tuple[list[int], dict[str, Any]]:
    """Project integer direction on `support` onto sphere of squared norm `target_l2_sq`.

    Enforces frozen tolerance |actual_l2 - target_l2| <= max(1.0, 0.02 * target_l2)
    without ever relaxing after scoring. Infeasible zero directions are preserved as
    zero vectors with feasible=False so callers count them as failures in ITT.
    """
    if target_l2_sq < 0:
        raise ValueError("target_l2_sq must be non-negative")
    if target_l2_sq == 0:
        return [0] * PERSISTENT_DIM, {
            "feasible": True,
            "target_l2_sq": 0,
            "actual_l2_sq": 0,
            "abs_l2_err": 0.0,
            "rel_l2_err": 0.0,
            "exact_l2_sq_match": True,
            "within_tolerance": True,
        }
    src = [delta24[i] for i in support]
    src_sq = sum(v * v for v in src)
    target_l2 = math.sqrt(target_l2_sq)
    if src_sq == 0 or not support:
        return [0] * PERSISTENT_DIM, {
            "feasible": False,
            "target_l2_sq": target_l2_sq,
            "actual_l2_sq": 0,
            "abs_l2_err": target_l2,
            "rel_l2_err": 1.0,
            "exact_l2_sq_match": False,
            "within_tolerance": False,
        }

    scale = math.sqrt(target_l2_sq / src_sq)
    cont = [v * scale for v in src]
    z = [_round_half_away(c) for c in cont]
    cur_sq = sum(v * v for v in z)

    for _ in range(max_steps):
        cur_err = abs(cur_sq - target_l2_sq)
        if cur_err == 0:
            break
        best_move = None
        best_key = None
        for idx in range(len(z)):
            old_v = z[idx]
            for step in (-1, 1):
                new_v = old_v + step
                new_sq = cur_sq - old_v * old_v + new_v * new_v
                new_err = abs(new_sq - target_l2_sq)
                if new_err < cur_err:
                    # Prefer smallest squared-norm error, then highest dot product with continuous direction
                    dot_delta = step * cont[idx]
                    key = (-new_err, dot_delta, -idx)
                    if best_key is None or key > best_key:
                        best_key = key
                        best_move = (idx, new_v, new_sq)
        if best_move is None:
            break
        idx, new_v, cur_sq = best_move
        z[idx] = new_v

    out = [0] * PERSISTENT_DIM
    for s_idx, val in zip(support, z):
        out[s_idx] = val
    actual_sq = sum(v * v for v in z)
    actual_l2 = math.sqrt(actual_sq)
    abs_err = abs(actual_l2 - target_l2)
    rel_err = abs_err / max(1.0, target_l2)
    tol = max(ABS_L2_LATTICE_FLOOR, REL_L2_TOLERANCE * target_l2)
    return out, {
        "feasible": True,
        "target_l2_sq": target_l2_sq,
        "actual_l2_sq": actual_sq,
        "abs_l2_err": abs_err,
        "rel_l2_err": rel_err,
        "exact_l2_sq_match": actual_sq == target_l2_sq,
        "within_tolerance": abs_err <= tol + 1e-12,
    }


def matched_random_on_support(
    active_len: int,
    target_l2_sq: int,
    rng: random.Random,
) -> list[int]:
    """Sample an integer vector of length active_len (>=4) with EXACT L2^2 == target_l2_sq."""
    if target_l2_sq == 0:
        return [0] * active_len
    if active_len < 4:
        raise ValueError(f"Exact Lagrange 4-squares requires active_len >= 4, got {active_len}")
    indices = list(range(active_len))
    rng.shuffle(indices)
    main_idx = indices[:-4]
    tail_idx = indices[-4:]
    vec = [0] * active_len
    used = 0
    if main_idx:
        raw = [rng.gauss(0.0, 1.0) for _ in main_idx]
        norm = math.sqrt(sum(v * v for v in raw)) or 1.0
        frac = 0.85 * (len(main_idx) / active_len)
        scale_mag = math.sqrt(target_l2_sq * frac) / norm
        for idx, g in zip(main_idx, raw):
            val = int(math.trunc(g * scale_mag))
            if used + val * val <= target_l2_sq:
                vec[idx] = val
                used += val * val
    rem = target_l2_sq - used
    sq4 = list(_four_squares(rem))
    rng.shuffle(sq4)
    for idx, mag in zip(tail_idx, sq4):
        vec[idx] = (-mag if rng.random() < 0.5 else mag)
    assert sum(v * v for v in vec) == target_l2_sq
    return vec


def project_vec_into_int_ball(vec: np.ndarray, max_l2_sq: int) -> np.ndarray:
    """Truncate integer vector toward zero so ||out||_2^2 <= max_l2_sq strictly."""
    if max_l2_sq <= 0:
        return np.zeros_like(vec, dtype=np.int64)
    sq = int(np.sum(vec.astype(np.int64) ** 2))
    if sq <= max_l2_sq:
        return vec.astype(np.int64, copy=True)
    scale = math.sqrt(max_l2_sq / float(sq))
    out = np.trunc(vec.astype(np.float64) * scale).astype(np.int64)
    # Truncation toward zero can never increase |v_i|, so ||out||^2 <= max_l2_sq is guaranteed;
    # defensive loop handles any float64 edge rounding.
    while int(np.sum(out * out)) > max_l2_sq:
        idx = int(np.argmax(np.abs(out)))
        out[idx] = out[idx] - 1 if out[idx] > 0 else out[idx] + 1
    return out


def active_complement_coords(
    edit_support_v2: tuple[int, ...],
    scope: str,
) -> tuple[list[int], list[int]]:
    """Return (v1_coords, v2_coords) strictly disjoint from edit_support_v2."""
    edit_set = set(edit_support_v2)
    v1_coords = list(range(PERSISTENT_DIM)) if scope in ("joint_v1_v2", "v1_only") else []
    v2_coords = [i for i in range(PERSISTENT_DIM) if i not in edit_set] if scope in ("joint_v1_v2", "v2_only") else []
    return v1_coords, v2_coords


def active_anatomical_blocks(
    edit_support_v2: tuple[int, ...],
    scope: str,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Return (v1_blocks, v2_blocks) of unedited anatomical blocks."""
    edit_set = set(edit_support_v2)
    v1_blocks: list[tuple[int, ...]] = []
    if scope in ("joint_v1_v2", "v1_only"):
        v1_blocks = [tuple(range(0, 8)), tuple(range(8, 16)), tuple(range(16, 24))]
    v2_blocks: list[tuple[int, ...]] = []
    if scope in ("joint_v1_v2", "v2_only"):
        for blk in (tuple(range(0, 8)), tuple(range(8, 16))):
            if not (set(blk) & edit_set):
                v2_blocks.append(blk)
        t3_rem = tuple(i for i in range(16, 24) if i not in edit_set)
        if t3_rem:
            v2_blocks.append(t3_rem)
    return v1_blocks, v2_blocks


def build_target_tuples(target_kind: str, states: list[int]) -> np.ndarray:
    """Return (N, 4) int64 targets for DEV_REVERSIBLE_OPS = (ID, INC, DEC, ADD2)."""
    rows = []
    for s in states:
        if target_kind == "real_target":
            rows.append([apply_op(s, op) for op in DEV_REVERSIBLE_OPS])
        elif target_kind == "fake_constant":
            rows.append([s, s, s, s])
        elif target_kind == "fake_reflection":
            rows.append([s, (s + 3) % 4, (s + 1) % 4, (s + 2) % 4])
        else:
            raise ValueError(f"unknown target_kind: {target_kind}")
    return np.asarray(rows, dtype=np.int64)


def evaluate_exhaustive_joint_complement(
    fmdl: FastIntModel,
    v1_base_per_pair: np.ndarray,      # (N, 4, 8)
    v1_alt_per_pair: np.ndarray,       # (N, 4, 8) opposite-state V1 trajectory
    v2_base_per_pair: np.ndarray,      # (N, 4, 8)
    v2_alt_per_pair: np.ndarray,       # (N, 4, 8) opposite-state V2 trajectory
    op2_embs_per_pair: np.ndarray,     # (N, 8)
    edit_delta24: np.ndarray,          # (N, 24) fixed edit held constant
    edit_support_v2: tuple[int, ...],
    rev_targets: np.ndarray,           # (N, 4)
    rst_targets: np.ndarray,           # (N, 2)
    b_comp_sq_per_pair: np.ndarray,    # (N,) int64
    scope: str,
) -> dict[str, Any]:
    """100% EXHAUSTIVE enumeration over all 3^G joint (v1, v2) anatomical block perturbations.

    Exact worst-case over the finite registered fixture (NOT a lower bound).
    Enforces strict orthogonality c2|_{S_edit} == 0 and ||c1||^2 + ||c2||^2 <= B_comp^2.
    """
    n_pairs = len(v1_base_per_pair)
    v1_blocks, v2_blocks = active_anatomical_blocks(edit_support_v2, scope)
    g1 = len(v1_blocks)
    g2 = len(v2_blocks)
    n_configs = (3 ** g1) * (3 ** g2)

    v1_flat = state_to_persistent_batch(v1_base_per_pair)      # (N, 24)
    v1_alt_flat = state_to_persistent_batch(v1_alt_per_pair)   # (N, 24)
    v2_flat = state_to_persistent_batch(v2_base_per_pair)      # (N, 24)
    v2_alt_flat = state_to_persistent_batch(v2_alt_per_pair)   # (N, 24)

    # Precompute all Visit-1 configs (at full B^2 and half B^2//2)
    v1_actions = list(itertools.product((0, -1, 1), repeat=g1)) if g1 > 0 else [()]
    v2_actions = list(itertools.product((0, -1, 1), repeat=g2)) if g2 > 0 else [()]

    # Build raw block directions per pair
    def _build_raw_vecs(base_f: np.ndarray, alt_f: np.ndarray, blocks: list[tuple[int, ...]], acts: list[tuple[int, ...]]) -> np.ndarray:
        # returns (N, K, 24)
        k = len(acts)
        out = np.zeros((n_pairs, k, PERSISTENT_DIM), dtype=np.int64)
        for ci, act in enumerate(acts):
            for bi, a in enumerate(act):
                if a == 0:
                    continue
                idx = list(blocks[bi])
                if a == -1:
                    out[:, ci, idx] = -base_f[:, idx]
                else:
                    out[:, ci, idx] = alt_f[:, idx] - base_f[:, idx]
        return out

    u1_raw = _build_raw_vecs(v1_flat, v1_alt_flat, v1_blocks, v1_actions)  # (N, K1, 24)
    u2_raw = _build_raw_vecs(v2_flat, v2_alt_flat, v2_blocks, v2_actions)  # (N, K2, 24)

    # Project vectors cleanly in batch into budget ball (N, K, 24)
    def _project_batch(u: np.ndarray, budgets_sq: np.ndarray) -> np.ndarray:
        # u: (N, K, 24), budgets_sq: (N,)
        sq = np.sum(u * u, axis=-1)  # (N, K)
        b_col = budgets_sq[:, None]  # (N, 1)
        need = (sq > b_col) & (sq > 0)
        out = u.copy()
        if np.any(need):
            scale = np.ones_like(sq, dtype=np.float64)
            scale[need] = np.sqrt(np.maximum(0.0, b_col.repeat(u.shape[1], axis=1)[need]) / sq[need].astype(np.float64))
            scaled = np.trunc(u.astype(np.float64) * scale[:, :, None]).astype(np.int64)
            out[need] = scaled[need]
            # Verify no float edge overshoot
            rem_sq = np.sum(out * out, axis=-1)
            over = rem_sq > b_col
            if np.any(over):
                for ni, ki in zip(*np.where(over)):
                    out[ni, ki] = project_vec_into_int_ball(out[ni, ki], int(budgets_sq[ni]))
        zero_b = budgets_sq <= 0
        if np.any(zero_b):
            out[zero_b] = 0
        return out

    b_full = b_comp_sq_per_pair
    b_half1 = b_comp_sq_per_pair // 2
    b_half2 = b_comp_sq_per_pair - b_half1

    c1_full = _project_batch(u1_raw, b_full)    # (N, K1, 24)
    c1_half = _project_batch(u1_raw, b_half1)   # (N, K1, 24)
    c2_full = _project_batch(u2_raw, b_full)    # (N, K2, 24)
    c2_half = _project_batch(u2_raw, b_half2)   # (N, K2, 24)

    # Run Block 2 ONCE on c1_full and c1_half -> h2_after_v1: (N, K1, 4, 8)
    k1 = len(v1_actions)
    k2 = len(v2_actions)
    v1_rep = np.broadcast_to(v1_base_per_pair[:, None, :, :], (n_pairs, k1, N_TOKENS, D_MODEL))
    op2_rep = np.broadcast_to(op2_embs_per_pair[:, None, :], (n_pairs, k1, D_MODEL))

    h2_full_v1 = fmdl.step_visit_full(persistent_to_state_batch(v1_rep, c1_full), op2_rep, 1)  # (N, K1, 4, 8)
    h2_half_v1 = fmdl.step_visit_full(persistent_to_state_batch(v1_rep, c1_half), op2_rep, 1)  # (N, K1, 4, 8)
    # Add fixed edit_delta24 ONCE to every h2_after_v1
    edit_rep = np.broadcast_to(edit_delta24[:, None, :], (n_pairs, k1, PERSISTENT_DIM))
    h2_full_v1_ed = persistent_to_state_batch(h2_full_v1, edit_rep)
    h2_half_v1_ed = persistent_to_state_batch(h2_half_v1, edit_rep)

    # Now assemble ALL K1 * K2 joint configs cleanly!
    # Index 0 in v1_actions is all-zeros; index 0 in v2_actions is all-zeros.
    worst_rev_ok = np.ones(n_pairs, dtype=bool)
    worst_n_ok = np.full(n_pairs, 5, dtype=np.int64)
    worst_min_margin = np.full(n_pairs, np.iinfo(np.int64).max, dtype=np.int64)
    worst_rst_ok = np.ones(n_pairs, dtype=bool)
    worst_c1 = np.zeros((n_pairs, PERSISTENT_DIM), dtype=np.int64)
    worst_c2 = np.zeros((n_pairs, PERSISTENT_DIM), dtype=np.int64)

    # Evaluate in slices over k1 (at most 27 slices, each slice has N*k2 <= 48*27 = 1296 rows!)
    for i1 in range(k1):
        # For each i2 in 0..k2-1:
        # if i1 == 0: base is h2_full_v1_ed[:, 0] (which has c1=0), c2 is c2_full[:, i2]
        # if i1 > 0 and i2 == 0: base is h2_full_v1_ed[:, i1], c2 is 0
        # if i1 > 0 and i2 > 0: base is h2_half_v1_ed[:, i1], c2 is c2_half[:, i2]
        h2_slice = np.empty((n_pairs, k2, N_TOKENS, D_MODEL), dtype=np.int64)
        c1_slice = np.empty((n_pairs, k2, PERSISTENT_DIM), dtype=np.int64)
        c2_slice = np.empty((n_pairs, k2, PERSISTENT_DIM), dtype=np.int64)
        if i1 == 0:
            h2_slice[:, :, :, :] = h2_full_v1_ed[:, 0:1, :, :]
            c1_slice[:, :, :] = 0
            c2_slice[:, :, :] = c2_full
        else:
            h2_slice[:, 0, :, :] = h2_full_v1_ed[:, i1, :, :]
            c1_slice[:, 0, :] = c1_full[:, i1, :]
            c2_slice[:, 0, :] = 0
            if k2 > 1:
                h2_slice[:, 1:, :, :] = h2_half_v1_ed[:, i1:i1 + 1, :, :]
                c1_slice[:, 1:, :] = c1_half[:, i1:i1 + 1, :]
                c2_slice[:, 1:, :] = c2_half[:, 1:, :]

        h2_cand = persistent_to_state_batch(h2_slice, c2_slice)  # (N, K2, 4, 8)
        flat_h2 = h2_cand.reshape(n_pairs * k2, N_TOKENS, D_MODEL)
        rev_lg = fmdl.v2_to_rev_logits(flat_h2).reshape(n_pairs, k2, 4, N_CLASSES)
        rev_preds = np.argmax(rev_lg, axis=-1)  # (N, K2, 4)
        correct_mask = rev_preds == rev_targets[:, None, :]  # (N, K2, 4)
        n_ok = np.sum(correct_mask, axis=-1)  # (N, K2)
        rev_all = n_ok == 4  # (N, K2)

        # Compute min reversible margin across the 4 rev ops
        t_rep = np.broadcast_to(rev_targets[:, None, :], (n_pairs, k2, 4)).reshape(n_pairs * k2, 4)
        margins = strict_margins_batch(rev_lg.reshape(n_pairs * k2, 4, N_CLASSES), t_rep).reshape(n_pairs, k2, 4)
        min_m = np.min(margins, axis=-1)  # (N, K2)

        # Pick worst i2 per pair inside this slice (min n_ok, then min min_m)
        # Deterministic composite key: n_ok * 10^12 + min_m
        score = n_ok.astype(np.int64) * 10**11 + min_m.astype(np.int64)
        best_i2 = np.argmin(score, axis=-1)  # (N,)
        rows = np.arange(n_pairs)
        s_n_ok = n_ok[rows, best_i2]
        s_min_m = min_m[rows, best_i2]
        s_rev_all = rev_all[rows, best_i2]

        better = (s_n_ok < worst_n_ok) | ((s_n_ok == worst_n_ok) & (s_min_m < worst_min_margin))
        if np.any(better):
            b_idx = np.where(better)[0]
            worst_n_ok[b_idx] = s_n_ok[b_idx]
            worst_min_margin[b_idx] = s_min_m[b_idx]
            worst_rev_ok[b_idx] = s_rev_all[b_idx]
            worst_c1[b_idx] = c1_slice[b_idx, best_i2[b_idx]]
            worst_c2[b_idx] = c2_slice[b_idx, best_i2[b_idx]]
            # Also evaluate reset ops at the newly chosen worst state
            rst_lg = fmdl.v2_to_rst_logits(h2_cand[b_idx, best_i2[b_idx]])  # (B, 2, 4)
            rst_preds = np.argmax(rst_lg, axis=-1)
            worst_rst_ok[b_idx] = np.all(rst_preds == rst_targets[b_idx], axis=-1)

    # Verify orthogonality & exact complement budget on every chosen worst state!
    if edit_support_v2:
        assert int(np.max(np.abs(worst_c2[:, list(edit_support_v2)]))) == 0, "complement touched edit support!"
    tot_comp_sq = np.sum(worst_c1 * worst_c1, axis=-1) + np.sum(worst_c2 * worst_c2, axis=-1)
    assert bool(np.all(tot_comp_sq <= b_comp_sq_per_pair)), "complement exceeded budget!"

    return {
        "n_configs_enumerated": n_configs,
        "exact_worst_case_over_fixture": True,
        "rev_sim_mask": worst_rev_ok,
        "rst_sim_mask": worst_rst_ok,
        "worst_min_margin": worst_min_margin,
        "c1_l2": np.sqrt(np.sum(worst_c1 * worst_c1, axis=-1)),
        "c2_l2": np.sqrt(np.sum(worst_c2 * worst_c2, axis=-1)),
        "total_comp_l2": np.sqrt(tot_comp_sq.astype(np.float64)),
    }


def evaluate_adversarial_coord_complement(
    fmdl: FastIntModel,
    v1_base_per_pair: np.ndarray,      # (N, 4, 8)
    v2_base_per_pair: np.ndarray,      # (N, 4, 8)
    op2_embs_per_pair: np.ndarray,     # (N, 8)
    edit_delta24: np.ndarray,          # (N, 24)
    edit_support_v2: tuple[int, ...],
    rev_targets: np.ndarray,           # (N, 4)
    rst_targets: np.ndarray,           # (N, 2)
    b_comp_sq_per_pair: np.ndarray,    # (N,) int64
    scope: str,
    *,
    budget_evals: int = COMP_ADV_BUDGET,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Bounded coordinate-level joint adversarial complement search (LOWER BOUND on worst-case damage).

    Strictly obeys evals <= budget_evals per pair, c2|_{S_edit} == 0, and ||c1||^2 + ||c2||^2 <= B_comp^2.
    """
    n_pairs = len(v1_base_per_pair)
    v1_coords, v2_coords = active_complement_coords(edit_support_v2, scope)
    d1 = len(v1_coords)
    d2 = len(v2_coords)
    d_act = d1 + d2

    if d_act == 0 or int(np.max(b_comp_sq_per_pair)) == 0:
        h2_ed = persistent_to_state_batch(v2_base_per_pair, edit_delta24)
        rev_preds = np.argmax(fmdl.v2_to_rev_logits(h2_ed), axis=-1)
        rst_preds = np.argmax(fmdl.v2_to_rst_logits(h2_ed), axis=-1)
        return {
            "evals_used_per_pair": 1,
            "budget_evals_per_pair": budget_evals,
            "exact_worst_case_over_fixture": False,
            "interpretation": "lower_bound_on_worst_case_damage",
            "rev_sim_mask": np.all(rev_preds == rev_targets, axis=-1),
            "rst_sim_mask": np.all(rst_preds == rst_targets, axis=-1),
            "c1_l2": np.zeros(n_pairs, dtype=np.float64),
            "c2_l2": np.zeros(n_pairs, dtype=np.float64),
            "total_comp_l2": np.zeros(n_pairs, dtype=np.float64),
        }

    v1_flat = state_to_persistent_batch(v1_base_per_pair)
    v2_flat = state_to_persistent_batch(v2_base_per_pair)
    base_h2_ed = persistent_to_state_batch(v2_base_per_pair, edit_delta24)

    def _unpack_and_eval(z_act: np.ndarray, cached_h2_v1_ed: np.ndarray | None = None):
        # z_act: (N, d_act) int64
        c1 = np.zeros((n_pairs, PERSISTENT_DIM), dtype=np.int64)
        c2 = np.zeros((n_pairs, PERSISTENT_DIM), dtype=np.int64)
        if d1 > 0:
            c1[:, v1_coords] = z_act[:, :d1]
        if d2 > 0:
            c2[:, v2_coords] = z_act[:, d1:]
        if cached_h2_v1_ed is not None:
            h2_ed = cached_h2_v1_ed
        elif d1 == 0:
            h2_ed = base_h2_ed
        else:
            h1_p = persistent_to_state_batch(v1_base_per_pair, c1)
            h2_p = fmdl.step_visit_full(h1_p, op2_embs_per_pair, 1)
            h2_ed = persistent_to_state_batch(h2_p, edit_delta24)
        h2_tot = persistent_to_state_batch(h2_ed, c2) if d2 > 0 else h2_ed
        rev_lg = fmdl.v2_to_rev_logits(h2_tot)  # (N, 4, 4)
        rev_preds = np.argmax(rev_lg, axis=-1)
        n_ok = np.sum(rev_preds == rev_targets, axis=-1)
        margins = strict_margins_batch(rev_lg, rev_targets)
        min_m = np.min(margins, axis=-1)
        sum_m = np.sum(margins, axis=-1)
        return n_ok, min_m, sum_m, h2_ed, h2_tot

    def _project_act_batch(z: np.ndarray) -> np.ndarray:
        sq = np.sum(z * z, axis=-1)
        need = (sq > b_comp_sq_per_pair) & (sq > 0)
        out = z.copy()
        if np.any(need):
            scale = np.sqrt(np.maximum(0.0, b_comp_sq_per_pair[need].astype(np.float64)) / sq[need].astype(np.float64))
            out[need] = np.trunc(z[need].astype(np.float64) * scale[:, None]).astype(np.int64)
            rem_sq = np.sum(out * out, axis=-1)
            for ni in np.where(rem_sq > b_comp_sq_per_pair)[0]:
                out[ni] = project_vec_into_int_ball(out[ni], int(b_comp_sq_per_pair[ni]))
        zero_b = b_comp_sq_per_pair <= 0
        if np.any(zero_b):
            out[zero_b] = 0
        return out

    # Stage 1: 16 deterministic initializations (0, zero-ablation direction, + 14 random sphere directions)
    rng = np.random.default_rng(seed)
    best_z = np.zeros((n_pairs, d_act), dtype=np.int64)
    best_n_ok, best_min_m, best_sum_m, best_h2_v1_ed, best_h2_tot = _unpack_and_eval(best_z)
    evals = 1

    # Probe 1: full zero-ablation direction on active coords
    z_ablate = np.zeros((n_pairs, d_act), dtype=np.int64)
    if d1 > 0:
        z_ablate[:, :d1] = -v1_flat[:, v1_coords]
    if d2 > 0:
        z_ablate[:, d1:] = -v2_flat[:, v2_coords]
    z_ablate = _project_act_batch(z_ablate)

    init_cands = [z_ablate]
    radii = np.sqrt(b_comp_sq_per_pair.astype(np.float64))
    for _ in range(14):
        g = rng.standard_normal((n_pairs, d_act))
        norms = np.linalg.norm(g, axis=-1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        cand = np.trunc((g / norms) * radii[:, None]).astype(np.int64)
        init_cands.append(_project_act_batch(cand))

    for cand in init_cands:
        if evals >= budget_evals:
            break
        n_ok, min_m, sum_m, h2_ed, h2_tot = _unpack_and_eval(cand)
        evals += 1
        better = (
            (n_ok < best_n_ok)
            | ((n_ok == best_n_ok) & (min_m < best_min_m))
            | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m < best_sum_m))
        )
        if np.any(better):
            best_z[better] = cand[better]
            best_n_ok[better] = n_ok[better]
            best_min_m[better] = min_m[better]
            best_sum_m[better] = sum_m[better]
            best_h2_v1_ed[better] = h2_ed[better]
            best_h2_tot[better] = h2_tot[better]

    # Stage 2: deterministic coordinate-descent passes within exact remaining budget
    b_int = np.maximum(1, np.rint(radii).astype(np.int64))
    step_divs = (2, 4, 8, 16, 1000)  # last div gives step = 1
    coord_cursor = 0
    for div in step_divs:
        if evals >= budget_evals:
            break
        steps = np.maximum(1, b_int // div)
        for _ in range(d_act):
            if evals >= budget_evals:
                break
            ci = coord_cursor % d_act
            coord_cursor += 1
            is_v2_coord = ci >= d1
            for sgn in (1, -1):
                if evals >= budget_evals:
                    break
                cand = best_z.copy()
                cand[:, ci] += sgn * steps
                cand = _project_act_batch(cand)
                # Only reuse cached h2_v1_ed when coordinate is in v2 AND projection didn't alter v1 coords!
                can_cache = is_v2_coord and (d1 == 0 or bool(np.array_equal(cand[:, :d1], best_z[:, :d1])))
                n_ok, min_m, sum_m, h2_ed, h2_tot = _unpack_and_eval(
                    cand, cached_h2_v1_ed=best_h2_v1_ed if can_cache else None
                )
                evals += 1
                better = (
                    (n_ok < best_n_ok)
                    | ((n_ok == best_n_ok) & (min_m < best_min_m))
                    | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m < best_sum_m))
                )
                if np.any(better):
                    best_z[better] = cand[better]
                    best_n_ok[better] = n_ok[better]
                    best_min_m[better] = min_m[better]
                    best_sum_m[better] = sum_m[better]
                    best_h2_v1_ed[better] = h2_ed[better]
                    best_h2_tot[better] = h2_tot[better]

    # Verify strict budget & orthogonality
    c1_fin = np.zeros((n_pairs, PERSISTENT_DIM), dtype=np.int64)
    c2_fin = np.zeros((n_pairs, PERSISTENT_DIM), dtype=np.int64)
    if d1 > 0:
        c1_fin[:, v1_coords] = best_z[:, :d1]
    if d2 > 0:
        c2_fin[:, v2_coords] = best_z[:, d1:]
    if edit_support_v2:
        assert int(np.max(np.abs(c2_fin[:, list(edit_support_v2)]))) == 0
    tot_sq = np.sum(c1_fin * c1_fin, axis=-1) + np.sum(c2_fin * c2_fin, axis=-1)
    assert bool(np.all(tot_sq <= b_comp_sq_per_pair))
    assert evals <= budget_evals

    rst_preds = np.argmax(fmdl.v2_to_rst_logits(best_h2_tot), axis=-1)
    return {
        "evals_used_per_pair": evals,
        "budget_evals_per_pair": budget_evals,
        "exact_worst_case_over_fixture": False,
        "interpretation": "lower_bound_on_worst_case_damage",
        "rev_sim_mask": best_n_ok == 4,
        "rst_sim_mask": np.all(rst_preds == rst_targets, axis=-1),
        "c1_l2": np.sqrt(np.sum(c1_fin * c1_fin, axis=-1)),
        "c2_l2": np.sqrt(np.sum(c2_fin * c2_fin, axis=-1)),
        "total_comp_l2": np.sqrt(tot_sq.astype(np.float64)),
    }


def discover_write_budgeted(
    fmdl: FastIntModel,
    v2_base_per_pair: np.ndarray,      # (N, 4, 8)
    support_v2: tuple[int, ...],
    rev_targets: np.ndarray,           # (N, 4) real OR fake target
    rst_targets: np.ndarray,           # (N, 2)
    budget_l2_sq_per_pair: np.ndarray, # (N,) int64 displacement budget
    *,
    budget_evals: int = DISC_BUDGET,
    seed: int = 20261222,
) -> dict[str, Any]:
    """Identical target-agnostic candidate-discovery procedure for real and fake targets.

    Searches delta in Z^{support_v2} with ||delta||_2^2 <= budget_l2_sq_per_pair using
    exactly <= budget_evals candidate evaluations per pair (target-agnostic initializations +
    coordinate-ascent sweeps maximizing (n_correct_rev_ops, min_rev_margin, sum_rev_margins)).
    """
    n_pairs = len(v2_base_per_pair)
    d = len(support_v2)
    sup_idx = list(support_v2)

    def _project_batch(z: np.ndarray) -> np.ndarray:
        sq = np.sum(z * z, axis=-1)
        need = (sq > budget_l2_sq_per_pair) & (sq > 0)
        out = z.copy()
        if np.any(need):
            scale = np.sqrt(np.maximum(0.0, budget_l2_sq_per_pair[need].astype(np.float64)) / sq[need].astype(np.float64))
            out[need] = np.trunc(z[need].astype(np.float64) * scale[:, None]).astype(np.int64)
            rem_sq = np.sum(out * out, axis=-1)
            for ni in np.where(rem_sq > budget_l2_sq_per_pair)[0]:
                out[ni] = project_vec_into_int_ball(out[ni], int(budget_l2_sq_per_pair[ni]))
        zero_b = budget_l2_sq_per_pair <= 0
        if np.any(zero_b):
            out[zero_b] = 0
        return out

    def _eval_z(z: np.ndarray):
        d24 = np.zeros((n_pairs, PERSISTENT_DIM), dtype=np.int64)
        d24[:, sup_idx] = z
        h2 = persistent_to_state_batch(v2_base_per_pair, d24)
        rev_lg = fmdl.v2_to_rev_logits(h2)
        rev_preds = np.argmax(rev_lg, axis=-1)
        n_ok = np.sum(rev_preds == rev_targets, axis=-1)
        margins = strict_margins_batch(rev_lg, rev_targets)
        min_m = np.min(margins, axis=-1)
        sum_m = np.sum(margins, axis=-1)
        return n_ok, min_m, sum_m, d24, h2

    rng = np.random.default_rng(seed)
    radii = np.sqrt(budget_l2_sq_per_pair.astype(np.float64))

    best_z = np.zeros((n_pairs, d), dtype=np.int64)
    best_n_ok, best_min_m, best_sum_m, best_d24, best_h2 = _eval_z(best_z)
    evals = 1

    # 16 shared target-agnostic random directions on support_v2 (identical for real and fake!)
    for k in range(16):
        if evals >= budget_evals:
            break
        if d == 2:
            # Evenly spaced angles on the circle for 2D (deterministic, target-agnostic)
            ang = 2.0 * math.pi * k / 16.0
            cand = np.stack([
                np.trunc(radii * math.cos(ang)),
                np.trunc(radii * math.sin(ang)),
            ], axis=-1).astype(np.int64)
        else:
            g = rng.standard_normal((n_pairs, d))
            norms = np.linalg.norm(g, axis=-1, keepdims=True)
            norms = np.where(norms > 0, norms, 1.0)
            cand = np.trunc((g / norms) * radii[:, None]).astype(np.int64)
        cand = _project_batch(cand)
        n_ok, min_m, sum_m, d24, h2 = _eval_z(cand)
        evals += 1
        better = (
            (n_ok > best_n_ok)
            | ((n_ok == best_n_ok) & (min_m > best_min_m))
            | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m > best_sum_m))
        )
        if np.any(better):
            best_z[better] = cand[better]
            best_n_ok[better] = n_ok[better]
            best_min_m[better] = min_m[better]
            best_sum_m[better] = sum_m[better]
            best_d24[better] = d24[better]
            best_h2[better] = h2[better]

    # Budgeted coordinate-ascent sweeps using exact remaining evals up to budget_evals
    b_int = np.maximum(1, np.rint(radii).astype(np.int64))
    step_divs = (2, 3, 4, 6, 8, 12, 16, 24, 32, 64, 1000) if d == 2 else (2, 4, 8, 16, 1000)
    coord_cursor = 0
    while evals < budget_evals:
        made_step = False
        for div in step_divs:
            if evals >= budget_evals:
                break
            steps = np.maximum(1, b_int // div)
            for _ in range(d):
                if evals >= budget_evals:
                    break
                ci = coord_cursor % d
                coord_cursor += 1
                for sgn in (1, -1):
                    if evals >= budget_evals:
                        break
                    cand = best_z.copy()
                    cand[:, ci] += sgn * steps
                    cand = _project_batch(cand)
                    n_ok, min_m, sum_m, d24, h2 = _eval_z(cand)
                    evals += 1
                    made_step = True
                    better = (
                        (n_ok > best_n_ok)
                        | ((n_ok == best_n_ok) & (min_m > best_min_m))
                        | ((n_ok == best_n_ok) & (min_m == best_min_m) & (sum_m > best_sum_m))
                    )
                    if np.any(better):
                        best_z[better] = cand[better]
                        best_n_ok[better] = n_ok[better]
                        best_min_m[better] = min_m[better]
                        best_sum_m[better] = sum_m[better]
                        best_d24[better] = d24[better]
                        best_h2[better] = h2[better]
        if not made_step:
            break

    # Verify strict displacement bound & support confinement
    assert bool(np.all(np.sum(best_d24 * best_d24, axis=-1) <= budget_l2_sq_per_pair))
    out_of_sup = [i for i in range(PERSISTENT_DIM) if i not in set(support_v2)]
    if out_of_sup:
        assert int(np.max(np.abs(best_d24[:, out_of_sup]))) == 0
    assert evals == budget_evals

    rst_preds = np.argmax(fmdl.v2_to_rst_logits(best_h2), axis=-1)
    return {
        "evals_used_per_pair": evals,
        "budget_evals_per_pair": budget_evals,
        "delta24": best_d24,
        "delta_l2": np.sqrt(np.sum(best_d24 * best_d24, axis=-1).astype(np.float64)),
        "rev_sim_mask": best_n_ok == 4,
        "rst_sim_mask": np.all(rst_preds == rst_targets, axis=-1),
        "min_margin": best_min_m,
    }
