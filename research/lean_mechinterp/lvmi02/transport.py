"""Cross-visit rank-limited linear transport fitting, integer export, and exact shams.

Stdlib-only functions handle applying exported integer transport maps,
exact rank- and displacement-matched derangement shuffled-map shams, and
exact displacement-matched random integer writes.
Fitting runs strictly on training roots and TRANSPORT_FIT_OPS only.
"""
from __future__ import annotations

import copy
import math
import random
from typing import Any

from model import (
    argmax4,
    persistent_state_radius_sq,
    resume_from_v2_to_logits,
    sha256_json,
    visit1_state,
    visit2_state,
)
from task import (
    D_MODEL,
    SCALE,
    TRANSPORT_FIT_OPS,
    TRANSPORT_FIT_RESET_OPS,
    TRANSPORT_FIT_REVERSIBLE_OPS,
    V1_CANONICAL_4,
    V2_RECIPIENTS,
    apply_op,
    embed_op,
    v2_donor_index_for_state,
    v2_state_of,
)

PERSISTENT_TOKENS = (0, 1, 3)
PERSISTENT_DIM = len(PERSISTENT_TOKENS) * D_MODEL  # 24
SHAM_SEEDS = (70001, 70002, 70003, 70004)
RANDOM_WRITE_SEED = 80001


def flatten_persistent(state: list[list[int]]) -> list[int]:
    """Flatten minimal causally upstream bundle (Tokens 0, 1, 3) into 24 ints."""
    out: list[int] = []
    for t in PERSISTENT_TOKENS:
        out.extend(state[t])
    return out


def add_persistent_delta(state: list[list[int]], delta24: list[int]) -> list[list[int]]:
    if len(delta24) != PERSISTENT_DIM:
        raise ValueError(f"expected {PERSISTENT_DIM}-dim delta, got {len(delta24)}")
    out = [row[:] for row in state]
    for slot_idx, tok_idx in enumerate(PERSISTENT_TOKENS):
        base = slot_idx * D_MODEL
        out[tok_idx] = [out[tok_idx][c] + delta24[base + c] for c in range(D_MODEL)]
    return out


def l2_sq(vec: list[int]) -> int:
    return sum(v * v for v in vec)


def visit1_narrow_delta(v1_states: list[list[list[int]]], base_state: int, target_state: int) -> list[int]:
    """2D narrow subspace write Delta^(1)(base_state -> target_state) on Token 3 coords [0, 1]."""
    ref = v1_states[base_state][3]
    donor = v1_states[target_state][3]
    return [donor[0] - ref[0], donor[1] - ref[1]]


def raw_shift_delta24(delta2: list[int]) -> list[int]:
    """Embed 2D narrow subspace write directly into Token 3 coords [0, 1] (indices 16, 17)."""
    out = [0] * PERSISTENT_DIM
    out[16] = delta2[0]
    out[17] = delta2[1]
    return out


def transport_int_delta24(delta2: list[int], m_int: list[list[int]], scale: int = SCALE) -> list[int]:
    """Exact integer scaled linear map floor((M_int @ delta2) / scale)."""
    if len(m_int) != PERSISTENT_DIM or any(len(row) != 2 for row in m_int):
        raise ValueError("m_int must be 24x2")
    d0, d1 = delta2[0], delta2[1]
    return [(row[0] * d0 + row[1] * d1) // scale for row in m_int]


def transport_float_delta24(delta2: list[int], m_float: list[list[float]]) -> list[int]:
    """Float-rounded realized write round(M_float @ delta2) for mismatch audit."""
    if len(m_float) != PERSISTENT_DIM or any(len(row) != 2 for row in m_float):
        raise ValueError("m_float must be 24x2")
    d0, d1 = float(delta2[0]), float(delta2[1])
    return [int(round(row[0] * d0 + row[1] * d1)) for row in m_float]


def permute_matrix_rows(mat: list[list[Any]], perm: list[int]) -> list[list[Any]]:
    return [list(mat[perm[r]]) for r in range(len(perm))]


def generate_derangement(dim: int, seed: int, forbidden_self_block: tuple[int, ...] = (16, 17)) -> list[int]:
    """Deterministic derangement of range(dim) that moves forbidden_self_block off itself."""
    rng = random.Random(seed)
    items = list(range(dim))
    block_set = set(forbidden_self_block)
    for _ in range(10000):
        rng.shuffle(items)
        if all(items[i] != i for i in range(dim)) and all(items[i] not in block_set for i in block_set if i < dim):
            return items
    raise RuntimeError(f"failed to generate derangement for dim={dim} seed={seed}")


def generate_sham_permutations(dim: int = PERSISTENT_DIM, seeds: tuple[int, ...] = SHAM_SEEDS) -> list[list[int]]:
    block = (16, 17) if dim == PERSISTENT_DIM else (0, 1)
    perms = [generate_derangement(dim, s, block) for s in seeds]
    if len({tuple(p) for p in perms}) != len(perms):
        raise RuntimeError("duplicate sham permutations generated")
    return perms


def _four_squares(n: int) -> tuple[int, int, int, int]:
    """Exact decomposition of any non-negative int n into four squares."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return (0, 0, 0, 0)
    r0 = math.isqrt(n)
    if r0 * r0 == n:
        return (r0, 0, 0, 0)
    for a in range(r0, -1, -1):
        rem1 = n - a * a
        r1 = math.isqrt(rem1)
        if r1 * r1 == rem1:
            return (a, r1, 0, 0)
    for a in range(r0, -1, -1):
        rem1 = n - a * a
        for b in range(min(a, math.isqrt(rem1)), -1, -1):
            rem2 = rem1 - b * b
            c = math.isqrt(rem2)
            if c * c == rem2:
                return (a, b, c, 0)
    for a in range(r0, -1, -1):
        rem1 = n - a * a
        for b in range(min(a, math.isqrt(rem1)), -1, -1):
            rem2 = rem1 - b * b
            for c in range(min(b, math.isqrt(rem2)), -1, -1):
                rem3 = rem2 - c * c
                d = math.isqrt(rem3)
                if d * d == rem3:
                    return (a, b, c, d)
    raise RuntimeError(f"Lagrange four-square search failed for {n}")


def matched_random_write_delta24(target_l2_sq: int, rng: random.Random) -> list[int]:
    """Sample a random integer vector in Z^24 with EXACT squared Euclidean norm target_l2_sq."""
    if target_l2_sq == 0:
        return [0] * PERSISTENT_DIM
    if target_l2_sq < 0:
        raise ValueError("target_l2_sq must be non-negative")
    # Pick 20 coordinates for random Gaussian direction (truncated toward zero),
    # reserve 4 random coordinates for exact four-square completion!
    indices = list(range(PERSISTENT_DIM))
    rng.shuffle(indices)
    main_idx = indices[:20]
    tail_idx = indices[20:]
    raw = [rng.gauss(0.0, 1.0) for _ in main_idx]
    norm = math.sqrt(sum(v * v for v in raw)) or 1.0
    # Target ~85% of squared norm in the 20 random coordinates, remainder in the 4 tail coordinates
    scale_mag = math.sqrt(target_l2_sq * 0.85) / norm
    vec = [0] * PERSISTENT_DIM
    used = 0
    for idx, g in zip(main_idx, raw):
        val = int(math.trunc(g * scale_mag))
        if used + val * val <= target_l2_sq:
            vec[idx] = val
            used += val * val
    rem = target_l2_sq - used
    sq4 = list(_four_squares(rem))
    rng.shuffle(sq4)
    for idx, mag in zip(tail_idx, sq4):
        sign = -1 if rng.random() < 0.5 else 1
        vec[idx] = sign * mag
    assert l2_sq(vec) == target_l2_sq, f"norm mismatch: {l2_sq(vec)} != {target_l2_sq}"
    return vec


def apply_upstream_bundle(
    recip_state: list[list[int]],
    donor_state: list[list[int]],
    component_mask: tuple[str, ...] = ("query_subspace", "query_complement", "token_0", "token_1"),
) -> tuple[list[list[int]], list[int]]:
    """Transplant specified subset of the minimal causally upstream bundle (Tokens 0, 1, 3).

    Returns (patched_state, delta24) where delta24 is the exact physical displacement in Z^24.
    """
    allowed = {"query_subspace", "query_complement", "token_0", "token_1"}
    mask = set(component_mask)
    if not mask <= allowed:
        raise ValueError(f"unknown bundle component: {mask - allowed}")
    out = [row[:] for row in recip_state]
    if "token_0" in mask:
        out[0] = donor_state[0][:]
    if "token_1" in mask:
        out[1] = donor_state[1][:]
    if "query_subspace" in mask:
        out[3][0] = donor_state[3][0]
        out[3][1] = donor_state[3][1]
    if "query_complement" in mask:
        for c in range(2, D_MODEL):
            out[3][c] = donor_state[3][c]
    before = flatten_persistent(recip_state)
    after = flatten_persistent(out)
    delta24 = [a - b for a, b in zip(after, before)]
    return out, delta24


def _eval_map_on_transport_fit_ops(
    train_models: list[dict[str, Any]],
    m_int: list[list[int]],
    scale: int = SCALE,
) -> dict[str, float]:
    """Score candidate integer map STRICTLY on training roots and TRANSPORT_FIT_OPS."""
    rev_scores = []
    rst_scores = []
    for mdl in train_models:
        v1 = [visit1_state(mdl, p) for p in V1_CANONICAL_4]
        v2 = [visit2_state(mdl, p) for p in V2_RECIPIENTS]
        rev_ok = 0
        rst_ok = 0
        total_pairs = 0
        for r_idx, p2 in enumerate(V2_RECIPIENTS):
            s2 = v2_state_of(p2)
            for s_star in range(4):
                if s_star == s2:
                    continue
                total_pairs += 1
                d2 = visit1_narrow_delta(v1, s2, s_star)
                d24 = transport_int_delta24(d2, m_int, scale)
                patched = add_persistent_delta(v2[r_idx], d24)
                if all(
                    argmax4(resume_from_v2_to_logits(mdl, patched, op)) == apply_op(s_star, op)
                    for op in TRANSPORT_FIT_REVERSIBLE_OPS
                ):
                    rev_ok += 1
                if all(
                    argmax4(resume_from_v2_to_logits(mdl, patched, op)) == apply_op(s_star, op)
                    for op in TRANSPORT_FIT_RESET_OPS
                ):
                    rst_ok += 1
        rev_scores.append(rev_ok / total_pairs)
        rst_scores.append(rst_ok / total_pairs)
    return {
        "mean_transport_fit_reversible_sim": sum(rev_scores) / len(rev_scores),
        "mean_transport_fit_reset_sim": sum(rst_scores) / len(rst_scores),
        "per_train_root_reversible": rev_scores,
        "per_train_root_reset": rst_scores,
    }


def _causal_refine_map(
    train_models: list[dict[str, Any]],
    m_init: list[list[float]],
    *,
    steps: int,
    lr: float,
    scale: int,
    query_only: bool,
) -> list[list[float]]:
    """Refine rank-<=2 linear map M via STE AdamW strictly on training roots & TRANSPORT_FIT_OPS."""
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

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

    # Precompute frozen Visit-1 narrow deltas and Visit-2 recipient states on training roots
    op_embs = {op: torch.tensor(embed_op(op, scale), dtype=torch.float64) for op in TRANSPORT_FIT_OPS}
    root_caches = []
    for mdl in train_models:
        v1 = [visit1_state(mdl, p) for p in V1_CANONICAL_4]
        v2 = [visit2_state(mdl, p) for p in V2_RECIPIENTS]
        blk = mdl["blocks"][0] if mdl["architecture"] == "tied" else mdl["blocks"][2]
        aw = torch.tensor(blk["attention_weight"], dtype=torch.float64)
        ab = torch.tensor(blk["attention_bias"], dtype=torch.float64)
        iw = torch.tensor(blk["mlp_in_weight"], dtype=torch.float64)
        ib = torch.tensor(blk["mlp_in_bias"], dtype=torch.float64)
        ow = torch.tensor(blk["mlp_out_weight"], dtype=torch.float64)
        ob = torch.tensor(blk["mlp_out_bias"], dtype=torch.float64)
        hw = torch.tensor(mdl["head_weight"], dtype=torch.float64)
        hb = torch.tensor(mdl["head_bias"], dtype=torch.float64)
        pair_v2 = []
        pair_d2 = []
        pair_targets = {op: [] for op in TRANSPORT_FIT_OPS}
        for r_idx, p2 in enumerate(V2_RECIPIENTS):
            s2 = v2_state_of(p2)
            for s_star in range(4):
                if s_star == s2:
                    continue
                pair_v2.append(v2[r_idx])
                pair_d2.append(visit1_narrow_delta(v1, s2, s_star))
                for op in TRANSPORT_FIT_OPS:
                    pair_targets[op].append(apply_op(s_star, op))
        root_caches.append({
            "v2": torch.tensor(pair_v2, dtype=torch.float64),  # (48, 4, 8)
            "d2": torch.tensor(pair_d2, dtype=torch.float64),  # (48, 2)
            "targets": {op: torch.tensor(pair_targets[op], dtype=torch.long) for op in TRANSPORT_FIT_OPS},
            "aw": aw, "ab": ab, "iw": iw, "ib": ib, "ow": ow, "ob": ob, "hw": hw, "hb": hb,
        })

    m_param = torch.nn.Parameter(torch.tensor(m_init, dtype=torch.float64))
    mask = torch.zeros((PERSISTENT_DIM, 2), dtype=torch.float64)
    if query_only:
        mask[16:24, :] = 1.0
    else:
        mask[:, :] = 1.0
    opt = torch.optim.AdamW([m_param], lr=lr, weight_decay=0.0)

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        m_masked = m_param * mask
        m_int_ste = ste_round(m_masked * scale)
        total_loss = torch.zeros((), dtype=torch.float64)
        for rc in root_caches:
            # delta24: (48, 24)
            d24 = ste_floor((rc["d2"] @ m_int_ste.T) / scale)
            t0 = rc["v2"][:, 0, :] + d24[:, 0:8]
            t1 = rc["v2"][:, 1, :] + d24[:, 8:16]
            t3 = rc["v2"][:, 3, :] + d24[:, 16:24]
            for op in TRANSPORT_FIT_OPS:
                t2 = op_embs[op].unsqueeze(0).expand(48, -1)
                st = torch.stack([t0, t1, t2, t3], dim=1)
                mean = ste_floor(st.sum(dim=1) / 4.0)
                att = ste_floor(mean @ rc["aw"].T / scale) + rc["ab"]
                r3 = t3 + att
                hid = torch.relu(ste_floor(r3 @ rc["iw"].T / scale) + rc["ib"])
                q3 = r3 + ste_floor(hid @ rc["ow"].T / scale) + rc["ob"]
                logits = (ste_floor(q3 @ rc["hw"].T / scale) + rc["hb"]) / scale
                total_loss = total_loss + F.cross_entropy(logits, rc["targets"][op])
        loss = total_loss / (len(root_caches) * len(TRANSPORT_FIT_OPS))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([m_param], 5.0)
        opt.step()

    with torch.no_grad():
        final = (m_param * mask).tolist()
    return final


def fit_transport_map(
    train_models: list[dict[str, Any]],
    *,
    train_seeds: list[int],
    architecture_label: str,
    scale: int = SCALE,
    query_only: bool = False,
    ridge_lambdas: tuple[float, ...] = (0.01, 0.1, 1.0),
    refine_steps_grid: tuple[int, ...] = (0, 150),
    refine_lr: float = 0.05,
) -> dict[str, Any]:
    """Fit & select one frozen rank-<=2 linear transport map on training roots only.

    Uses strictly TRANSPORT_FIT_OPS (REF0..3, RST1, RST3) and never touches
    development seeds or development continuations.
    """
    import numpy as np

    if not train_models:
        raise ValueError("train_models must be nonempty")

    # Gather state-aligned (Delta^(1), Delta_v2_bundle) pairs across training roots
    xs = []
    ys = []
    for mdl in train_models:
        v1 = [visit1_state(mdl, p) for p in V1_CANONICAL_4]
        v2 = [visit2_state(mdl, p) for p in V2_RECIPIENTS]
        for r_idx, p2 in enumerate(V2_RECIPIENTS):
            s2 = v2_state_of(p2)
            base_flat = flatten_persistent(v2[r_idx])
            for s_star in range(4):
                if s_star == s2:
                    continue
                d_idx = v2_donor_index_for_state(s_star, r_idx)
                donor_flat = flatten_persistent(v2[d_idx])
                d2 = visit1_narrow_delta(v1, s2, s_star)
                d24 = [a - b for a, b in zip(donor_flat, base_flat)]
                if query_only:
                    d24 = [0] * 16 + d24[16:24]
                xs.append(d2)
                ys.append(d24)

    X = np.asarray(xs, dtype=np.float64)  # (N, 2)
    Y = np.asarray(ys, dtype=np.float64)  # (N, 24)
    xtx = X.T @ X
    xty = X.T @ Y
    scale_reg = float(np.trace(xtx) / 2.0) if np.trace(xtx) > 0 else 1.0

    candidates = []
    for lam in ridge_lambdas:
        W = np.linalg.solve(xtx + (lam * scale_reg) * np.eye(2), xty)  # (2, 24)
        m_ridge = W.T.tolist()  # (24, 2)
        if query_only:
            for r in range(16):
                m_ridge[r] = [0.0, 0.0]
        for steps in refine_steps_grid:
            if steps == 0:
                m_float = copy.deepcopy(m_ridge)
            else:
                m_float = _causal_refine_map(
                    train_models, m_ridge, steps=steps, lr=refine_lr, scale=scale, query_only=query_only
                )
            m_int = [[int(round(v * scale)) for v in row] for row in m_float]
            if query_only:
                for r in range(16):
                    m_float[r] = [0.0, 0.0]
                    m_int[r] = [0, 0]
            metrics = _eval_map_on_transport_fit_ops(train_models, m_int, scale)
            svals = np.linalg.svd(np.asarray(m_float, dtype=np.float64), compute_uv=False).tolist()
            candidates.append({
                "ridge_lambda": lam,
                "causal_refine_steps": steps,
                "m_float": m_float,
                "m_int": m_int,
                "singular_values_float": svals,
                "rank_int": int(np.linalg.matrix_rank(np.asarray(m_int, dtype=np.float64))),
                **metrics,
            })

    # Selection rule from REGISTRATION.json:
    # maximize mean_transport_fit_reversible_sim subject to reset >= 0.90 (fallback to max rev if none).
    eligible = [c for c in candidates if c["mean_transport_fit_reset_sim"] >= 0.90]
    pool = eligible if eligible else candidates
    selected = max(
        pool,
        key=lambda c: (c["mean_transport_fit_reversible_sim"], c["mean_transport_fit_reset_sim"], -c["causal_refine_steps"]),
    )

    shams_perms = generate_sham_permutations(PERSISTENT_DIM, SHAM_SEEDS)
    if query_only:
        # Permute ONLY within Token 3 coords 16..23 so query-only sham stays inside Token 3!
        q_perms = generate_sham_permutations(D_MODEL, SHAM_SEEDS)
        shams_perms = [list(range(16)) + [16 + j for j in qp] for qp in q_perms]

    sham_m_ints = [permute_matrix_rows(selected["m_int"], p) for p in shams_perms]
    sham_m_floats = [permute_matrix_rows(selected["m_float"], p) for p in shams_perms]

    artifact = {
        "schema": "LVMI02/frozen-transport-map/v1",
        "architecture_label": architecture_label,
        "codomain": "query_token_only_8d_padded_24d" if query_only else "minimal_upstream_bundle_24d",
        "query_only": query_only,
        "rank_limit": 2,
        "scale": scale,
        "train_seeds": list(train_seeds),
        "fit_ops": list(TRANSPORT_FIT_OPS),
        "selected_ridge_lambda": selected["ridge_lambda"],
        "selected_causal_refine_steps": selected["causal_refine_steps"],
        "selected_rank_int": selected["rank_int"],
        "selected_singular_values_float": selected["singular_values_float"],
        "selected_train_reversible_sim": selected["mean_transport_fit_reversible_sim"],
        "selected_train_reset_sim": selected["mean_transport_fit_reset_sim"],
        "reset_gate_satisfied_in_selection": bool(eligible),
        "m_float": selected["m_float"],
        "m_int": selected["m_int"],
        "sham_permutations": shams_perms,
        "sham_m_ints": sham_m_ints,
        "sham_m_floats": sham_m_floats,
        "candidate_summary": [
            {
                "ridge_lambda": c["ridge_lambda"],
                "causal_refine_steps": c["causal_refine_steps"],
                "rank_int": c["rank_int"],
                "mean_transport_fit_reversible_sim": c["mean_transport_fit_reversible_sim"],
                "mean_transport_fit_reset_sim": c["mean_transport_fit_reset_sim"],
            }
            for c in candidates
        ],
    }
    artifact["map_sha256"] = sha256_json({"m_int": artifact["m_int"], "sham_permutations": shams_perms})
    return artifact
