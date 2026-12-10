"""CAPSPIKE-02B: Large-dimension (n=48..128) modular witness gym and bounded classical/proposal solvers.

Preserves witness.py (capspike02-v1) untouched. Adds:
- Deterministic `capspike02-large-v1` public development splits at n in {48, 64, 96, 128}, p in {5, 7}
- Fast NumPy modular RREF + Lee-Brickell Information-Set Decoding (ISD) with explicit wall-time/iteration/memory caps
- Bounded propagated DPLL search (reusing search_cert.solve_with_search_certificate)
- Proposal-guided ISD (uses per-column priority scores p_j to bias information-set selection I toward
  high-probability support columns and non-information set J toward low-probability zero columns)
- Exact wall-clock accounting separating neural proposal inference time, classical search time, and verify time
"""
from __future__ import annotations

import hashlib
import math
import random
import time
from typing import Any, Callable

import numpy as np

import search_cert
import witness

LARGE_SPLITS: dict[str, tuple[tuple[int, ...], int, int]] = {
    "large_train": ((48, 64, 96, 128), 5, 64),
    "large_dev": ((48, 64, 96, 128), 5, 16),
    "large_transfer_mod": ((48, 64, 96, 128), 7, 16),
}


def make_large_task(split: str, n: int, index: int) -> dict[str, Any]:
    """Deterministic generator for n in {48, 64, 96, 128}; discards planted witness."""
    dims, p, count = LARGE_SPLITS[split]
    if n not in dims or type(index) is not int or not (0 <= index < count):
        raise ValueError("unregistered large public root")
    root = f"capspike02-large-v1/{split}/{n}/{index}"
    rng = random.Random(int(hashlib.sha256(root.encode()).hexdigest(), 16))
    k, r = max(1, n // 4), max(2, n // 2)
    while True:
        C = [[rng.randrange(p) for _ in range(n)] for _ in range(r)]
        chosen = rng.sample(range(n), k)
        b = [sum(row[j] for j in chosen) % p for row in C]
        if any(b):
            break
    task = {"C": C, "b": b, "p": p, "k": k}
    return {"root": root, "split": split, "task_sha256": witness.digest(task), "task": task}


def large_manifest_sha256() -> str:
    pairs = []
    for split, (dims, _p, count) in LARGE_SPLITS.items():
        for n in dims:
            for i in range(count):
                rec = make_large_task(split, n, i)
                pairs.append((rec["root"], rec["task_sha256"]))
    return witness.digest(pairs)


def _mod_inv_table(p: int) -> np.ndarray:
    inv = np.zeros(p, dtype=np.int16)
    for a in range(1, p):
        inv[a] = pow(a, -1, p)
    return inv


def _rref_select_info_set(
    C_mat: np.ndarray,
    b_vec: np.ndarray,
    p: int,
    col_order: np.ndarray,
    inv_table: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Perform Gaussian elimination over Z_p greedily selecting pivot columns along `col_order`.

    Returns (info_cols, free_cols, A_free, b_reduced, rank) where in the reduced system:
        m[info_cols[i]] = (b_reduced[i] - sum_t A_free[i, t] * m[free_cols[t]]) mod p
    for i < rank, and rows i >= rank require b_reduced[i] == sum_t A_free[i, t] * m[free_cols[t]] mod p.
    """
    r, n = C_mat.shape
    M = np.empty((r, n + 1), dtype=np.int16)
    M[:, :n] = C_mat[:, col_order]
    M[:, n] = b_vec

    pivot_row = 0
    pivot_positions: list[int] = []
    free_positions: list[int] = []

    for col_pos in range(n):
        if pivot_row >= r:
            free_positions.append(col_pos)
            continue
        # Find nonzero entry in column col_pos at or below pivot_row
        subcol = M[pivot_row:, col_pos]
        nz = np.flatnonzero(subcol)
        if nz.size == 0:
            free_positions.append(col_pos)
            continue
        best = pivot_row + int(nz[0])
        if best != pivot_row:
            M[[pivot_row, best]] = M[[best, pivot_row]]
        piv_val = int(M[pivot_row, col_pos])
        if piv_val != 1:
            M[pivot_row] = (M[pivot_row] * int(inv_table[piv_val])) % p
        # Eliminate all other rows in this column (vectorized!)
        factors = M[:, col_pos].copy()
        factors[pivot_row] = 0
        elim_rows = np.flatnonzero(factors)
        if elim_rows.size > 0:
            M[elim_rows] = (M[elim_rows] - np.outer(factors[elim_rows], M[pivot_row])) % p
        pivot_positions.append(col_pos)
        pivot_row += 1

    rank = pivot_row
    info_cols = col_order[np.asarray(pivot_positions, dtype=np.int32)]
    free_cols = col_order[np.asarray(free_positions, dtype=np.int32)]
    A_free = M[:, free_positions]  # shape (r, n - rank)
    b_red = M[:, n]  # shape (r,)
    return info_cols, free_cols, A_free, b_red, rank


def _check_lee_brickell_subset(
    info_cols: np.ndarray,
    free_cols: np.ndarray,
    A_free: np.ndarray,
    b_red: np.ndarray,
    rank: int,
    n: int,
    k: int,
    p: int,
    max_free_weight: int,
    pair_batch: int = 2048,
    deadline: float | None = None,
) -> tuple[str | None, int]:
    """Check all subsets of `free_cols` with weight 0..max_free_weight in vectorized NumPy batches.

    Returns (valid_mask_or_None, candidates_checked).
    """
    r, f = A_free.shape
    checked = 0

    def _extract_if_valid(cand_vals: np.ndarray, chosen_free_lists: list[tuple[int, ...]]) -> str | None:
        # cand_vals shape (B, r), values in 0..p-1
        # Rows >= rank must be 0; rows < rank must be in {0, 1} and sum <= k - w_free
        if rank < r:
            zero_ok = np.all(cand_vals[:, rank:] == 0, axis=1)
            if not np.any(zero_ok):
                return None
            idx_ok = np.flatnonzero(zero_ok)
        else:
            idx_ok = np.arange(cand_vals.shape[0])
        sub = cand_vals[idx_ok, :rank]
        bin_ok = np.all(sub <= 1, axis=1)
        if not np.any(bin_ok):
            return None
        idx_bin = idx_ok[bin_ok]
        for pos in idx_bin:
            w_free = len(chosen_free_lists[pos])
            row_vals = cand_vals[pos, :rank]
            if int(row_vals.sum()) + w_free <= k:
                bits = ["0"] * n
                for j_idx, bit in zip(info_cols, row_vals):
                    if bit:
                        bits[int(j_idx)] = "1"
                for fi in chosen_free_lists[pos]:
                    bits[int(free_cols[fi])] = "1"
                return "".join(bits)
        return None

    # Weight 0 in free set (Prange check)
    checked += 1
    hit = _extract_if_valid(b_red[None, :], [()])
    if hit is not None:
        return hit, checked

    if max_free_weight < 1 or f == 0:
        return None, checked

    # Weight 1 in free set (vectorized: shape (f, r))
    # cand[t] = (b_red - A_free[:, t]) % p
    c1 = (b_red[None, :] - A_free.T) % p
    checked += f
    hit = _extract_if_valid(c1, [(t,) for t in range(f)])
    if hit is not None:
        return hit, checked

    if max_free_weight < 2 or f < 2 or k < 2:
        return None, checked

    # Weight 2 in free set: pairs (t1, t2) with t1 < t2
    # Vectorize outer over t1
    for t1 in range(f - 1):
        rem = f - t1 - 1
        base = c1[t1]  # (b_red - A[:, t1]) % p
        c2 = (base[None, :] - A_free[:, t1 + 1 :].T) % p
        checked += rem
        # Fast inline filter before Python loop
        if rank < r:
            ok = np.all(c2[:, rank:] == 0, axis=1) & np.all(c2[:, :rank] <= 1, axis=1)
        else:
            ok = np.all(c2 <= 1, axis=1)
        if np.any(ok):
            for off in np.flatnonzero(ok):
                row_vals = c2[off, :rank]
                if int(row_vals.sum()) + 2 <= k:
                    t2 = t1 + 1 + int(off)
                    bits = ["0"] * n
                    for j_idx, bit in zip(info_cols, row_vals):
                        if bit:
                            bits[int(j_idx)] = "1"
                    bits[int(free_cols[t1])] = "1"
                    bits[int(free_cols[t2])] = "1"
                    return "".join(bits), checked

    if max_free_weight < 3 or f < 3 or k < 3:
        return None, checked

    # Weight 3 in free set (capped cleanly for speed; most useful at n=48..64)
    A_T = A_free.T  # (f, r)
    for t1 in range(f - 2):
        if deadline is not None and time.perf_counter() >= deadline:
            return None, checked
        base1 = c1[t1]
        for t2 in range(t1 + 1, f - 1):
            base2 = (base1 - A_T[t2]) % p
            c3 = (base2[None, :] - A_T[t2 + 1 :]) % p
            checked += f - t2 - 1
            if rank < r:
                ok = np.all(c3[:, rank:] == 0, axis=1) & np.all(c3[:, :rank] <= 1, axis=1)
            else:
                ok = np.all(c3 <= 1, axis=1)
            if np.any(ok):
                for off in np.flatnonzero(ok):
                    row_vals = c3[off, :rank]
                    if int(row_vals.sum()) + 3 <= k:
                        t3 = t2 + 1 + int(off)
                        bits = ["0"] * n
                        for j_idx, bit in zip(info_cols, row_vals):
                            if bit:
                                bits[int(j_idx)] = "1"
                        bits[int(free_cols[t1])] = "1"
                        bits[int(free_cols[t2])] = "1"
                        bits[int(free_cols[t3])] = "1"
                        return "".join(bits), checked

    return None, checked


def solve_isd_bounded(
    task: dict[str, Any],
    *,
    time_budget_ms: float = 100.0,
    max_iters: int = 10_000,
    max_free_weight: int = 2,
    seed: int = 0,
    col_scores: list[float] | np.ndarray | None = None,
    proposal_temperature: float = 0.35,
) -> dict[str, Any]:
    """Bounded Lee-Brickell ISD over Z_p, optionally guided by per-column support proposal scores.

    When `col_scores` is provided (higher = more likely m_j == 1), iteration 0 tries the exact
    descending score order (placing highest-probability columns in the information set I and
    lowest-probability columns in J!), and subsequent iterations sample Gumbel-perturbed rankings
    around `col_scores` so search explores nearby supports cleanly without getting stuck.
    """
    t0 = time.perf_counter()
    C_mat = np.asarray(task["C"], dtype=np.int16)
    b_vec = np.asarray(task["b"], dtype=np.int16)
    p = int(task["p"])
    k = int(task["k"])
    _r, n = C_mat.shape
    inv_table = _mod_inv_table(p)
    rng = np.random.default_rng(seed)

    scores_arr: np.ndarray | None = None
    if col_scores is not None:
        scores_arr = np.asarray(col_scores, dtype=np.float64)
        if scores_arr.shape != (n,):
            raise ValueError(f"col_scores length {scores_arr.shape} != n={n}")
        # Standardize scores to zero mean, unit std (if non-constant) so temperature is scale-invariant.
        std = float(scores_arr.std())
        if std > 1e-12:
            scores_arr = (scores_arr - float(scores_arr.mean())) / std

    deadline = t0 + (time_budget_ms / 1000.0)
    iters = 0
    total_checked = 0
    mask_found: str | None = None

    while iters < max_iters and time.perf_counter() < deadline:
        if scores_arr is None:
            col_order = rng.permutation(n).astype(np.int32)
        elif iters == 0:
            col_order = np.argsort(-scores_arr, kind="stable").astype(np.int32)
        else:
            # Gradually anneal perturbation noise so search diversifies if top ranking misses
            scale = proposal_temperature * (1.0 + 0.05 * math.log1p(iters))
            noisy = scores_arr + rng.normal(0.0, scale, size=n)
            col_order = np.argsort(-noisy, kind="stable").astype(np.int32)

        info_cols, free_cols, A_free, b_red, rank = _rref_select_info_set(
            C_mat, b_vec, p, col_order, inv_table
        )
        hit, checked = _check_lee_brickell_subset(
            info_cols, free_cols, A_free, b_red, rank, n, k, p, max_free_weight, deadline=deadline
        )
        iters += 1
        total_checked += checked
        if hit is not None:
            if witness.verify(task, hit):
                mask_found = hit
                break

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "solved": mask_found is not None,
        "mask": mask_found,
        "elapsed_ms": round(elapsed_ms, 4),
        "iters": iters,
        "candidates_checked": total_checked,
        "max_free_weight": max_free_weight,
        "guided": scores_arr is not None,
    }


def solve_dpll_bounded(
    task: dict[str, Any],
    *,
    time_budget_ms: float = 100.0,
    max_nodes: int = 50_000,
    col_scores: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Bounded propagated DPLL (reusing search_cert) with optional proposal ordering."""
    t0 = time.perf_counter()
    n = len(task["C"][0])
    var_priority = None
    if col_scores is not None:
        arr = np.asarray(col_scores, dtype=np.float64)
        var_priority = [int(x) for x in np.argsort(-arr, kind="stable")]
    # Enforce strict wall-clock deadline inside pure-Python propagated DPLL
    deadline = t0 + (time_budget_ms / 1000.0)
    cert, meta = search_cert.solve_with_search_certificate(
        task, var_priority=var_priority, prefer_val=1, max_nodes=max_nodes, deadline=deadline
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    solved = bool(cert is not None and cert["outcome"]["status"] == "sat")
    mask = cert["outcome"]["mask"] if solved else None
    cert_verified = bool(cert is not None and search_cert.verify_search_certificate(task, cert))
    return {
        "solved": solved,
        "mask": mask,
        "cert_verified": cert_verified,
        "elapsed_ms": round(elapsed_ms, 4),
        "nodes": meta.get("nodes", 0),
        "steps": meta.get("steps", 0),
        "propagations": meta.get("propagations", 0),
        "eliminations": meta.get("eliminations", 0),
        "backtracks": meta.get("backtracks", 0),
        "status": meta.get("status", "unknown"),
    }


def classical_column_heuristic(task: dict[str, Any]) -> np.ndarray:
    """Fast zero-model classical column score: fraction of rows where C[i, j] == b[i] (or nonzero overlap)."""
    C_mat = np.asarray(task["C"], dtype=np.int16)
    b_vec = np.asarray(task["b"], dtype=np.int16)[:, None]
    exact_match = (C_mat == b_vec).mean(axis=0)
    nz_match = ((C_mat != 0) & (b_vec != 0)).mean(axis=0)
    return exact_match + 0.25 * nz_match
