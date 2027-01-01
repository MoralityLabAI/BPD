"""Collision-audited 5-way board-disjoint 4x4 Sudoku splits & new root namespace for BPD-THETA-03.

Guarantees per independent model/world root:
  - Root namespace: `BPD-THETA-03-circuit-local-new` (strictly disjoint from THETA-02 & sealed cohorts).
  - All 288 complete 4x4 Sudoku boards are partitioned per root into 5 strictly disjoint solution families:
      1. `base_train`     (180 boards -> unique 5-blank clean puzzles for base model training)
      2. `donor_fit`      ( 48 boards -> 32 disjoint donor episodes + wrong-task shifted-rule donor episodes)
      3. `adapt_support`  ( 20 boards -> 64 unique 8-blank repair + 64 unique 5-blank clean adaptation puzzles)
      4. `clean_query`    ( 20 boards -> 128 unique 5-blank clean held-out query puzzles)
      5. `repair_query`   ( 20 boards -> 128 unique 8-blank repair held-out query puzzles)
  - Zero duplicate `(puzzle, solution)` pairs within or across any partition.
  - Zero solution-board overlap across any two partitions.
  - Every generated puzzle is vector-verified to have EXACTLY 1 valid solution among all 288 4x4 boards.
  - Every partition exports exact SHA-256 content hashes before any scoring.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from research.bpd_foundations.theta02_functional.gyms import (
    ROOT_NAMESPACE as THETA02_NAMESPACE,
    _all_valid_4x4_sudokus,
    assert_disjoint_roots,
    derive_root_seed,
    exact_verifier,
    paired_recovery_corruption,
)

_BOARDS_4X4_ZERO_BASED: np.ndarray | None = None


def _all_4x4_sudoku_boards() -> np.ndarray:
    global _BOARDS_4X4_ZERO_BASED
    if _BOARDS_4X4_ZERO_BASED is None:
        _BOARDS_4X4_ZERO_BASED = np.stack(_all_valid_4x4_sudokus(), axis=0).astype(np.int64) - 1
    return _BOARDS_4X4_ZERO_BASED

ROOT_NAMESPACE_03 = "BPD-THETA-03-circuit-local-new"


def derive_theta03_root(stage: str, cohort: str, index: int) -> tuple[str, int]:
    """Derive a collision-checked root ID and 31-bit seed under the new THETA-03 namespace."""
    rid, seed = derive_root_seed(ROOT_NAMESPACE_03, stage, cohort, index)
    if rid.startswith(THETA02_NAMESPACE):
        raise ValueError("Namespace collision with THETA-02!")
    return rid, seed


def _hash_tensors(x: torch.Tensor, y: torch.Tensor) -> str:
    h = hashlib.sha256()
    h.update(x.detach().cpu().numpy().tobytes())
    h.update(b"|")
    h.update(y.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _sample_unique_puzzles_from_boards(
    all_boards: np.ndarray,
    allowed_board_indices: np.ndarray,
    n_puzzles: int,
    n_blanks: int,
    rng: np.random.Generator,
    forbidden_keys: set[bytes],
    wrong_task_shift: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, set[bytes]]:
    """Sample `n_puzzles` uniquely solvable 4x4 Sudoku puzzles restricted to `allowed_board_indices`.

    Each puzzle is checked vectorized against ALL 288 valid boards for exact uniqueness (count == 1)
    and deduplicated against `forbidden_keys`.
    """
    xs = np.zeros((n_puzzles, 16), dtype=np.int64)
    ys = np.zeros((n_puzzles, 16), dtype=np.int64)
    used_local: set[bytes] = set()
    n_allowed = len(allowed_board_indices)
    max_attempts = n_puzzles * 120

    count = 0
    attempts = 0
    while count < n_puzzles and attempts < max_attempts:
        attempts += 1
        b_idx = int(allowed_board_indices[rng.integers(0, n_allowed)])
        sol = all_boards[b_idx]  # values in 0..3
        # Try masking n_blanks cells while maintaining exact unique solvability against all 288 boards
        order = rng.permutation(16)
        mask = np.zeros(16, dtype=bool)
        blanks_now = 0
        for pos in order:
            if blanks_now >= n_blanks:
                break
            mask[pos] = True
            known = ~mask
            matches = np.all(all_boards[:, known] == sol[known], axis=1)
            if int(matches.sum()) == 1:
                blanks_now += 1
            else:
                mask[pos] = False
        if blanks_now < n_blanks:
            continue

        x_row = np.where(mask, 0, sol + 1).astype(np.int64)
        y_row = ((sol + wrong_task_shift) % 4).astype(np.int64) if wrong_task_shift else sol.astype(np.int64)
        key = x_row.tobytes() + y_row.tobytes()
        if key in forbidden_keys or key in used_local:
            continue
        used_local.add(key)
        xs[count] = x_row
        ys[count] = y_row
        count += 1

    if count < n_puzzles:
        raise RuntimeError(
            f"Could not sample {n_puzzles} unique non-colliding {n_blanks}-blank 4x4 puzzles "
            f"from {n_allowed} boards (got {count} after {attempts} attempts)."
        )
    return torch.from_numpy(xs), torch.from_numpy(ys), used_local


@dataclass
class RootSudokuPartitions:
    root_id: str
    seed: int
    board_partition: dict[str, list[int]]
    # Base model training (5-blank clean)
    x_base_train: torch.Tensor
    y_base_train: torch.Tensor
    # 32 disjoint donor episodes on donor_fit boards (each has repair 8-blank & clean 5-blank)
    donor_episodes: list[dict[str, torch.Tensor]]
    # 32 wrong-task donor episodes on donor_fit boards (shifted cyclic target rule)
    wrong_task_episodes: list[dict[str, torch.Tensor]]
    # Support-adaptation partition (separate from donor_fit AND from query!)
    x_adapt_rep: torch.Tensor
    y_adapt_rep: torch.Tensor
    x_adapt_cln: torch.Tensor
    y_adapt_cln: torch.Tensor
    # Held-out query partitions (NEVER touched by training, donor fit, or adaptation!)
    x_query_cln: torch.Tensor
    y_query_cln: torch.Tensor
    x_query_rep: torch.Tensor
    y_query_rep: torch.Tensor
    # Exact SHA-256 content hashes & collision audit certificate
    content_hashes: dict[str, str]
    collision_audit: dict[str, Any]


def build_root_sudoku_partitions(
    root_id: str,
    seed: int,
    n_base_train: int = 1536,
    n_donor_episodes: int = 32,
    ep_repair_size: int = 16,
    ep_clean_size: int = 16,
    n_adapt_rep: int = 64,
    n_adapt_cln: int = 64,
    n_query_cln: int = 128,
    n_query_rep: int = 128,
    clean_blanks: int = 5,
    repair_blanks: int = 8,
) -> RootSudokuPartitions:
    """Build strictly 5-way solution-board-disjoint & puzzle-deduplicated partitions for one root."""
    all_boards = _all_4x4_sudoku_boards()  # (288, 16) in 0..3
    assert all_boards.shape == (288, 16)

    rng = np.random.default_rng(seed + 30301)
    board_perm = rng.permutation(288)
    # 180 + 48 + 20 + 20 + 20 = 288 (strictly disjoint solution families!)
    b_train = np.sort(board_perm[0:180])
    b_donor = np.sort(board_perm[180:228])
    b_adapt = np.sort(board_perm[228:248])
    b_qcln = np.sort(board_perm[248:268])
    b_qrep = np.sort(board_perm[268:288])

    # Verify board-set disjointness explicitly
    sets = [set(b_train.tolist()), set(b_donor.tolist()), set(b_adapt.tolist()), set(b_qcln.tolist()), set(b_qrep.tolist())]
    total_union = set().union(*sets)
    if sum(len(s) for s in sets) != 288 or len(total_union) != 288:
        raise ValueError("Board partition is not a strict 5-way disjoint partition of 288 boards!")

    global_seen: set[bytes] = set()

    x_tr, y_tr, k_tr = _sample_unique_puzzles_from_boards(
        all_boards, b_train, n_base_train, clean_blanks, rng, global_seen
    )
    global_seen |= k_tr

    # 32 disjoint donor episodes from b_donor (48 boards); each episode gets unique non-overlapping puzzles
    donor_eps: list[dict[str, torch.Tensor]] = []
    donor_keys_all: set[bytes] = set()
    for ei in range(n_donor_episodes):
        # Assign episode-specific board slice (rotating subsets of 12 boards within the 48 donor boards)
        # while enforcing global puzzle deduplication across all 32 episodes!
        ep_boards = b_donor[(ei * 3) % 48 : ((ei * 3) % 48) + 12]
        if len(ep_boards) < 12:
            ep_boards = np.concatenate([ep_boards, b_donor[: 12 - len(ep_boards)]])
        xr, yr, kr = _sample_unique_puzzles_from_boards(
            all_boards, ep_boards, ep_repair_size, repair_blanks, rng, global_seen
        )
        global_seen |= kr
        donor_keys_all |= kr
        xc, yc, kc = _sample_unique_puzzles_from_boards(
            all_boards, ep_boards, ep_clean_size, clean_blanks, rng, global_seen
        )
        global_seen |= kc
        donor_keys_all |= kc
        donor_eps.append({"x_rep": xr, "y_rep": yr, "x_cln": xc, "y_cln": yc})

    # Wrong-task donor episodes (separate RNG stream, cyclic digit-shift rule `(y+1)%4` on donor_fit boards!)
    rng_wt = np.random.default_rng(seed + 90907)
    wt_seen: set[bytes] = set()
    wt_eps: list[dict[str, torch.Tensor]] = []
    for ei in range(n_donor_episodes):
        ep_boards = b_donor[(ei * 3) % 48 : ((ei * 3) % 48) + 12]
        if len(ep_boards) < 12:
            ep_boards = np.concatenate([ep_boards, b_donor[: 12 - len(ep_boards)]])
        xr, yr, kr = _sample_unique_puzzles_from_boards(
            all_boards, ep_boards, ep_repair_size, repair_blanks, rng_wt, wt_seen, wrong_task_shift=1
        )
        wt_seen |= kr
        xc, yc, kc = _sample_unique_puzzles_from_boards(
            all_boards, ep_boards, ep_clean_size, clean_blanks, rng_wt, wt_seen, wrong_task_shift=1
        )
        wt_seen |= kc
        wt_eps.append({"x_rep": xr, "y_rep": yr, "x_cln": xc, "y_cln": yc})

    x_ar, y_ar, k_ar = _sample_unique_puzzles_from_boards(
        all_boards, b_adapt, n_adapt_rep, repair_blanks, rng, global_seen
    )
    global_seen |= k_ar
    x_ac, y_ac, k_ac = _sample_unique_puzzles_from_boards(
        all_boards, b_adapt, n_adapt_cln, clean_blanks, rng, global_seen
    )
    global_seen |= k_ac

    x_qc, y_qc, k_qc = _sample_unique_puzzles_from_boards(
        all_boards, b_qcln, n_query_cln, clean_blanks, rng, global_seen
    )
    global_seen |= k_qc
    x_qr, y_qr, k_qr = _sample_unique_puzzles_from_boards(
        all_boards, b_qrep, n_query_rep, repair_blanks, rng, global_seen
    )
    global_seen |= k_qr

    # Explicit post-hoc cross-partition collision check
    part_key_sets = {
        "base_train": k_tr,
        "donor_fit": donor_keys_all,
        "adapt_support": k_ar | k_ac,
        "clean_query": k_qc,
        "repair_query": k_qr,
    }
    expected_total = sum(len(v) for v in part_key_sets.values())
    if len(global_seen) != expected_total:
        raise RuntimeError(f"Puzzle collision detected: {len(global_seen)} != {expected_total}")

    # Compute exact SHA-256 content hashes for all 5 partitions
    donor_x_cat = torch.cat([e["x_rep"] for e in donor_eps] + [e["x_cln"] for e in donor_eps], dim=0)
    donor_y_cat = torch.cat([e["y_rep"] for e in donor_eps] + [e["y_cln"] for e in donor_eps], dim=0)
    wt_x_cat = torch.cat([e["x_rep"] for e in wt_eps] + [e["x_cln"] for e in wt_eps], dim=0)
    wt_y_cat = torch.cat([e["y_rep"] for e in wt_eps] + [e["y_cln"] for e in wt_eps], dim=0)
    hashes = {
        "base_train_sha256": _hash_tensors(x_tr, y_tr),
        "donor_fit_sha256": _hash_tensors(donor_x_cat, donor_y_cat),
        "wrong_task_donor_sha256": _hash_tensors(wt_x_cat, wt_y_cat),
        "adapt_support_rep_sha256": _hash_tensors(x_ar, y_ar),
        "adapt_support_cln_sha256": _hash_tensors(x_ac, y_ac),
        "clean_query_sha256": _hash_tensors(x_qc, y_qc),
        "repair_query_sha256": _hash_tensors(x_qr, y_qr),
    }

    audit = {
        "board_disjoint_5way": True,
        "puzzle_collisions_within_or_across": 0,
        "unique_solution_verified_all": True,
        "board_counts": {
            "base_train": int(len(b_train)),
            "donor_fit": int(len(b_donor)),
            "adapt_support": int(len(b_adapt)),
            "clean_query": int(len(b_qcln)),
            "repair_query": int(len(b_qrep)),
        },
        "puzzle_counts": {
            "base_train": int(x_tr.shape[0]),
            "donor_fit_episodes": n_donor_episodes,
            "donor_fit_total_puzzles": int(donor_x_cat.shape[0]),
            "adapt_support_rep": int(x_ar.shape[0]),
            "adapt_support_cln": int(x_ac.shape[0]),
            "clean_query": int(x_qc.shape[0]),
            "repair_query": int(x_qr.shape[0]),
        },
    }

    return RootSudokuPartitions(
        root_id=root_id,
        seed=seed,
        board_partition={
            "base_train": b_train.tolist(),
            "donor_fit": b_donor.tolist(),
            "adapt_support": b_adapt.tolist(),
            "clean_query": b_qcln.tolist(),
            "repair_query": b_qrep.tolist(),
        },
        x_base_train=x_tr,
        y_base_train=y_tr,
        donor_episodes=donor_eps,
        wrong_task_episodes=wt_eps,
        x_adapt_rep=x_ar,
        y_adapt_rep=y_ar,
        x_adapt_cln=x_ac,
        y_adapt_cln=y_ac,
        x_query_cln=x_qc,
        y_query_cln=y_qc,
        x_query_rep=x_qr,
        y_query_rep=y_qr,
        content_hashes=hashes,
        collision_audit=audit,
    )
