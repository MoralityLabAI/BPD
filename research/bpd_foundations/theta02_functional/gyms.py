"""Benign reasoning gyms with exact verifiers and disjoint root-seeded generators (BPD-THETA-02-new).

Gyms:
  1. pointer_chasing: multi-hop pointer dereference over a table of size M (depths r = 1, 2, 4, 8, 16)
  2. modular_arithmetic: iterated modular affine/polynomial recurrence mod P (depths r = 1, 2, 4, 8, 16)
  3. boolean_world_repair: multi-step 8-bit Boolean cellular/Horn world propagation & repair (depths r = 1..16)
  4. storyworld_transitions: finite-state multi-actor storyworld automaton transitions (depths r = 1..16)
  5. sudoku_4x4: exact 4x4 constraint-satisfaction Sudoku with unique solution (for multi-root models)
  6. sudoku_9x9_trm: fresh collision-audited 9x9 Sudoku puzzles for native 7M PureSudokuTRM checkpoints
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT_NAMESPACE = "BPD-THETA-02-new"


def derive_root_seed(namespace: str, task: str, split: str, root_index: int) -> tuple[str, int]:
    """Deterministically derive a collision-free root ID and 32-bit seed from namespace/task/split/index."""
    root_id = f"{namespace}:{task}:{split}:r{root_index:03d}"
    digest = hashlib.sha256(root_id.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:4], "little") & 0x7FFFFFFF
    return root_id, seed


def assert_disjoint_roots(*groups: list[str]) -> None:
    seen: set[str] = set()
    for grp in groups:
        if len(set(grp)) != len(grp):
            raise ValueError("Duplicate root ID within split group")
        overlap = seen.intersection(grp)
        if overlap:
            raise ValueError(f"Overlapping roots across splits: {sorted(overlap)[:5]}")
        seen.update(grp)


@dataclass
class GymDataset:
    task: str
    root_id: str
    seed: int
    vocab_size: int
    seq_len: int
    out_classes: int
    readout_mode: str  # "last" or "all"
    steps: int
    x: torch.Tensor  # (N, seq_len) long
    y: torch.Tensor  # (N,) long for "last", or (N, seq_len) long for "all"
    meta: dict[str, Any]


def exact_verifier(logits: torch.Tensor, targets: torch.Tensor, readout_mode: str) -> torch.Tensor:
    """Return boolean tensor of shape (N,) indicating strict exact match per example."""
    preds = logits.argmax(dim=-1)
    if readout_mode == "last":
        return preds == targets
    return (preds == targets).all(dim=-1)


def cell_accuracy(logits: torch.Tensor, targets: torch.Tensor, readout_mode: str) -> float:
    preds = logits.argmax(dim=-1)
    return float((preds == targets).float().mean().item())


def paired_recovery_corruption(before_ok: torch.Tensor, after_ok: torch.Tensor) -> dict[str, Any]:
    """Compute strict paired wrong->correct (recovery) and correct->wrong (corruption) counts & rates."""
    if before_ok.shape != after_ok.shape or before_ok.dtype != torch.bool or after_ok.dtype != torch.bool:
        raise ValueError("Expected matching boolean tensors")
    n = int(before_ok.numel())
    recovered = int((~before_ok & after_ok).sum().item())
    corrupted = int((before_ok & ~after_ok).sum().item())
    before_n = int(before_ok.sum().item())
    after_n = int(after_ok.sum().item())
    assert after_n - before_n == recovered - corrupted
    return {
        "n": n,
        "before_correct": before_n,
        "after_correct": after_n,
        "before_acc": before_n / max(n, 1),
        "after_acc": after_n / max(n, 1),
        "delta_acc": (after_n - before_n) / max(n, 1),
        "recovered_count": recovered,
        "corrupted_count": corrupted,
        "recovery_rate": recovered / max(n, 1),
        "corruption_rate": corrupted / max(n, 1),
        "gross_corruption_on_clean": corrupted / max(before_n, 1) if before_n > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 1. Pointer Chasing Gym
# ---------------------------------------------------------------------------
def generate_pointer_chasing(
    root_id: str,
    seed: int,
    n_samples: int = 256,
    steps: int = 4,
    table_size: int = 8,
    variant: str = "clean",
    example_offset: int = 0,
) -> GymDataset:
    """Table T[0..M-1] + start pointer p_0; target is p_r where p_{t+1} = perm[T[p_t]].

    Each root has a root-specific cyclic/bijection offset `perm` so independent roots
    represent genuinely distinct trained worlds.
    `variant="repair"` introduces a localized world rule update (swapping 2 target slots in `perm`)
    or deeper hop count to test selective circuit repair without corrupting unchanged slots!
    """
    world_rng = np.random.default_rng(seed)
    perm = world_rng.permutation(table_size).astype(np.int64)
    if variant == "repair":
        # Localized 2-slot rule perturbation in the pointer world (affects paths visiting slots 0 or 1)
        perm = perm.copy()
        perm[0], perm[1] = perm[1], perm[0]
    elif variant == "wrong_task":
        perm = world_rng.permutation(table_size).astype(np.int64)

    ex_rng = np.random.default_rng(seed + 100003 + example_offset * 997)
    # Sequence: [T[0], T[1], ..., T[M-1], start_p] (length M + 1 = 9)
    tables = ex_rng.integers(0, table_size, size=(n_samples, table_size), dtype=np.int64)
    starts = ex_rng.integers(0, table_size, size=(n_samples, 1), dtype=np.int64)
    x_np = np.concatenate([tables, starts], axis=1)

    p = starts[:, 0].copy()
    for _ in range(steps):
        p = perm[tables[np.arange(n_samples), p]]

    return GymDataset(
        task="pointer_chasing",
        root_id=root_id,
        seed=seed,
        vocab_size=table_size,
        seq_len=table_size + 1,
        out_classes=table_size,
        readout_mode="last",
        steps=steps,
        x=torch.from_numpy(x_np).long(),
        y=torch.from_numpy(p).long(),
        meta={"table_size": table_size, "perm": perm.tolist(), "variant": variant},
    )


# ---------------------------------------------------------------------------
# 2. Modular Arithmetic Recurrence Gym
# ---------------------------------------------------------------------------
def generate_modular_arithmetic(
    root_id: str,
    seed: int,
    n_samples: int = 256,
    steps: int = 4,
    modulus: int = 11,
    variant: str = "clean",
    example_offset: int = 0,
) -> GymDataset:
    """Iterated modular recurrence: s_{t+1} = (a * s_t + b * c_t + bias_root) mod P over `steps`.

    Input sequence: [s_0, a, b, c_0, c_1, c_2, c_3, marker] (len 8); c_t wraps mod 4 for steps > 4.
    """
    world_rng = np.random.default_rng(seed)
    bias_root = int(world_rng.integers(1, modulus))
    mult_root = int(world_rng.integers(1, modulus))
    if variant == "repair":
        bias_root = (bias_root + 1) % modulus
    elif variant == "wrong_task":
        bias_root = (bias_root + 5) % modulus
        mult_root = (mult_root % (modulus - 1)) + 1

    ex_rng = np.random.default_rng(seed + 200003 + example_offset * 997)
    s0 = ex_rng.integers(0, modulus, size=(n_samples,), dtype=np.int64)
    a = ex_rng.integers(1, modulus, size=(n_samples,), dtype=np.int64)
    b = ex_rng.integers(0, modulus, size=(n_samples,), dtype=np.int64)
    c = ex_rng.integers(0, modulus, size=(n_samples, 4), dtype=np.int64)
    marker = np.full((n_samples, 1), min(steps, modulus - 1), dtype=np.int64)
    x_np = np.concatenate([s0[:, None], a[:, None], b[:, None], c, marker], axis=1)

    s = s0.copy()
    for t in range(steps):
        s = (a * s + mult_root * b * c[:, t % 4] + bias_root) % modulus

    return GymDataset(
        task="modular_arithmetic",
        root_id=root_id,
        seed=seed,
        vocab_size=modulus,
        seq_len=8,
        out_classes=modulus,
        readout_mode="last",
        steps=steps,
        x=torch.from_numpy(x_np).long(),
        y=torch.from_numpy(s).long(),
        meta={"modulus": modulus, "bias_root": bias_root, "mult_root": mult_root, "variant": variant},
    )


# ---------------------------------------------------------------------------
# 3. Boolean World Repair Gym
# ---------------------------------------------------------------------------
def generate_boolean_world_repair(
    root_id: str,
    seed: int,
    n_samples: int = 256,
    steps: int = 4,
    width: int = 8,
    variant: str = "clean",
    example_offset: int = 0,
) -> GymDataset:
    """8-bit recurrent Boolean world automaton (cyclic 3-neighbor nonlinear Boolean rule per cell).

    Input: 8 binary cells (0/1). Output: exact 8-bit world state after `steps` recurrent ticks.
    `variant="repair"` flips one entry of the 8-entry truth table (localized world law repair).
    """
    world_rng = np.random.default_rng(seed)
    # Pick a non-trivial balanced 3-input Boolean truth table (4 ones, 4 zeros)
    tt = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    world_rng.shuffle(tt)
    if variant == "repair":
        tt = tt.copy()
        tt[3] = 1 - tt[3]
    elif variant == "wrong_task":
        tt = 1 - tt

    ex_rng = np.random.default_rng(seed + 300007 + example_offset * 997)
    state = ex_rng.integers(0, 2, size=(n_samples, width), dtype=np.int64)
    x_np = state.copy()
    cur = state.copy()
    for _ in range(steps):
        left = np.roll(cur, 1, axis=1)
        right = np.roll(cur, -1, axis=1)
        idx = (left << 2) | (cur << 1) | right
        cur = tt[idx]

    return GymDataset(
        task="boolean_world_repair",
        root_id=root_id,
        seed=seed,
        vocab_size=2,
        seq_len=width,
        out_classes=2,
        readout_mode="all",
        steps=steps,
        x=torch.from_numpy(x_np).long(),
        y=torch.from_numpy(cur).long(),
        meta={"width": width, "truth_table": tt.tolist(), "variant": variant},
    )


# ---------------------------------------------------------------------------
# 4. Storyworld State Transitions Gym
# ---------------------------------------------------------------------------
def generate_storyworld_transitions(
    root_id: str,
    seed: int,
    n_samples: int = 256,
    steps: int = 4,
    n_states: int = 8,
    n_events: int = 4,
    variant: str = "clean",
    example_offset: int = 0,
) -> GymDataset:
    """Finite-state Storyworld automaton: initial world state s_0 + event tape e_0..e_7.

    Transition table T_root[state, event] -> next_state. After `steps` turns (wrapping event tape),
    predict final world state s_r. `variant="repair"` updates one narrative law T_root[0, 0].
    """
    world_rng = np.random.default_rng(seed)
    trans = world_rng.integers(0, n_states, size=(n_states, n_events), dtype=np.int64)
    # Ensure non-constant transitions
    for st in range(n_states):
        if len(set(trans[st].tolist())) < 2:
            trans[st, 0] = (st + 1) % n_states
    if variant == "repair":
        trans = trans.copy()
        trans[0, 0] = (trans[0, 0] + 1) % n_states
        trans[1, 1] = (trans[1, 1] + 1) % n_states
    elif variant == "wrong_task":
        trans = world_rng.integers(0, n_states, size=(n_states, n_events), dtype=np.int64)

    ex_rng = np.random.default_rng(seed + 400009 + example_offset * 997)
    s0 = ex_rng.integers(0, n_states, size=(n_samples, 1), dtype=np.int64)
    events = ex_rng.integers(0, n_events, size=(n_samples, 8), dtype=np.int64)
    # Token encoding: state token in [0..7], event tokens shifted to [8..11]
    x_np = np.concatenate([s0, events + n_states], axis=1)

    s = s0[:, 0].copy()
    for t in range(steps):
        s = trans[s, events[:, t % 8]]

    return GymDataset(
        task="storyworld_transitions",
        root_id=root_id,
        seed=seed,
        vocab_size=n_states + n_events,
        seq_len=9,
        out_classes=n_states,
        readout_mode="last",
        steps=steps,
        x=torch.from_numpy(x_np).long(),
        y=torch.from_numpy(s).long(),
        meta={"n_states": n_states, "n_events": n_events, "variant": variant},
    )


# ---------------------------------------------------------------------------
# 5. Synthetic 4x4 Sudoku Gym (Exact Constraint Satisfaction)
# ---------------------------------------------------------------------------
def _all_valid_4x4_sudokus() -> list[np.ndarray]:
    boards: list[np.ndarray] = []
    grid = np.zeros((4, 4), dtype=np.int64)

    def backtrack(pos: int) -> None:
        if pos == 16:
            boards.append(grid.copy().reshape(16))
            return
        r, c = divmod(pos, 4)
        br, bc = (r // 2) * 2, (c // 2) * 2
        used = set(grid[r, :]) | set(grid[:, c]) | set(grid[br : br + 2, bc : bc + 2].reshape(-1))
        for val in (1, 2, 3, 4):
            if val not in used:
                grid[r, c] = val
                backtrack(pos + 1)
                grid[r, c] = 0

    backtrack(0)
    return boards


_SUDOKU4_CACHE: np.ndarray | None = None


def generate_sudoku_4x4(
    root_id: str,
    seed: int,
    n_samples: int = 256,
    steps: int = 4,
    n_blanks: int = 5,
    variant: str = "clean",
    example_offset: int = 0,
) -> GymDataset:
    """4x4 Sudoku with root-specific digit/board mapping and guaranteed unique-solution verifier.

    Tokens: 0 = blank, 1..4 = given digits. Targets: 0..3 (representing digits 1..4) at all 16 cells.
    `variant="repair"` increases blank difficulty (`n_blanks + 3 = 8` blanks, guaranteed unique solution,
    requiring deeper multi-step constraint propagation) while `variant="wrong_task"` permutes target digits.
    """
    global _SUDOKU4_CACHE
    if _SUDOKU4_CACHE is None:
        _SUDOKU4_CACHE = np.stack(_all_valid_4x4_sudokus(), axis=0)  # (288, 16)
    all_boards = _SUDOKU4_CACHE

    world_rng = np.random.default_rng(seed)
    order = world_rng.permutation(len(all_boards))
    digit_perm = world_rng.permutation(4) + 1
    target_blanks = n_blanks + (3 if variant == "repair" else 0)
    wrong_perm = np.roll(np.arange(4), 1)

    ex_rng = np.random.default_rng(seed + 500009 + example_offset * 997)
    xs, ys = [], []
    for i in range(n_samples):
        base = all_boards[int(order[i % len(order)])]
        sol = digit_perm[base - 1]  # values in 1..4
        q = sol.copy()
        # Dig cells while strictly guaranteeing unique solution among all 288 valid 4x4 boards
        pos_order = ex_rng.permutation(16)
        blanks_done = 0
        for pos in pos_order:
            if blanks_done >= target_blanks:
                break
            saved = q[pos]
            q[pos] = 0
            # Vectorized exact uniqueness check across all 288 valid 4x4 boards (~5 microseconds!)
            n_match = int(np.sum(np.all((all_boards == q) | (q == 0), axis=1)))
            if n_match == 1:
                blanks_done += 1
            else:
                q[pos] = saved
        xs.append(q)
        y_row = sol - 1  # classes 0..3
        if variant == "wrong_task":
            y_row = wrong_perm[y_row]
        ys.append(y_row)

    return GymDataset(
        task="sudoku_4x4",
        root_id=root_id,
        seed=seed,
        vocab_size=5,
        seq_len=16,
        out_classes=4,
        readout_mode="all",
        steps=steps,
        x=torch.from_numpy(np.stack(xs)).long(),
        y=torch.from_numpy(np.stack(ys)).long(),
        meta={"n_blanks": target_blanks, "unique_solution_guaranteed": True, "variant": variant},
    )


def generate_gym_dataset(
    task: str,
    root_id: str,
    seed: int,
    n_samples: int = 256,
    steps: int = 4,
    variant: str = "clean",
    example_offset: int = 0,
) -> GymDataset:
    if task == "pointer_chasing":
        return generate_pointer_chasing(root_id, seed, n_samples=n_samples, steps=steps, variant=variant, example_offset=example_offset)
    if task == "modular_arithmetic":
        return generate_modular_arithmetic(root_id, seed, n_samples=n_samples, steps=steps, variant=variant, example_offset=example_offset)
    if task == "boolean_world_repair":
        return generate_boolean_world_repair(root_id, seed, n_samples=n_samples, steps=steps, variant=variant, example_offset=example_offset)
    if task == "storyworld_transitions":
        return generate_storyworld_transitions(root_id, seed, n_samples=n_samples, steps=steps, variant=variant, example_offset=example_offset)
    if task == "sudoku_4x4":
        return generate_sudoku_4x4(root_id, seed, n_samples=n_samples, steps=steps, variant=variant, example_offset=example_offset)
    raise ValueError(f"Unknown gym task: {task!r}")


# ---------------------------------------------------------------------------
# 6. Fresh 9x9 Sudoku Generator for Native 7M TRM (Collision-Audited)
# ---------------------------------------------------------------------------
def _solve_9x9_count(grid: list[int], limit: int = 2) -> tuple[int, list[int] | None]:
    """Exact MRV backtracking 9x9 Sudoku solver returning (solution_count <= limit, first_solution)."""
    rows = [0] * 9
    cols = [0] * 9
    boxes = [0] * 9
    empties = []
    for idx, val in enumerate(grid):
        if val == 0:
            empties.append(idx)
        else:
            bit = 1 << val
            r, c = divmod(idx, 9)
            b = (r // 3) * 3 + (c // 3)
            if (rows[r] | cols[c] | boxes[b]) & bit:
                return 0, None
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit

    sols = 0
    first_sol: list[int] | None = None
    work = list(grid)

    def dfs(rem: list[int]) -> None:
        nonlocal sols, first_sol
        if sols >= limit:
            return
        if not rem:
            sols += 1
            if first_sol is None:
                first_sol = list(work)
            return
        best_i = -1
        best_cands = 0
        best_cnt = 10
        for i, idx in enumerate(rem):
            r, c = divmod(idx, 9)
            b = (r // 3) * 3 + (c // 3)
            cands = 0x3FE & ~(rows[r] | cols[c] | boxes[b])
            cnt = cands.bit_count()
            if cnt == 0:
                return
            if cnt < best_cnt:
                best_cnt = cnt
                best_i = i
                best_cands = cands
                if cnt == 1:
                    break
        idx = rem[best_i]
        nxt_rem = rem[:best_i] + rem[best_i + 1 :]
        r, c = divmod(idx, 9)
        b = (r // 3) * 3 + (c // 3)
        cands = best_cands
        while cands:
            bit = cands & -cands
            cands ^= bit
            val = bit.bit_length() - 1
            work[idx] = val
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            dfs(nxt_rem)
            rows[r] ^= bit
            cols[c] ^= bit
            boxes[b] ^= bit
            work[idx] = 0
            if sols >= limit:
                return

    dfs(empties)
    return sols, first_sol


def generate_fresh_9x9_sudoku_puzzles(
    n_puzzles: int = 16,
    clues: int = 30,
    seed: int = 2026121199,
    exclude_questions: set[str] | None = None,
) -> list[dict[str, str]]:
    """Generate fresh unique-solution 9x9 Sudoku puzzles (never touching sealed ARG-03 test.jsonl)."""
    rng = np.random.default_rng(seed)
    excluded = set(exclude_questions or ())
    # Base canonical valid 9x9 Latin-box pattern
    base = np.array(
        [[(r * 3 + r // 3 + c) % 9 + 1 for c in range(9)] for r in range(9)],
        dtype=np.int64,
    )
    puzzles: list[dict[str, str]] = []
    seen_q: set[str] = set()
    attempts = 0
    while len(puzzles) < n_puzzles and attempts < n_puzzles * 40:
        attempts += 1
        # Random valid Sudoku automorphism: permute digits, bands, stacks, rows within bands, cols within stacks
        g = base.copy()
        dperm = rng.permutation(9) + 1
        g = dperm[g - 1]
        row_ord = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
        col_ord = np.concatenate([s * 3 + rng.permutation(3) for s in rng.permutation(3)])
        g = g[row_ord][:, col_ord]
        if rng.random() < 0.5:
            g = g.T
        sol_list = g.reshape(81).tolist()
        q_list = list(sol_list)
        # Dig cells while preserving unique solution
        positions = rng.permutation(81).tolist()
        target_blanks = 81 - clues
        blanks = 0
        for pos in positions:
            if blanks >= target_blanks:
                break
            saved = q_list[pos]
            q_list[pos] = 0
            cnt, _ = _solve_9x9_count(q_list, limit=2)
            if cnt == 1:
                blanks += 1
            else:
                q_list[pos] = saved
        q_str = "".join("." if v == 0 else str(v) for v in q_list)
        a_str = "".join(str(v) for v in sol_list)
        if q_str in excluded or q_str in seen_q:
            continue
        seen_q.add(q_str)
        puzzles.append(
            {
                "id": f"BPD-THETA-02-sudoku9-{len(puzzles):03d}",
                "question": q_str,
                "answer": a_str,
                "clues": str(81 - blanks),
            }
        )
    return puzzles
