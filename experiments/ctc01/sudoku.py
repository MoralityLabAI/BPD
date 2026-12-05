"""Fresh Sudoku traces with task validity independent of fixed-point validity.

The 9x9 transition reuses LoopScope's synchronous naked/hidden-single rule.
All puzzles are newly generated; this module never opens historical datasets.
Explicit trace construction is charged as preprocessing because it executes
the propagation trajectory before the distribution solvers see its matrix.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import time

import numpy as np

from mechinterp.loopscope02.scripts.sudoku_prop import (
    is_valid_solution as valid9,
    trace_propagation as trace9,
)


def units(size: int, box: int) -> list[tuple[int, ...]]:
    rows = [tuple(r * size + c for c in range(size)) for r in range(size)]
    cols = [tuple(r * size + c for r in range(size)) for c in range(size)]
    boxes = [tuple((r + dr) * size + c + dc
                   for dr in range(box) for dc in range(box))
             for r in range(0, size, box) for c in range(0, size, box)]
    return rows + cols + boxes


UNITS4 = units(4, 2)
PEERS4 = [set().union(*(set(u) for u in UNITS4 if i in u)) - {i}
          for i in range(16)]


def valid4(board: tuple[int, ...], givens: tuple[int, ...]) -> bool:
    return (len(board) == 16 and all(1 <= x <= 4 for x in board)
            and all(not g or g == b for g, b in zip(givens, board))
            and all(set(board[i] for i in u) == {1, 2, 3, 4} for u in UNITS4))


@lru_cache(maxsize=1)
def all_solutions4() -> tuple[tuple[int, ...], ...]:
    """Exhaustively enumerate the 4x4 domain using independent backtracking."""
    found: list[tuple[int, ...]] = []
    board = [0] * 16

    def visit(i: int) -> None:
        if i == 16:
            found.append(tuple(board))
            return
        for d in sorted({1, 2, 3, 4} - {board[j] for j in PEERS4[i]}):
            board[i] = d
            visit(i + 1)
        board[i] = 0

    visit(0)
    return tuple(found)


def step4(board: tuple[int, ...]) -> tuple[int, ...]:
    candidates = {i: {1, 2, 3, 4} - {board[j] for j in PEERS4[i]}
                  for i, d in enumerate(board) if d == 0}
    assigns = {i: next(iter(c)) for i, c in candidates.items() if len(c) == 1}
    for u in UNITS4:
        for d in {1, 2, 3, 4} - {board[i] for i in u}:
            possible = [i for i in u if i in candidates and d in candidates[i]]
            if len(possible) == 1:
                if possible[0] in assigns and assigns[possible[0]] != d:
                    raise ValueError("conflicting singles in generated puzzle")
                assigns[possible[0]] = d
    nxt = list(board)
    for i, d in assigns.items():
        nxt[i] = d
    return tuple(nxt)


def trace4(board: tuple[int, ...]) -> tuple[tuple[int, ...], ...]:
    states = [board]
    for _ in range(17):
        nxt = step4(states[-1])
        if nxt == states[-1]:
            return tuple(states)
        states.append(nxt)
    raise RuntimeError("monotone 4x4 propagation exceeded its finite bound")


def solution9(rng: np.random.Generator) -> tuple[int, ...]:
    bands, stacks = rng.permutation(3), rng.permutation(3)
    rows = [3 * int(b) + int(r) for b in bands for r in rng.permutation(3)]
    cols = [3 * int(b) + int(c) for b in stacks for c in rng.permutation(3)]
    digits = rng.permutation(np.arange(1, 10))
    return tuple(int(digits[(3 * r + r // 3 + c) % 9]) for r in rows for c in cols)


def make_sudoku_cases(split: str, roots_per_family: int = 16, n: int = 32) -> list:
    from .finite import FiniteCase

    split_index = {"train": 0, "dev": 1, "development": 1, "test": 2,
                   "evaluation": 2, "heldout": 2, "eval": 2}.get(split)
    if split_index is None:
        raise ValueError(f"unknown Sudoku split {split!r}")
    started = time.perf_counter()
    solutions = all_solutions4()
    enum_time = time.perf_counter() - started
    cases, seen = [], set()
    for root in range(roots_per_family):
        rng = np.random.default_rng(8452000 + split_index * 10000 + root)
        size = 4 if root % 2 == 0 else 9
        count = (3 if root % 4 == 0 else 9) if size == 4 else (18 if root % 4 == 1 else 48)
        build_started = time.perf_counter()
        for attempt in range(10000):
            solution = solutions[int(rng.integers(len(solutions)))] if size == 4 else solution9(rng)
            keep = set(map(int, rng.choice(size * size, count, replace=False)))
            board = tuple(d if i in keep else 0 for i, d in enumerate(solution))
            digest = hashlib.sha256(bytes([size]) + bytes(board)).hexdigest()
            # A content-level split rule prevents identical puzzles crossing splits.
            if int(digest[:12], 16) % 3 != split_index or digest in seen:
                continue
            if size == 4:
                states = trace4(board)
                validator = valid4
                completions = sum(all(not g or g == d for g, d in zip(board, s))
                                  for s in solutions)
                assert completions > 0 and valid4(solution, board)
            else:
                trace = trace9("".join(str(x) for x in board))
                states = trace.rounds_grids
                validator = valid9
                completions = None
                assert valid9(solution, board)
            if len(states) > n:
                continue
            break
        else:
            raise RuntimeError("Sudoku generation exhausted its deterministic search budget")
        seen.add(digest)
        terminal = len(states) - 1
        # Unused padding states are copies of the terminal board.
        expanded = list(states) + [states[-1]] * (n - len(states))
        P = np.zeros((n, n))
        for i in range(n):
            P[min(i + 1, terminal), i] = 1
        p0 = np.zeros(n)
        p0[0] = 1
        target = np.zeros(n)
        target[terminal] = 1
        correct = np.array([float(validator(s, board)) for s in expanded])
        solved = bool(correct[terminal])
        cases.append(FiniteCase(
            case_id=f"sudoku-{split}-{root:03d}", family="sudoku", split=split,
            P=P, p0=p0, target=target, correct_mask=correct,
            metadata={
                "root_id": f"sudoku-{split}-{root:03d}",
                "seed": 8452000 + split_index * 10000 + root,
                "size": size, "clues": count, "puzzle": list(board),
                "puzzle_sha256": digest, "solution_witness": list(solution),
                "solution_count_exact": completions,
                "uniqueness_status": ("unique" if completions == 1 else "multiple")
                if completions is not None else "unchecked; valid witness supplied",
                "propagation_states": [list(s) for s in states],
                "terminal_solved": solved, "terminal_unfilled": states[-1].count(0),
                "propagation_calls_preprocessing": len(states),
                "matrix_materialization_includes_full_trajectory": True,
                "preprocessing_seconds": time.perf_counter() - build_started,
                "shared_4x4_enumeration_seconds": enum_time,
                "shared_4x4_solutions": len(solutions),
                "generation_attempts": attempt + 1,
                "target_provenance": "monotone propagation trace plus direct valid-board verifier",
                "transition_provenance": "LoopScope02 synchronous singles for 9x9; generalized finite rule for 4x4",
                "task_success_rule": "any completed board satisfying every row, column, box and given",
                "access_model": "explicit orbit matrix; preprocessing already executes propagation"
            }))
    return cases
