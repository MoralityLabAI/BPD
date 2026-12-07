"""Prospective SGD-03 root generation using the existing Sudoku generator."""

import random

from mechinterp.bpd.experiments.bpd_sgd_02.design import (
    digest_file, digest_text, previous_contamination,
)
from mechinterp.dark_fiber_gyms import sudoku_roster

from .protocol import FITS

AUDIT_SEED = 270303207
SCREEN_SEED = 270304207
ASSESSMENT_SEED = 270305207
SCREEN_CLUES = (22, 23) * 16


def make_root(namespace, seed, index, clues):
    rng = random.Random(f"BPD-SGD-03:{namespace}:{seed}:{index}")
    row = {"id": f"sgd03-{namespace}-{seed}-{index:02}", "namespace": namespace, "seed": seed,
           "index": index, "clues": clues}
    for attempt in range(1, 61):
        solution = sudoku_roster.generate_diverse_solution(rng)
        puzzle = sudoku_roster.delete_clues(solution, clues, rng)
        if puzzle is not None:
            return row | {"attempts": attempt, "question": puzzle, "solution": solution,
                          "question_sha256": digest_text(puzzle), "solution_sha256": digest_text(solution)}
    return row | {"attempts": 60, "failure": "unique-solution construction exhausted"}


def make_roster(experiment):
    fit = {
        str(seed): [make_root(f"fit-{label}", seed, i, clues) for i, clues in enumerate((22, 23, 24))]
        for label, seed in zip(("a", "b"), FITS)
    }
    audit = [make_root("audit", AUDIT_SEED, i, clues) for i, clues in enumerate((22, 23))]
    screen = [
        make_root("screen", SCREEN_SEED, i, clues)
        | {"evaluation_id": f"sgd03-assessment-{ASSESSMENT_SEED}-{i:02}"}
        for i, clues in enumerate(SCREEN_CLUES)
    ]
    prior = [previous_contamination(experiment.with_name(name) / "receipts")
             for name in ("bpd_sgd_01", "bpd_sgd_02")]
    used = [set().union(*(p[i] for p in prior)) for i in range(3)]
    prior_counts = list(map(len, used))
    cohort = [*(r for group in fit.values() for r in group), *audit, *screen]
    for row in cohort:
        if "failure" in row:
            continue
        fields = (row["id"], row["question_sha256"], row["solution_sha256"])
        if any(value in group for group, value in zip(used, fields)):
            raise ValueError(f"overlapping development root at {row['id']}")
        for group, value in zip(used, fields):
            group.add(value)
    return {
        "fit": fit, "audit": audit, "screen": screen,
        "generator_sha256": digest_file(sudoku_roster.__file__),
        "prior_unique_ids_puzzles_solutions": prior_counts, "overlap": False,
        "assessment_seed": ASSESSMENT_SEED,
        "assessment_rule": "selected clean-screen outcomes are paired under their preallocated assessment identities",
    }


def select_assessment(roster, measured):
    valid = [row for row in roster if row["id"] in measured]
    wrong = [row for row in valid if not measured[row["id"]]["correct"]]
    clean = [row for row in valid if measured[row["id"]]["correct"]]
    return [{
        "id": row["evaluation_id"], "screen_id": row["id"],
        "question_sha256": row["question_sha256"], "solution_sha256": row["solution_sha256"],
        "baseline_correct": measured[row["id"]]["correct"],
        "baseline_prediction": measured[row["id"]]["prediction"],
        "stable_wrong_cells": measured[row["id"]]["stable_wrong_cells"],
    } for row in sorted(wrong[:8] + clean[:8], key=lambda row: row["index"])]
