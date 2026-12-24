#!/usr/bin/env python3
"""Export self-contained, unique-solution benign 4x4 Sudoku fixture for BLC-14.

Reads existing `sudoku4.jsonl` from LoopedTransformers (or verifies existing fixture),
certifies unique solutions via `experiments.ctc01.sudoku.all_solutions4`, deduplicates
by exact puzzle string, and writes a compact, path-scrubbed JSON fixture partitioned
deterministically across 64 strictly disjoint roots (3,840 unique puzzles = 64 x 60).
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
from experiments.ctc01.sudoku import all_solutions4, trace4, valid4  # noqa: E402


DEFAULT_SOURCE = (
    Path.home()
    / "OneDrive"
    / "Documents"
    / "GitHub"
    / "LoopedTransformers"
    / "experiments"
    / "recurrence_monitorability_v0"
    / "datasets"
    / "validation"
    / "sudoku4.jsonl"
)
OUT_PATH = Path(__file__).resolve().parent / "fixtures" / "sudoku4_benign_64roots.json"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_fixture(source: Path = DEFAULT_SOURCE, out_path: Path = OUT_PATH) -> dict:
    raw = source.read_bytes()
    source_sha = sha256_bytes(raw)
    sols = all_solutions4()

    seen: set[str] = set()
    by_rounds: dict[int, list[dict]] = {1: [], 2: []}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        puz = tuple(int(v) for v in row["semantic"]["puzzle"])
        p_str = "".join(str(v) for v in puz)
        if p_str in seen:
            continue
        seen.add(p_str)
        matches = [s for s in sols if all(not g or g == d for g, d in zip(puz, s))]
        if len(matches) != 1:
            continue
        sol = matches[0]
        assert valid4(sol, puz)
        tr = trace4(puz)
        rd = len(tr) - 1
        bucket = 2 if rd >= 2 else 1
        by_rounds[bucket].append(
            {
                "puzzle": p_str,
                "solution": "".join(str(v) for v in sol),
                "rounds": rd,
                "clues": sum(1 for v in puz if v != 0),
            }
        )

    rng = random.Random(2026122414)
    rng.shuffle(by_rounds[1])
    rng.shuffle(by_rounds[2])

    # 64 roots x 60 unique puzzles = 3,840 puzzles.
    # Each root gets 15 round-2 puzzles + 45 round-1 puzzles = 60 puzzles
    # Split per root: 28 train (7 r2 + 21 r1), 16 obs_fit (4 r2 + 12 r1), 16 eval (4 r2 + 12 r1).
    n_roots = 64
    assert len(by_rounds[2]) >= n_roots * 15, f"need {n_roots * 15} r2, got {len(by_rounds[2])}"
    assert len(by_rounds[1]) >= n_roots * 45, f"need {n_roots * 45} r1, got {len(by_rounds[1])}"

    roots = []
    used_check: set[str] = set()
    i1, i2 = 0, 0
    for r in range(n_roots):
        r_train = by_rounds[2][i2 : i2 + 7] + by_rounds[1][i1 : i1 + 21]
        i2 += 7
        i1 += 21
        r_fit = by_rounds[2][i2 : i2 + 4] + by_rounds[1][i1 : i1 + 12]
        i2 += 4
        i1 += 12
        r_eval = by_rounds[2][i2 : i2 + 4] + by_rounds[1][i1 : i1 + 12]
        i2 += 4
        i1 += 12
        rng_r = random.Random(2026122414 + r)
        rng_r.shuffle(r_train)
        rng_r.shuffle(r_fit)
        rng_r.shuffle(r_eval)
        for item in r_train + r_fit + r_eval:
            assert item["puzzle"] not in used_check
            used_check.add(item["puzzle"])
        roots.append(
            {
                "root_id": f"sudoku4_root_{r:02d}",
                "seed": 20261400 + r,
                "train": r_train,
                "obs_fit": r_fit,
                "eval": r_eval,
            }
        )

    payload = {
        "schema": "blc14.sudoku4_benign_fixture.v1",
        "source_dataset": "MoralityLabAI/LoopedTransformers:experiments/recurrence_monitorability_v0/datasets/validation/sudoku4.jsonl",
        "source_sha256": source_sha,
        "exact_unique_solution_certified": True,
        "verifier": "experiments.ctc01.sudoku.all_solutions4",
        "n_roots": n_roots,
        "total_unique_puzzles": len(used_check),
        "cross_root_overlap": 0,
        "cross_split_overlap": 0,
        "per_root_counts": {"train": 28, "obs_fit": 16, "eval": 16},
        "roots": roots,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(
        f"Wrote {out_path.name}: {n_roots} roots, {len(used_check)} unique puzzles, "
        f"size={out_path.stat().st_size} bytes, source_sha256={source_sha[:16]}..."
    )
    return payload


if __name__ == "__main__":
    build_fixture()
