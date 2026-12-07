"""Prospective root manifests and finite worker allocation for SGD-02."""

import hashlib
import json
import random
from pathlib import Path

from mechinterp.dark_fiber_gyms.sudoku_roster import delete_clues, generate_diverse_solution

FIT_SEEDS = (270_201_207, 270_202_207)
AUDIT = 270_203_207
SCREEN = 270_204_207
EVAL = 270_205_207
SCREEN_CLUES = (23, 24, 22, 25) * 8
ROOT_ATTEMPTS = 60
ARMS = ("expanded", "raw_rankmatched", "bpd4", "shuffled", "random",
        "full_gradient", "covariance", "no_op")


def digest_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def digest_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")
    temp.replace(path)


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def root(namespace, seed, i, clues):
    rng = random.Random(f"BPD-SGD-02:{namespace}:{seed}:{i}")
    record = {"id": f"sgd02-{namespace}-{seed}-{i:02}", "seed": seed, "namespace": namespace,
              "index": i, "clues": clues}
    for attempt in range(1, ROOT_ATTEMPTS + 1):
        target = generate_diverse_solution(rng)
        q = delete_clues(target, clues, rng)
        if q is not None:
            return record | {"attempts": attempt, "question": q, "solution": target,
                             "question_sha256": digest_text(q), "solution_sha256": digest_text(target)}
    return record | {"attempts": ROOT_ATTEMPTS, "failure": "unique-solution generation exhausted"}


def previous_contamination(receipts):
    ids, questions, solutions = set(), set(), set()

    def collect(item):
        if isinstance(item, dict):
            if "question_sha256" in item and "solution_sha256" in item:
                if "id" in item:
                    ids.add(item["id"])
                questions.add(item["question_sha256"])
                solutions.add(item["solution_sha256"])
            for value in item.values():
                collect(value)
        elif isinstance(item, list):
            for value in item:
                collect(value)

    for path in receipts.glob("*.json"):
        if path.name != "SHA256SUMS.json":
            collect(read_json(path))
    return ids, questions, solutions


def make_roster(parent_receipts):
    fits = {
        seed: [root(f"fit-{j}", seed, i, clues) for i, clues in enumerate((23, 24))]
        for j, seed in enumerate(FIT_SEEDS)
    }
    audits = [root("curvature-audit", AUDIT, i, clues) for i, clues in enumerate((23, 24))]
    screening = [
        root("screen", SCREEN, i, clues) | {"evaluation_id": f"sgd02-eval-{EVAL}-{i:02}",
                                           "evaluation_namespace_seed": EVAL}
        for i, clues in enumerate(SCREEN_CLUES)
    ]
    ids, qhashes, shashes = previous_contamination(parent_receipts)
    prior_sizes = {k: len(values) for k, values in zip(("ids", "questions", "solutions"),
                                                     (ids, qhashes, shashes))}
    for board in [*fits[FIT_SEEDS[0]], *fits[FIT_SEEDS[1]], *audits, *screening]:
        if "failure" in board:
            continue
        rid, q, s = board["id"], board["question_sha256"], board["solution_sha256"]
        if rid in ids or q in qhashes or s in shashes:
            raise ValueError(f"duplicate or previous-root overlap: {rid}")
        ids.add(rid)
        qhashes.add(q)
        shashes.add(s)
    return {"fit_roots": fits, "audit_roots": audits, "screening": screening,
            "prior_hashes_checked": prior_sizes,
            "evaluation_namespace": {"seed": EVAL, "assignment": "ordered clean-screen subset with shared source puzzle"},
            "fit_and_audit_contamination": "none"}


def pairs(rows):
    return [rows[i:i + 2] for i in range(0, len(rows), 2)]


def choose_assessment(screen_pool, clean):
    wrong = [r for r in screen_pool if r["id"] in clean and not clean[r["id"]]["correct"]]
    correct = [r for r in screen_pool if r["id"] in clean and clean[r["id"]]["correct"]]
    chosen = sorted([*wrong[:8], *correct[:4]], key=lambda r: r["index"])
    return [{"id": r["evaluation_id"], "screen_id": r["id"],
             "question_sha256": r["question_sha256"], "baseline_correct": clean[r["id"]]["correct"]}
            for r in chosen]


def allocate(tasks, workers=9):
    """Balance one two-root forward per task across bounded shards."""
    if not 1 <= workers <= 10:
        raise ValueError("invalid per-fit worker allocation")
    n = min(len(tasks), workers)
    return [tasks[i::n] for i in range(n)]
