"""Collect train-only suffix responses after controlled boundary-state corruption."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import run
from analyze import boundary_answer
from followup import Journal, train_cases


def true_boundary(case):
    return boundary_answer(dict(direction="forward", node=case["start"], rows=case["graph"][:-4]))


def wrong_boundary(case):
    return (true_boundary(case) + 1 + case["root"] % 7) % 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(panel="train_corruption", model=run.MODEL, backend="inkling",
                  train_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  transport_sha256=hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest())
    with (args.out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(args.out, config, "inkling")
        for case in train_cases():
            cell = run.digest([config, case["graph_hash"]])
            if cell in journal.done:
                continue
            task = dict(direction="forward", node=wrong_boundary(case), rows=case["graph"][-4:])
            cap = 2048 // (case["depth"] // 4)
            response = journal.call(cell, 0, task, cap)
            run.append(journal.cells, dict(id=cell, root=case["root"], graph_hash=case["graph_hash"],
                                           response=response))
            if response["stop"]:
                return 2
        print(json.dumps(dict(attempts=len(journal.started), completed=True)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
