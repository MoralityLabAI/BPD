"""Fill smoke transport coverage after a registered early checker rejection."""

import argparse
import json
import time
from pathlib import Path

import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("smoke", type=Path)
    args = parser.parse_args()
    directory = args.smoke
    cells = [json.loads(line) for line in (directory / "cells.jsonl").read_text().splitlines()]
    if len(cells) != 4 or any(cell["stop"] for cell in cells):
        parser.error("the registered smoke must finish without a transport stop")
    if any(len(call["usage"]) != 3 for cell in cells for call in cell["receipts"]):
        parser.error("the registered smoke must have complete provider token usage")
    missing = 11 - sum(cell["calls"] for cell in cells)
    if missing == 0:
        return 0
    inverse = next(cell for cell in cells if cell["arm"] == "chunk_inverse")
    if missing != 2 or inverse["calls"] != 2 or inverse["failure"] != "check_failure":
        parser.error("only the observed missing second inverse block is supported")
    first_forward = inverse["receipts"][0]
    if first_forward["answer"] != run.solve(first_forward["task"]):
        parser.error("the first proposal cannot seed diagnostic calls")
    case = next(run.cases(1, (8,)))
    node = first_forward["answer"]
    rows = case["graph"][4:]
    tail = directory / "transport-tail.jsonl"
    tail.touch(exist_ok=False)

    def probe(direction, supplied_node):
        task = dict(direction=direction, node=supplied_node, rows=rows)
        run.append(tail, dict(event="start", task=task, cap=512, diagnostic=True))
        receipt = run.transport(task, 512)
        run.append(tail, dict(event="end", response=receipt))
        return receipt

    forward = probe("forward", node)
    if forward["stop"]:
        return 2
    # A solver-supplied probe input, if needed, is transport coverage only.
    proposal = forward["answer"] if forward["status"] == "ok" else run.solve(
        dict(direction="forward", node=node, rows=rows))
    time.sleep(2)
    backward = probe("inverse", proposal)
    return 2 if backward["stop"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
