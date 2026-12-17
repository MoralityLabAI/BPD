"""Run additional split-isolated BLC-08 development and training panels."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import run
from analyze import USAGE_KEYS, boundary_answer, read_lines, sum_complete


BUDGET = 2048
TRAIN_SEED = 202612052800
DEV_ARMS = ("full", "chunk_2", "chunk", "chunk_8", "chunk_reallocate", "chunk_adaptive")
COMPARISONS = tuple((arm, "chunk") for arm in DEV_ARMS if arm != "chunk") + (
    ("chunk_adaptive", "chunk_reallocate"), ("chunk_adaptive", "full"),
)
FIXED = {"full": 16, "chunk_2": 2, "chunk": 4, "chunk_8": 8}
ROOTS = 8


def train_cases():
    for root in range(TRAIN_SEED, TRAIN_SEED + ROOTS):
        for depth in (8, 16):
            rng = random.Random(f"blc08:train:{root}:{depth}")
            while True:
                graph = [rng.sample(range(8), 8) for _ in range(depth)]
                graph_hash = run.digest(graph)
                if int(graph_hash, 16) % 10 < 8:
                    break
            yield dict(root=root, depth=depth, graph=graph, start=rng.randrange(8), graph_hash=graph_hash)


def dev_cases():
    return [case for case in run.cases(2 * ROOTS, (16,)) if case["root"] >= run.SEED + ROOTS]


class Journal:
    """Replay completed requests and retain interrupted requests as unknown failures."""

    def __init__(self, directory, config, backend):
        directory.mkdir(parents=True, exist_ok=True)
        self.calls = directory / "calls.jsonl"
        self.cells = directory / "cells.jsonl"
        saved = directory / "config.json"
        if saved.exists() and json.loads(saved.read_text()) != config:
            raise ValueError("checkpoint configuration changed")
        if not saved.exists():
            saved.write_text(json.dumps(config, indent=2) + "\n")
        for path in (self.calls, self.cells):
            if path.exists() and not path.read_bytes().endswith(b"\n"):
                if path.stat().st_size:
                    raise ValueError(f"checkpoint has a partial record: {path}")
        journal = read_lines(self.calls)
        self.started = {event["id"]: event for event in journal if event["event"] == "start"}
        self.ended = {event["id"]: event["response"] for event in journal if event["event"] == "end"}
        self.done = {cell["id"] for cell in read_lines(self.cells)}
        self.pace = backend == "inkling"
        self.transport = run.transport if self.pace else run.reference
        self.last = None

    def call(self, cell, index, task, cap):
        call_id = run.digest([cell, index])
        event = dict(event="start", id=call_id, cell=cell, task=task, cap=cap)
        if call_id in self.started:
            if event != self.started[call_id]:
                raise ValueError("resumed request differs from recorded request")
            response = self.ended.get(call_id, dict(status="error", answer=None, usage={}, stop=False,
                                                   latency_s=0., error="unknown_interrupted_attempt"))
        else:
            if self.pace and self.last is not None:
                time.sleep(max(0, 2 - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            run.append(self.calls, event)
            self.started[call_id] = event
            response = self.transport(task, cap)
            run.append(self.calls, dict(event="end", id=call_id, response=response))
            self.ended[call_id] = response
        return dict(response, task=task, cap=cap)


def evaluate(case, arm, call, reference):
    graph = case["graph"]
    node = case["start"]
    offset = 0
    inverse = arm == "train_inverse"
    chunk_size = len(graph) if inverse else FIXED.get(arm, 4)
    direction = "inverse" if inverse else "forward"
    allocate_slack = arm in ("chunk_reallocate", "chunk_adaptive")
    remaining = BUDGET
    planned = math.ceil(len(graph) / (2 if arm == "chunk_adaptive" else chunk_size))
    receipts = []
    failure = None
    while offset < len(graph):
        size = min(chunk_size, len(graph) - offset)
        if allocate_slack:
            cap = remaining * size // (len(graph) - offset)
        else:
            share, remainder = divmod(BUDGET, planned)
            cap = share + int(len(receipts) < remainder)
        if cap < 1:
            failure = "completion_budget_exhausted"
            break
        task = dict(direction=direction, node=node, rows=graph[offset:offset + size])
        response = call(len(receipts), task, cap)
        receipts.append(response)
        if response["status"] != "ok" or response["stop"]:
            failure = "forward_failure"
            break
        node = response["answer"]
        offset += size
        used = response["usage"].get("completion_tokens", 0 if reference else None)
        if used is None or used > cap:
            raise ValueError("invalid completion usage")
        if allocate_slack:
            remaining -= used
        if arm == "chunk_adaptive":
            if 10 * used <= 7 * cap:
                chunk_size = 8
            elif 10 * used >= 9 * cap:
                chunk_size = 2
            else:
                chunk_size = 4
    target = boundary_answer(dict(direction=direction, node=case["start"], rows=graph))
    usage = {key: sum_complete([call["usage"].get(key) for call in receipts]) for key in USAGE_KEYS}
    if usage["completion_tokens"] is not None and usage["completion_tokens"] > BUDGET:
        raise ValueError("solution exceeded completion budget")
    return dict(
        root=case["root"], depth=case["depth"], graph_hash=case["graph_hash"], arm=arm, budget=BUDGET,
        exact=failure is None and node == target, accepted=failure is None,
        answer=node if failure is None else None, target=target, failure=failure,
        stop=any(call["stop"] for call in receipts), calls=len(receipts), planned_calls=planned,
        assigned_cap=sum(item["cap"] for item in receipts), capped=sum(item.get("finish") == "length" for item in receipts),
        usage=usage, latency_s=sum(item["latency_s"] for item in receipts), receipts=receipts,
    )


def verifier_tasks():
    # Comparisons are paired on the candidate and block. The repeated forward
    # prompt has no candidate because its result is compared outside the model.
    for case in dev_cases():
        x = case["start"]
        rows = case["graph"][:4]
        true = boundary_answer(dict(direction="forward", node=x, rows=rows))
        false = (true + random.Random(f"verifier:{case['root']}").randint(1, 7)) % 8
        probes = [(cap, arm, label, y) for cap in (256, 512) for arm in ("repeat", "inverse")
                  for label, y in (("correct", true), ("wrong", false))]
        random.Random(f"verifier:order:{case['root']}").shuffle(probes)
        for cap, arm, label, candidate in probes:
            task = dict(direction="forward" if arm == "repeat" else "inverse",
                        node=x if arm == "repeat" else candidate, rows=rows)
            yield dict(root=case["root"], graph_hash=case["graph_hash"], arm=arm,
                       cap=cap, label=label, candidate=candidate, task=task,
                       accept_answer=candidate if arm == "repeat" else x)


def run_panel(args, config, checkpoint):
    if args.panel == "verifier":
        for probe in verifier_tasks():
            cell = run.digest([config, probe])
            if cell in checkpoint.done:
                continue
            response = checkpoint.call(cell, 0, probe["task"], probe["cap"])
            verdict = ("unavailable" if response["status"] != "ok" else
                       "accept" if response["answer"] == probe["accept_answer"] else "reject")
            run.append(checkpoint.cells, dict(probe, id=cell, verdict=verdict, response=response))
            if response["stop"]:
                return 2
        return 0

    if args.panel == "sham":
        for case in run.cases(ROOTS, (16,)):
            arm = "chunk_repeat"
            cell = run.digest([config, case["graph_hash"], arm, BUDGET])
            if cell in checkpoint.done:
                continue
            result = run.evaluate(case, arm, BUDGET,
                                  lambda task, cap, i: checkpoint.call(cell, i, task, cap))
            run.append(checkpoint.cells, dict(result, id=cell))
            if result["stop"]:
                return 2
        return 0

    cases = train_cases() if args.panel == "train" else dev_cases()
    for case in cases:
        arms = list(config["arms"])
        random.Random(f"blc08:{args.panel}:order:{case['root']}").shuffle(arms)
        for arm in arms:
            cell = run.digest([config, case["graph_hash"], arm, BUDGET])
            if cell in checkpoint.done:
                continue
            result = evaluate(case, arm, lambda i, task, cap: checkpoint.call(cell, i, task, cap),
                              args.backend == "reference")
            run.append(checkpoint.cells, dict(result, id=cell))
            if result["stop"]:
                return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=("size", "train", "verifier", "sham"), required=True)
    parser.add_argument("--backend", choices=("inkling", "reference"), default="reference")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.backend == "inkling" and not os.getenv("TINKER_API_KEY"):
        parser.error("Inkling requires TINKER_API_KEY")
    arms = {"size": list(DEV_ARMS), "sham": ["chunk_repeat"], "verifier": ["repeat", "inverse"],
            "train": ["chunk", "train_inverse"]}
    config = dict(
        panel=args.panel, backend=args.backend, roots=ROOTS, model=run.MODEL, caps=[BUDGET],
        depths=[8, 16] if args.panel == "train" else [16],
        arms=arms[args.panel],
        comparisons=[list(pair) for pair in COMPARISONS] if args.panel == "size" else [],
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        transport_sha256=hashlib.sha256(Path(run.__file__).read_bytes()).hexdigest(),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = Journal(args.out, config, args.backend)
        status = run_panel(args, config, journal)
    counts = Counter("verifier" if args.panel == "verifier" else row["arm"] for row in read_lines(journal.cells))
    print(json.dumps(dict(panel=args.panel, attempts=len(journal.started), recorded=counts, exit=status)))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
