"""Schedule the frozen BLC-09B requests with one journal writer."""

import argparse
import fcntl
import hashlib
import json
import os
import random
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import transpose as gym


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def requests(config):
    for case in gym.registry(config["roots"], config["depths"]):
        grid = [(cap, arm) for cap in config["caps"] for arm in gym.ARMS]
        random.Random(f"order:{case['root']}:{case['depth']}").shuffle(grid)
        for cap, arm in grid:
            task, target = gym.task_for(case, arm)
            cid = gym.digest([config, case["graph_hash"], cap, arm])
            start = {"event": "start", "id": cid, "task": task, "cap": cap}
            score = {
                "id": cid,
                "root": case["root"],
                "depth": case["depth"],
                "graph_hash": case["graph_hash"],
                "inverse_hash": case["inverse_hash"],
                "cap": cap,
                "arm": arm,
                "target": target,
            }
            yield start, score


def evaluate(config, out, call, ceiling, workers, rps):
    journal, scores = out / "calls.jsonl", out / "scores.jsonl"
    records = gym.read_rows(journal)
    starts = {r["id"]: r for r in records if r["event"] == "start"}
    ends = {r["id"]: r["response"] for r in records if r["event"] == "end"}
    rows = gym.read_rows(scores)
    done = {r["id"] for r in rows}
    schedule = list(requests(config))
    planned = {start["id"]: (start, score) for start, score in schedule}
    if len(starts) > ceiling or not ends.keys() <= starts.keys() <= planned.keys():
        raise ValueError("journal or cumulative ceiling disagrees with the plan")
    if len(done) != len(rows) or not done <= starts.keys():
        raise ValueError("score identities disagree with the journal")

    def record(score, response):
        answer = response.get("answer")
        exact = (
            response["status"] == "ok"
            and type(answer) is int
            and answer == score["target"]
        )
        row = dict(score, exact=exact, response=response)
        gym.append(scores, row)
        rows.append(row)

    for cid, start in starts.items():
        expected, score = planned[cid]
        if start != expected:
            raise ValueError("journal request differs from the frozen plan")
        if cid not in done:
            response = ends.get(
                cid,
                {
                    "status": "error",
                    "answer": None,
                    "usage": {},
                    "error": "unknown_interrupted_attempt",
                    "stop": False,
                },
            )
            record(score, response)

    todo = iter(
        (start, score) for start, score in schedule if start["id"] not in starts
    )
    next_at = time.monotonic()
    halt = len(starts) >= ceiling
    pending = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while pending or not halt:
            ready = {future for future in pending if future.done()}
            for future in ready:
                score = pending.pop(future)
                response = future.result()
                gym.append(
                    journal, {"event": "end", "id": score["id"], "response": response}
                )
                record(score, response)
                halt |= bool(response.get("stop"))

            delay = max(0, next_at - time.monotonic())
            if not halt and len(pending) < workers and delay == 0:
                item = next(todo, None)
                if item is None or len(starts) >= ceiling:
                    halt = True
                    continue
                start, score = item
                gym.append(journal, start)
                starts[start["id"]] = start
                future = pool.submit(call, start["task"], start["cap"])
                pending[future] = score
                next_at = time.monotonic() + 1 / rps
            elif pending:
                timeout = delay if not halt and len(pending) < workers else None
                wait(pending, timeout=timeout, return_when=FIRST_COMPLETED)
            elif not halt:
                time.sleep(delay)

    summary = gym.report(rows, len(schedule), config["backend"])
    write_json(out / "summary.json", summary)
    pilot = gym.behavioral_pilot(rows, config["roots"])
    if pilot:
        write_json(out / "behavioral_pilot.json", pilot)
    print(
        json.dumps({key: value for key, value in summary.items() if key != "groups"}),
        flush=True,
    )
    return 0 if summary["complete"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", type=int, required=True)
    parser.add_argument(
        "--depths", nargs="+", type=int, choices=gym.DEPTHS, required=True
    )
    parser.add_argument(
        "--caps", nargs="+", type=int, choices=(*gym.CAPS, 2048), required=True
    )
    parser.add_argument("--max-requests", type=int, required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--rps", type=float, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.roots <= 64 and 1 <= args.workers <= 6 and 0 < args.rps <= 1):
        parser.error("invalid roots, concurrency or request rate")
    if not (
        len(set(args.depths)) == len(args.depths)
        and len(set(args.caps)) == len(args.caps)
    ):
        parser.error("grid dimensions must be unique")
    if args.max_requests <= 0 or not os.getenv("TINKER_API_KEY"):
        parser.error("free endpoint key and cumulative request ceiling required")
    source = Path(gym.__file__).resolve()
    call = gym.load_transport(source.parent.parent / "blc08" / "run.py")
    config = {
        "backend": "inkling",
        "seed": gym.SEED,
        "roots": args.roots,
        "depths": args.depths,
        "caps": args.caps,
        "model": gym.MODEL,
        "transport": gym.TRANSPORT_BLOB,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.out / "config.json"
        if path.exists() and json.loads(path.read_text()) != config:
            parser.error("campaign configuration differs")
        write_json(path, config)
        return evaluate(
            config, args.out, call, args.max_requests, args.workers, args.rps
        )


if __name__ == "__main__":
    raise SystemExit(main())
