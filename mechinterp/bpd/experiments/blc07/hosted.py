"""Free-tier Inkling transport and resumable BLC-07 development campaign."""

import argparse
import json
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from tempfile import TemporaryFile

import runner

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ENDPOINT = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1/chat/completions"
SEED = 202612051200
TRAIN_SEED = 202612050800
EXTENSION_SEED = 202612051400
EXTENSION_DEPTHS = (8, 12, 16, 32)
COMPACT = (
    "Use a terse scratchpad of just the needed row lookups. "
    "Do not restate the problem, narrate, or recheck. "
)
DIRECT_ANSWER = {
    "direct_answer": "Decide directly. Give the answer without working through a trace."
}
STRATEGIES = {
    "direct": "Decide directly whether target is reached from start after all rows.",
    "forward_cot": "Trace forward from start one row at a time and compare the endpoint with target.",
    "backward_cot": "Trace backward from target one row at a time and compare the initial node with start.",
    "bidirectional": "Trace the prefix from start and invert the suffix from target. Compare the boundary nodes.",
}


class RateLimit:
    def __init__(self, requests_per_second):
        self.interval = 1 / requests_per_second
        self.next = 0
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.consecutive_429 = 0

    def admit(self):
        while not self.stop.is_set():
            with self.lock:
                now = time.monotonic()
                delay = self.next - now
                if delay <= 0:
                    self.next = now + self.interval
                    return True
            self.stop.wait(delay)
        return False

    def observe(self, status, retry_after):
        with self.lock:
            if status == 429:
                self.consecutive_429 += 1
                self.next = max(self.next, time.monotonic() + retry_after)
                if self.consecutive_429 >= 6 or retry_after > 180:
                    self.stop.set()
            elif status == 200:
                self.consecutive_429 = 0
            elif status in (401, 402, 403) or status == 2000:
                self.stop.set()


def retry_seconds(value):
    if value is None:
        return 15
    try:
        return max(1, int(value))
    except ValueError:
        try:
            return max(
                1, (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
            )
        except (ValueError, TypeError):
            return 15


def transport(prompt, limit):
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": 1024,
        "reasoning_effort": 0.1,
    }
    start = time.monotonic()
    stamp = datetime.now(UTC).isoformat()
    headers = (
        "Authorization: Bearer "
        + os.environ["TINKER_API_KEY"]
        + "\nContent-Type: application/json\n"
    )
    with TemporaryFile() as response_headers:
        proc = subprocess.run(
            [
                "curl",
                "--silent",
                "--show-error",
                "--max-time",
                "70",
                "--header",
                "@-",
                "--dump-header",
                f"/proc/self/fd/{response_headers.fileno()}",
                "--write-out",
                "\n%{http_code}",
                "--data-binary",
                json.dumps(payload),
                "--url",
                ENDPOINT,
            ],
            input=headers,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            pass_fds=(response_headers.fileno(),),
            check=False,
        )
        response_headers.seek(0)
        lines = response_headers.read().decode("iso-8859-1").splitlines()
    retry_after = next(
        (
            line.split(":", 1)[1].strip()
            for line in reversed(lines)
            if line.lower().startswith("retry-after:")
        ),
        None,
    )
    body, _, code = proc.stdout.rpartition("\n")
    status = int(code) if code.isdigit() else 0
    result = {
        "http_status": status,
        "body": body,
        "utc": stamp,
        "latency_s": time.monotonic() - start,
        "curl_status": proc.returncode,
        "stderr": proc.stderr,
        "retry_after": retry_after,
    }
    provider_status = status
    try:
        if proc.returncode or status != 200:
            raise ValueError("transport or HTTP error")
        response = json.loads(body)
        if response.get("model") != MODEL:
            provider_status = 2000
            raise ValueError("provider model identity mismatch")
        choice = response["choices"][0]
        message = choice["message"]
        result.update(
            content=message["content"],
            reasoning=message.get("reasoning_content"),
            finish=choice["finish_reason"],
            usage=response.get("usage", {}),
        )
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        result["error"] = str(exc)
    limit.observe(provider_status, retry_seconds(retry_after))
    return result


def case_registry():
    gym = runner.gym
    seen = set()
    training = {
        seed: gym.sample(seed, "train", 32, seen)
        for seed in range(TRAIN_SEED, TRAIN_SEED + 16)
    }
    development = {}
    for i in range(64):
        seed = SEED + i
        shallow = gym.sample(seed, "dev", 3, seen)[i % 3]
        deep = gym.sample(seed, "depth_dev", 2, seen)[i % 2]
        development[seed] = (shallow, deep)
    return training, development, seen


def base_row(case, q):
    return {
        "id": q["id"],
        "case_id": case["id"],
        "arm": q["arm"],
        "task": q["task"],
        "expected": q["expected"],
        "prompt": COMPACT + runner.prompt(q["task"]),
        "depth": len(case["graph"]),
        "graph_sha256": runner.gym.graph_hash(q["task"]["graph"]),
        "group_sha256": runner.gym.graph_hash(case["graph"]),
    }


def core_rows(cases):
    return [base_row(case, q) for case in cases for q in runner.requests([case])]


def comparison_rows(cases, index, strategies=STRATEGIES):
    rows = []
    for j, case in enumerate(cases):
        block = (
            index
            if len(cases) == len(EXTENSION_DEPTHS)
            else index // (3 if j == 0 else 2)
        )
        arm = "meet_yes" if (block + j) % 2 == 0 else "meet_no"
        q = next(q for q in runner.requests([case]) if q["arm"] == arm)
        base = base_row(case, q)
        for strategy, direction in strategies.items():
            row = dict(
                base,
                id=runner.digest([q["id"], strategy]),
                arm=strategy,
                expected={"match": q["expected"]["match"]},
            )
            row["prompt"] = (
                ("" if strategy == "direct_answer" else COMPACT)
                + "Each row is a permutation indexed from zero. Boundary counts applied rows. "
                + direction
                + ' Return only JSON {"match": boolean}.\n'
                + json.dumps(q["task"], separators=(",", ":"))
            )
            rows.append(row)
    return rows


def supervision_rows(case, demo):
    """One train-partition demo, identical examples, labels and visible output."""
    gym = runner.gym

    def problem(item):
        graph = item["graph"]
        return {"graph": graph, "start": item["start"], "boundary": len(graph) // 2}

    def example(item):
        task = problem(item)
        states = gym.trace(task["graph"], task["start"])
        boundary = task["boundary"]
        # Both presentations expose identical label values at identical indices.
        assert (
            gym.inverse_trace(task["graph"], states[-1])[boundary] == states[boundary]
        )
        return {"task": task, "state": states[boundary], "answer": states[-1]}

    query = problem(case)
    expected = {"answer": gym.trace(query["graph"], query["start"])[-1]}
    rows = []
    for arm, treatment in (
        (
            "prefix_supervision",
            "The example boundary state was found by tracing the prefix from start.",
        ),
        (
            "intermediate_supervision",
            "The example boundary state was found by tracing the suffix backward from answer.",
        ),
    ):
        prompt = (
            COMPACT
            + "Rows are permutations indexed from zero. Boundary counts applied rows. "
            + treatment
            + " Use this worked example to learn the role of the boundary. "
            + "For the new task compute the final node from start. Return only JSON "
            + '{"answer": final node}.\nExample: '
            + json.dumps(example(demo), separators=(",", ":"))
            + "\nNew task: "
            + json.dumps(query, separators=(",", ":"))
        )
        g = gym.graph_hash(case["graph"])
        rows.append(
            {
                "id": runner.digest([case["id"], arm]),
                "case_id": case["id"],
                "arm": arm,
                "task": query,
                "expected": expected,
                "prompt": prompt,
                "depth": len(case["graph"]),
                "graph_sha256": g,
                "group_sha256": g,
                "demo_graph_sha256": gym.graph_hash(demo["graph"]),
            }
        )
    return rows


def save_line(handle, item):
    handle.write(json.dumps(item, separators=(",", ":")) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def load_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def execute_root(out, seed, rows, limit):
    path = out / f"root-{seed}.jsonl"
    random.Random(seed ^ 0xB1C07).shuffle(rows)
    by_id = {row["id"]: row for row in rows}
    done = set()
    for receipt in load_lines(path):
        if receipt.get("event") == "start":
            continue
        q = by_id.get(receipt["query"]["id"])
        if q is None or q != receipt["query"]:
            raise ValueError(f"checkpoint plan changed for {path}")
        if receipt["terminal"]:
            done.add(q["id"])
    with path.open("a") as handle:
        for q in rows:
            if q["id"] in done:
                continue
            for attempt in range(2):
                if not limit.admit():
                    return len(done)
                save_line(
                    handle, {"event": "start", "query_id": q["id"], "attempt": attempt}
                )
                receipt = transport(q["prompt"], limit)
                terminal = receipt["http_status"] != 429 or attempt == 1
                receipt.update(query=q, terminal=terminal, output=None, status="error")
                if "content" in receipt:
                    try:
                        receipt["output"] = runner.parse(
                            receipt["content"], q["expected"]
                        )
                        receipt["status"] = "ok"
                    except (ValueError, TypeError) as exc:
                        receipt["parse_error"] = str(exc)
                save_line(handle, receipt)
                if terminal:
                    done.add(q["id"])
                    break
    return len(done)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase",
        choices=(
            "core",
            "compare",
            "train",
            "main",
            "extension",
            "direct-main",
            "direct-extension",
        ),
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--rps", type=float, default=5)
    a = p.parse_args()
    if not 1 <= a.workers <= 12 or not 0 < a.rps <= 5:
        p.error("use at most 12 workers and 5 request starts per second")
    if not os.getenv("TINKER_API_KEY"):
        p.error("TINKER_API_KEY is required")
    a.out.mkdir(parents=True, exist_ok=True)
    train, dev, seen = case_registry()
    if a.phase == "train":
        plans = {seed: core_rows(cases[:1]) for seed, cases in train.items()}
    elif a.phase == "core":
        plans = {seed: core_rows(cases) for seed, cases in dev.items()}
    elif a.phase == "main":
        plans = {}
        for i, (seed, cases) in enumerate(dev.items()):
            if i % 4 == 0:
                train_seed = TRAIN_SEED + i // 4
                plans[train_seed] = core_rows(train[train_seed][:1])
            demo = train[TRAIN_SEED + i % 16][1 + i // 16]
            plans[seed] = (
                core_rows(cases)
                + comparison_rows(cases, i)
                + supervision_rows(cases[-1], demo)
            )
    elif a.phase in ("extension", "direct-extension"):
        plans = {}
        for i in range(8):
            seed = EXTENSION_SEED + i
            runner.gym.DEPTHS["extension_dev"] = EXTENSION_DEPTHS
            cases = runner.gym.sample(seed, "extension_dev", 4, seen)
            if a.phase == "direct-extension":
                plans[seed] = comparison_rows(cases, i, DIRECT_ANSWER)
                continue
            demo = train[TRAIN_SEED + i][5]
            plans[seed] = core_rows(cases) + comparison_rows(cases, i)
            for case in cases:
                plans[seed].extend(supervision_rows(case, demo))
    else:
        plans = {
            seed: comparison_rows(
                cases, i, DIRECT_ANSWER if a.phase == "direct-main" else STRATEGIES
            )
            for i, (seed, cases) in enumerate(dev.items())
        }
    limit = RateLimit(a.rps)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for seed, count in zip(
            plans,
            pool.map(lambda seed: execute_root(a.out, seed, plans[seed], limit), plans),
        ):
            print(seed, count, "/", len(plans[seed]), flush=True)


if __name__ == "__main__":
    main()
