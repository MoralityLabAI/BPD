"""Replay BLC-09B journals and report root-paired behavioral outcomes."""

import argparse
import json
import random
from collections import Counter, defaultdict
from math import comb
from pathlib import Path
from statistics import mean, median

import run_hosted
import transpose as gym


def replay(folder):
    config = json.loads((folder / "config.json").read_bytes())
    roster = {
        start["id"]: (start, score) for start, score in run_hosted.requests(config)
    }
    source = gym.read_rows(folder / "calls.jsonl")
    starts, ends = {}, {}
    statuses = Counter()
    for event in source:
        cid = event["id"]
        if event["event"] == "start":
            if cid in starts or event != roster[cid][0]:
                raise ValueError("repeated or changed request")
            starts[cid] = event
        elif event["event"] == "end":
            if cid in ends or cid not in starts:
                raise ValueError("repeated or unstarted response")
            ends[cid] = response = event["response"]
            statuses[str(response.get("http_status", 0))] += 1
            if response.get("http_status") == 200 and "finish" in response:
                body = json.loads(response["body"])
                assert body["model"] == gym.MODEL
                assert response["finish"] == body["choices"][0]["finish_reason"]
                usage = response["usage"]
                assert all(body["usage"][key] == value for key, value in usage.items())
                if response["status"] == "ok":
                    answer = json.loads(body["choices"][0]["message"]["content"])
                    assert type(answer["answer"]) is int and answer == {
                        "answer": response["answer"]
                    }
            elif response["status"] == "ok":
                raise ValueError("accepted answer lacks a verified HTTP receipt")
        else:
            raise ValueError("unknown journal event")
    rows = gym.read_rows(folder / "scores.jsonl")
    scores = set()
    for row in rows:
        cid = row["id"]
        start, planned = roster[cid]
        response = row["response"]
        assert cid in starts and cid not in scores
        assert all(row[key] == value for key, value in planned.items())
        assert gym.solve(start["task"]) == row["target"]
        assert (
            ends.get(cid) == response
            or response.get("error") == "unknown_interrupted_attempt"
        )
        answer = response.get("answer")
        assert row["exact"] == (
            response["status"] == "ok"
            and type(answer) is int
            and answer == row["target"]
        )
        scores.add(cid)
    assert scores == starts.keys()
    if (folder / "summary.json").exists():
        actual = json.loads((folder / "summary.json").read_bytes())
        assert gym.report(rows, len(roster), "inkling") == actual
    return rows, len(roster), statuses


def percentile(values, p):
    ordered = sorted(values)
    return ordered[round(p * (len(ordered) - 1))] if ordered else None


def paired(left, right):
    roots = sorted(left.keys() & right.keys())
    delta = [int(right[k]["exact"]) - int(left[k]["exact"]) for k in roots]
    if not delta:
        return None
    wins, losses = delta.count(1), delta.count(-1)
    n = wins + losses
    p = min(1, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    rng = random.Random(243)
    bootstrap = [mean(rng.choices(delta, k=len(delta))) for _ in range(6000)]
    ci = [percentile(bootstrap, p) for p in (0.025, 0.975)]
    return {
        "roots": len(roots),
        "right_wins": wins,
        "left_wins": losses,
        "ties": len(delta) - n,
        "accuracy_delta": mean(delta),
        "accuracy_delta_ci95": ci,
        "exact_paired_p": p,
        "zero_discordance_upper95": 1 - 0.05 ** (1 / len(delta)) if n == 0 else None,
    }


def repeatability(indexed, repeated):
    pairs = [(row, repeated[key]) for key, row in indexed.items() if key in repeated]
    valid = [
        (a, b)
        for a, b in pairs
        if a["response"]["status"] == b["response"]["status"] == "ok"
    ]
    agree = [
        (a, b) for a, b in valid if a["response"]["answer"] == b["response"]["answer"]
    ]
    return {
        "pairs": len(pairs),
        "both_valid": len(valid),
        "same_answer": len(agree),
        "same_wrong_answer": sum(not a["exact"] for a, _ in agree),
        "exact_status_discordant": sum(a["exact"] != b["exact"] for a, b in pairs),
        "both_failed": sum(not a["exact"] and not b["exact"] for a, b in pairs),
        "same_reported_token_totals": sum(
            "total_tokens" in a["response"]["usage"]
            and a["response"]["usage"]["total_tokens"]
            == b["response"]["usage"].get("total_tokens")
            for a, b in pairs
        ),
    }


def metrics(rows):
    index = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        cell = index[row["depth"], row["cap"]][row["arm"]]
        root = row["root"]
        if root in cell:
            raise ValueError("overlapping grids must be reported as repeats")
        cell[root] = row

    arms = gym.report(rows, len(rows), "inkling")["groups"]
    for item in arms:
        raw = list(index[item["depth"], item["cap"]][item["arm"]].values())
        answers = [r["response"] for r in raw]
        latency = [r["latency_s"] for r in answers if "latency_s" in r]
        item.update(
            valid=sum(r["status"] == "ok" for r in answers),
            missing_usage=sum("total_tokens" not in r["usage"] for r in answers),
            latency_n=len(latency),
            latency_median_s=median(latency) if latency else None,
            latency_p95_s=percentile(latency, 0.95),
        )

    contrasts = {}
    for (depth, cap), cell in sorted(index.items()):
        indexed, search = cell["inverse_indexed"], cell["inverse_search"]
        forward, repeated = cell["forward"], cell["indexed_repeat"]
        contrasts[f"{depth}/{cap}"] = {
            "indexed_minus_search": paired(search, indexed),
            "indexed_minus_forward": paired(forward, indexed),
            "forward_minus_search": paired(search, forward),
            "repeatability": repeatability(indexed, repeated),
        }
    budgets = {}
    for depth, cap in sorted(index):
        previous_caps = [c for d, c in index if d == depth and c < cap]
        if not previous_caps:
            continue
        previous = max(previous_caps)
        budgets[f"{depth}/{cap}_minus_{previous}"] = {}
        for arm in gym.ARMS:
            low, high = index[depth, previous][arm], index[depth, cap][arm]
            assert all(
                low[k]["graph_hash"] == high[k]["graph_hash"]
                for k in low.keys() & high.keys()
            )
            budgets[f"{depth}/{cap}_minus_{previous}"][arm] = paired(low, high)
    return arms, contrasts, budgets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows, total_plan, statuses = [], 0, Counter()
    for folder in args.checkpoints:
        part, plan, counts = replay(folder)
        rows.extend(part)
        total_plan += plan
        statuses.update(counts)
    arms, contrasts, budgets = metrics(rows)
    run_hosted.write_json(
        args.out,
        {
            "model": gym.MODEL,
            "planned": total_plan,
            "scored": len(rows),
            "http_status_counts": dict(statuses),
            "arms": arms,
            "contrasts": contrasts,
            "budget_contrasts": budgets,
        },
    )


if __name__ == "__main__":
    main()
