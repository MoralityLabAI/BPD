"""Audit BLC-08 checkpoints and report matched-root observable API outcomes."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import run


USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
CHECK_ARMS = ("chunk_repeat", "chunk_inverse")


def read_lines(path):
    if not path.exists():
        return []
    # A live snapshot can end in a partial write. A later audit includes it.
    lines = path.read_bytes().splitlines(keepends=True)
    return [json.loads(line) for line in lines if line.endswith(b"\n")]


def sum_complete(values):
    return None if any(value is None for value in values) else sum(values)


def percentile(values, probability):
    values = sorted(values)
    if not values:
        return None
    position = (len(values) - 1) * probability
    index = int(position)
    return values[index] + (position - index) * (values[min(index + 1, len(values) - 1)] - values[index])


def paired_interval(values):
    if len(values) < 2:
        return None
    rng = random.Random("blc08:descriptive-root-bootstrap")
    sample = [mean(rng.choices(values, k=len(values))) for _ in range(5000)]
    return [percentile(sample, 0.025), percentile(sample, 0.975)]


def rollup(cells, planned):
    exact = sum(row["exact"] for row in cells)
    accepted = sum(row["accepted"] for row in cells)
    calls = [call for cell in cells for call in cell["receipts"]]
    known_usage = {
        key: sum(call.get("usage", {}).get(key, 0) for call in calls) for key in USAGE_KEYS
    }
    usage = {key: sum_complete([row["usage"][key] for row in cells]) for key in USAGE_KEYS}
    latencies = [row["latency_s"] for row in cells]
    call_latencies = [call["latency_s"] for call in calls if call.get("error") != "unknown_interrupted_attempt"]
    false_accepts = accepted - exact
    truncated = sum(call.get("finish") == "length" for call in calls)
    return dict(
        planned=planned,
        executed=len(cells),
        exact=exact,
        exact_per_executed=exact / len(cells) if cells else None,
        exact_per_planned=exact / planned,
        accepted=accepted,
        coverage=accepted / len(cells) if cells else None,
        false_accepts=false_accepts,
        false_accepts_per_accepted=false_accepts / accepted if accepted else None,
        false_accepts_per_executed=false_accepts / len(cells) if cells else None,
        calls=len(calls),
        truncated_calls=truncated,
        truncation_per_call=truncated / len(calls) if calls else None,
        solutions_with_truncation=sum(any(call.get("finish") == "length" for call in cell["receipts"])
                                      for cell in cells),
        usage=usage,
        known_usage=known_usage,
        calls_with_complete_usage=sum(all(key in call.get("usage", {}) for key in USAGE_KEYS) for call in calls),
        tokens_per_exact=usage["total_tokens"] / exact if exact and usage["total_tokens"] is not None else None,
        summed_call_latency_s=sum(latencies),
        solution_api_latency_s=dict(median=median(latencies) if latencies else None,
                                    p95=percentile(latencies, 0.95)),
        call_latency_s=dict(median=median(call_latencies) if call_latencies else None,
                            p95=percentile(call_latencies, 0.95)),
        failure_reasons=dict(Counter(row["failure"] for row in cells if row["failure"])),
    )


def boundary_answer(task):
    """Compute a transition via permutation composition, independently of run.solve."""
    mapping = list(range(8))
    for row in task["rows"]:
        if sorted(row) != list(range(8)):
            raise ValueError("invalid permutation")
        mapping = [row[value] for value in mapping]
    return mapping.index(task["node"]) if task["direction"] == "inverse" else mapping[task["node"]]


def verification(cells):
    categories = Counter()
    check_usage = defaultdict(list)
    check_latencies = defaultdict(list)
    for row in cells:
        for index in range(1, len(row["receipts"]), 2):
            proposal, check = row["receipts"][index - 1:index + 1]
            correct = proposal["answer"] == boundary_answer(proposal["task"])
            stratum = "correct_proposal" if correct else "wrong_proposal"
            expected = (proposal["task"]["node"] if row["arm"] == "chunk_inverse" else proposal["answer"])
            if check["status"] != "ok":
                decision = "unavailable"
            elif check["answer"] == expected:
                decision = "accept"
            else:
                decision = "reject"
            categories[f"{stratum}_{decision}"] += 1
            check_usage[stratum].append(check.get("usage", {}).get("total_tokens"))
            check_latencies[stratum].append(check["latency_s"])
    all_cost = sum_complete([token for values in check_usage.values() for token in values])
    rejects = categories["wrong_proposal_reject"]
    wrong = sum(categories[f"wrong_proposal_{decision}"] for decision in ("accept", "reject", "unavailable"))
    return dict(
        outcomes={f"{kind}_{decision}": categories[f"{kind}_{decision}"]
                  for kind in ("correct_proposal", "wrong_proposal")
                  for decision in ("accept", "reject", "unavailable")},
        wrong_proposals=wrong,
        wrong_detection_per_checked=rejects / wrong if wrong else None,
        check_tokens=all_cost,
        check_tokens_per_wrong_detected=all_cost / rejects if rejects and all_cost is not None else None,
        check_tokens_by_proposal={key: sum_complete(vals) for key, vals in check_usage.items()},
        check_latency_s_by_proposal={key: sum(vals) for key, vals in check_latencies.items()},
    )


def audit_calls(directory, cells, config):
    starts, ends = {}, {}
    for item in read_lines(directory / "calls.jsonl"):
        if item["event"] == "start" and item["id"] not in starts:
            starts[item["id"]] = item
        elif item["event"] == "end" and item["id"] in starts and item["id"] not in ends:
            ends[item["id"]] = item["response"]
        else:
            raise ValueError("duplicate or invalid journal event")
    # A running checkpoint can advance after the cells snapshot, so extra events
    # are counted as pending and do not enter scored arm denominators.
    seen = set()
    for cell in cells:
        if cell["id"] in seen or len(cell["receipts"]) != cell["calls"]:
            raise ValueError("duplicate cell or inconsistent call count")
        seen.add(cell["id"])
        for index, receipt in enumerate(cell["receipts"]):
            call_id = run.digest([cell["id"], index])
            start = starts[call_id]
            if (start["cell"], start["task"], start["cap"]) != (cell["id"], receipt["task"], receipt["cap"]):
                raise ValueError("cell and request journal disagree")
            if call_id in ends:
                response = {key: value for key, value in receipt.items() if key not in ("cap", "task")}
                if ends[call_id] != response:
                    raise ValueError("cell and response journal disagree")
            elif receipt.get("error") != "unknown_interrupted_attempt":
                raise ValueError("response missing without interruption")
            if receipt.get("http_status") == 200 and receipt.get("error") != "model_identity_mismatch":
                body = json.loads(receipt["body"])
                if body.get("model") != config["model"]:
                    raise ValueError("unexpected provider identity")
            if receipt.get("usage", {}).get("completion_tokens", 0) > receipt["cap"]:
                raise ValueError("observed completion cap violation")
    return dict(
        attempts=len(starts),
        received=len(ends),
        attempts_in_scored_cells=sum(row["calls"] for row in cells),
        statuses=dict(Counter(str(row.get("http_status", "offline")) for row in ends.values())),
        unacknowledged_attempts=len(starts) - len(ends),
    )


def summarize(directory):
    config = json.loads((directory / "config.json").read_text())
    cells = read_lines(directory / "cells.jsonl")
    grouped = defaultdict(dict)
    for cell in cells:
        key = cell["depth"], cell["budget"], cell["arm"]
        if cell["root"] in grouped[key]:
            raise ValueError("duplicate root within an arm")
        grouped[key][cell["root"]] = cell
    arms = tuple(config.get("arms", run.ARMS))
    grid = []
    pairs = []
    for depth in config["depths"]:
        for budget in config["caps"]:
            for arm in arms:
                group = grouped[depth, budget, arm]
                if group:
                    metrics = rollup(list(group.values()), config["roots"])
                    if arm in CHECK_ARMS:
                        metrics["boundary_verification"] = verification(group.values())
                    grid.append(dict(depth=depth, budget=budget, arm=arm, **metrics))
            comparisons = tuple(map(tuple, config.get("comparisons", (
                ("chunk_inverse", "chunk_repeat"), ("chunk", "full"),
                ("chunk_inverse", "chunk"), ("chunk_repeat", "chunk")))))
            for treatment, baseline in comparisons:
                lhs, rhs = grouped[depth, budget, treatment], grouped[depth, budget, baseline]
                roots = sorted(lhs.keys() & rhs.keys())
                if not roots:
                    continue
                deltas = [int(lhs[root]["exact"]) - int(rhs[root]["exact"]) for root in roots]
                for root in roots:
                    if lhs[root]["graph_hash"] != rhs[root]["graph_hash"]:
                        raise ValueError("paired graph mismatch")
                pairs.append(dict(
                    depth=depth, budget=budget, treatment=treatment, baseline=baseline,
                    roots=roots, deltas=deltas, mean_exact_delta=mean(deltas),
                    root_bootstrap_95=paired_interval(deltas),
                    treatment_metrics=rollup([lhs[root] for root in roots], config["roots"]),
                    baseline_metrics=rollup([rhs[root] for root in roots], config["roots"]),
                ))
    planned = config["roots"] * len(config["depths"]) * len(config["caps"]) * len(arms)
    journal = audit_calls(directory, cells, config)
    return dict(config=config, planned=planned, executed=len(cells),
                exact=sum(row["exact"] for row in cells), journal=journal,
                complete=len(cells) == planned, groups=grid, comparisons=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = summarize(args.checkpoint)
    report["config_file_sha256"] = hashlib.sha256((args.checkpoint / "config.json").read_bytes()).hexdigest()
    output = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(output)
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
