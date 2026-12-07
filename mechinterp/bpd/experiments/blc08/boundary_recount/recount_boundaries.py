"""Recount published BLC-07 and BLC-08 boundary comparisons offline."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

BLC08 = Path(__file__).resolve().parent.parent
BLC07 = BLC08.parent / "blc07"
sys.path[:0] = [str(BLC08), str(BLC07)]

import analyze  # noqa: E402
import run  # noqa: E402
import runner as blc07  # noqa: E402

SOURCE = "bf5bbc657e4d51b2c787533cb9874c15c6733308"
HASHES = {
    "blc07": "1940971b194e9228fb8313e946816060655fd999231baf6c93001afd031a5862",
    "blc08": "93453238e8880413d1d29e1edf465f0bfbe328eabafddd43bae37c5fc0a4e054",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def archive_path(experiment):
    path = BLC08.parent / experiment / "hosted_results" / "receipts.tar.gz"
    require(sha256(path.read_bytes()).hexdigest() == HASHES[experiment], f"{experiment} archive hash mismatch")
    return path


def classify(finish, parse, content, expected, accept_capped=False):
    """Classify a provider reply under the experiment-specific capped-output rule."""
    if finish == "length" and not accept_capped:
        return "truncated"
    if finish not in ("stop", "length"):
        return "other"
    try:
        actual = parse(content)
    except (ValueError, TypeError):
        return "truncated" if finish == "length" else "malformed"
    return "exact" if actual == expected else "usable_wrong"


def count(rows):
    counts = Counter(row["outcome"] for row in rows)
    return {name: counts[name] for name in ("exact", "truncated", "malformed", "usable_wrong", "other")}


def pair_counts(pairs):
    pairs = list(pairs)
    outcomes = Counter((a["outcome"] == "exact", b["outcome"] == "exact") for a, b in pairs)
    return dict(
        pairs=len(pairs), both_exact=outcomes[True, True], compact_only=outcomes[True, False],
        control_only=outcomes[False, True], neither=outcomes[False, False],
        compact_only_control_failure=dict(Counter(b["outcome"] for a, b in pairs
                                                  if a["outcome"] == "exact" and b["outcome"] != "exact")),
        control_only_compact_failure=dict(Counter(a["outcome"] for a, b in pairs
                                                  if b["outcome"] == "exact" and a["outcome"] != "exact")),
    )


def score08_cell(cell, case):
    key = cell["root"], cell["depth"], cell["budget"], cell["arm"]
    require(case["graph_hash"] == cell["graph_hash"], f"graph mismatch for {key}")
    target = analyze.boundary_answer(dict(direction="forward", rows=case["graph"], node=case["start"]))
    require(target == cell["target"], f"target mismatch for {key}")
    calls = []
    failure = None
    wrong_calls = 0
    offset, node = 0, case["start"]
    for index, receipt in enumerate(cell["receipts"]):
        raw = json.loads(receipt["body"])
        choice = raw["choices"][0]
        task = receipt["task"]
        check = index % 2 and cell["arm"] in run.ARMS[2:]
        if check:
            previous = cell["receipts"][index - 1]
            expected_task = previous["task"]
            if cell["arm"] == "chunk_inverse":
                expected_task = dict(expected_task, direction="inverse", node=previous["answer"])
        else:
            end = offset + len(task["rows"])
            expected_task = dict(direction="forward", node=node, rows=case["graph"][offset:end])
            offset = end
        require(task == expected_task, f"request task mismatch for {key}")
        outcome = classify(choice["finish_reason"], run.strict_answer, choice["message"]["content"],
                           analyze.boundary_answer(task))
        wrong_calls += outcome == "usable_wrong"
        calls.append(dict(outcome=outcome, finish=choice["finish_reason"], cap=receipt["cap"],
                          rows=len(task["rows"]), input=task["node"], answer=receipt["answer"],
                          final_content_present=choice["message"]["content"] is not None, usage=receipt["usage"]))
        if outcome not in ("exact", "usable_wrong"):
            require(receipt["status"] != "ok" and index == len(cell["receipts"]) - 1, f"unexpected status for {key}")
            failure = outcome
        elif check and receipt["answer"] != (node if cell["arm"] == "chunk_inverse" else previous["answer"]):
            require(index == len(cell["receipts"]) - 1, f"continued after rejected check for {key}")
            failure = "other"
        elif not check:
            if cell["arm"] in run.ARMS[2:]:
                require(index + 1 < len(cell["receipts"]), f"missing checker call for {key}")
            else:
                node = receipt["answer"]
        else:
            node = previous["answer"]
    if failure is None:
        require(offset == case["depth"], f"incomplete graph for {key}")
    outcome = failure or ("exact" if node == target else "usable_wrong")
    require((outcome == "exact") == cell["exact"], f"exactness mismatch for {key}")
    return dict(outcome=outcome, target=target, graph_hash=cell["graph_hash"], cell_id=cell["id"], calls=calls,
                usable_wrong_calls=wrong_calls, tokens=sum(call["usage"]["total_tokens"] for call in calls))


def cost(rows):
    rows = list(rows)
    exact = sum(row["outcome"] == "exact" for row in rows)
    tokens = sum(row["tokens"] for row in rows)
    calls = sum(len(row["calls"]) for row in rows)
    return dict(exact=exact, cells=len(rows), tokens=tokens, calls=calls,
                tokens_per_exact=tokens / exact if exact else None, calls_per_exact=calls / exact if exact else None,
                failures=count(rows), usable_wrong_calls=sum(row["usable_wrong_calls"] for row in rows))


def audit08(path):
    reports = {}
    with tarfile.open(path) as archive, TemporaryDirectory() as temp:
        for panel in ("dev8", "size"):
            directory = Path(temp)
            for name in ("cells.jsonl", "calls.jsonl", "config.json"):
                with archive.extractfile(f"{panel}/{name}") as handle:
                    (directory / name).write_bytes(handle.read())
            config = json.loads((directory / "config.json").read_text())
            cells = analyze.read_lines(directory / "cells.jsonl")
            audit = analyze.audit_calls(directory, cells, config)
            require(audit["attempts"] == audit["received"] == audit["attempts_in_scored_cells"],
                    f"unmatched provider calls in {panel}")
            registry = {}
            for cell in cells:
                if cell["arm"] != "full":
                    continue
                task = cell["receipts"][0]["task"]
                case = dict(graph=task["rows"], start=task["node"], depth=len(task["rows"]),
                            graph_hash=run.digest(task["rows"]))
                key = cell["root"], cell["depth"]
                require(case["depth"] == cell["depth"] and case == registry.setdefault(key, case),
                        f"unmatched full-chain input for root and depth {key}")
            roots = sorted({cell["root"] for cell in cells})
            arms = tuple(config.get("arms", run.ARMS))
            scores = {(r["root"], r["depth"], r["budget"], r["arm"]): score08_cell(r, registry[r["root"], r["depth"]])
                      for r in cells}
            expected_keys = {(root, depth, budget, arm) for root in roots for depth in config["depths"]
                             for budget in config["caps"] for arm in arms}
            require(len(scores) == len(cells) and set(scores) == expected_keys and len(roots) == config["roots"],
                    f"incomplete or duplicate matched grid in {panel}")
            pairings = defaultdict(list)
            root_rows = defaultdict(dict)
            tiers = defaultdict(list)
            compact_wins = []
            for key, score in sorted(scores.items()):
                root, depth, budget, arm = key
                if arm == "full":
                    continue
                full = scores[root, depth, budget, "full"]
                pairings[arm].append((score, full))
                root_rows[root].setdefault(arm, []).append((score, full))
                tiers[depth, budget, arm].append((score, full))
                if arm == "chunk" and score["outcome"] == "exact" and full["outcome"] != "exact":
                    compact_wins.append(dict(root=root, depth=depth, budget=budget, compact=score, full=full))
            reports[panel] = dict(
                roots=roots, arms={arm: cost(score for key, score in scores.items() if key[-1] == arm) for arm in arms},
                comparisons={arm: pair_counts(pairs) for arm, pairs in pairings.items()},
                conditions=[dict(depth=depth, budget=budget, arm=arm, **pair_counts(pairs),
                                 compact=cost(a for a, _ in pairs), full=cost(b for _, b in pairs))
                            for (depth, budget, arm), pairs in sorted(tiers.items())],
                root_comparisons=[dict(root=root, arms={arm: pair_counts(pairs) for arm, pairs in row.items()})
                                  for root, row in sorted(root_rows.items())],
                compact_only_wins=compact_wins,
            )
            if panel == "size":
                reports[panel]["root_costs"] = [
                    dict(root=root, arms={arm: cost([scores[root, 16, 2048, arm]]) for arm in arms}) for root in roots
                ]
    return reports


def score07(row):
    query = row["query"]
    task = query["task"]
    if "task" in task:
        expected = {key: value for key, value in blc07.reference(task).items() if key in query["expected"]}
    else:
        expected = {"answer": blc07.reference(dict(task, task="forward"))["answer"]}
    require(expected == query["expected"], f"BLC-07 score key mismatch for {query['id']}")
    require(blc07.gym.graph_hash(task["graph"]) == query["graph_sha256"], f"BLC-07 graph mismatch for {query['id']}")
    finish = row.get("finish")
    content = row.get("content")
    if "content" in row:
        raw = json.loads(row["body"])
        choice = raw["choices"][0]
        require(raw["model"] == run.MODEL and choice["finish_reason"] == finish
                and choice["message"]["content"] == content, f"BLC-07 provider mismatch for {query['id']}")
    outcome = classify(finish, lambda value: blc07.parse(value, expected), content, expected, accept_capped=True)
    require((outcome == "exact") == (row["output"] == expected), f"BLC-07 exactness mismatch for {query['id']}")
    return dict(outcome=outcome, finish_length=finish == "length", query=query)


def audit07(path):
    arms = defaultdict(list)
    by_case = defaultdict(dict)
    roots = defaultdict(set)
    with tarfile.open(path) as archive:
        for member in archive:
            panel, _, filename = member.name.partition("/")
            if panel not in ("main", "extension", "direct-main", "direct-extension"):
                continue
            if not (member.isfile() and filename.startswith("root-") and filename.endswith(".jsonl")):
                continue
            root = int(filename.removeprefix("root-").removesuffix(".jsonl"))
            if panel == "main" and 202612050800 <= root < 202612050816:
                continue
            roots[panel].add(root)
            with archive.extractfile(member) as handle:
                for line in handle:
                    row = json.loads(line)
                    if not row.get("terminal"):
                        continue
                    score = score07(row)
                    q = score["query"]
                    band = "2–4" if q["depth"] <= 4 else "5–6" if q["depth"] <= 6 else str(q["depth"])
                    group = by_case[root, band, q["case_id"]]
                    require(q["arm"] not in group, f"duplicate BLC-07 terminal result for {q['id']}")
                    group[q["arm"]] = score
                    arms[band, q["arm"]].append(score)
    contrasts = defaultdict(list)
    for (_, band, _), group in by_case.items():
        for treatment, control in (("bidirectional", "forward_cot"), ("intermediate_supervision", "prefix_supervision")):
            if treatment not in group:
                continue
            pair = group[treatment], group[control]
            a, b = (row["query"] for row in pair)
            require(a["task"] == b["task"] and a.get("demo_graph_sha256") == b.get("demo_graph_sha256"),
                    "unmatched BLC-07 comparison")
            contrasts[band, treatment, control].append(pair)
    return dict(
        development_roots=sorted(set().union(*roots.values())),
        development_cases=len(by_case),
        roots_by_panel={panel: sorted(seeds) for panel, seeds in roots.items()},
        arms=[dict(band=band, arm=arm, cells=len(rows), finish_length=sum(r["finish_length"] for r in rows),
                   **count(rows)) for (band, arm), rows in sorted(arms.items())],
        comparisons=[dict(band=band, treatment=treatment, control=control, **pair_counts(pairs))
                     for (band, treatment, control), pairs in sorted(contrasts.items())],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    old = audit07(archive_path("blc07"))
    new = audit08(archive_path("blc08"))
    root_sets = [set(old["development_roots"]), set(new["dev8"]["roots"]), set(new["size"]["roots"])]
    unique = set().union(*root_sets)
    require(len(unique) == sum(map(len, root_sets)), "root ID overlap between development panels")
    result = dict(source_commit=SOURCE, archive_sha256=HASHES, independent_development_roots=len(unique),
                  blc07=old, blc08=new)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
