"""Compare fixed-site pass timing from the six published CPU RAM JSONL artifacts."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean


def read_rows(path):
    data = path.read_bytes()
    return [json.loads(line) for line in data.splitlines()], hashlib.sha256(data).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def dump_rows(path, rows):
    data = "".join(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows).encode()
    path.write_bytes(data)
    return {"rows": len(rows), "sha256": hashlib.sha256(data).hexdigest()}


def top10(rank):
    return rank is not None and rank <= 10


def reciprocal(rank):
    return 0.0 if rank is None else 1 / rank


def token_metrics(rows, arm):
    ranks = [r["arms"][arm] for r in rows]
    visible = [tuple(map(top10, v)) for v in ranks]
    transitions = Counter((a, c) for a, _, c in visible)
    patterns = Counter("".join("1" if hit else "0" for hit in v) for v in visible)
    rr = [tuple(map(reciprocal, v)) for v in ranks]
    return {
        "roots": len(rows),
        "unrepresentable_roots": sum(not r["label_ids"] for r in rows),
        "top10_roots": [sum(v[i] for v in visible) for i in range(3)],
        "mean_reciprocal_rank": [mean(v[i] for v in rr) for i in range(3)],
        "mean_paired_reciprocal_rank_change_3_minus_1": mean(v[2] - v[0] for v in rr),
        "gained_top10": transitions[False, True],
        "lost_top10": transitions[True, False],
        "held_top10_at_both_endpoints": transitions[True, True],
        "held_top10_at_all_three_passes": patterns["111"],
        "absent_top10_at_both_endpoints": transitions[False, False],
        "top10_visibility_patterns": {format(i, "03b"): patterns[format(i, "03b")] for i in range(8)},
    }


def query_metrics(rows):
    diffs = [row["svd_minus_fit"] for row in rows]
    changes = [v[2] - v[0] for v in diffs]
    signs = Counter(1 if value > 1e-7 else -1 if value < -1e-7 else 0 for value in changes)
    return {
        "roots": len(rows),
        "fit_mean_relative_l2": [mean(row["fit_relative_l2"][i] for row in rows) for i in range(3)],
        "svd_mean_relative_l2": [mean(row["svd_relative_l2"][i] for row in rows) for i in range(3)],
        "mean_paired_svd_minus_fit": [mean(v[i] for v in diffs) for i in range(3)],
        "fit_wins_per_pass": [sum(v[i] > 1e-7 for v in diffs) for i in range(3)],
        "fit_losses_per_pass": [sum(v[i] < -1e-7 for v in diffs) for i in range(3)],
        "fit_ties_per_pass": [sum(abs(v[i]) <= 1e-7 for v in diffs) for i in range(3)],
        "mean_paired_advantage_change_3_minus_1": mean(changes),
        "roots_advantage_increased": signs[1],
        "roots_advantage_decreased": signs[-1],
        "roots_advantage_tied": signs[0],
    }


def grouped(rows, roots, sites):
    groups = defaultdict(dict)
    for row in rows:
        root, layer, pass_no = (row[key] for key in ("root", "layer", "pass_no"))
        if layer not in sites:
            continue
        identity = roots[root]
        assert row["family"] == identity["family"] and row["capture_sha256"] == identity["capture_sha256"]
        assert row["visit"] == layer + 12 * (pass_no - 1)
        assert pass_no in (1, 2, 3) and pass_no not in groups[root, layer]
        groups[root, layer][pass_no] = row
    assert set(groups) == {(root, layer) for root in roots for layer in sites}
    assert all(set(passes) == {1, 2, 3} for passes in groups.values())
    return groups


def run():
    base = Path(__file__).resolve().parents[2] / "outputs/tournament"
    destination = base / "pass-timing"
    destination.mkdir(exist_ok=True)
    cohorts = {"current-native-dev": (8, "captured native final greedy token"),
               "historical-development": (92, "verified intermediate integer token")}
    summary = {
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "query_advantage": "relative L2 of native SVD8 minus relative L2 of site17 float factors",
        "query_tie_tolerance_absolute": 1e-7,
        "weighting": "equal roots within each cohort/site/family; no pass or site mixing",
        "cohorts": {},
    }
    for cohort, (n_roots, target) in cohorts.items():
        files = {}
        for kind, expected in (("roots", n_roots), ("token", n_roots * 6), ("query", n_roots * 9)):
            path = base / "ram" / f"{cohort}-{kind}.jsonl"
            rows, digest = read_rows(path)
            assert len(rows) == expected
            files[kind] = {"input": path.name, "sha256": digest, "rows": rows}
        roots = {r["root"]: r for r in files["roots"]["rows"]}
        assert len(roots) == n_roots
        token = grouped(files["token"]["rows"], roots, (11, 17))
        query = grouped(files["query"]["rows"], roots, (17,))
        arms = sorted(next(iter(token.values()))[1]["arms"])
        assert len(arms) == 23
        assert all(sorted(r["arms"]) == arms for r in files["token"]["rows"])
        paired_token, paired_query = [], []
        for (root, layer), passes in sorted(token.items()):
            identity = roots[root]
            ranks = {arm: [passes[i]["arms"][arm]["rank"] for i in (1, 2, 3)] for arm in arms}
            assert all((rank is None) == (not identity["label_ids"]) for values in ranks.values() for rank in values)
            paired_token.append({"root": root, "family": identity["family"], "layer": layer,
                                 "capture_sha256": identity["capture_sha256"], "label_ids": identity["label_ids"],
                                 "arms": ranks})
        for (root, layer), passes in sorted(query.items()):
            site_fit = [passes[i]["arms"]["site17_float_factors"]["relative_l2"] for i in (1, 2, 3)]
            svd = [passes[i]["arms"]["svd8"]["relative_l2"] for i in (1, 2, 3)]
            paired_query.append({"root": root, "family": roots[root]["family"], "layer": layer,
                                 "capture_sha256": roots[root]["capture_sha256"],
                                 "fit_relative_l2": site_fit, "svd_relative_l2": svd,
                                 "svd_minus_fit": [b-a for a, b in zip(site_fit, svd, strict=True)]})
        families = sorted({r["family"] for r in roots.values()})
        token_result = {}
        for layer in (11, 17):
            site = [r for r in paired_token if r["layer"] == layer]
            token_result[layer] = {"all_roots": {arm: token_metrics(site, arm) for arm in arms},
                                   "by_family": {fam: {arm: token_metrics([r for r in site if r["family"] == fam], arm)
                                                       for arm in arms} for fam in families}}
        query_result = {"all_roots": query_metrics(paired_query),
                        "by_family": {fam: query_metrics([r for r in paired_query if r["family"] == fam])
                                      for fam in families}}
        summary["cohorts"][cohort] = {
            "roots": n_roots, "token_target": target,
            "families": dict(Counter(r["family"] for r in roots.values())),
            "unrepresentable_roots": [r["root"] for r in roots.values() if not r["label_ids"]],
            "inputs": {k: {"file": v["input"], "rows": len(v["rows"]), "sha256": v["sha256"]}
                       for k, v in files.items()},
            "paired_token_rows": dump_rows(destination / f"{cohort}-token-transitions.jsonl", paired_token),
            "paired_site17_query_rows": dump_rows(destination / f"{cohort}-site17-query-timing.jsonl", paired_query),
            "token_by_layer": token_result, "site17_query": query_result,
        }
    dump(destination / "summary.json", summary)


if __name__ == "__main__":
    run()
