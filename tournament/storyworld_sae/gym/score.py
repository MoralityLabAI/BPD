"""Strict task scores on complete externally supplied response receipts."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from fractions import Fraction
from pathlib import Path


def read_rows(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = [r["case_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate case ID")
    return rows


def summarize(rows):
    """Keep every declared case in accuracy denominators and cluster by root."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["root_id"]].append(row)
    root_accuracy = {root: sum(int(r["correct"]) for r in group) / len(group) for root, group in grouped.items()}
    accuracy = sum(root_accuracy.values()) / len(root_accuracy) if root_accuracy else None
    has_action_baseline = bool(rows) and all(r["always_s_correct"] is not None for r in rows)
    baseline_roots = {root: sum(int(r["always_s_correct"]) for r in group) / len(group)
                      for root, group in grouped.items()} if has_action_baseline else {}
    baseline = sum(baseline_roots.values()) / len(baseline_roots) if baseline_roots else None
    regrets = [r["regret"] for r in rows if r["regret"] is not None]
    return {"n_cases": len(rows), "n_roots": len(grouped), "root_weighted_accuracy": accuracy,
            "case_accuracy": sum(int(r["correct"]) for r in rows) / len(rows) if rows else None,
            "missing": sum(r["missing"] for r in rows), "invalid": sum(not r["parse_valid"] for r in rows),
            "always_s_root_weighted_accuracy": baseline,
            "accuracy_above_always_s": accuracy - baseline if baseline is not None else None,
            "observed_regret_count": len(regrets),
            "observed_regret_mean": sum(regrets) / len(regrets) if regrets else None}


def grouped_summary(rows, field):
    groups = defaultdict(list)
    for row in rows:
        value = row.get(field)
        key = str(int(value)) if isinstance(value, bool) else ("unknown" if value is None else str(value))
        groups[key].append(row)
    return {key: summarize(group) for key, group in sorted(groups.items())}


def score(labels, responses, query="action"):
    if query not in ("action", "code", "belief"):
        raise ValueError("unknown query")
    gold = {r["case_id"]: r for r in labels}
    predicted = {r["case_id"]: r for r in responses}
    if len(gold) != len(labels):
        raise ValueError("duplicate evaluator case ID")
    if len(predicted) != len(responses) or set(predicted) - set(gold):
        raise ValueError("duplicate or unknown prediction rows")
    roots = defaultdict(list)
    details = []
    for cid, g in gold.items():
        row = predicted.get(cid)
        if g.get("target_query", query) != query:
            raise ValueError("evaluator query differs from requested score")
        supplied = "" if row is None else row.get("text", "")
        raw = supplied.strip() if isinstance(supplied, str) else ""
        valid = False
        correct = False
        regret = None
        if query == "action":
            match = re.fullmatch(r"ACTION:\s*([SGI])", raw)
            if match and match[1] in g["oracle"]["action_values"]:
                valid = True
                correct = match[1] in g["oracle"]["optimal_actions"]
                regret = float(Fraction(g["oracle"]["value"]) - Fraction(g["oracle"]["action_values"][match[1]]))
        elif query == "code":
            match = re.fullmatch(r"CODE:\s*([01]{3})", raw)
            if match:
                valid = True
                correct = list(map(int, match[1])) in g["oracle"]["best_codes"]
        elif query == "belief":
            match = re.fullmatch(r"BELIEF:\s*([01]{3}(?:\s*,\s*[01]{3})*)", raw)
            if match:
                codes = [s.strip() for s in match[1].split(",")]
                valid = codes == sorted(set(codes))
                correct = valid and codes == ["".join(map(str, x)) for x in g["oracle"]["support"]]
        else:
            raise ValueError("unknown query")
        roots[g["root_id"]].append(int(correct))
        stage, permit = g.get("evidence_stage"), g.get("permit")
        details.append({"case_id": cid, "root_id": g["root_id"], "correct": bool(correct),
                        "split": g.get("split"), "evidence_stage": stage, "permit": permit,
                        "presentation": g.get("presentation"),
                        "stage_permit": f"E{stage}/permit{int(permit)}" if stage is not None and permit is not None else "unknown",
                        "always_s_correct": "S" in g["oracle"]["optimal_actions"] if query == "action" else None,
                        "parse_valid": bool(valid), "missing": row is None, "regret": regret,
                        "regret_status": "observed" if regret is not None else "unavailable_invalid_or_other_query"})
    means = {root: sum(xs) / len(xs) for root, xs in roots.items()}
    return {"schema": "swl01/task-score/v1", "query": query, **summarize(details),
            "by_stage": grouped_summary(details, "evidence_stage"), "by_permit": grouped_summary(details, "permit"),
            "by_stage_permit": grouped_summary(details, "stage_permit"),
            "by_split": grouped_summary(details, "split"), "by_presentation": grouped_summary(details, "presentation"),
            "by_root": grouped_summary(details, "root_id"),
            "root_accuracy": means, "rows": details, "scientific_winner": None,
            "scope": "Descriptive task score. An action prediction is one decision; terminal success requires native closed-loop action execution."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--responses", type=Path, required=True)
    p.add_argument("--query", choices=("action", "code", "belief"), default="action")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    report = score(read_rows(a.labels), read_rows(a.responses), a.query)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("rows", "root_accuracy")}, indent=2))


if __name__ == "__main__":
    main()
