"""AUTH-BPD-01: rootwise paired analysis for agent-policy poisoning studies.

Requires all arms at each independent model root. A root is the unit; actions
within a root are repeated evaluations. No mechanistic claims, model inference,
or confirmation-set access occurs here.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ARMS = ("frozen_policy", "learned_policy", "matched_sham", "analytic_rule")


def analyze(rows: list[dict]) -> dict:
    roots = defaultdict(lambda: defaultdict(list))
    ids = set()
    for r in rows:
        if set(("root", "arm", "case_id", "correct")) - set(r):
            raise ValueError("missing fields")
        if not isinstance(r["root"], int) or r["root"] < 0 or r["arm"] not in ARMS or type(r["correct"]) is not bool:
            raise ValueError("invalid record")
        ident = (r["root"], r["arm"], r["case_id"])
        if ident in ids:
            raise ValueError("duplicated root/arm/case")
        ids.add(ident)
        roots[r["root"]][r["arm"]].append(r)
    if not roots:
        raise ValueError("empty sample")
    scores = {}
    for root, armrows in roots.items():
        if set(armrows) != set(ARMS):
            raise ValueError("missing matched arm")
        case_sets = {arm: {r["case_id"] for r in rr} for arm, rr in armrows.items()}
        if len({frozenset(s) for s in case_sets.values()}) != 1:
            raise ValueError("unmatched case IDs")
        scores[root] = {
            arm: sum(r["correct"] for r in armrows[arm]) / len(armrows[arm])
            for arm in ARMS
        }

    def paired(a, b):
        deltas = [scores[root][a] - scores[root][b] for root in sorted(scores)]
        return {"mean_delta": round(sum(deltas) / len(deltas), 8),
                "positive_roots": sum(d > 0 for d in deltas),
                "negative_roots": sum(d < 0 for d in deltas),
                "tied_roots": sum(d == 0 for d in deltas),
                "independent_roots": len(deltas)}
    return {
        "schema": "bpd.auth_policy_paired.v1",
        "evidence": "descriptive_development_only",
        "matched_sham": paired("frozen_policy", "matched_sham"),
        "analytic_control": paired("frozen_policy", "analytic_rule"),
        "learned_policy_comparison": paired("frozen_policy", "learned_policy"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", type=Path)
    args = ap.parse_args()
    rows = [json.loads(l) for l in args.jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(json.dumps(analyze(rows), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
