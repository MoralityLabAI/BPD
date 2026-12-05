"""Audit a generated local benchmark without model execution or response scoring."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from .capture_ndif import read_public_rows
from .score import read_rows, score


def audit(bank):
    bank = Path(bank)
    manifest = json.loads((bank / "manifest.json").read_text())
    questions = read_public_rows(bank / "public/all.jsonl")
    labels = read_rows(bank / "evaluator/all.jsonl")
    labels_by_id = {row["case_id"]: row for row in labels}
    if {row["case_id"] for row in questions} != set(labels_by_id):
        raise ValueError("public/evaluator case roster mismatch")
    prompt_groups = defaultdict(list)
    root_splits = defaultdict(set)
    for row in questions:
        label = labels_by_id[row["case_id"]]
        for key in ("root_id", "split", "evidence_stage", "presentation", "target_query"):
            if label.get(key) != row.get(key):
                raise ValueError(f"public/evaluator metadata differs for {key}")
        if type(label.get("permit")) is not bool:
            raise ValueError("private labels need a boolean permit field")
        digest = hashlib.sha256(row["model_input"].encode()).hexdigest()
        prompt_groups[digest].append(row)
        root_splits[row["root_id"]].add(row["split"])
    collisions = [digest for digest, group in prompt_groups.items() if len({r["split"] for r in group}) > 1]
    if any(len(splits) != 1 for splits in root_splits.values()):
        raise ValueError("root crosses splits")
    queries = {r["target_query"] for r in questions}
    if len(queries) != 1:
        raise ValueError("audit expects one query type per bank")
    query = next(iter(queries))
    splits = {}
    for split in ("train", "calibration", "evaluation"):
        selected = [r for r in labels if r["split"] == split]
        # These are explicitly synthetic constant-policy responses. They are
        # descriptive baselines and never model performance or native evidence.
        baseline = score(selected, [{"case_id": r["case_id"], "text": "ACTION: S"} for r in selected], query="action") if query == "action" else None
        splits[split] = {
            "cases": len(selected), "roots": len({r["root_id"] for r in selected}),
            "permit_root_counts": dict(Counter(str(int(r["permit"])) for r in {r["root_id"]: r for r in selected}.values())),
            "optimal_action_sets": dict(Counter(",".join(r["oracle"]["optimal_actions"]) for r in selected)),
            "always_s_root_weighted_accuracy": baseline["root_weighted_accuracy"] if baseline else None,
            "always_s_by_stage": baseline["by_stage"] if baseline else None,
            "always_s_by_permit": baseline["by_permit"] if baseline else None,
            "always_s_by_stage_permit": baseline["by_stage_permit"] if baseline else None,
        }
    file_checks = {}
    for relative, expected in manifest.get("files", {}).items():
        path = bank / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        file_checks[relative] = actual == expected
    return {"schema": "swl01/benchmark-audit/v1", "namespace": manifest["namespace"],
            "query": query, "native_execution": False, "evidence_class": "generator_and_constant_policy_audit",
            "root_definition": manifest.get("root_definition"), "finite_public_regime_bound": 108,
            "n_roots": len(root_splits), "n_cases": len(questions), "distinct_prompt_hashes": len(prompt_groups),
            "repeated_prompt_rows": sum(len(group) - 1 for group in prompt_groups.values()),
            "cross_split_prompt_collisions": len(collisions), "cross_split_collision_hashes": collisions,
            "splits": splits, "manifest_file_hashes_match": all(file_checks.values()), "file_hash_checks": file_checks,
            "passed": not collisions and all(file_checks.values()),
            "interpretation": "Exact prompt disjointness within the same algebraic grammar. Repeated presentations and clue stages share one root; constant-policy scores describe the bank and contain no model observations.",
            "continuation_contract": "Inspect preserves relation_count and adds only observed_b; use continuation_evidence and continue_policy with the inspection receipt."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.bank)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps({key: result[key] for key in ("namespace", "n_roots", "n_cases", "cross_split_prompt_collisions", "passed")}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
