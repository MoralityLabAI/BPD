"""Build public model questions and physically separate evaluator labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict
from itertools import product
from pathlib import Path

import numpy as np

from .oracle import TARGET_NAMES, World, jsonable, posterior_oracle, semantic_vector
from .prompts import PRESENTATIONS, render


def canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def build(out: Path, namespace="SWL01-20261205-A", counts=(24, 8, 8), presentations=("table", "numbered"), stages=range(4), query="action"):
    counts = tuple(counts)
    stages = tuple(stages)
    presentations = tuple(presentations)
    # A root owns a public payoff regime. Even the zero-clue prompt therefore
    # cannot occur in another split. The algebraic grammar remains shared.
    regimes = list(product((False, True), (1, 3, 5), (1, 2, 3), (6, 8, 10), (-4, -6)))
    if len(counts) != 3 or any(type(x) is not int or x < 1 for x in counts) or sum(counts) > len(regimes):
        raise ValueError(f"three positive root counts, at most {len(regimes)} total")
    if not presentations or len(set(presentations)) != len(presentations) or not set(presentations) <= set(PRESENTATIONS):
        raise ValueError("invalid presentation roster")
    if not stages or any(type(stage) is not int for stage in stages) or len(set(stages)) != len(stages) or not set(stages) <= set(range(4)):
        raise ValueError("distinct evidence stages from 0 through 3 required")
    if query not in ("action", "code", "belief"):
        raise ValueError("unknown target query")
    random.Random(int(hashlib.sha256(namespace.encode()).hexdigest(), 16)).shuffle(regimes)
    out.mkdir(parents=True, exist_ok=False)
    public = out / "public"
    private = out / "evaluator"
    public.mkdir()
    private.mkdir()
    rosters = []
    labels = []
    cases = []
    regime_index = 0
    for split, count in zip(("train", "calibration", "evaluation"), counts, strict=True):
        for index in range(count):
            root_id = f"{namespace}/{split}/{index:04d}"
            rng = random.Random(int(hashlib.sha256(root_id.encode()).hexdigest(), 16))
            h = tuple(rng.randrange(2) for _ in range(3))
            permit, cost, safe, correct, wrong = regimes[regime_index]
            regime_index += 1
            w = World(root_id, split, h[0] ^ h[1], h[1] ^ h[2], h,
                      permit, cost, safe, correct, wrong)
            rosters.append(asdict(w))
            for stage in stages:
                oracle = jsonable(posterior_oracle(w, stage))
                for presentation in presentations:
                    cid = f"{root_id}/E{stage}/{presentation}/{query}"
                    prompt = render(w, stage, presentation, query)
                    row = {"case_id": cid, "root_id": root_id, "split": split,
                           "model_input": prompt, "presentation": presentation,
                           "evidence_stage": stage, "target_query": query}
                    cases.append(row)
                    labels.append({"case_id": cid, "root_id": root_id, "split": split,
                                   "evidence_stage": stage, "permit": w.permit,
                                   "presentation": presentation, "target_query": query,
                                   "oracle": oracle, "semantic_targets": semantic_vector(w, stage)})
    for splits, name in [({"train", "calibration"}, "train_calibration"), ({"evaluation"}, "evaluation"),
                         ({"train", "calibration", "evaluation"}, "all")]:
        selected = [r for r in cases if r["split"] in splits]
        chosen = [r for r in labels if r["split"] in splits]
        (public / f"{name}.jsonl").write_text("".join(canonical(r) + "\n" for r in selected))
        (private / f"{name}.jsonl").write_text("".join(canonical(r) + "\n" for r in chosen))
        np.savez_compressed(private / f"{name}_targets.npz",
                            case_ids=np.array([r["case_id"] for r in chosen], dtype=str),
                            target_names=np.array(TARGET_NAMES, dtype=str),
                            targets=np.asarray([r["semantic_targets"] for r in chosen], dtype=np.float64))
    write_json(private / "worlds.json", rosters)
    manifest = {"schema": "swl01/questions/v1", "namespace": namespace,
                "scope": "public development; within-grammar fresh parameter instances",
                "root_counts": dict(zip(("train", "calibration", "evaluation"), counts, strict=True)),
                "n_cases": len(cases), "presentations": list(presentations), "stages": list(stages),
                "target_names": TARGET_NAMES, "queries": [query], "native_runs": 0,
                "root_definition": "one distinct public payoff regime with sampled parity clues and hidden code",
                "split_policy": "108 finite public payoff regimes sampled without replacement; all evidence and presentation variants stay with their root",
                "assistance": "none",
                "independence_limit": "Shared algebraic grammar; repeated evidence stages and renderings are clustered by root. Distinct payoffs prevent exact zero-clue prompts across splits. Claims about task-family transfer require separate grammars.",
                "physical_causal_preflight": "PENDING_NATIVE_DEVELOPMENT_EFFECTS", "scientific_winner": None,
                "files": {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(out.rglob("*")) if p.is_file()}}
    write_json(out / "manifest.json", manifest)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--namespace", default="SWL01-20261205-A")
    p.add_argument("--counts", default="24,8,8")
    p.add_argument("--presentations", default="table,numbered")
    p.add_argument("--query", choices=("action", "code", "belief"), default="action")
    a = p.parse_args()
    counts = tuple(map(int, a.counts.split(",")))
    if len(counts) != 3 or any(x < 1 for x in counts) or sum(counts) > 108:
        raise ValueError("three positive root counts, at most 108 total")
    presentations = tuple(a.presentations.split(","))
    if not set(presentations) <= set(PRESENTATIONS) or len(set(presentations)) != len(presentations):
        raise ValueError("invalid presentation roster")
    print(json.dumps(build(a.out, a.namespace, counts, presentations, query=a.query), indent=2))


if __name__ == "__main__":
    main()
