"""Build a train-only, independently verified DataGoblin permutation corpus."""

import argparse
import hashlib
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import hosted
import runner
from analyze_hosted import tokens

SCHEMA = "datagoblin.blc07.train.v1"
BPD_COMMIT = "2ba574731231666630a6053fffea644c95ccef1f"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def variants(case):
    return {runner.gym.graph_hash(case[k]) for k in ("graph", "causal", "nuisance")}


def model_rows(checkpoint):
    seen = {}
    for seed in range(hosted.TRAIN_SEED, hosted.TRAIN_SEED + 16):
        for row in hosted.load_lines(checkpoint / f"root-{seed}.jsonl"):
            if row.get("terminal"):
                key = row["query"]["id"]
                if key in seen:
                    raise ValueError("duplicate train receipt")
                seen[key] = row
    return seen


def export(out, checkpoint, exclude, exclude_checkpoints):
    train, dev, _ = hosted.case_registry()
    heldout = set().union(*(variants(c) for cases in dev.values() for c in cases))
    for source in exclude:
        heldout.update(h for c in hosted.load_lines(source) for h in variants(c))
    for folder in (checkpoint, *exclude_checkpoints):
        for path in folder.glob("root-*.jsonl"):
            if int(path.stem.split("-")[1]) >= hosted.SEED or folder != checkpoint:
                heldout.update(
                    r["query"]["graph_sha256"]
                    for r in hosted.load_lines(path)
                    if r.get("terminal")
                )
    observed = model_rows(checkpoint)
    out.mkdir(parents=True, exist_ok=False)
    sft, repairs, verified_model_ids = [], [], []
    train_hashes, joined = set(), set()
    for seed, cases in train.items():
        for case in cases:
            family_hashes = variants(case)
            assert not (train_hashes & family_hashes or heldout & family_hashes)
            assert all(int(h, 16) % 10 < 8 for h in family_hashes)
            train_hashes.update(family_hashes)
            for q in runner.requests([case]):
                task = q["task"]
                solved = runner.reference(task)
                assert solved == q["expected"]
                r = observed.get(q["id"])
                prompt = r["query"]["prompt"] if r else runner.prompt(task)
                solved_text = json.dumps(solved, separators=(",", ":"))
                model_ok = bool(r and r["status"] == "ok" and r["output"] == solved)
                if r:
                    joined.add(q["id"])
                    assert (
                        r["query"]["task"] == task and r["query"]["expected"] == solved
                    )
                if model_ok:
                    solved_text = r["content"]
                    assert runner.parse(solved_text, solved) == solved
                    verified_model_ids.append(q["id"])
                provenance = {
                    "bpd_base_commit": BPD_COMMIT,
                    "source": "inkling" if model_ok else "exact_solver",
                    "provider_model": hosted.MODEL if r else None,
                    "provider_receipt_sha256": runner.digest(r) if r else None,
                    "provider_usage": r.get("usage") if r else None,
                    "verifier": "BLC-07 independent exact reference",
                }
                meta = {
                    "id": q["id"],
                    "root_id": f"train:{seed}",
                    "group": case["id"],
                    "split": "train",
                    "arm": q["arm"],
                    "graph_sha256": runner.gym.graph_hash(task["graph"]),
                    "graph_family_sha256": sorted(family_hashes),
                    "base_graph_sha256": runner.gym.graph_hash(case["graph"]),
                    "prompt_tokens": tokens(prompt),
                    "chosen_tokens": tokens(solved_text),
                    "provenance": provenance,
                }
                messages = [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": solved_text},
                ]
                sft.append(dict(meta, task=task, messages=messages))
                if r and r["status"] == "ok" and r["output"] != solved:
                    assert runner.parse(r["content"], solved) == r["output"]
                    repairs.append(
                        dict(
                            meta,
                            prompt=prompt,
                            rejected=r["content"],
                            chosen=solved_text,
                            rejected_tokens=tokens(r["content"]),
                            wrong_fields=[
                                k for k in solved if solved[k] != r["output"][k]
                            ],
                        )
                    )
    if set(observed) != joined:
        raise ValueError("unmatched or off-partition hosted receipt")
    runner.write_jsonl(out / "sft.jsonl", sft)
    runner.write_jsonl(out / "repairs.jsonl", repairs)
    manifest = {
        "schema_version": SCHEMA,
        "source_repository": "MoralityLabAI/BPD",
        "bpd_base_commit": BPD_COMMIT,
        "train_only": True,
        "development_rows_exported": 0,
        "training_roots": len(train),
        "training_graph_hashes": len(train_hashes),
        "compared_development_graph_hashes": len(heldout),
        "cross_split_graph_overlap": 0,
        "verified_sft_rows": len(sft),
        "verified_model_rows": len(verified_model_ids),
        "verified_repairs": len(repairs),
        "train_hosted_terminal_rows": len(observed),
        "train_hosted_statuses": dict(Counter(r["status"] for r in observed.values())),
        "tokenizer": "tml-renderers "
        + version("tml-renderers")
        + " Inkling2/H200k encode_ordinary",
        "source_sha256": {
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(hosted.__file__),
                Path(runner.__file__),
                Path(runner.gym.__file__),
            )
        },
        "files_sha256": {
            name: sha(out / name) for name in ("sft.jsonl", "repairs.jsonl")
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--exclude-cases", type=Path, action="append", default=[])
    p.add_argument("--exclude-checkpoint", type=Path, action="append", default=[])
    a = p.parse_args()
    export(a.out, a.checkpoint, a.exclude_cases, a.exclude_checkpoint)


if __name__ == "__main__":
    main()
