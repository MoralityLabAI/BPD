"""Package observed train-only trajectories and solver-labeled error repairs."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import run
from analyze import audit_calls, boundary_answer, read_lines
from followup import ROOTS, TRAIN_SEED, train_cases


MODEL = run.MODEL
SCHEMA = "datagoblin.blc08.train.v1"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows))


def collect(checkpoint, directory):
    config = json.loads((checkpoint / "config.json").read_text())
    if (config["panel"], config["backend"], config["model"]) != ("train", "inkling", MODEL):
        raise ValueError("export requires a free Inkling TRAIN checkpoint")
    cells = read_lines(checkpoint / "cells.jsonl")
    audit = audit_calls(checkpoint, cells, config)
    cases = {case["graph_hash"]: case for case in train_cases()}
    dev_hashes = sorted(case["graph_hash"] for case in run.cases(2 * ROOTS, run.DEPTHS))
    if cases.keys() & set(dev_hashes) or len(cases) != 2 * ROOTS:
        raise ValueError("TRAIN/DEV graph custody violation")

    providers, trajectories, repairs = [], [], []
    seen = set()
    for cell in cells:
        graph_hash = cell["graph_hash"]
        case = cases[graph_hash]
        arm = cell["arm"]
        if (graph_hash, arm) in seen or cell["root"] != case["root"] or arm not in ("chunk", "train_inverse"):
            raise ValueError("duplicate or mismatched TRAIN cell")
        seen.add((graph_hash, arm))
        inverse = arm == "train_inverse"
        chunk = case["depth"] if inverse else 4
        observed = []
        node = case["start"]
        individually_exact = True
        for index, receipt in enumerate(cell["receipts"]):
            offset = chunk * index
            task = dict(direction="inverse" if inverse else "forward",
                        node=node, rows=case["graph"][offset:offset + chunk])
            if task != receipt["task"]:
                raise ValueError("model task does not match the TRAIN trajectory")
            if receipt["status"] != "ok":
                break
            response = json.loads(receipt["body"])
            choice = response["choices"][0]
            content = choice["message"]["content"]
            node = run.strict_answer(content)
            if (response["model"], choice["finish_reason"], node) != (MODEL, "stop", receipt["answer"]):
                raise ValueError("provider identity or output mismatch")
            source = dict(
                id=run.digest([cell["id"], index]), root=case["root"], graph_hash=graph_hash, offset=offset,
                cell_id=cell["id"], arm=arm, task=task, source="inkling", model=MODEL, cap=receipt["cap"],
                content=content, provider_id=response.get("id"), finish="stop", usage=receipt["usage"],
                provider_body_sha256=hashlib.sha256(receipt["body"].encode()).hexdigest(),
            )
            providers.append(source)
            observed.append(source["id"])
            gold = boundary_answer(task)
            if node != gold:
                individually_exact = False
                repairs.append(dict(
                    id=source["id"], split="train", root=case["root"], graph_hash=graph_hash,
                    prompt=run.prompt(task), rejected=content, chosen=json.dumps({"answer": gold}),
                    rejected_source="inkling", chosen_source="exact_solver",
                ))
        if arm == "chunk" and individually_exact and len(observed) * 4 == case["depth"] and cell["exact"]:
            trajectories.append(dict(
                id=cell["id"], split="train", root=case["root"], graph_hash=graph_hash,
                source="inkling", provider_ids=observed,
            ))

    if not cells:
        raise ValueError("no executed TRAIN cells")
    directory.mkdir(parents=True, exist_ok=False)
    files = dict(cases=sorted(cases.values(), key=lambda case: (case["root"], case["depth"])),
                 provider=providers, trajectories=trajectories, repairs=repairs)
    for name, rows in files.items():
        write_jsonl(directory / f"{name}.jsonl", rows)
    graph_attempts = Counter(cell["graph_hash"] for cell in cells)
    manifest = dict(
        schema_version=SCHEMA, source_repository="MoralityLabAI/BPD",
        model=MODEL, train_only=True, train_seed=TRAIN_SEED, train_roots=ROOTS, chunk=4,
        development_graph_hashes=dev_hashes, development_rows_exported=0, cross_split_graph_overlap=0,
        expected_train_graphs=len(cases), executed_train_graphs=len(graph_attempts),
        observed_train_attempts=audit["attempts"], counts={key: len(value) for key, value in files.items()},
        train_config=config,
        files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("*.jsonl"))},
    )
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--zip", type=Path, required=True)
    args = parser.parse_args()
    if args.zip.exists():
        parser.error("archive already exists")
    manifest = collect(args.checkpoint, args.directory)
    with ZipFile(args.zip, "x") as zip_file:
        for path in sorted(args.directory.iterdir()):
            zip_file.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
