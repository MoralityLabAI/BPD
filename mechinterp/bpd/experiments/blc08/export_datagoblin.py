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
from corruption import true_boundary, wrong_boundary


MODEL = run.MODEL
SCHEMA = "datagoblin.blc08.train.v1"


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows))


def collect_state_repairs(checkpoint, cases, providers, trajectories):
    if checkpoint is None:
        return None, []
    config = json.loads((checkpoint / "config.json").read_text())
    if (config["panel"], config["backend"], config["model"]) != ("train_corruption", "inkling", MODEL):
        raise ValueError("invalid corruption checkpoint")
    events = read_lines(checkpoint / "calls.jsonl")
    requests = {event["id"]: event for event in events if event["event"] == "start"}
    responses = {event["id"]: event["response"] for event in events if event["event"] == "end"}
    by_id = {row["id"]: row for row in providers}
    exact_suffix = {row["graph_hash"]: by_id[row["provider_ids"][-1]] for row in trajectories}
    rows = []
    for cell in read_lines(checkpoint / "cells.jsonl"):
        case = cases[cell["graph_hash"]]
        cell_id = run.digest([config, case["graph_hash"]])
        call_id = run.digest([cell_id, 0])
        reply = cell["response"]
        task = dict(direction="forward", node=wrong_boundary(case), rows=case["graph"][-4:])
        cap = 2048 // (case["depth"] // 4)
        request = dict(event="start", id=call_id, cell=cell_id, task=task, cap=cap)
        if cell["id"] != cell_id or cell["root"] != case["root"] or requests[call_id] != request:
            raise ValueError("corruption request lineage mismatch")
        if reply["status"] != "ok" or case["graph_hash"] not in exact_suffix:
            continue
        if responses[call_id] != {key: val for key, val in reply.items() if key not in ("task", "cap")}:
            raise ValueError("corruption response journal mismatch")
        provider = json.loads(reply["body"])
        choice = provider["choices"][0]
        content = choice["message"]["content"]
        proposed = run.strict_answer(content)
        repaired_task = dict(task, node=true_boundary(case))
        correct = boundary_answer(repaired_task)
        if (provider["model"], choice["finish_reason"], proposed) != (MODEL, "stop", reply["answer"]):
            raise ValueError("corruption model lineage mismatch")
        if proposed != boundary_answer(task) or proposed == correct:
            continue
        verified = exact_suffix[case["graph_hash"]]
        if verified["task"] != repaired_task or run.strict_answer(verified["content"]) != correct:
            raise ValueError("corrected task is missing its independently exact comparator")
        rows.append(dict(
            id=call_id, split="train", kind="induced_boundary_corruption", root=case["root"],
            graph_hash=case["graph_hash"], corrupted_task=task, repaired_task=repaired_task,
            corrupted_prompt=run.prompt(task), repaired_prompt=run.prompt(repaired_task),
            rejected=content, chosen=json.dumps({"answer": correct}), rejected_source="inkling",
            chosen_source="exact_solver", correct_suffix_receipt=verified["id"], cap=cap,
            provider_model=MODEL, provider_id=provider.get("id"), provider_usage=reply["usage"],
            provider_body_sha256=hashlib.sha256(reply["body"].encode()).hexdigest(),
        ))
    return config, rows


def collect(checkpoint, directory, corruption_checkpoint=None):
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
    corruption_config, state_repairs = collect_state_repairs(corruption_checkpoint, cases, providers, trajectories)
    directory.mkdir(parents=True, exist_ok=False)
    files = dict(cases=sorted(cases.values(), key=lambda case: (case["root"], case["depth"])),
                 provider=providers, trajectories=trajectories, repairs=repairs, state_repairs=state_repairs)
    for name, rows in files.items():
        write_jsonl(directory / f"{name}.jsonl", rows)
    graph_attempts = Counter(cell["graph_hash"] for cell in cells)
    manifest = dict(
        schema_version=SCHEMA, source_repository="MoralityLabAI/BPD",
        model=MODEL, train_only=True, train_seed=TRAIN_SEED, train_roots=ROOTS, chunk=4,
        development_graph_hashes=dev_hashes, development_rows_exported=0, cross_split_graph_overlap=0,
        expected_train_graphs=len(cases), executed_train_graphs=len(graph_attempts),
        observed_train_attempts=audit["attempts"], counts={key: len(value) for key, value in files.items()},
        train_config=config, corruption_config=corruption_config,
        files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob("*.jsonl"))},
    )
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--corruption-checkpoint", type=Path)
    args = parser.parse_args()
    if args.zip.exists():
        parser.error("archive already exists")
    manifest = collect(args.checkpoint, args.directory, args.corruption_checkpoint)
    with ZipFile(args.zip, "x") as zip_file:
        for path in sorted(args.directory.iterdir()):
            zip_file.writestr(ZipInfo(path.name), path.read_bytes(), compress_type=ZIP_DEFLATED)
    print(json.dumps(manifest["counts"]))


if __name__ == "__main__":
    main()
