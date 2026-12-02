"""Portable campaign export, candidate prediction, scoring, and qualification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .adapters import procedural_record
from .episodes import generate_episodes, observation, score_predictions, verify_episode
from .groups import make_group
from .operators import BilinearOperator, digest_json
from .protocol import load_manifest, load_protocol
from .splits import validate_split


def _jsonl(rows):
    return "".join(json.dumps(row, sort_keys=True, allow_nan=False) + "\n" for row in rows)


def _read_jsonl(path):
    rows = []
    for index, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank JSONL record at line {index}.")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"Expected a JSON object at line {index}.")
        rows.append(value)
    return rows


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export_campaign(campaign, output, partition="train", per_length=64, group_name=None):
    """Export public tasks separately from private verifier references."""
    if type(per_length) is not int or per_length < 1:
        raise ValueError("per_length must be positive.")
    protocol = load_protocol(campaign)
    rows, records, groups = [], [], []
    for index, (family, parameter) in enumerate(protocol["base_groups"]):
        group = make_group(family, parameter)
        if group_name is not None and group.name != group_name:
            continue
        split = load_manifest(campaign, family, parameter, protocol["primary_split_seed"])
        episodes = generate_episodes(group, split, partition,
                                     tuple(protocol["sequence_lengths"]), per_length,
                                     protocol["sequence_seed"] + index)
        for row in episodes:
            verify_episode(group, split, row)
        rows.extend(episodes)
        groups.append({"family": family, "parameter": parameter, "name": group.name, "split": split})
        if partition == "train":
            records.extend(procedural_record(group, split, row) for row in episodes)
    if not rows:
        raise ValueError("No campaign group matches the requested export.")
    content = {"tasks.jsonl": _jsonl([observation(row) for row in rows]),
               "references.jsonl": _jsonl(rows)}
    if partition == "train":
        content["training_records.jsonl"] = _jsonl(records)
    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=False)
    for name, text in content.items():
        (destination / name).write_text(text)
    manifest = {"schema": "md02.external-export.v1", "partition": partition,
                "campaign_protocol_sha256": protocol["sha256"],
                "count": len(rows), "per_length_per_group": per_length,
                "lengths": protocol["sequence_lengths"], "groups": groups,
                "public_task_file": "tasks.jsonl", "private_reference_file": "references.jsonl",
                "files": {name: {"sha256": _file_hash(destination / name),
                                  "bytes": (destination / name).stat().st_size}
                          for name in content},
                "training_record_contract": "Generic verified procedural records; no external project schema is asserted.",
                "candidate_contract": "Give candidates tasks.jsonl only; references and manifest remain with the evaluator."}
    manifest["sha256"] = digest_json(manifest)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    return {"output": str(destination.resolve()), "count": len(rows), "partition": partition,
            "manifest_sha256": manifest["sha256"]}


def load_export(export):
    """Validate exported file custody and every exact reference before scoring."""
    directory = Path(export)
    metadata = json.loads((directory / "manifest.json").read_text())
    if metadata.get("schema") != "md02.external-export.v1":
        raise ValueError("Unknown export schema.")
    if metadata.get("sha256") != digest_json({k: v for k, v in metadata.items() if k != "sha256"}):
        raise ValueError("Export manifest hash mismatch.")
    expected = {"tasks.jsonl", "references.jsonl"}
    if metadata["partition"] == "train":
        expected.add("training_records.jsonl")
    if set(metadata["files"]) != expected:
        raise ValueError("Unexpected export file inventory.")
    if metadata["public_task_file"] != "tasks.jsonl" or metadata["private_reference_file"] != "references.jsonl":
        raise ValueError("Unexpected public/private file mapping.")
    for name, record in metadata["files"].items():
        path = directory / name
        if path.stat().st_size != record["bytes"] or _file_hash(path) != record["sha256"]:
            raise ValueError(f"Export file hash mismatch: {name}")
    groups = {}
    for row in metadata["groups"]:
        group = make_group(row["family"], row["parameter"])
        if row["name"] != group.name or group.name in groups:
            raise ValueError("Duplicate or mismatched exported group.")
        validate_split(group, row["split"])
        groups[group.name] = (group, row["split"])
    references = _read_jsonl(directory / "references.jsonl")
    if len(references) != metadata["count"] or len({row["id"] for row in references}) != len(references):
        raise ValueError("Export episode count or IDs are inconsistent.")
    for row in references:
        if row["group"] not in groups or row["partition"] != metadata["partition"]:
            raise ValueError("Reference uses an unregistered group or partition.")
        group, split = groups[row["group"]]
        verify_episode(group, split, row)
        if row["requested_transition_count"] < 1:
            raise ValueError("Reference lacks a requested-partition transition.")
    tasks = _read_jsonl(directory / "tasks.jsonl")
    if tasks != [observation(row) for row in references]:
        raise ValueError("Public tasks differ from the verified references.")
    if metadata["partition"] == "train":
        expected_records = [procedural_record(*groups[row["group"]], row) for row in references]
        if _read_jsonl(directory / "training_records.jsonl") != expected_records:
            raise ValueError("Training records differ from the verified train traces.")
    return metadata, references


def score_export(export, predictions):
    metadata, references = load_export(export)
    result = score_predictions(references, Path(predictions).read_text().splitlines())
    return {"schema": "md02.external-score.v1", "export_sha256": metadata["sha256"],
            "predictions_sha256": _file_hash(predictions), "partition": metadata["partition"], **result}


def predict_tasks(tasks, output, reference="exact", checkpoint=None):
    if reference not in ("exact", "constant", "bilinear"):
        raise ValueError("Unknown reference candidate.")
    if (reference == "bilinear") != (checkpoint is not None):
        raise ValueError("A checkpoint is required only for the bilinear candidate.")
    model = BilinearOperator.load(checkpoint) if checkpoint is not None else None
    rows, predictions, seen = _read_jsonl(tasks), [], set()
    if not rows:
        raise ValueError("No tasks supplied.")
    for row in rows:
        if set(row) != {"id", "family", "parameter", "group", "initial", "operands"}:
            raise ValueError("Task record violates the public observation contract.")
        if type(row["id"]) is not str or not row["id"] or row["id"] in seen:
            raise ValueError("Task IDs must be unique nonempty strings.")
        seen.add(row["id"])
        group = make_group(row["family"], row["parameter"])
        if row["group"] != group.name or not isinstance(row["operands"], list) or not row["operands"]:
            raise ValueError("Malformed public task.")
        initial = group._element(row["initial"])
        operands = [group._element(v) for v in row["operands"]]
        if reference == "exact":
            answer = group.fold(operands, initial)
        elif reference == "constant":
            answer = group.identity
        else:
            if model.family != group.family or model.dim != group.dim:
                raise ValueError("Bilinear checkpoint does not support this task family/dimension.")
            state = group.coords[initial].copy()
            for operand in operands:
                state = model.step(state, group.coords[operand])
            answer = int(group.decode(state))
        predictions.append({"id": row["id"], "prediction": answer})
    path = Path(output)
    if path.exists():
        raise FileExistsError("Prediction output already exists.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_jsonl(predictions))
    return {"output": str(path.resolve()), "count": len(predictions), "reference": reference}


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m algebra_gym", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="Export public tasks with separate verifier references.")
    export.add_argument("--campaign", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--partition", choices=("train", "dev", "confirm"), default="train")
    export.add_argument("--per-length", type=int, default=64)
    export.add_argument("--group", help="Optional group name, such as C23, XOR4, or D11.")
    score = sub.add_parser("score", help="Validate an export and score candidate JSONL responses.")
    score.add_argument("--export", required=True)
    score.add_argument("--predictions", required=True)
    predict = sub.add_parser("predict", help="Run an explicit reference candidate on public tasks.")
    predict.add_argument("--tasks", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--reference", choices=("exact", "constant", "bilinear"), default="exact")
    predict.add_argument("--checkpoint")
    freeze = sub.add_parser("freeze", help="Freeze source, split manifests, and campaign settings.")
    freeze.add_argument("--output", required=True)
    freeze.add_argument("--steps", type=int, default=1280)
    freeze.add_argument("--seeds", type=int, default=5)
    qualify = sub.add_parser("qualify", help="Run the frozen coordinate-reference campaign.")
    qualify.add_argument("--campaign", required=True)
    train = sub.add_parser("train", help="Fit all frozen token arms on CPU with optional PyTorch.")
    train.add_argument("--campaign", required=True)
    train.add_argument("--workers", type=int, default=4)
    confirm = sub.add_parser("confirm", help="Evaluate frozen token checkpoints once.")
    confirm.add_argument("--campaign", required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        result = export_campaign(args.campaign, args.output, args.partition, args.per_length, args.group)
    elif args.command == "score":
        result = score_export(args.export, args.predictions)
    elif args.command == "predict":
        result = predict_tasks(args.tasks, args.output, args.reference, args.checkpoint)
    elif args.command == "freeze":
        if args.steps < 1 or args.seeds < 1:
            parser.error("steps and seeds must be positive")
        from .settings import DEFAULT_TOKEN_CONFIG, TOKEN_ARMS
        from .protocol import freeze_campaign
        config = dict(DEFAULT_TOKEN_CONFIG, steps=args.steps, eval_every=min(320, args.steps))
        protocol = freeze_campaign(args.output, config, TOKEN_ARMS, tuple(range(args.seeds)))
        result = {"campaign": str(Path(args.output).resolve()), "protocol_sha256": protocol["sha256"]}
    elif args.command == "qualify":
        from .reference_campaign import run_reference_campaign
        result = run_reference_campaign(args.campaign)
    else:
        if args.command == "train" and args.workers < 1:
            parser.error("workers must be positive")
        try:
            from importlib import import_module
            import_module("torch")
            from .token_campaign import train_campaign, evaluate_campaign
        except ImportError as exc:
            raise RuntimeError("Token training and confirmation require the optional CPU PyTorch dependency.") from exc
        result = (train_campaign(args.campaign, args.workers) if args.command == "train"
                  else evaluate_campaign(args.campaign))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0
