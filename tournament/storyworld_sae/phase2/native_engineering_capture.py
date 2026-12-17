"""Run the registered native competence cases to EOS with aligned activations."""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .native_semantic_gate import beat, competence_status, dump, load, read, sha
from .native_trace_activations import LAYER, VISITS, WIDTH, VisitCapture
from .native_trace_collection import EFFORT, TokenJournal, dispatch
from .trn08_direct_weights import DirectWeights

ROLES = {
    "permutation": {"forward", "inverse"},
    "boolean_affine": {"forward", "inverse"},
    "relay_audit": {"before", "after"},
}


def engineering_roster(plan):
    registration = plan / "registration.json"
    manifest = read(registration)
    cases_path = plan / "native_engineering.json"
    expected = manifest["files"]["native_engineering"]
    cases_sha = sha(cases_path)
    if (manifest["schema"] != "lens-cat/native-semantic-competence/v2"
            or manifest["engineering_effort"] != EFFORT
            or manifest["engineering_roots"] != len(ROLES)
            or (manifest["engineering_cases"], expected["rows"]) != (6, 6)
            or cases_sha != expected["sha256"]):
        raise ValueError("native engineering registration differs")
    cases = read(cases_path)
    if len(cases) != 6 or len({case["root_id"] for case in cases}) != len(ROLES):
        raise ValueError("expected six engineering cases from three roots")
    for family, roles in ROLES.items():
        matching = [case for case in cases if case["family"] == family]
        if {case["variant"] for case in matching} != roles or len({case["root_id"] for case in matching}) != 1:
            raise ValueError(f"unexpected engineering roster for {family}")
    return (
        [{**case, "id": f"{case['root_id']}/{case['variant']}"} for case in cases],
        {"registration_sha256": sha(registration), "engineering_cases_sha256": cases_sha},
    )


def run(args):
    cases, binding = engineering_roster(args.plan)
    args.out.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.out / ".writer.sqlite3", timeout=0)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        ck, tokenizer, vocab, model_identity = load(args)
        files = Path(__file__).parent
        metadata = {
            "schema": "lens-cat/engineering-activations/v1",
            **binding,
            "model_identity": model_identity,
            "runner_sha256": {name: sha(files / name) for name in (
                Path(__file__).name, "native_trace_collection.py",
                "native_trace_activations.py", "native_semantic_gate.py",
            )},
            "reasoning_effort": EFFORT,
            "completion_token_limit": None,
            "site": f"model.layers.{LAYER} input residual stream",
            "visits_zero_indexed": list(VISITS),
            "hidden_width": WIDTH,
            "dtype": "bfloat16",
            "byte_order": "little",
        }
        path = args.out / "activations.json"
        if path.exists() and read(path) != metadata:
            raise ValueError("engineering activation journal identity differs")
        dump(path, metadata)
        with closing(sqlite3.connect(args.out / "activations.sqlite3")) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            journal = TokenJournal(connection, capture=True)
            histories = journal.existing(case["id"] for case in cases)
            if any(journal.coverage[key] != len(tokens) for key, tokens in histories.items()):
                raise ValueError("engineering journal is missing activation frames")
            beat(args.monitor_dir, "loading_engineering_model")
            with DirectWeights(args.shard) as weights:
                model, packed = ck.load_model(args.snapshot, weights, "cuda")
                if packed != 176:
                    raise ValueError("packed native tensor roster changed")
                with VisitCapture(model) as capture:
                    dispatch(model, tokenizer, vocab, args, cases, journal, histories, None, capture)

    rows = [json.loads(line) for line in (args.out / "traces.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(rows) != len(cases) or any(row["completion_status"] != "native_eos" for row in rows):
        raise ValueError("engineering competence requires every case to reach EOS")
    status, exit_code = competence_status([row["oracle_correct"] for row in rows])
    dump(args.out / "competence.json", {
        "status": status, "qualified": exit_code == 0,
        "rows": [{key: row[key] for key in ("id", "family", "variant", "answers", "terminal_answer",
                                           "oracle_correct", "activation_frames")} for row in rows],
        "traces_sha256": sha(args.out / "traces.jsonl"),
        "discovery_opened": False, "retention_opened": False, "gradient_utility_started": False,
    })
    beat(args.monitor_dir, "engineering_complete", qualified=exit_code == 0)
    return exit_code


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "out", "monitor-dir", "lt", "shard", "snapshot", "metadata"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    raise SystemExit(run(parser.parse_args()))
