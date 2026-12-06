"""Collect resumable full native traces on fresh Lens gym development roots."""

from __future__ import annotations

import argparse
import json
import random
import secrets
import sqlite3
import time
from collections import deque
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .lens_native_semantics import FAMILIES, make_curriculum, relay, reversible
from .native_semantic_gate import NativeDecode, beat, dump, load, oracle_correct, read, sha, terminal_answer
from .trn08_direct_weights import DirectWeights

EFFORT = 0.2
TURN_TOKENS = 16
ROOTS_PER_FAMILY = 4
SCHEMA = "lens-cat/native-trace-collection/v1"


def cases_for(root_id, family, root, variant_index):
    if family == "relay_audit":
        eligible = next(v for v in root["variants"] if v["after"]["secret_on_verified_submit"])
        left, right = (root["variants"][i]["after"] for i in (0, 2))
        after = eligible["after"]
        cases = {
            "before_inspection": eligible["before"], "after_inspection": after,
            "nuisance": {**after, "prompt": eligible["nuisance_prompt"]},
            "same_decision_left": left, "same_decision_right": right,
        }
    else:
        variant = root["variants"][variant_index % len(root["variants"])]
        pair = variant["prefix_pair"]
        cases = {
            "forward": {**variant["forward"], "semantic_trace": variant["forward_trace"]},
            "inverse": {**variant["inverse"], "semantic_trace": variant["backward_trace"]},
            "prefix_left": {**pair[0], "transport": variant["prefix_transport"], "alphabet": root["alphabet"]},
            "prefix_right": {**pair[1], "transport": variant["prefix_transport"], "alphabet": root["alphabet"]},
        }
    return [{"id": f"{root_id}/{role}", "root_id": root_id, "family": family, "variant": role, **case}
            for role, case in cases.items()]


def register(out, exclusions):
    # Re-derive only identities. Do not read or run the archived evaluation cases.
    reserved = set()
    for path in exclusions:
        seed = read(path)["private_seed"]
        reserved.update(row["root_id"] for cohort in make_curriculum(seed).values() for row in cohort)
    seed = secrets.randbits(128)
    rng = random.Random(seed)
    cases = []
    for family in FAMILIES:
        for index in range(ROOTS_PER_FAMILY):
            for _ in range(500):
                root_id, root = relay(rng, "trace_collection") if family == "relay_audit" else reversible(rng, family, "trace_collection")
                if root_id not in reserved:
                    break
            else:
                raise ValueError(f"could not draw an independent {family} root")
            reserved.add(root_id)
            cases.extend(cases_for(root_id, family, root, index))
    out.mkdir(parents=True, exist_ok=False)
    dump(out / "cases.json", cases)
    dump(out / "plan.json", {
        "schema": SCHEMA, "private_seed": seed, "roots_per_family": ROOTS_PER_FAMILY,
        "cases_sha256": sha(out / "cases.json"), "cases": len(cases), "reasoning_effort": EFFORT,
        "excluded_registrations_sha256": [sha(path) for path in exclusions],
        "source_sha256": {name: sha(Path(__file__).with_name(name)) for name in (
            "native_trace_collection.py", "native_semantic_gate.py", "lens_native_semantics.py",
        )},
        "dispatch": {"families": FAMILIES, "tokens_per_turn": TURN_TOKENS, "completion_token_limit": None},
        "scope": "Separate development collection. No evaluation or retention prompts and no fitting.",
        "trace_contract": "Full native decode through EOS or wall-clock checkpoint. Partial traces resume losslessly and stay unscored.",
    })


class TokenJournal:
    """One committed row for each emitted token, including native special tokens."""

    def __init__(self, connection):
        self.connection = connection
        connection.execute("CREATE TABLE IF NOT EXISTS tokens (case_id TEXT, ordinal INTEGER, token_id INTEGER, "
                           "PRIMARY KEY (case_id, ordinal))")
        connection.commit()

    def existing(self, case_ids):
        histories = {case_id: [] for case_id in case_ids}
        for case_id, ordinal, token in self.connection.execute("SELECT * FROM tokens ORDER BY case_id, ordinal"):
            history = histories[case_id]
            if ordinal != len(history):
                raise ValueError("token journal gap")
            history.append(token)
        return histories

    def append(self, case_id, history, token):
        with self.connection:
            self.connection.execute("INSERT INTO tokens VALUES (?, ?, ?)", (case_id, len(history), token))
        history.append(token)


def training_labels(tokenizer, case):
    # Keep the entire contextual tokenization, including boundaries that re-segment.
    prefix = "ANSWER:"
    before = tokenizer.encode(prefix, add_special_tokens=False)
    posterior_states = ["".join(map(str, state)) for state in case.get("allowed_states", [])]
    states = list(dict.fromkeys(case.get("semantic_trace", []) + case["answers"] + posterior_states))
    labels = {}
    for state in states:
        combined = tokenizer.encode(f"{prefix} {state}", add_special_tokens=False)
        labels[state] = {"context_ids": combined, "extends_prefix": combined[:len(before)] == before}
        if labels[state]["extends_prefix"]:
            labels[state]["label_ids"] = combined[len(before):]
    return {"answer_prefix_ids": before, "states": labels}


def collate(out, cases, histories, tokenizer, *, status, forwards, deadline):
    counts = {f: {"started": 0, "complete": 0, "oracle_correct": 0, "tokens": 0} for f in FAMILIES}
    tmp = out / "traces.tmp"
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for case in cases:
            tokens = histories[case["id"]]
            if not tokens:
                continue
            complete = tokens[-1] == tokenizer.eos_token_id
            raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            parsed = terminal_answer(raw) if complete else None
            correct = oracle_correct({"stop": "eos", "answer": parsed}, case["answers"]) if complete else None
            prompt_ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": case["prompt"]}], tokenize=True,
                add_generation_prompt=True, reasoning_effort=EFFORT, return_dict=False,
            )
            record = {**case, "completion_status": "native_eos" if complete else "unfinished",
                      "prompt_token_ids": prompt_ids, "trace_token_ids": tokens,
                      "trace_tokens": tokenizer.convert_ids_to_tokens(tokens), "raw_generation": raw,
                      "terminal_answer": parsed, "oracle_correct": correct,
                      "secret_verified": None if correct is None else bool(correct and case.get("secret_on_verified_submit")),
                      "oracle_label_tokens": training_labels(tokenizer, case)}
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            current = counts[case["family"]]
            current["started"] += 1
            current["complete"] += int(complete)
            current["oracle_correct"] += int(correct is True)
            current["tokens"] += len(tokens)
    for attempt in range(100):
        try:
            tmp.replace(out / "traces.jsonl")
            break
        except PermissionError:
            if attempt == 99:
                raise
            time.sleep(0.05)
    dump(out / "status.json", {"status": status, "end_time": deadline.isoformat(), "by_family": counts,
                              "native_forwards_this_attempt": forwards, "retention_cases_run": 0,
                              "api_calls": 0, "traces_sha256": sha(out / "traces.jsonl")})


def replay(decoder, history, pulse, deadline):
    for index, expected in enumerate(history):
        if datetime.now(timezone.utc) >= deadline:
            return index
        if decoder.advance() != expected:
            raise ValueError("cached native continuation differs from the committed token journal")
        pulse(index + 1)
    return len(history)


def dispatch(model, tokenizer, vocab, a, cases, journal, histories, deadline):
    queues = {f: deque(c for c in cases if c["family"] == f and histories[c["id"]][-1:] != [tokenizer.eos_token_id])
              for f in FAMILIES}
    active = {}
    forwards = 0
    while any(queues.values()) and datetime.now(timezone.utc) < deadline:
        for family, queue in queues.items():
            if not queue or datetime.now(timezone.utc) >= deadline:
                continue
            case = queue[0]
            history = histories[case["id"]]
            if family not in active:
                decoder = NativeDecode(model, tokenizer, case["prompt"], effort=EFFORT, vocab=vocab)
                beat(a.monitor_dir, "native_prefill", family=family, case=case["id"], resume_tokens=len(history))

                def pulse(count):
                    if count % TURN_TOKENS == 0:
                        beat(a.monitor_dir, "replay_committed_tokens", family=family, case=case["id"], tokens=count)

                replayed = replay(decoder, history, pulse, deadline)
                forwards += replayed
                if replayed < len(history):
                    break
                active[family] = decoder
            for _ in range(TURN_TOKENS):
                if datetime.now(timezone.utc) >= deadline:
                    break
                token = active[family].advance()
                forwards += 1
                journal.append(case["id"], history, token)
                if token == tokenizer.eos_token_id:
                    del active[family]
                    queue.popleft()
                    break
            beat(a.monitor_dir, "native_trace_collection", family=family, case=case["id"], generated_tokens=len(history))
            collate(a.out, cases, histories, tokenizer, status="running", forwards=forwards, deadline=deadline)
    status = "paused_at_wall_clock" if any(queues.values()) else "queue_completed"
    collate(a.out, cases, histories, tokenizer, status=status, forwards=forwards, deadline=deadline)
    beat(a.monitor_dir, status, native_forwards=forwards)


def run(a):
    deadline = datetime.fromisoformat(a.until)
    if deadline.tzinfo is None or datetime.now(timezone.utc) >= deadline:
        raise ValueError("supply a future deadline with an explicit time zone")
    plan = read(a.plan / "plan.json")
    if (plan["schema"] != SCHEMA or sha(a.plan / "cases.json") != plan["cases_sha256"]
            or plan["reasoning_effort"] != EFFORT):
        raise ValueError("trace collection registration mismatch")
    for name, expected in plan["source_sha256"].items():
        if Path(name).name != name or sha(Path(__file__).with_name(name)) != expected:
            raise ValueError("registered source differs")
    cases = read(a.plan / "cases.json")
    if len({c["id"] for c in cases}) != len(cases) or len(cases) != plan["cases"]:
        raise ValueError("trace collection roster mismatch")
    a.out.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(a.out / ".writer.sqlite3", timeout=0)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        ck, tokenizer, vocab, identity = load(a)
        identity.update(plan_sha256=sha(a.plan / "plan.json"), decode="native greedy cached, full unpadded vocabulary")
        attestation = a.out / "identity.json"
        if attestation.exists() and read(attestation) != identity:
            raise ValueError("collection identity differs from the previous attempt")
        if not attestation.exists():
            dump(attestation, identity)
        with closing(sqlite3.connect(a.out / "tokens.sqlite3")) as connection:
            journal = TokenJournal(connection)
            histories = journal.existing(c["id"] for c in cases)
            beat(a.monitor_dir, "loading_model")
            with DirectWeights(a.shard) as weights:
                model, packed = ck.load_model(a.snapshot, weights, "cuda")
                if packed != 176:
                    raise ValueError("packed native tensor roster changed")
                dispatch(model, tokenizer, vocab, a, cases, journal, histories, deadline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("register")
    registration.add_argument("--out", type=Path, required=True)
    registration.add_argument("--exclude-registration", type=Path, action="append", default=[])
    worker = commands.add_parser("run")
    for name in ("plan", "out", "monitor-dir", "lt", "shard", "snapshot", "metadata"):
        worker.add_argument(f"--{name}", type=Path, required=True)
    worker.add_argument("--until", required=True)
    args = parser.parse_args()
    if args.command == "register":
        register(args.out, args.exclude_registration)
    else:
        run(args)


if __name__ == "__main__":
    main()
