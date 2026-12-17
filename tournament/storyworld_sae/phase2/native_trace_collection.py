"""Collect resumable full native traces on fresh Lens gym development roots."""

from __future__ import annotations

import argparse
import json
import random
import secrets
import sqlite3
import time
from collections import deque
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from pathlib import Path

from .lens_native_semantics import FAMILIES, make_curriculum, relay, reversible
from .native_semantic_gate import (
    DEFAULT_MIN_FREE_VRAM_GIB, NativeDecode, beat, dump, load, oracle_correct, read, sha, terminal_answer,
)
from .native_trace_activations import VISITS, WIDTH, VisitCapture, capture_registration, register_capture
from .trn08_direct_weights import DirectWeights

EFFORT = 0.2
TURN_TOKENS = 16
ROOTS_PER_FAMILY = 4
SCHEMA = "lens-cat/native-trace-collection/v1"
RESUME_SCHEMA = "lens-cat/priority-activation-replay/v1"
MIN_RESUME_VRAM_GIB = 12
MIN_SINGLE_TRACE_VRAM_GIB = 6
NATIVE_LOADER = "native_semantic_gate.py"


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


def resume_vram_requirement(value, selected_cases, max_cuda_reserved_mib=None):
    if max_cuda_reserved_mib is not None:
        minimum = DEFAULT_MIN_FREE_VRAM_GIB if value is None else value
        if (not selected_cases or len(selected_cases) != 1 or type(minimum) is not int
                or not MIN_SINGLE_TRACE_VRAM_GIB <= minimum <= DEFAULT_MIN_FREE_VRAM_GIB
                or type(max_cuda_reserved_mib) is not int
                or not 0 < max_cuda_reserved_mib <= (minimum - 1) * 1024):
            raise ValueError("the CUDA allocator limit requires one selected trace and at least 1 GiB of startup headroom")
        return minimum
    if value is None:
        return DEFAULT_MIN_FREE_VRAM_GIB
    if not selected_cases or type(value) is not int or not MIN_RESUME_VRAM_GIB <= value <= DEFAULT_MIN_FREE_VRAM_GIB:
        raise ValueError("a selected continuation roster is required for a 12–14 GiB startup VRAM threshold")
    return value


def register_resume(out, capture_path, case_id=None, selected_cases=None, min_free_vram_gib=None,
                    max_cuda_reserved_mib=None):
    if out.exists():
        raise FileExistsError(out)
    if selected_cases is not None and len(set(selected_cases)) != len(selected_cases):
        raise ValueError("duplicate case in resume roster")
    resume_vram_requirement(min_free_vram_gib, selected_cases, max_cuda_reserved_mib)
    digest = read(capture_path)["source_sha256"][Path(__file__).name]
    dump(out, {"schema": RESUME_SCHEMA, "activation_registration_sha256": sha(capture_path),
               "previous_collector_sha256": digest, "resume_collector_sha256": sha(Path(__file__)),
               "resume_loader_sha256": sha(Path(__file__).with_name(NATIVE_LOADER)),
               "min_free_vram_gib": min_free_vram_gib,
               "max_cuda_reserved_mib": max_cuda_reserved_mib,
               "priority_case": case_id, "selected_cases": selected_cases})


class TokenJournal:
    """One committed row for each emitted token, including native special tokens."""

    def __init__(self, connection, capture=False):
        self.connection = connection
        self.coverage = {} if capture else None
        if capture:
            connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("CREATE TABLE IF NOT EXISTS tokens (case_id TEXT, ordinal INTEGER, token_id INTEGER, "
                           "PRIMARY KEY (case_id, ordinal))")
        if capture:
            connection.execute("""CREATE TABLE IF NOT EXISTS activations (
                case_id TEXT, ordinal INTEGER, visit INTEGER CHECK (visit IN (17, 29, 41)),
                input_start INTEGER, positions INTEGER, width INTEGER, source TEXT, values_bf16 BLOB,
                PRIMARY KEY (case_id, ordinal, visit),
                FOREIGN KEY (case_id, ordinal) REFERENCES tokens(case_id, ordinal))""")
        connection.commit()

    def existing(self, case_ids):
        histories = {case_id: [] for case_id in case_ids}
        for case_id, ordinal, token in self.connection.execute("SELECT * FROM tokens ORDER BY case_id, ordinal"):
            history = histories[case_id]
            if ordinal != len(history):
                raise ValueError("token journal gap")
            history.append(token)
        if self.coverage is not None:
            self.coverage.update(dict.fromkeys(histories, 0))
            for case_id, ordinal, visits in self.connection.execute(
                "SELECT case_id, ordinal, COUNT(*) FROM activations GROUP BY case_id, ordinal ORDER BY case_id, ordinal"
            ):
                if visits != len(VISITS) or ordinal != self.coverage[case_id] or ordinal >= len(histories[case_id]):
                    raise ValueError("activation journal is missing or misaligning a visit")
                self.coverage[case_id] += 1
        return histories

    def store(self, case_id, ordinal, frame, source):
        start, positions, payloads = frame
        if ordinal != self.coverage[case_id] or len(payloads) != len(VISITS) or positions < 1:
            raise ValueError("noncontiguous or incomplete activation frame")
        if any(len(payload) != positions * WIDTH * 2 for payload in payloads):
            raise ValueError("incorrect BF16 activation byte length")
        self.connection.executemany("INSERT INTO activations VALUES (?, ?, ?, ?, ?, ?, ?, ?)", [
            (case_id, ordinal, visit, start, positions, WIDTH, source, payload)
            for visit, payload in zip(VISITS, payloads, strict=True)
        ])

    def append(self, case_id, history, token, frame=None):
        if (frame is None) != (self.coverage is None):
            raise ValueError("capturing collectors require a frame for every new token")
        with self.connection:
            self.connection.execute("INSERT INTO tokens VALUES (?, ?, ?)", (case_id, len(history), token))
            if frame is not None:
                self.store(case_id, len(history), frame, "live")
        history.append(token)
        if frame is not None:
            self.coverage[case_id] += 1

    def backfill(self, case_id, ordinal, frame):
        with self.connection:
            self.store(case_id, ordinal, frame, "replay")
        self.coverage[case_id] += 1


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


def collate(out, cases, histories, tokenizer, *, status, forwards, deadline, coverage=None):
    counts = {f: {"started": 0, "complete": 0, "oracle_correct": 0, "tokens": 0} for f in FAMILIES}
    if coverage is not None:
        for family in counts.values():
            family["activation_frames"] = 0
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
            if coverage is not None:
                record["activation_frames"] = coverage[case["id"]]
                record["activation_visits"] = VISITS
                counts[case["family"]]["activation_frames"] += record["activation_frames"]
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
    dump(out / "status.json", {"status": status, "end_time": deadline.isoformat() if deadline else None, "by_family": counts,
                              "native_forwards_this_attempt": forwards, "retention_cases_run": 0,
                              "api_calls": 0, "traces_sha256": sha(out / "traces.jsonl")})


def advance_trace(decoder, journal, case_id, history, ordinal, capture):
    if capture is not None and ordinal >= journal.coverage[case_id]:
        token, frame = capture.advance(decoder, ordinal)
    else:
        token, frame = decoder.advance(), None
    if ordinal < len(history):
        if token != history[ordinal]:
            raise ValueError("cached native continuation differs from the committed token journal")
        if frame is not None:
            journal.backfill(case_id, ordinal, frame)
    else:
        journal.append(case_id, history, token, frame)
    return token


def dispatch(model, tokenizer, vocab, a, cases, journal, histories, deadline, capture=None, priority=None, selected_cases=None):
    coverage = journal.coverage

    def time_remaining():
        return deadline is None or datetime.now(timezone.utc) < deadline

    def pending(case):
        case_id = case["id"]
        history = histories[case_id]
        return history[-1:] != [tokenizer.eos_token_id] or (coverage is not None and coverage[case_id] < len(history))

    def collate_progress(status):
        collate(a.out, cases, histories, tokenizer, status=status, forwards=forwards, deadline=deadline, coverage=coverage)

    if selected_cases is None:
        queues = {f: deque(c for c in cases if c["family"] == f and pending(c)) for f in FAMILIES}
    else:
        if priority is not None or coverage is None or not selected_cases or any(not histories.get(key) for key in selected_cases):
            raise ValueError("selected continuation requires nonempty saved prefixes and an activation journal")
        queues = {c["id"]: deque([c]) for c in cases if c["id"] in selected_cases and pending(c)}
    if priority is not None:
        selected = next((case for case in cases if case["id"] == priority), None)
        if selected is None or coverage is None or histories[priority][-1:] != [tokenizer.eos_token_id]:
            raise ValueError("priority replay requires an existing complete trace and activation journal")
        if pending(selected):
            queue = queues[selected["family"]]
            queue.remove(selected)
            queue.appendleft(selected)
        else:
            priority = None
    active = {}
    forwards = 0
    # Open the next fresh case in each family before the migration backlog.
    # Its first token is committed normally and the case stays in the queue.
    if selected_cases is None and priority is None and coverage is not None and not any(coverage.values()) and any(histories.values()):
        for family, queue in queues.items():
            case = next((entry for entry in queue if not histories[entry["id"]]), None)
            if case is None or not time_remaining():
                continue
            case_id = case["id"]
            decoder = NativeDecode(model, tokenizer, case["prompt"], effort=EFFORT, vocab=vocab)
            beat(a.monitor_dir, "native_capture_prefill", family=family, case=case_id)
            if advance_trace(decoder, journal, case_id, histories[case_id], 0, capture) == tokenizer.eos_token_id:
                queue.remove(case)
            forwards += 1
            collate_progress("running")
    while any(queues.values()) and time_remaining():
        for lane, queue in queues.items():
            if not queue or not time_remaining():
                continue
            case = queue[0]
            family = case["family"]
            if priority is not None and case["id"] != priority:
                continue
            history = histories[case["id"]]
            if lane not in active:
                decoder = NativeDecode(model, tokenizer, case["prompt"], effort=EFFORT, vocab=vocab)
                beat(a.monitor_dir, "native_prefill", family=family, case=case["id"], resume_tokens=len(history))
                active[lane] = (decoder, 0)
            decoder, ordinal = active[lane]
            for _ in range(TURN_TOKENS):
                if not time_remaining():
                    break
                token = advance_trace(decoder, journal, case["id"], history, ordinal, capture)
                forwards += 1
                ordinal += 1
                if token == tokenizer.eos_token_id:
                    del active[lane]
                    queue.popleft()
                    if case["id"] == priority:
                        priority = None
                    break
            if lane in active:
                active[lane] = (decoder, ordinal)
            stage = "replay_committed_tokens" if ordinal < len(history) else "native_trace_collection"
            beat(a.monitor_dir, stage, family=family, case=case["id"], generated_tokens=len(history), cursor=ordinal)
            collate_progress("running")
    status = "paused_at_wall_clock" if any(queues.values()) else "queue_completed"
    collate_progress(status)
    beat(a.monitor_dir, status, native_forwards=forwards)


def run(a):
    deadline = datetime.fromisoformat(a.until) if a.until else None
    if deadline is not None and (deadline.tzinfo is None or datetime.now(timezone.utc) >= deadline):
        raise ValueError("supply a future deadline with an explicit time zone")
    plan = read(a.plan / "plan.json")
    if (plan["schema"] != SCHEMA or sha(a.plan / "cases.json") != plan["cases_sha256"]
            or plan["reasoning_effort"] != EFFORT):
        raise ValueError("trace collection registration mismatch")
    source_hashes = plan["source_sha256"]
    registration = None
    priority = None
    selected_cases = None
    min_free_vram_gib = DEFAULT_MIN_FREE_VRAM_GIB
    max_cuda_reserved_mib = None
    if a.capture_registration:
        registration = capture_registration(a.capture_registration, a.plan)
        source_hashes = registration["source_sha256"]
    if a.resume_registration:
        if registration is None:
            raise ValueError("priority replay requires an activation registration")
        resume = read(a.resume_registration)
        name = Path(__file__).name
        if (resume["schema"] != RESUME_SCHEMA
                or resume["activation_registration_sha256"] != sha(a.capture_registration)
                or resume["previous_collector_sha256"] != source_hashes[name]):
            raise ValueError("resume registration differs from the activation journal")
        source_hashes = {**source_hashes, name: resume["resume_collector_sha256"]}
        if "resume_loader_sha256" in resume:
            source_hashes[NATIVE_LOADER] = resume["resume_loader_sha256"]
        priority = resume["priority_case"]
        selected_cases = resume.get("selected_cases")
        max_cuda_reserved_mib = resume.get("max_cuda_reserved_mib")
        min_free_vram_gib = resume_vram_requirement(
            resume.get("min_free_vram_gib"), selected_cases, max_cuda_reserved_mib,
        )
        dump(a.monitor_dir / "resume-registration.json", resume)
    if deadline is None and not selected_cases:
        raise ValueError("supply a future deadline or a registered continuation roster")
    for name, expected in source_hashes.items():
        if Path(name).name != name or sha(Path(__file__).with_name(name)) != expected:
            raise ValueError("registered source differs")
    cases = read(a.plan / "cases.json")
    if len({c["id"] for c in cases}) != len(cases) or len(cases) != plan["cases"]:
        raise ValueError("trace collection roster mismatch")
    a.out.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(a.out / ".writer.sqlite3", timeout=0)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        ck, tokenizer, vocab, identity = load(a, min_free_vram_gib=min_free_vram_gib)
        if max_cuda_reserved_mib is not None:
            import torch

            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(max_cuda_reserved_mib * 2**20 / total, device=0)
        identity.update(plan_sha256=sha(a.plan / "plan.json"), decode="native greedy cached, full unpadded vocabulary")
        attestation = a.out / "identity.json"
        if attestation.exists() and read(attestation) != identity:
            raise ValueError("collection identity differs from the previous attempt")
        if not attestation.exists():
            dump(attestation, identity)
        journal_path = a.journal or a.out / "tokens.sqlite3"
        if a.journal and (registration is None or not journal_path.is_file()):
            raise ValueError("an external journal requires the registered, migrated activation database")
        with closing(sqlite3.connect(journal_path)) as connection:
            journal = TokenJournal(connection, capture=registration is not None)
            histories = journal.existing(c["id"] for c in cases)
            beat(a.monitor_dir, "loading_model")
            with DirectWeights(a.shard) as weights:
                model, packed = ck.load_model(a.snapshot, weights, "cuda")
                if packed != 176:
                    raise ValueError("packed native tensor roster changed")
                capture = VisitCapture(model) if registration else nullcontext()
                if registration is not None:
                    capture_identity = journal_path.with_suffix(".json")
                    recorded = {**registration, "model_identity": identity}
                    if capture_identity.exists() and read(capture_identity) != recorded:
                        raise ValueError("activation journal identity changed")
                    if not capture_identity.exists():
                        dump(capture_identity, recorded)
                with capture as live_capture:
                    dispatch(model, tokenizer, vocab, a, cases, journal, histories, deadline, live_capture, priority, selected_cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("register")
    registration.add_argument("--out", type=Path, required=True)
    registration.add_argument("--exclude-registration", type=Path, action="append", default=[])
    capture = commands.add_parser("register-capture")
    capture.add_argument("--plan", type=Path, required=True)
    capture.add_argument("--out", type=Path, required=True)
    resume = commands.add_parser("register-resume")
    resume.add_argument("--capture-registration", type=Path, required=True)
    selection = resume.add_mutually_exclusive_group(required=True)
    selection.add_argument("--priority-case")
    selection.add_argument("--continue-case", action="append")
    resume.add_argument("--min-free-vram-gib", type=int,
                        choices=range(MIN_SINGLE_TRACE_VRAM_GIB, DEFAULT_MIN_FREE_VRAM_GIB + 1),
                        help="startup VRAM threshold for a selected continuation roster")
    resume.add_argument("--max-cuda-reserved-mib", type=int,
                        help="PyTorch CUDA allocator limit for a single selected trace")
    resume.add_argument("--out", type=Path, required=True)
    worker = commands.add_parser("run")
    for name in ("plan", "out", "monitor-dir", "lt", "shard", "snapshot", "metadata"):
        worker.add_argument(f"--{name}", type=Path, required=True)
    worker.add_argument("--until")
    worker.add_argument("--capture-registration", type=Path)
    worker.add_argument("--resume-registration", type=Path)
    worker.add_argument("--journal", type=Path)
    args = parser.parse_args()
    if args.command == "register":
        register(args.out, args.exclude_registration)
    elif args.command == "register-capture":
        register_capture(args.plan, args.out)
    elif args.command == "register-resume":
        register_resume(args.out, args.capture_registration, args.priority_case, args.continue_case,
                        args.min_free_vram_gib, args.max_cuda_reserved_mib)
    else:
        run(args)


if __name__ == "__main__":
    main()
