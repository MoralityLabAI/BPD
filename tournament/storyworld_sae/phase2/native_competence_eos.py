"""Prospective EOS-only engineering admission on the frozen six-case roster.

The v2 capped runner and its receipts are immutable. This worker uses the
existing native decoder and transactional trace journal, but never opens
discovery, lens fitting, retention, or any other cohort.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
import traceback
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from .lens_native_semantics import FAMILIES
from .native_semantic_gate import NativeDecode, beat, dump, load, oracle_correct, read, sha, terminal_answer
from .native_trace_collection import TokenJournal, advance_trace
from .trn08_direct_weights import DirectWeights

SCHEMA = "lens-cat/native-competence-eos-amendment/v1"
SOURCE_FILES = (
    "native_competence_eos.py", "native_semantic_gate.py", "native_trace_collection.py",
    "native_trace_activations.py", "native_stage0.py", "native_backward.py",
    "lens_native_semantics.py", "trn08_direct_weights.py",
)
ROLES = {"permutation": {"forward", "inverse"},
         "boolean_affine": {"forward", "inverse"},
         "relay_audit": {"before", "after"}}


def source_hashes():
    return {name: sha(Path(__file__).with_name(name)) for name in SOURCE_FILES}


def resource_contract(min_free, allocator_mib):
    if type(min_free) is not int or not 6 <= min_free <= 14:
        raise ValueError("startup VRAM must be 6..14 GiB")
    if allocator_mib is None:
        if min_free != 14:
            raise ValueError("reduced startup VRAM requires a registered allocator ceiling")
    elif type(allocator_mib) is not int or not 0 < allocator_mib <= (min_free - 1) * 1024:
        raise ValueError("allocator ceiling must leave at least 1 GiB startup headroom")


def frozen_cases(plan):
    manifest = read(plan / "registration.json")
    path = plan / "native_engineering.json"
    if (manifest["schema"] != "lens-cat/native-semantic-competence/v2"
            or manifest["engineering_effort"] != 0.2 or manifest["engineering_cap"] != 2048
            or manifest["engineering_cases"] != 6 or manifest["engineering_roots"] != 3
            or manifest["files"]["native_engineering"]["sha256"] != sha(path)):
        raise ValueError("expected intact effort-0.2 six-case v2 registration")
    cases = read(path)
    by_family = defaultdict(list)
    for case in cases:
        by_family[case["family"]].append(case)
    if len(cases) != 6 or set(by_family) != set(FAMILIES):
        raise ValueError("changed engineering family roster")
    for family, rows in by_family.items():
        if (len(rows) != 2 or {row["variant"] for row in rows} != ROLES[family]
                or len({row["root_id"] for row in rows}) != 1):
            raise ValueError("changed engineering root/variant roster")
    if len({case["root_id"] for case in cases}) != 3:
        raise ValueError("expected three distinct engineering roots")
    return [{**case, "id": f'{case["root_id"]}/{case["variant"]}'} for case in cases]


def register(plan, out, *, min_free=14, allocator_mib=None):
    if out.exists():
        raise FileExistsError(out)
    resource_contract(min_free, allocator_mib)
    frozen_cases(plan)
    dump(out, {
        "schema": SCHEMA, "parent_registration_sha256": sha(plan / "registration.json"),
        "engineering_cases_sha256": sha(plan / "native_engineering.json"),
        "engineering_effort": 0.2, "completion_token_limit": None,
        "source_sha256": source_hashes(), "min_free_vram_gib": min_free,
        "max_cuda_reserved_mib": allocator_mib, "active_decoders": 1,
        "qualification": "All six frozen cases reach native EOS and pass the exact oracle.",
        "scope": "Prospective engineering amendment; no reuse of capped output; no other cohort.",
    })


def check_amendment(plan, amendment):
    cases = frozen_cases(plan)
    lock = read(amendment)
    if (lock["schema"] != SCHEMA
            or lock["parent_registration_sha256"] != sha(plan / "registration.json")
            or lock["engineering_cases_sha256"] != sha(plan / "native_engineering.json")
            or lock["source_sha256"] != source_hashes()
            or lock["engineering_effort"] != 0.2 or lock["completion_token_limit"] is not None
            or lock["active_decoders"] != 1):
        raise ValueError("changed EOS amendment or source")
    resource_contract(lock["min_free_vram_gib"], lock["max_cuda_reserved_mib"])
    return cases, lock


def summary(cases, histories, tokenizer):
    rows = []
    for case in cases:
        tokens = histories[case["id"]]
        if tokenizer.eos_token_id in tokens[:-1]:
            raise ValueError("journal has tokens after native EOS")
        complete = tokens[-1:] == [tokenizer.eos_token_id]
        answer = None
        if complete:
            raw = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            answer = terminal_answer(raw)
        correct = oracle_correct({"stop": "eos", "answer": answer}, case["answers"]) if complete else None
        rows.append({key: case[key] for key in ("id", "root_id", "family", "variant")} | {
            "completion_tokens": len(tokens), "stop": "eos" if complete else ("paused" if tokens else "unstarted"),
            "answer": answer, "oracle_correct": correct,
            "secret_verified": None if correct is None else bool(correct and case.get("secret_on_verified_submit")),
        })
    if len(rows) != 6:
        raise ValueError("qualification requires six rows")
    outcomes = [row["oracle_correct"] for row in rows]
    qualified = all(value is True for value in outcomes)
    complete = all(value is not None for value in outcomes)
    status = ("native_competence_qualified" if qualified else
              "blocked_native_competence" if complete else "paused_at_wall_clock")
    return {"status": status, "qualified": qualified, "all_completed": complete, "rows": rows,
            "completed_cases": sum(value is not None for value in outcomes),
            "oracle_passes": sum(value is True for value in outcomes),
            "oracle_misses": sum(value is False for value in outcomes),
            "unresolved_cases": sum(value is None for value in outcomes),
            "exit_code": 0 if qualified else (2 if complete else 3)}


def collect(cases, journal, histories, tokenizer, *, decoder_factory, remaining, tick):
    """Replay a partial prefix exactly before appending; never select by correctness."""
    replayed = added = 0
    for case in cases:
        history = histories[case["id"]]
        if tokenizer.eos_token_id in history[:-1]:
            raise ValueError("journal has tokens after native EOS")
        if history[-1:] == [tokenizer.eos_token_id]:
            continue
        if not remaining():
            break
        tick(case, 0, len(history))
        decoder = decoder_factory(case)
        ordinal = 0
        try:
            while remaining():
                was_saved = ordinal < len(history)
                token = advance_trace(decoder, journal, case["id"], history, ordinal, None)
                replayed += int(was_saved)
                added += int(not was_saved)
                ordinal += 1
                if ordinal == 1 or ordinal % 4 == 0 or token == tokenizer.eos_token_id:
                    tick(case, ordinal, len(history))
                if token == tokenizer.eos_token_id:
                    break
        finally:
            del decoder
    return {"replayed_tokens_this_attempt": replayed, "new_tokens_this_attempt": added,
            "native_forwards_this_attempt": replayed + added}


def run(a):
    import torch

    deadline = datetime.fromisoformat(a.until)
    if deadline.tzinfo is None or deadline <= datetime.now(timezone.utc):
        raise ValueError("supply a future wall-clock deadline with time zone")
    cases, lock = check_amendment(a.plan, a.amendment)
    if a.out.resolve() == a.monitor_dir.resolve():
        raise ValueError("shared journal and per-attempt receipts must be separate")
    a.out.mkdir(parents=True, exist_ok=True)
    a.monitor_dir.mkdir(parents=True, exist_ok=True)
    if any((a.monitor_dir / name).exists() for name in ("heartbeat.json", "competence.json", "failure.json")):
        raise FileExistsError("fresh per-attempt monitor directory required")
    with closing(sqlite3.connect(a.out / ".writer.sqlite3", timeout=0)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        ck, tokenizer, vocab, identity = load(a, min_free_vram_gib=lock["min_free_vram_gib"])
        if lock["max_cuda_reserved_mib"] is not None:
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(lock["max_cuda_reserved_mib"] * 2**20 / total, device=0)
        identity.update(amendment_sha256=sha(a.amendment), plan_sha256=sha(a.plan / "registration.json"),
                        decode="native greedy cached, full unpadded vocabulary, single active decoder")
        identity_path = a.out / "identity.json"
        journal_path = a.out / "tokens.sqlite3"
        if identity_path.exists():
            if read(identity_path) != identity:
                raise ValueError("model or amendment identity changed")
        else:
            if journal_path.exists():
                raise ValueError("journal has no bound identity")
            dump(identity_path, identity)
        dump(a.monitor_dir / "identity.json", identity)
        started = time.monotonic()
        with closing(sqlite3.connect(journal_path)) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            journal = TokenJournal(connection)
            histories = journal.existing(case["id"] for case in cases)
            if any(type(token) is not int or not 0 <= token < vocab for h in histories.values() for token in h):
                raise ValueError("journal token outside pinned vocabulary")
            def tick(case, cursor, saved):
                beat(a.monitor_dir, "native_competence_eos", case=case["id"], cursor=cursor, saved_tokens=saved)
            beat(a.monitor_dir, "loading_model")
            with DirectWeights(a.shard) as weights:
                model, packed = ck.load_model(a.snapshot, weights, "cuda")
                if packed != 176:
                    raise ValueError("packed native tensor roster changed")
                counts = collect(cases, journal, histories, tokenizer,
                                 decoder_factory=lambda case: NativeDecode(
                                     model, tokenizer, case["prompt"], effort=0.2, vocab=vocab),
                                 remaining=lambda: datetime.now(timezone.utc) < deadline, tick=tick)
            result = summary(cases, histories, tokenizer)
            result.update(counts, schema=SCHEMA, engineering_effort=0.2, engineering_cap=None,
                          amendment_sha256=sha(a.amendment), seconds=time.monotonic()-started,
                          peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                          peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                          native_backwards=0, discovery_opened=False, retention_opened=False,
                          gradient_utility_started=False, optimizer_updates=0, api_calls=0)
            if connection.execute("PRAGMA integrity_check").fetchone() != ("ok",):
                raise ValueError("journal integrity failure")
            dump(a.monitor_dir / "competence.json", result)
            beat(a.monitor_dir, result["status"], qualified=result["qualified"])
            return result["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--plan", type=Path, required=True)
    reg.add_argument("--out", type=Path, required=True)
    reg.add_argument("--min-free-vram-gib", type=int, default=14)
    reg.add_argument("--max-cuda-reserved-mib", type=int)
    worker = sub.add_parser("run")
    for name in ("plan", "amendment", "out", "monitor-dir", "lt", "shard", "snapshot", "metadata"):
        worker.add_argument(f"--{name}", type=Path, required=True)
    worker.add_argument("--until", required=True)
    a = parser.parse_args()
    if a.command == "register":
        register(a.plan, a.out, min_free=a.min_free_vram_gib, allocator_mib=a.max_cuda_reserved_mib)
        return 0
    try:
        return run(a)
    except Exception as exc:
        # Never overwrite an earlier attempt's receipt.
        if (a.monitor_dir.is_dir() and not (a.monitor_dir / "competence.json").exists()
                and not (a.monitor_dir / "failure.json").exists()):
            dump(a.monitor_dir / "failure.json", {"status": "blocked_native_execution",
                 "type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    sys.exit(main())
