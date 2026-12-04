"""Prepare, execute and score the original SQUID capped-trajectory replay."""

import argparse
import collections
import hashlib
import importlib.util
import itertools
import json
import os
import random
import re
import subprocess
import time
import zipfile
from pathlib import Path

import cap_replay

ROOTS = "1e475e737972ed33e6ca61462aacb6e0ad8720d9a78fb27cc93fe0c5a3e6a29a"
COMPLETIONS = "5489a1954a50132efea59117acca2e4268df2e0cf8229704243312abb075d405"
TRAJECTORIES = "f59e3fa2d97fee1ce1c67faf52b6a03c7b8c8dac1dcbda8764790f5a59cce83c"
MODEL = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
TOKENIZER = "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
BINARY = "9ec0f26f88d3ad8409fb8ea1f672b40268a88747ad89a1da0f488fe32cf8d177"
PARSER = "69d4ab3b8635ce2f5aacab104480bbdbc095272cee7891e0c74310d74e76fdaf"
GENERATOR = "321ff1db5128cc55ddc9c70a5e1a7f0caaf8559b2e7dd6e0780453b8dc6c3e51"
FLAGS = [
    "--mode",
    "nvfp4",
    "--kv",
    "fp8",
    "--ctx",
    "4096",
    "--mtp",
    "0",
    "--temp",
    "0",
    "--seed",
    "7124",
]
METRICS = re.compile(
    r"\[batch\] row=(\d+) prompt=(\d+) gen=(\d+) prefill=([.\d]+)ms decode=([.\d]+)ms"
)
EOS = 200006


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(obj):
    return (
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode()


def save(path, data, *, immutable=False):
    if immutable and path.exists():
        need(path.read_bytes() == data, f"frozen artifact changed: {path.name}")
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def load_module(source, expected, name):
    need(sha(source) == expected, f"{name} source hash")
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_lines(lines):
    metrics = None
    count = 0
    for line in lines:
        if line.startswith("[batch]"):
            need(metrics is None, "batch metrics without tokens")
            metrics = METRICS.fullmatch(line.strip())
            need(metrics and int(metrics[1]) == count, "batch ordinal or shape")
        elif line.startswith("TOKENS:"):
            need(metrics is not None, "token record without batch metrics")
            ids = [int(k) for k in line.partition(":")[2].strip().split(",")]
            need(
                len(ids) == int(metrics[3]) and all(0 <= x < 200058 for x in ids),
                "generated IDs",
            )
            yield int(metrics[2]), ids, float(metrics[4]), float(metrics[5])
            count += 1
            metrics = None
    need(metrics is None, "truncated batch log")


def stop_reason(ids, cap):
    need(
        0 < len(ids) <= cap and EOS not in ids[:-1], "premature EOS or empty generation"
    )
    if ids[-1] == EOS:
        return "eos"
    need(len(ids) == cap, "neither EOS nor cap")
    return "cap"


def prefix_check(old, ids):
    previous = old["generated_token_ids"]
    stop = stop_reason(ids, cap_replay.NEW)
    first = next((i for i, (x, y) in enumerate(zip(previous, ids)) if x != y), None)
    if first is None and len(ids) < len(previous):
        first = len(ids)
    if first is None and old["stop_reason"] == "eos" and len(ids) != len(previous):
        first = len(previous)
    exact = first is None and (old["stop_reason"] != "eos" or stop == "eos")
    return {
        "exact": exact,
        "first_difference": first,
        "original_id": previous[first]
        if first is not None and first < len(previous)
        else None,
        "replay_id": ids[first] if first is not None and first < len(ids) else None,
    }


def prepare(a):
    from tokenizers import Tokenizer

    work = a.work
    work.mkdir(parents=True, exist_ok=True)
    source = a.original_run
    base = a.lens_sources
    original = source / "completions.jsonl"
    need(
        sha(original) == COMPLETIONS
        and sha(a.binary) == BINARY
        and sha(a.tokenizer) == TOKENIZER,
        "original artifact pin",
    )
    identity = json.loads((source / "identity.json").read_bytes())
    manifest = json.loads((source / "manifest.json").read_bytes())
    need(
        identity == manifest["identity"] and manifest["sha256"] == COMPLETIONS,
        "original identity and manifest",
    )
    need(
        [
            identity[k]
            for k in (
                "model_sha256",
                "binary_sha256",
                "tokenizer_sha256",
                "source_corpus_sha256",
            )
        ]
        == [MODEL, BINARY, TOKENIZER, ROOTS]
        and identity["flags"] == FLAGS + ["--max-tokens", "384"],
        "native decode identity",
    )
    need(
        sha(a.activation_index) == identity["activation_index_sha256"],
        "original activation index",
    )
    first = {
        r["root"]: r["record"]["token"]
        for r in cap_replay.read(a.activation_index)
        if r["key"].startswith("corpus/")
    }
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    grade = load_module(base / "behavior.py", PARSER, "original_behavior").grade
    generator = load_module(base / "corpus.py", GENERATOR, "original_corpus")
    with zipfile.ZipFile(base / "evidence/pilot.zip") as archive:
        raw = archive.read("roots.jsonl")
        need(digest(raw) == ROOTS, "source corpus pin")
        roots = {r["root_id"]: r for r in map(json.loads, raw.splitlines())}
    trajectories = base / "local_behavior/evidence/trajectories.zip"
    need(sha(trajectories) == TRAJECTORIES, "original grading archive")
    with zipfile.ZipFile(trajectories) as archive:
        need(
            archive.read("completions.jsonl") == original.read_bytes(),
            "archived generated IDs",
        )
        graded = {
            r["root_id"]: r
            for r in map(json.loads, archive.read("graded.jsonl").splitlines())
        }
    regression = json.loads((base / "site17/evidence/squid-live.json").read_bytes())
    logs = list(source.glob("*.log"))
    need(len(logs) == 1, "identify one complete original batch log")
    input_path = logs[0].with_suffix(".input")
    input_lines = input_path.read_text(encoding="ascii").splitlines()
    records = cap_replay.read(original)
    cfg = {"do_sample": False, "sq_flags": FLAGS, "eos_id": EOS}
    normalized = []
    timings = {}
    counts = collections.defaultdict(collections.Counter)
    by_root = {r["root_id"]: r for r in records if r["kind"] == "root"}
    with logs[0].open(encoding="utf-8") as stdout:
        for r, text, batch in zip(
            records, input_lines, parse_lines(stdout), strict=True
        ):
            rid = r["root_id"]
            ids = r["completion_token_ids"]
            size, log_ids, prefill, decode = batch
            need(
                sha(source / "rows" / (r["key"] + ".json"))
                == digest((json.dumps(r) + "\n").encode()),
                "individual journal",
            )
            need(
                ids == log_ids
                and (prefill, decode) == (r["prefill_ms"], r["decode_ms"]),
                "exact original stdout",
            )
            need(
                digest(json.dumps(ids).encode()) == r["completion_sha256"],
                "original completion checksum",
            )
            stop = stop_reason(ids, cap_replay.OLD)
            need(
                r["stop_reason"] == ("length" if stop == "cap" else "eos"),
                "original stop reason",
            )
            prompt = [int(x) for x in text.split(",")]
            need(len(prompt) == size, "original prompt length")
            if r["kind"] == "control":
                need(
                    rid == regression["root"]
                    and prompt == regression["input_ids"]
                    and ids[0] == 75922,
                    "known control",
                )
                continue
            root = roots[rid]
            need(
                prompt == root["input_token_ids"] and ids[0] == first[rid],
                "original input and first token",
            )
            if r["kind"] == "repeat":
                need(ids == by_root[rid]["completion_token_ids"], "original repeat")
                continue
            need(r["kind"] == "root", "unknown original row")
            family = root["task_family"]
            world, _, mid, target, proof = generator.task(
                family, random.Random(root["seed"])
            )
            need(
                generator.encode(world) == generator.encode(root["world"])
                and target == root["verified_final_target"]
                and mid == root["verified_intermediate_target"],
                "frozen world and verified targets",
            )
            need(
                digest(generator.encode([family, world])) == rid
                and root["generator_revision"] == GENERATOR
                and digest(generator.encode([world, mid, target, proof]))
                == root["verifier_receipt"]["statement_sha256"],
                "world and verifier pin",
            )
            ph = digest(root["model_input"].encode())
            need(
                ph == root["prompt_hash"]
                and tokenizer.encode(root["model_input"], add_special_tokens=False).ids
                == prompt,
                "rendered prompt pin",
            )
            answer, correct = grade(tokenizer, ids, target)
            need(
                graded[rid]["parsed_answer"] == answer
                and graded[rid]["exact_correct"] == correct,
                "original parser replay",
            )
            normalized.append(
                {
                    "root_id": rid,
                    "family": family,
                    "prompt_sha256": ph,
                    "checkpoint_sha256": MODEL,
                    "tokenizer_sha256": TOKENIZER,
                    "runner_sha256": BINARY,
                    "decode_config": cfg,
                    "max_new_tokens": cap_replay.OLD,
                    "generated_token_ids": ids,
                    "stop_reason": stop,
                    "target": target,
                    "parsed_final": int(answer) if answer is not None else None,
                }
            )
            timings[rid] = {"prefill_ms": prefill, "decode_ms": decode}
            counts[family].update(
                roots=1,
                tokens=len(ids),
                correct=int(correct),
                cap=int(stop == "cap"),
                eos=int(stop == "eos"),
                correct_at_cap=int(correct and stop == "cap"),
            )
    need(
        len(records) == 770 and len(roots) == len(by_root) == len(graded) == 768,
        "original cohort size",
    )
    plan = cap_replay.manifest(normalized)
    selected = plan["cap_roots"] + [
        rid
        for family in sorted(plan["eos_controls_by_family"])
        for rid in plan["eos_controls_by_family"][family]
    ]
    instructions = [
        {"root_id": rid, "prompt_ids": roots[rid]["input_token_ids"]}
        for rid in selected
    ]
    save(work / "original.jsonl", b"".join(map(encoded, normalized)), immutable=True)
    save(work / "manifest.json", encoded(plan), immutable=True)
    save(work / "prompts.jsonl", b"".join(map(encoded, instructions)), immutable=True)
    save(work / "original-timing.json", encoded(timings), immutable=True)
    receipt = {
        "scope": "reconstructed_originals_before_extended_inference",
        "root_count": len(roots),
        "original_rows": len(records),
        "replay_rows": len(selected),
        "families": counts,
        "source_commits": {
            "squid": "ba58895e9630a8e2728e08a29b1c5e607ee97367",
            "behavior": "3091c1e4e1c6ac753ccf5ead692f099b40a83777",
            "generator": "1407a1054f08d7a63e1e91cf014bdfd9f7d84284",
            "collection": "4c3e7672cc1acc3e1d2d380fe84260fcc52d563e",
            "grading": "8a56b6a95873533b9bad0692ebc5c93104df1dd1",
        },
        "sources": {
            "completions": COMPLETIONS,
            "source_roots": ROOTS,
            "trajectories": TRAJECTORIES,
            "original_log": sha(logs[0]),
            "original_input_csv": sha(input_path),
            "native_shard_recorded": MODEL,
            "tokenizer": TOKENIZER,
            "runner": BINARY,
            "parser": PARSER,
            "generator": GENERATOR,
            "activation_index": sha(a.activation_index),
            "grading_source": sha(base / "local_behavior/grade.py"),
            "timeline": sha(work / "original-timing.json"),
        },
        "files": {
            name: sha(work / name)
            for name in (
                "original.jsonl",
                "manifest.json",
                "prompts.jsonl",
                "original-timing.json",
            )
        },
    }
    save(work / "preparation.json", encoded(receipt), immutable=True)
    print(
        json.dumps({"roots": len(roots), "selected": len(selected), "counts": counts}),
        flush=True,
    )


def bound_inputs(work):
    ready = json.loads((work / "preparation.json").read_bytes())
    for name, h in ready["files"].items():
        need(sha(work / name) == h, f"prepared {name} differs")
    original = cap_replay.read(work / "original.jsonl")
    old = cap_replay.index(original, cap_replay.OLD)
    plan = cap_replay.manifest(original)
    need(plan == json.loads((work / "manifest.json").read_bytes()), "frozen selection")
    jobs = cap_replay.read(work / "prompts.jsonl")
    keys = plan["cap_roots"] + [
        rid
        for f in sorted(plan["eos_controls_by_family"])
        for rid in plan["eos_controls_by_family"][f]
    ]
    need([r["root_id"] for r in jobs] == keys, "frozen order")
    return original, old, jobs


def verified_shard(work, path):
    """Reuse a digest only while its native file identity and change times agree."""
    receipt = work / "native-shard.json"

    def fingerprint():
        st = path.stat()
        return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]

    before = fingerprint()
    if receipt.exists():
        stored = json.loads(receipt.read_bytes())
        if stored.get("fingerprint") == before and stored.get("sha256") == MODEL:
            return MODEL
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        # Only this file's clean, fully consumed pages are candidates for eviction.
        offset = 0
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
            os.posix_fadvise(
                stream.fileno(), offset, len(chunk), os.POSIX_FADV_DONTNEED
            )
            offset += len(chunk)
    need(
        before == fingerprint() and hasher.hexdigest() == MODEL,
        "actual native shard differs",
    )
    save(receipt, encoded({"fingerprint": before, "sha256": MODEL}))
    return MODEL


def generate(a):
    import fcntl

    work = a.work
    lock = (work / "generate.lock").open("a+b")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    _, old, jobs = bound_inputs(work)
    native_shard = a.model / "model-00001-of-00001.safetensors"
    model_hash = verified_shard(work, native_shard)
    need(
        model_hash == MODEL
        and sha(a.binary) == BINARY
        and sha(a.model / "tokenizer.json") == TOKENIZER,
        "actual replay model, runner or tokenizer differs",
    )
    journal = work / "replay-rows"
    journal.mkdir(exist_ok=True)
    pending = []
    for r in jobs:
        p = journal / (r["root_id"] + ".json")
        if p.exists():
            prior = json.loads(p.read_bytes())
            need(
                prior["root_id"] == r["root_id"]
                and digest(encoded(prior["ids"])) == prior["ids_sha256"],
                "stored journal",
            )
            need(
                prefix_check(old[r["root_id"]], prior["ids"]) == prior["prefix"],
                "stored prefix classification",
            )
        else:
            pending.append(r)
    if not pending:
        print("All SQUID rows already present.", flush=True)
        return
    run = str(time.time_ns())
    csv = work / (run + ".input")
    save(
        csv,
        b"".join(
            (",".join(map(str, r["prompt_ids"])) + "\n").encode() for r in pending
        ),
    )
    cmd = [
        str(a.binary.resolve()),
        "batch-generate",
        str(a.model),
        "--tokens-file",
        str(csv.resolve()),
        *FLAGS,
        "--max-tokens",
        str(cap_replay.NEW),
    ]
    env = {k: v for k, v in os.environ.items() if not k.startswith("SQUID_")}
    env["LD_LIBRARY_PATH"] = "/usr/local/cuda/lib64:/usr/lib/wsl/lib:" + env.get(
        "LD_LIBRARY_PATH", ""
    )
    started = time.time()
    start_receipt = {
        "start_epoch": started,
        "rows": len(pending),
        "model": model_hash,
        "binary": BINARY,
        "tokenizer": TOKENIZER,
        "config_sha256": sha(a.model / "config.json"),
        "input_sha256": sha(csv),
        "flags": cmd[5:],
        "paid_compute_usd": 0,
    }
    save(work / (run + ".start.json"), encoded(start_receipt), immutable=True)
    with (
        (work / (run + ".log")).open("w", encoding="utf-8") as log,
        subprocess.Popen(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as proc,
    ):

        def tee():
            for line in proc.stdout:
                log.write(line)
                log.flush()
                yield line

        count = 0
        try:
            for i, (size, ids, prefill, decode) in enumerate(parse_lines(tee())):
                job = pending[i]
                root = job["root_id"]
                need(size == len(job["prompt_ids"]), "replay input length")
                prefix = prefix_check(old[root], ids)
                record = {
                    "root_id": root,
                    "ids": ids,
                    "ids_sha256": digest(encoded(ids)),
                    "prefill_ms": prefill,
                    "decode_ms": decode,
                    "run": run,
                    "batch_row": i,
                    "prefix": prefix,
                }
                save(journal / (root + ".json"), encoded(record), immutable=True)
                count += 1
                if not prefix["exact"]:
                    print("Recorded exact-prefix failure", root, prefix, flush=True)
                if count == 1 or count % 20 == 0:
                    print("SQUID checked", count, "/", len(pending), flush=True)
            need(
                proc.wait() == 0 and count == len(pending),
                "SQUID batch failed or incomplete",
            )
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
    run_receipt = dict(
        **start_receipt,
        wall_seconds=time.time() - started,
        stdout_sha256=sha(work / (run + ".log")),
    )
    save(work / (run + ".timing.json"), encoded(run_receipt), immutable=True)
    print("Completed and prefix-checked", count, "trajectories", flush=True)


def score(a):
    from tokenizers import Tokenizer

    original, old, jobs = bound_inputs(a.work)
    need(sha(a.tokenizer) == TOKENIZER, "scoring tokenizer")
    tokenizer = Tokenizer.from_file(str(a.tokenizer))
    grade = load_module(
        a.lens_sources / "behavior.py", PARSER, "original_behavior"
    ).grade
    replay = []
    changes = []
    by_family = collections.defaultdict(collections.Counter)
    sessions = collections.defaultdict(dict)
    original_times = json.loads((a.work / "original-timing.json").read_bytes())
    for before in original:
        timing = original_times[before["root_id"]]
        by_family[before["family"]].update(
            original_roots=1,
            original_tokens=len(before["generated_token_ids"]),
            original_prefill_ms=timing["prefill_ms"],
            original_decode_ms=timing["decode_ms"],
        )
    for job in jobs:
        root = job["root_id"]
        before = old[root]
        record = json.loads((a.work / "replay-rows" / (root + ".json")).read_bytes())
        ids = record["ids"]
        need(
            record["root_id"] == root and digest(encoded(ids)) == record["ids_sha256"],
            "replay receipt",
        )
        session = sessions[record["run"]]
        need(record["batch_row"] not in session, "duplicate SQUID replay ordinal")
        session[record["batch_row"]] = (job["prompt_ids"], record)
        prefix = prefix_check(before, ids)
        need(prefix == record["prefix"], "replay prefix classification")
        stop = stop_reason(ids, cap_replay.NEW)
        answer, _ = grade(tokenizer, ids, before["target"])
        after = dict(
            before,
            max_new_tokens=cap_replay.NEW,
            generated_token_ids=ids,
            stop_reason=stop,
            parsed_final=int(answer) if answer is not None else None,
        )
        replay.append(after)
        family = by_family[before["family"]]
        family.update(
            replayed=1,
            replay_tokens=len(ids),
            prefill_ms=record["prefill_ms"],
            decode_ms=record["decode_ms"],
        )
        kind = before["stop_reason"]
        family[kind + "_replayed"] += 1
        family[kind + "_exact"] += int(prefix["exact"])
        family["matched_original_tokens"] += len(before["generated_token_ids"])
        family["matched_original_prefill_ms"] += original_times[root]["prefill_ms"]
        family["matched_original_decode_ms"] += original_times[root]["decode_ms"]
        changes.append(
            {
                "root_id": root,
                "family": before["family"],
                "target": before["target"],
                "old_answer": before["parsed_final"],
                "new_answer": after["parsed_final"],
                "old_stop": before["stop_reason"],
                "new_stop": stop,
                "new_tokens": len(ids),
                "original_ids_sha256": digest(encoded(before["generated_token_ids"])),
                "replay_ids_sha256": record["ids_sha256"],
                "prefix": prefix,
                "prefill_ms": record["prefill_ms"],
                "decode_ms": record["decode_ms"],
            }
        )
    for run, rows in sessions.items():
        need(run.isdecimal(), "native run identifier")
        start = json.loads((a.work / (run + ".start.json")).read_bytes())
        csv = a.work / (run + ".input")
        need(
            (start["model"], start["binary"], start["tokenizer"])
            == (MODEL, BINARY, TOKENIZER)
            and start["flags"] == FLAGS + ["--max-tokens", str(cap_replay.NEW)]
            and start["input_sha256"] == sha(csv),
            "native run identity",
        )
        # A previous interrupted process may have written an incomplete trailing row.
        # Only the completed, journaled prefix of that session supplies evidence.
        with (
            (a.work / (run + ".log")).open(encoding="utf-8") as log,
            csv.open(encoding="ascii") as prompts,
        ):
            needed = max(rows) + 1
            found = 0
            for i, (line, batch) in enumerate(
                itertools.islice(zip(prompts, parse_lines(log)), needed)
            ):
                if i in rows:
                    prompt, record = rows[i]
                    need(
                        [int(k) for k in line.strip().split(",")] == prompt,
                        "native replay input",
                    )
                    need(
                        batch
                        == (
                            len(prompt),
                            record["ids"],
                            record["prefill_ms"],
                            record["decode_ms"],
                        ),
                        "native replay stdout",
                    )
                    found += 1
            need(found == len(rows), "missing native replay stdout")
    failures = [row for row in changes if not row["prefix"]["exact"]]
    try:
        audited = cap_replay.audit(original, replay)
    except ValueError as exc:
        if not failures:
            raise
        audited = {
            "scope": "registered_exact_replay_gate_failed",
            "reason": str(exc),
            "attempted": len(changes),
            "exact": len(changes) - len(failures),
            "failed": len(failures),
            "failed_roots": [r["root_id"] for r in failures],
        }
    save(a.work / "replay.jsonl", b"".join(map(encoded, replay)), immutable=True)
    save(a.work / "replay_audit.json", encoded(audited), immutable=True)
    save(
        a.work / "root_outcomes.jsonl", b"".join(map(encoded, changes)), immutable=True
    )
    receipt = {
        "families": by_family,
        "successful_runs": [
            json.loads(p.read_bytes()) for p in sorted(a.work.glob("*.timing.json"))
        ],
        "files": {
            name: sha(a.work / name)
            for name in (
                "original.jsonl",
                "replay.jsonl",
                "replay_audit.json",
                "root_outcomes.jsonl",
                "manifest.json",
            )
        },
    }
    save(a.work / "replay_provenance.json", encoded(receipt), immutable=True)
    print(json.dumps(audited.get("total", audited), sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="command", required=True)
    for name, fn, options in [
        (
            "prepare",
            prepare,
            ("binary", "tokenizer", "lens_sources", "original_run", "activation_index"),
        ),
        ("generate", generate, ("binary", "model")),
        ("score", score, ("tokenizer", "lens_sources")),
    ]:
        command = commands.add_parser(name)
        command.set_defaults(fn=fn)
        for key in ("work", *options):
            command.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    args = cli.parse_args()
    args.fn(args)
