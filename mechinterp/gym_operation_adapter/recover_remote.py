"""Project reviewed, bounded observations from direct archive tool pairs.

The normal importer keeps whole-session quarantine. This separate review lane
writes no transcript text, tool output, user messages, paths from the host,
or data from evaluation operations. It never executes observed commands.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

from collate import dump_rows, file_sha
from intake import HOME, PROTECTED, SECRET, archive_sessions, visible

# Extra exclusions for selection from a mixed-custody session.
EVALUATION = re.compile(
    r"\b(?:sealed|holdout|heldout|confirmation)\b|"
    r"\b(?:case|root)_\d+\.json\b|\b(?:gold|answers)[.-](?:jsonl?|csv)\b",
    re.I,
)
SHELL = re.compile(r'(?<!\w)(?:cmd|"cmd")\s*:\s*("(?:\\.|[^"\\])*")')
UNITTEST = re.compile(
    r"python -m unittest (?:discover -s experiments/[a-z0-9_]+/tests|"
    r"experiments\.[a-z0-9_]+\.tests\.test_contracts) -v"
)
WINDOWS_DISCOVERY = re.compile(
    r"& [A-Z]:[\\/][a-zA-Z0-9_]+[\\/]python\.exe -X utf8 -B -S -m "
    r"(unittest discover -s experiments/[a-z0-9_]+/tests -v)"
)
WRAPPED_UNITTEST = re.compile(
    r"raise SystemExit\(subprocess\.call\(\[sys\.executable,'-X','utf8','-B','-m',"
    r"'unittest','(experiments\.[a-z0-9_]+\.tests\.test_contracts)','-v'\]\)\)"
)
GPU = re.compile(
    r"nvidia-smi --query-gpu=(?:name,driver_version,memory.total|"
    r"name,memory.total,memory.used,memory.free|"
    r"utilization.gpu,memory.used,memory.total|memory.used,memory.total,utilization.gpu|"
    r"memory.used,memory.free,utilization.gpu)"
    r" --format=csv,noheader"
)
APPROVAL = "The following is the Codex agent history whose request action you are assessing."
SAFE_LABEL = re.compile(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,79}")
GPU_ROW = {
    "name,driver_version,memory.total":
        r"^NVIDIA GeForce RTX 3050(?: Laptop GPU)?, [0-9.]+, (\d+) MiB$",
    "name,memory.total,memory.used,memory.free":
        r"^NVIDIA GeForce RTX 3050(?: Laptop GPU)?, (\d+) MiB, (\d+) MiB, (\d+) MiB$",
    "utilization.gpu,memory.used,memory.total": r"^(\d+) %, (\d+) MiB, (\d+) MiB$",
    "memory.used,memory.total,utilization.gpu": r"^(\d+) MiB, (\d+) MiB, (\d+) %$",
    "memory.used,memory.free,utilization.gpu": r"^(\d+) MiB, (\d+) MiB, (\d+) %$",
}
GPU_FIELDS = {
    "name,driver_version,memory.total": ("total_mib",),
    "name,memory.total,memory.used,memory.free": ("total_mib", "used_mib", "free_mib"),
    "utilization.gpu,memory.used,memory.total": ("utilization_percent", "used_mib", "total_mib"),
    "memory.used,memory.total,utilization.gpu": ("used_mib", "total_mib", "utilization_percent"),
    "memory.used,memory.free,utilization.gpu": ("used_mib", "free_mib", "utilization_percent"),
}


def safe_pair(call, output):
    texts = (block["text"] for block in output
             if isinstance(block, dict) and isinstance(block.get("text"), str))
    values = [call, *texts, *(stdout for _, stdout in result_blocks(output))]
    for value in values:
        if any(pattern.search(value) for pattern in (PROTECTED, SECRET, EVALUATION)):
            raise ValueError("selected pair contains a custody or credential signal")


def result_blocks(output):
    if not isinstance(output, list):
        raise ValueError("expected typed tool result blocks")
    for block in output:
        if not isinstance(block, dict) or not isinstance(block.get("text"), str):
            continue
        text = block["text"]
        try:
            obj = json.loads(text)
        except ValueError:
            yield None, text
            continue
        if not isinstance(obj, dict):
            continue
        for key in ("result", "value", "r", "v"):
            if isinstance(obj.get(key), dict):
                obj = obj[key]
                break
        if type(obj.get("exit_code")) is int and isinstance(obj.get("output"), str):
            yield obj["exit_code"], obj["output"]


def project(call, output, command):
    """Verify the command and export only the recognized aggregate result."""
    safe_pair(call, output)
    shell = [json.loads(m[1]) for m in SHELL.finditer(call)]
    command_lines = []
    for script in shell:
        for segment in re.split(r"[;\r\n]", script):
            line = segment.strip()
            windows = WINDOWS_DISCOVERY.fullmatch(line)
            wrapped = WRAPPED_UNITTEST.fullmatch(line)
            if windows:
                line = "python -m " + windows[1]
            elif wrapped:
                line = "python -m unittest " + wrapped[1] + " -v"
            command_lines.append(line)
    if command_lines.count(command) != 1:
        raise ValueError("command must occur once as a literal shell command")
    is_test = UNITTEST.fullmatch(command)
    is_gpu = GPU.fullmatch(command)
    if not (is_test or is_gpu):
        raise ValueError("unsupported recovery command")
    operation = "unittest" if is_test else "nvidia-smi"
    if sum(len(re.findall(r"\b" + operation + r"\b", script)) for script in shell) != 1:
        raise ValueError("a sibling command makes the observation ambiguous")
    observations = []
    for code, stdout in result_blocks(output):
        if is_test:
            # A null, missing or nonzero tool exit cannot verify a passing fixture.
            if code == 0 and re.search(r"(?m)^OK\r?$", stdout):
                for match in re.finditer(r"(?m)^Ran (\d+) tests? in [0-9.]+s\r?$", stdout):
                    observations.append({"tests_passed": int(match[1]), "exit_code": 0})
        elif is_gpu:
            if code not in (0, None):
                continue
            fields = command.split("=", 1)[1].split()[0]
            for line in stdout.splitlines():
                match = re.fullmatch(GPU_ROW[fields], line.strip())
                if match is None:
                    continue
                result = dict(zip(GPU_FIELDS[fields], map(int, match.groups())))
                if "utilization_percent" in result and not 0 <= result["utilization_percent"] <= 100:
                    continue
                capacity = result.get("total_mib", 65536)
                if not 0 < capacity <= 65536 or any(
                    not 0 <= result[key] <= capacity
                    for key in ("used_mib", "free_mib") if key in result
                ):
                    continue
                if fields.startswith("name,"):
                    result["device_family"] = "RTX 3050"
                if code is not None:
                    result["exit_code"] = code
                observations.append(result)
    if len(observations) != 1:
        raise ValueError("expected one unambiguous bounded observation")
    return observations[0]


def pair_fingerprint(call_text, result_text):
    return hashlib.sha256(
        json.dumps([call_text, result_text], ensure_ascii=True).encode()
    ).hexdigest()


def recover(archive, digest, revision, plan, *, pair_fingerprints=None):
    if not re.fullmatch(r"[0-9a-f]{40}", revision) or file_sha(archive) != digest:
        raise ValueError("archive pin or checksum is invalid")
    requests = defaultdict(dict)
    for item in plan:
        if any(not SAFE_LABEL.fullmatch(item[key]) for key in ("id", "campaign", "family")):
            raise ValueError("invalid review labels")
        if item["call_line"] in requests[item["session_id"]]:
            raise ValueError("call selected twice")
        requests[item["session_id"]][item["call_line"]] = item
    rows, accepted = [], set()
    for sid, records in archive_sessions(archive):
        if sid not in requests:
            continue
        calls, results, call_counts = {}, defaultdict(list), Counter()
        approval = False
        for line, _, event in records:
            p = event["payload"]
            kind, cid = p["type"], p.get("call_id")
            if kind == "message" and p.get("role") == "user":
                content = p.get("content")
                approval |= isinstance(content, list) and any(
                    isinstance(block, dict) and str(block.get("text", "")).lstrip().startswith(APPROVAL)
                    for block in content
                )
            if kind in {"function_call", "custom_tool_call"} and cid:
                call_counts[cid] += 1
                if line in requests[sid]:
                    calls[cid] = line, p
            elif kind in {"function_call_output", "custom_tool_call_output"} and cid in calls:
                results[cid].append((line, p))
        if approval:
            raise ValueError("approval transcripts cannot supply direct operations")
        for cid, (line, p) in calls.items():
            spec = requests[sid][line]
            if call_counts[cid] != 1 or len(results[cid]) != 1:
                raise ValueError("selected call does not have a unique direct result")
            result_line, result = results[cid][0]
            if result_line != spec["result_line"] or result_line <= line:
                raise ValueError("source-line pair changed")
            call = p.get("arguments", p.get("input"))
            if not isinstance(call, str) or p.get("name") != "exec":
                raise ValueError("expected a direct exec wrapper")
            observation = project(call, result.get("output"), spec["command"])
            if observation != spec["observation"]:
                raise ValueError(f"reviewed observation changed for {spec['id']}")
            if pair_fingerprints is not None:
                call_item = visible({"type": "response_item", "payload": p})
                result_item = visible({"type": "response_item", "payload": result})
                texts = (item["text"] for item in (call_item, result_item))
                if all(len(item["text"]) <= 12000 for item in (call_item, result_item)):
                    pair_fingerprints[spec["id"]] = pair_fingerprint(
                        *(HOME.sub("<HOME>", text) for text in texts)
                    )
            accepted.add((sid, line))
            rows.append({
                "schema": "mgo.remote_operation.v1", "id": spec["id"],
                "campaign": spec["campaign"], "families": [spec["family"]],
                "source": "hf_archive", "command": spec["command"], "observation": observation,
                "evidence": {
                    "archive_revision": revision, "archive_sha256": digest, "session_id": sid,
                    "call_line": line, "result_line": result_line,
                    "pair_sha256": hashlib.sha256(json.dumps(
                        [p, result], sort_keys=True, ensure_ascii=True, separators=(",", ":")
                    ).encode()).hexdigest(),
                },
                "training_admission": False,
            })
    if len(accepted) != len(plan):
        raise ValueError("some reviewed pairs were not found as direct operations")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("review IDs must be unique")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--review-plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if any((parent / ".git").exists() for parent in out.parents):
        raise ValueError("private recovery belongs outside Git")
    if out.exists():
        raise FileExistsError(out)
    plan = json.loads(args.review_plan.read_bytes())
    rows = recover(args.archive, args.sha256, args.revision, plan)
    dump_rows(out, rows)
    print(json.dumps({"recovered_operations": len(rows), "training_admitted": 0}))


if __name__ == "__main__":
    main()
