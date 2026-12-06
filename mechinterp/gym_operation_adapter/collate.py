"""Combine Codex sources into a private, review-only operator corpus."""

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from intake import archive_sessions, inspect_records, local_records, protected_path

FAMILIES = {
    "BPD": r"\bbpd\b|behavioral parameter decomposition",
    "TRM": r"\b(?:trm|trmp|fsi[-_ ]?04|tiny recursive model)\b",
    "LDT": r"\b(?:ldt|hybridtrmldt|loop depth transformer)\b",
    "LoopScope": r"\bloop[-_ ]?scope(?:[-_ ]?\d+[a-z]?)?\b",
    "activation_intervention": (
        r"activation[-_ ](?:patch|steer|interven)|causal intervention|"
        r"depth[-_ ]steer|donor[-_ ](?:patch|swap)|\bactgra\b"
    ),
    "parameter_decomposition": (
        r"param(?:eter)?[-_ ]decomp(?:osition)?|component[-_ ](?:decomp|flow)|"
        r"\bblc[-_ ]?\d+"
    ),
    "mechanistic_geometry": (
        r"mechanistic geometry|manifold[-_ ](?:geometry|curvature)|"
        r"causal geometry|state[-_ ]radius|dark[-_ ]fiber|tangent[-_ ]projection"
    ),
    "EvalMath": r"\bevalmath\b|mechanistic[-_ ]resolution|matched[-_ ]sham",
    "Inkling": r"\binkling\b|\bink[-_ ]bpd",
    "low_VRAM": r"low[-_ ]vram|\b(?:rtx[-_ ]?3050|collatz[-_ ]3050)\b|\b[468]\s*gib\b.{0,20}\bvram|nvidia-smi --query-gpu=memory|\bvramorama\b",
}
CAMPAIGNS = {
    "collatz-3050": r"collatz[-_ ](?:3050|supervision)|collatz.{0,40}\b3050\b",
    "native-trm": r"fsi[-_ ]?04|\btrmp[-_ ]|native[-_ ]trm|trm[-_ ]curation",
    "ldt-fiber": r"(?:fg|gram)[-_ ]ldt|hybridtrmldt|ldt[-_ ]fiber",
    "loopscope": FAMILIES["LoopScope"],
    "inkling-component-flow": r"ink[-_ ]bpd|inkling[-_ ]component[-_ ]flow",
    "amm-strategy-memory": r"\b(?:bpd[-_])?amm[-_ ]?\d+|strategy[-_ ]memory",
    "blc": r"\b(?:bpd[-_])?blc[-_ ]?\d+",
    "depth-steering": r"depth[-_ ]steer|\bdt0[123][a-z]?\b",
    "actgra": r"\bactgra\b",
    "bdb-vram": r"bdb[-_ ]expanded|bdbx_onebit",
    "nc09-fixed12": r"\bnc[-_ ]?09\b|\bfc0[1-5]\b",
    "parameter-decomp": r"param(?:eter)?[-_ ]decomp(?:osition)?",
    "evalmath-planning": r"evalmath[-_/ ]mechinterp[-_ ]power|\bfsi[-_ ]?01\b",
}
OPERATION = re.compile(
    r"\b(?:python[\d.]*|pytest|uv run|git|rg|curl|ssh|Get-Content|"
    r"Get-FileHash|Get-ChildItem|bash|powershell|write_stdin|exec_command|"
    r"gh run|nvidia-smi|receipt|preflight|intervention|calibrat|traceback)",
    re.I,
)
FAILURE = re.compile(
    r"(?:exit code[: ]+[1-9]\d*|Traceback \(most recent call last\)|"
    r"out of memory|\bFAILED\b|REDESIGN_OR_PILOT_ONLY|\b(?:timed out|aborted)\b)",
    re.I,
)
NON_OPERATION = re.compile(
    r"(?m)^\s*(?:# AGENTS\.md instructions|<environment_context>|"
    r"Message Type:|::browser-complete)|execute mgo-01|gym_operation_adapter/intake\.py",
    re.I,
)
SESSION_ID = re.compile(
    r"(?i)([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})\.jsonl(?:\.zst)?$"
)


def labels(text, patterns):
    return {name for name, pattern in patterns.items() if re.search(pattern, text, re.I)}


def action_text(event):
    if event["kind"] == "tool_pair":
        return event["call"]["text"]
    return event["text"]


def trajectory(items):
    """Use user turns and command inputs as anchors, retaining paired observations."""
    turns = [[]]
    for item in items:
        if item["kind"] == "user" and turns[-1]:
            turns.append([])
        turns[-1].append(item)

    retained, families, campaigns = [], set(), set()
    inherited = set()
    inherited_campaigns = set()
    for turn in turns:
        anchors = [
            action_text(event) for event in turn
            if event["kind"] in {"user", "tool_pair"}
            and not NON_OPERATION.search(action_text(event))
        ]
        turn_families = labels("\n".join(anchors), FAMILIES)
        turn_campaigns = labels("\n".join(anchors), CAMPAIGNS)
        if turn_families:
            inherited = turn_families
            inherited_campaigns = turn_campaigns
        # Follow short recovery exchanges without pulling long unrelated turns.
        elif turn and turn[0]["kind"] == "user" and (
            len(turn[0]["text"]) > 320 or NON_OPERATION.search(turn[0]["text"])
        ):
            inherited = set()
            inherited_campaigns = set()
        if not inherited or not any(
            event["kind"] == "tool_pair"
            and OPERATION.search(event["call"]["tool"] + " " + action_text(event))
            for event in turn
        ):
            continue
        retained.extend(turn)
        families.update(inherited)
        campaigns.update(inherited_campaigns)
    return retained, sorted(families), sorted(campaigns)


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def dump_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def dump_rows(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=True) + "\n")


def campaign_groups(rows):
    components = []
    for row in rows:
        names = set(row["campaigns"])
        if not names:
            continue
        overlaps = [component for component in components if component & names]
        for component in overlaps:
            components.remove(component)
            names.update(component)
        components.append(names)
    groups = {name: sorted(component) for component in components for name in component}
    for row in rows:
        if not row["campaigns"]:
            row["group"] = None
            row["planned_split"] = "unresolved_review"
            continue
        component = groups[row["campaigns"][0]]
        group = "+".join(component)
        row["group"] = group
        # Component-level proposals only. Nothing goes into an active split.
        bucket = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 10
        row["planned_split"] = "development" if bucket < 2 else "train"


def deduplicate(entries):
    """Merge canonical ID and observable hash matches transitively."""
    lookup = {}
    clusters = []
    for entry in entries:
        keys = [("id", entry["session_id"])]
        if entry["visible_events"]:
            keys.append(("events", entry["observable_sha256"]))
        matches = {lookup[key] for key in keys if key in lookup}
        leader = min(matches, default=len(clusters))
        if not matches:
            clusters.append((set(), []))
        group_keys, members = clusters[leader]
        for index in sorted(matches - {leader}):
            old_keys, old_members = clusters[index]
            group_keys.update(old_keys)
            members.extend(old_members)
            clusters[index] = None
        group_keys.update(keys)
        members.append(entry)
        for key in group_keys:
            lookup[key] = leader
    return [cluster[1] for cluster in clusters if cluster is not None]


def inspect_session(source, identity, records, reference, counts):
    entry = inspect_records(records, counts, retain_unpaired=True)
    entry.update(source=source, session_id=identity.lower(), reference=str(reference))
    entry["items"], entry["families"], entry["campaigns"] = trajectory(entry["items"])
    return entry


def inspect_local(task):
    source, sid, path, reference = task
    counters = Counter()
    entry = inspect_session(source, sid, local_records(path), reference, counters)
    if path.suffix == ".zst":
        counters["zstd_rollouts"] += 1
        entry["compressed_file_sha256"] = file_sha(path)
    return entry, counters


def collect(args):
    out = args.out.resolve()
    if any((parent / ".git").exists() for parent in (out, *out.parents)):
        raise ValueError("private output must be outside a Git checkout")
    if out.exists():
        raise FileExistsError(out)
    counts = defaultdict(Counter)
    entries = []

    archive = args.archive.resolve()
    manifest = json.loads((archive.parent / "manifest.json").read_bytes())
    expected = {row["session_id"]: row["included_events"] for row in manifest["sessions"]}
    raw_counts = Counter()
    raw_types = Counter()

    def count_records(sid, records):
        for record in records:
            raw_counts[sid] += 1
            raw_types[record[2]["payload"]["type"]] += 1
            yield record

    for sid, records in archive_sessions(archive):
        if sid.lower() == args.exclude_session:
            for _ in count_records(sid, records):
                pass
            counts["hf_archive"]["excluded_current_session"] += 1
            continue
        entries.append(inspect_session(
            "hf_archive", sid, count_records(sid, records), archive.name, counts["hf_archive"]
        ))
    if raw_counts != {sid: count for sid, count in expected.items() if count}:
        raise ValueError("archive session event counts differ from the pinned manifest")

    if raw_types != manifest["event_counts"]:
        raise ValueError("archive event-type counts differ from the pinned manifest")

    local_tasks = []
    for source, root in args.local:
        counts[source]["files_seen"] += 0
        root = Path(root).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in sorted(root.rglob("*.jsonl*")):
            if (
                path.is_symlink() or not path.is_file() or not path.name.startswith("rollout-")
                or not path.name.endswith((".jsonl", ".jsonl.zst"))
            ):
                counts[source]["skipped_unrecognized_file"] += 1
                continue
            if protected_path(path, root):
                counts[source]["skipped_protected_path"] += 1
                continue
            match = SESSION_ID.search(path.name)
            if not match:
                counts[source]["skipped_unrecognized_session_id"] += 1
                continue
            sid = match[1].lower()
            if sid == args.exclude_session:
                counts[source]["excluded_current_session"] += 1
                continue
            local_tasks.append((source, sid, path, path.relative_to(root)))

    def collect_local(results):
        for index, (entry, counters) in enumerate(results, 1):
            counts[entry["source"]].update(counters)
            entries.append(entry)
            if index % 100 == 0:
                print(f"Scanned {index}/{len(local_tasks)} local rollouts.", file=sys.stderr, flush=True)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            collect_local(executor.map(inspect_local, local_tasks, chunksize=1))
    else:
        collect_local(map(inspect_local, local_tasks))

    rows = []
    clusters = deduplicate(entries)
    for cluster in clusters:
        reasons = sorted({reason for entry in cluster for reason in entry["quarantine"]})
        for entry in cluster:
            entry["merged_quarantine"] = reasons
        if reasons:
            continue
        eligible = [entry for entry in cluster if entry["items"]]
        if not eligible:
            continue
        representative = max(
            eligible, key=lambda entry: (entry["visible_events"], entry["source"] != "hf_archive")
        )
        row_id = representative["session_id"]
        origins = sorted({entry["source"] for entry in cluster})
        counts[representative["source"]]["selected_trajectories"] += 1
        representative["selected"] = True
        rows.append({
            "schema": "mgo.trajectory.v1", "id": row_id,
            "source": representative["source"], "source_presence": origins,
            "source_sha256": representative["sha256"], "families": representative["families"],
            "campaigns": sorted({name for entry in cluster for name in entry["campaigns"]}),
            "events": representative["items"],
            "training_admission": False,
        })

    campaign_groups(rows)
    family_counts = Counter(family for row in rows for family in row["families"])
    family_by_source = defaultdict(Counter)
    event_counts = Counter()
    for row in rows:
        family_by_source[row["source"]].update(row["families"])
        event_counts.update(event["kind"] for event in row["events"])
    for row in rows:
        event_counts["tool_outputs_with_failure_signal"] += sum(
            bool(FAILURE.search(event["result"]["text"]))
            for event in row["events"] if event["kind"] == "tool_pair"
        )
    out.mkdir(parents=True)
    inventory = [{key: value for key, value in entry.items() if key != "items"} for entry in entries]
    archive_files = {}
    for name in (".gitattributes", "README.md", "manifest.json", archive.name):
        path = archive.parent / name
        archive_files[name] = {"bytes": path.stat().st_size, "sha256": file_sha(path)}
    receipt = {
        "schema": "mgo.coverage.v1",
        "archive_revision": args.revision,
        "archive_files": archive_files,
        "archive_events": sum(raw_counts.values()),
        "archive_event_types": dict(raw_types),
        "archive_sessions": len(expected),
        "archive_nonempty_sessions": len(raw_counts),
        "source_counts": {source: dict(counter) for source, counter in counts.items()},
        "unique_session_clusters": len(clusters),
        "duplicate_source_records": len(entries) - len(clusters),
        "cross_source_clusters": sum(len({entry["source"] for entry in group}) > 1 for group in clusters),
        "quarantined_clusters": sum(bool(group[0]["merged_quarantine"]) for group in clusters),
        "trajectories": len(rows),
        "families": dict(family_counts),
        "families_by_source": {source: dict(counter) for source, counter in family_by_source.items()},
        "retained_events": dict(event_counts),
        "campaign_groups": dict(Counter(row["group"] or "unresolved" for row in rows)),
        "proposed_splits": dict(Counter(row["planned_split"] for row in rows)),
        "training_admitted": 0,
    }
    dump_rows(out / "operation_trajectories.jsonl", rows)
    dump_rows(out / "source_inventory.jsonl", inventory)
    dump_json(out / "coverage.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local", required=True, action="append", nargs=2, metavar=("LABEL", "ROOT"))
    parser.add_argument("--exclude-session", default=os.environ.get("CODEX_SESSION_ID", ""))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1, help="Number of CPU workers for local files")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    collect(args)
