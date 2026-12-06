"""Integrate verified archive projections into a private MGO trajectory bundle."""

import argparse
import ast
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import zipfile

from collate import campaign_groups
from recover_remote import GPU, pair_fingerprint, project, recover


def sha(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, indent=2) + "\n").encode()


def jsonl_bytes(rows):
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows).encode()


def rows_in(data):
    return [json.loads(line) for line in data.splitlines() if line]


def read_bundle(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate ZIP member")
        payloads = {name: archive.read(name) for name in names}
    checks = payloads.pop("SHA256SUMS").decode().splitlines()
    declared = dict(line.split("  ", 1)[::-1] for line in checks)
    if len(declared) != len(checks) or {k: sha(v) for k, v in payloads.items()} != declared:
        raise ValueError("bundle checksum mismatch")
    return payloads


def blocks_from_local(text):
    # Native stored projections use str(list); some clients record plain stdout.
    if text.startswith("["):
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError, RecursionError):
            return []
        if isinstance(value, list):
            return value
    return [{"text": text}]


def provenance_key(session, call_line, result_line):
    return session.lower(), call_line, result_line


def deduplicate(locals_, remote, hashes):
    """Prefer existing local evidence and keep distinct hardware measurements."""
    stats = Counter(local_trajectories=len(locals_), remote_operations_checked=len(remote))
    local_ids = {
        identity.lower()
        for row in locals_ for identity in (row["id"], *row.get("session_aliases", []))
    }
    local_locators = set()
    local_fingerprints = set()
    local_observations = defaultdict(list)
    commands = {row["command"] for row in remote}
    local_command_hits = set()
    for row in locals_:
        for event in row["events"]:
            if event["kind"] != "tool_pair":
                continue
            stats["local_tool_pairs_checked"] += 1
            call, result = event["call"], event["result"]
            for identity in (row["id"], *row.get("session_aliases", [])):
                local_locators.add(provenance_key(identity, call["line"], result["line"]))
            if call.get("truncated") or result.get("truncated"):
                continue
            local_fingerprints.add(pair_fingerprint(call["text"], result["text"]))
            for command in commands:
                # Module/path or query is still recognizable through the wrappers.
                probe = command.removeprefix("python -m unittest ").removesuffix(" -v")
                if probe not in call["text"]:
                    continue
                local_command_hits.add(command)
                try:
                    observed = project(call["text"], blocks_from_local(result["text"]), command)
                except ValueError:
                    continue
                local_observations[command].append((observed, set(row["campaigns"])))

    kept, duplicates = [], []
    seen_locators, seen_fingerprints, seen_semantics = set(), set(), set()
    for row in remote:
        ev = row["evidence"]
        loc = provenance_key(ev["session_id"], ev["call_line"], ev["result_line"])
        stats["local_session_identity_matches"] += loc[0] in local_ids
        fingerprint = hashes.get(row["id"])
        observed = row["observation"]
        command = row["command"]
        semantic = (row["campaign"], command, json.dumps(observed, sort_keys=True))
        comparable = local_observations.get(command, ())
        stats["remote_operations_with_local_command_hits"] += command in local_command_hits
        stats["remote_operations_with_comparable_local_projections"] += bool(comparable)
        if loc in local_locators:
            reason = "local_source_locator"
        elif fingerprint and fingerprint in local_fingerprints:
            reason = "local_observable_pair_fingerprint"
        elif any(
            observed == other and (not GPU.fullmatch(command) or row["campaign"] in campaigns)
            for other, campaigns in comparable
        ):
            reason = "local_projected_operation"
        elif loc in seen_locators or ev["pair_sha256"] in seen_fingerprints:
            reason = "repeated_remote_source_pair"
        elif semantic in seen_semantics:
            reason = "repeated_remote_projected_operation"
        else:
            kept.append(row)
            seen_locators.add(loc)
            seen_fingerprints.add(ev["pair_sha256"])
            seen_semantics.add(semantic)
            continue
        duplicates.append({"operation_id": row["id"], "reason": reason})
    stats["duplicates_against_local"] = sum(row["reason"].startswith("local_") for row in duplicates)
    stats["duplicates_within_recovery"] = len(duplicates) - stats["duplicates_against_local"]
    stats["retained_remote_operations"] = len(kept)
    return kept, duplicates, dict(stats)


def recovery_trajectories(kept, inventory):
    by_session = defaultdict(list)
    refs = {row["session_id"]: row for row in inventory if row["source"] == "hf_archive"}
    for row in kept:
        by_session[row["evidence"]["session_id"]].append(row)
    for sid, operations in by_session.items():
        source = refs[sid]
        if not source["merged_quarantine"]:
            raise ValueError("bounded integration expects the original quarantined source")
        operations.sort(key=lambda row: row["evidence"]["call_line"])
        source["bounded_recovery_operations"] = len(operations)
        events = [{"kind": "bounded_operation", **operation} for operation in operations]
        yield {
            "schema": "mgo.trajectory.v1",
            "id": sid,
            "source": "hf_archive",
            "source_presence": ["hf_archive"],
            "source_sha256": source["sha256"],
            "evidence_scope": "bounded_recovery_only",
            "source_session_quarantined": True,
            "families": sorted({family for event in events for family in event["families"]}),
            "campaigns": sorted({event["campaign"] for event in events}),
            "events": events,
            "training_admission": False,
        }


def coverage_report(coverage, admission, tokens):
    counts = coverage["source_counts"]
    d = coverage["operation_deduplication"]
    recovery = coverage["bounded_remote_recovery"]
    lines = [
        "# MGO-01 source inventory and coverage", "",
        f"The pinned Hugging Face archive revision is `{coverage['archive_revision']}`. "
        f"Its manifest records {coverage['archive_sessions']} sessions, including "
        f"{coverage['archive_nonempty_sessions']} populated sessions and {coverage['archive_events']:,} events.", "",
        "| Source | Populated sessions or local files | Whole-session quarantine | Trajectories |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in ("hf_archive", "local_active", "local_archived"):
        count = counts[name]
        lines.append(f"| {name} | {count['files_seen']:,} | {count.get('quarantined_files', 0):,} | "
                     f"{count.get('selected_trajectories', 0) + count.get('bounded_recovery_trajectories', 0)} |")
    lines.extend([
        "",
        f"The merged corpus contains {coverage['trajectories']} trajectories. It retains "
        f"{coverage['retained_events']['tool_pair']:,} full local call/result pairs and "
        f"{recovery['operations']} bounded remote operations. The source sessions for the bounded observations remain quarantined.",
        "",
        f"Deduplication compared {d['remote_operations_checked']} recovered operations against "
        f"{d['local_tool_pairs_checked']:,} local pairs across {d['local_trajectories']} trajectories. "
        f"It removed {d['duplicates_against_local']} against local evidence and {d['duplicates_within_recovery']} within the recovery input.",
        "",
        "The comparison used source-session and line identity, exact retained pair fingerprints and supported command/result projections. "
        "Matching GPU projections require a shared campaign for semantic deduplication. Historical archive and local inventory deduplication counts are recorded in coverage.json.",
        "",
        "| Operation family | Trajectories | Bounded remote operations |",
        "| --- | ---: | ---: |",
    ])
    for family in sorted(coverage["families"].keys() | admission["candidate_counts_by_family"].keys()):
        lines.append(f"| {family.replace('_', ' ')} | {coverage['families'].get(family, 0)} | "
                     f"{recovery['operations_by_family'].get(family, 0)} |")
    lines.extend([
        "",
        "Family labels can overlap. The bounded operations are review material outside the candidate datasets and every active split.",
        f"The candidate datasets contain {sum(v['rows'] for v in admission['datasets'].values())} rows. "
        f"Proxy accounting totals {tokens['estimated_candidate_target_tokens']:,} candidate target tokens, "
        "including both preference alternatives. Admitted training yield is zero.",
        "",
        "The recovery audit and its review plan accompany the original source inventory, evidence index, admission manifest and token accounting in the private ZIP.",
        "",
    ])
    return "\n".join(lines)


def integrate(base, recovery, archive):
    coverage = json.loads(base["coverage.json"])
    admission = json.loads(base["admission_manifest.json"])
    if "bounded_remote_recovery" in coverage or admission["training_admission"]:
        raise ValueError("expected the original review-only bundle")
    local = rows_in(base["operation_trajectories.jsonl"])
    if any(row["source"] == "hf_archive" or row["training_admission"] is not False for row in local):
        raise ValueError("expected a local-only, unadmitted trajectory corpus")
    inventory = rows_in(base["source_inventory.jsonl"])
    remote = rows_in(recovery["remote-operations.jsonl"])
    audit = json.loads(recovery["audit-receipt.json"])
    revision = coverage["archive_revision"]
    digest = coverage["archive_files"][archive.name]["sha256"]
    if (audit["archive_revision"], audit["archive_sha256"]) != (revision, digest):
        raise ValueError("recovery belongs to a different archive")
    hashes = {}
    verified = recover(archive, digest, revision, json.loads(recovery["review-plan.json"]),
                       pair_fingerprints=hashes)
    if remote != verified or len(remote) != audit["recovered_operations"]:
        raise ValueError("bounded operations differ from a replay of the reviewed archive projection")
    kept, duplicates, stats = deduplicate(local, remote, hashes)
    recovered = list(recovery_trajectories(kept, inventory))
    combined = local + recovered
    if len({row["id"] for row in combined}) != len(combined):
        raise ValueError("overlapping trajectory envelope IDs require review")
    campaign_groups(combined)
    for row in recovered:
        row["planned_split"] = "unresolved_review"

    family_counts = defaultdict(Counter)
    for row in combined:
        family_counts[row["source"]].update(row["families"])
    coverage.update(
        trajectories=len(combined),
        families=dict(Counter(family for r in combined for family in r["families"])),
        families_by_source={k: dict(v) for k, v in family_counts.items()},
        campaign_groups=dict(Counter(r["group"] or "unresolved" for r in combined)),
        proposed_splits=dict(Counter(r["planned_split"] for r in combined)),
        operation_deduplication={**stats, "duplicate_receipts": duplicates},
        bounded_remote_recovery={
            "trajectories": len(recovered), "operations": len(kept),
            "operations_by_family": dict(Counter(f for r in kept for f in r["families"])),
            "source_sessions_released_from_quarantine": 0,
        },
    )
    coverage["source_counts"]["hf_archive"]["bounded_recovery_trajectories"] = len(recovered)
    coverage["retained_events"]["bounded_operation"] = len(kept)
    trajectory_data = jsonl_bytes(combined)
    kept_data = jsonl_bytes(kept)
    admission["bounded_remote_recovery"] = {
        "trajectory_file": "operation_trajectories.jsonl", "trajectory_file_sha256": sha(trajectory_data),
        "projection_file": "remote_recovered_operations.jsonl", "projection_file_sha256": sha(kept_data),
        "disposition": "QUARANTINE", "purpose": "review_material", "training_admission": False,
        "active_split": None, "candidate_rows_added": 0,
        "operations": [
            {"id": r["id"], "trajectory_id": r["evidence"]["session_id"], "campaign": r["campaign"],
             "families": r["families"], "review_status": "verified_bounded_archive_projection",
             "disposition": "QUARANTINE", "active_split": None, "training_admission": False}
            for r in kept
        ],
    }
    if admission["custody"]["active_rows_by_split"] or any(r["training_admission"] for r in admission["candidates"]):
        raise ValueError("review bundle contains active training rows")
    evidence = rows_in(base["trajectory_evidence.jsonl"])
    evidence.extend(
        {"trajectory_id": r["id"], "campaign_report_references": [],
         "observed_exact_commit_or_blob_references": [],
         "bounded_operation_ids": [event["id"] for event in r["events"]],
         "scope": "Verified archive projection. Call and result locators are attached to each bounded operation."}
        for r in recovered
    )
    report = coverage_report(coverage, admission, json.loads(base["token_accounting.json"]))
    merged = {
        **base,
        "admission_manifest.json": json_bytes(admission),
        "coverage.json": json_bytes(coverage),
        "coverage_report.md": report.encode(),
        "operation_trajectories.jsonl": trajectory_data,
        "source_inventory.jsonl": jsonl_bytes(inventory),
        "trajectory_evidence.jsonl": jsonl_bytes(evidence),
        "remote_recovered_operations.jsonl": kept_data,
        "remote_recovery_review_plan.json": recovery["review-plan.json"],
        "remote_recovery_audit_receipt.json": recovery["audit-receipt.json"],
    }
    return merged, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("base-bundle", "recovery-bundle", "archive", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or any((parent / ".git").exists() for parent in out.parents):
        raise ValueError("write to a new private path outside Git")
    merged, coverage = integrate(read_bundle(args.base_bundle), read_bundle(args.recovery_bundle), args.archive)
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
        for name, data in sorted(merged.items()):
            bundle.writestr(name, data)
        bundle.writestr("SHA256SUMS", "".join(f"{sha(data)}  {name}\n" for name, data in sorted(merged.items())))
    if read_bundle(out) != merged:
        raise ValueError("merged bundle verification failed")
    print(json.dumps({**coverage["operation_deduplication"],
                      "total_trajectories": coverage["trajectories"],
                      "bounded_remote_recovery": coverage["bounded_remote_recovery"]}))


if __name__ == "__main__":
    main()
