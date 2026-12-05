"""Produce BLC-08 smoke, verifier and preflight receipts from checkpoint logs."""

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import run
from analyze import boundary_answer, read_lines, sum_complete, summarize

PREFLIGHT_BLOB = "0ff062f76f5534d9f18425f986ae3e750397f50c"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def smoke(root, out):
    checkpoint = root / "smoke"
    records = read_lines(checkpoint / "calls.jsonl")
    diagnostic = read_lines(checkpoint / "transport-tail.jsonl")
    seen = [event["response"] for event in records + diagnostic if event["event"] == "end"]
    identity = [json.loads(row["body"]).get("model") if row.get("http_status") == 200 else None for row in seen]
    usage_complete = all(len(row["usage"]) == 3 for row in seen)
    receipt = dict(
        registered_starts=sum(row["event"] == "start" for row in records),
        diagnostic_starts=sum(row["event"] == "start" for row in diagnostic),
        responses=len(seen), exact_identity=sum(value == run.MODEL for value in identity),
        complete_usage=usage_complete,
        complete=len(seen) == 11 and all(value == run.MODEL for value in identity) and usage_complete,
        outcome_counts=dict(Counter(row.get("finish", "") for row in seen)),
    )
    dump(out / "smoke-transport.json", receipt)


def audit_inference(root, out):
    phases = {}
    for phase in ("smoke", "dev8", "train", "size", "verifier", "sham", "corruption"):
        records = read_lines(root / phase / "calls.jsonl")
        if phase == "smoke":
            records.extend(read_lines(root / phase / "transport-tail.jsonl"))
        if not records:
            continue
        caps = Counter(row["cap"] for row in records if row["event"] == "start")
        responses = [row["response"] for row in records if row["event"] == "end"]
        statuses = Counter(str(row.get("http_status")) for row in responses)
        identities = 0
        for row in responses:
            if row.get("http_status") == 200:
                try:
                    identities += json.loads(row["body"]).get("model") == run.MODEL
                except (ValueError, AttributeError):
                    pass
        phases[phase] = dict(
            attempts=sum(caps.values()), responses=len(responses), exact_model_id_responses=identities,
            complete_usage=sum(len(row["usage"]) == 3 for row in responses),
            assigned_completion_caps=dict(sorted(caps.items())), http_statuses=dict(statuses),
        )
    dump(out / "api-audit.json", dict(
        model=run.MODEL, endpoint=run.URL, phases=phases,
        total_attempts=sum(phase["attempts"] for phase in phases.values()),
        total_exact_model_id_responses=sum(phase["exact_model_id_responses"] for phase in phases.values()),
    ))


def verifier(root, out):
    rows = read_lines(root / "verifier" / "cells.jsonl")
    if not rows:
        return
    groups = []
    for cap in (256, 512):
        for arm in ("repeat", "inverse"):
            block = [row for row in rows if row["cap"] == cap and row["arm"] == arm]
            outcomes = Counter(f'{row["label"]}_{row["verdict"]}' for row in block)
            costs = sum_complete([row["response"]["usage"].get("total_tokens") for row in block])
            wrong_checks = sum(row["label"] == "wrong" for row in block)
            correct_checks = sum(row["label"] == "correct" for row in block)
            groups.append(dict(
                cap=cap, arm=arm, calls=len(block), outcomes=dict(outcomes), wrong_checks=wrong_checks,
                correct_checks=correct_checks, total_tokens=costs,
                solver_exact_checks=sum(row["response"]["answer"] == boundary_answer(row["task"]) for row in block),
                tokens_per_wrong_detected=costs / outcomes["wrong_reject"] if costs and outcomes["wrong_reject"] else None,
                latency_s=sum(row["response"]["latency_s"] for row in block),
                truncations=sum(row["response"].get("finish") == "length" for row in block),
            ))
    dump(out / "verifier.json", dict(planned_calls=64, recorded_calls=len(rows), groups=groups))


def preflight(root, out, script):
    code = script.read_bytes()
    blob = hashlib.sha1(f"blob {len(code)}\0".encode() + code).hexdigest()
    if blob != PREFLIGHT_BLOB:
        raise ValueError("EvalMath script does not match the pinned blob")
    primary = {
        (cell["root"], cell["arm"]): cell
        for cell in read_lines(root / "dev8" / "cells.jsonl")
        if (cell["depth"], cell["budget"]) == (16, 2048)
    }
    sham = {cell["root"]: cell for cell in read_lines(root / "sham" / "cells.jsonl")}
    spec = dict(
        schema_version=1, experiment_id="BLC08-NATIVE-MECHANISTIC-RESOLUTION",
        independent_unit="independent generator root under one hosted model",
        alpha=".05", scientific_min_effect=".08", target_effect=".125", measurement_resolution=".015625",
        sham_quantile=".95", sham_confidence=".95", planned_comparisons=1, confirm_units_planned=64,
        pilot_from_development_only=True, heldout_sealed=False, units_independent=True, physical_dose=None,
        pilot=[],
    )
    for seed in range(run.SEED, run.SEED + 8):
        a = primary.get((seed, "chunk_inverse"))
        b = primary.get((seed, "chunk_repeat"))
        if a and b:
            effect = int(a["exact"]) - int(b["exact"])
            spec["pilot"].append(dict(unit_id=str(seed), paired_effect=str(effect), sham_effects=[]))
    specs = {"native": spec}
    common = [row for row in spec["pilot"] if int(row["unit_id"]) in sham]
    if common:
        rows = []
        for row in common:
            seed = int(row["unit_id"])
            replica = sham[seed]
            original = primary[seed, "chunk_repeat"]
            if replica["graph_hash"] != original["graph_hash"]:
                raise ValueError("behavioral repeatability graph mismatch")
            rows.append(dict(row, sham_effects=[str(int(replica["exact"]) - int(original["exact"]))]))
        specs["behavioral"] = dict(spec, experiment_id="BLC08-BEHAVIORAL-REPEATABILITY",
                                   sham_source="same-input repeated-forward rerun", pilot=rows)
    outcomes = {}
    for name, values in specs.items():
        source, result = out / f"{name}-pilot.json", out / f"{name}-preflight.json"
        dump(source, values)
        proc = subprocess.run([
            sys.executable, str(script), "--pilot", str(source), "--strict", "--out", str(result),
        ], capture_output=True, text=True, check=False)
        (out / f"{name}-preflight.log").write_text(proc.stderr + proc.stdout + f"exit={proc.returncode}\n")
        outcomes[name] = proc.returncode
    dump(out / "preflight-status.json", dict(
        pinned_git_blob=blob, strict_exit_codes=outcomes, native_physical_dose=None,
        assessment="REDESIGN_OR_PILOT_ONLY",
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--evalmath", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.checkpoint_root, args.output
    out.mkdir(parents=True, exist_ok=True)
    for panel in ("reference", "smoke", "dev8", "size", "train", "sham"):
        checkpoint = root / panel
        if (checkpoint / "config.json").exists():
            dump(out / f"{panel}-report.json", summarize(checkpoint))
    smoke(root, out)
    audit_inference(root, out)
    verifier(root, out)
    preflight(root, out, args.evalmath)


if __name__ == "__main__":
    main()
