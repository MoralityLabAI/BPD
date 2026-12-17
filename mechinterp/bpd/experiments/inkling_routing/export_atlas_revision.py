"""Export compact, development-only INK-ATLAS-01 JSONL for DataGoblin."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SCHEMA = "bpd/ink-atlas01-native-development/v1"
RECORD_SCHEMA = "bpd.ink_atlas01.mechanistic_revision.v1"


def compact_arms(arms):
    result = {}
    for name, arm in arms.items():
        observations = []
        for intervention in arm["interventions"]:
            for signed in intervention["signed"]:
                hook = signed["hook"]
                observations.append({
                    "sites": intervention["sites"],
                    **{key: value for key, value in signed.items() if key != "hook"},
                    "delivered": hook["delivered"],
                    "native_reader_calls": hook["calls"],
                    "max_message_parity_abs": hook["max_message_parity_abs"],
                })
        result[name] = {key: value for key, value in arm.items() if key != "interventions"}
        result[name]["observations"] = observations
    return result


def export(report_path: Path, out: Path) -> int:
    raw = report_path.read_bytes()
    source = json.loads(raw)
    if (source["schema"] != SOURCE_SCHEMA or source["training_updates"] != 0
            or source["paid_api_calls"] != 0 or source["status"].endswith("_IN_PROGRESS")):
        raise ValueError("finalized offline development receipt required")
    journal = report_path.with_name(report_path.name + ".forwards.jsonl").read_bytes()
    journal_digest = hashlib.sha256(journal).hexdigest()
    if journal_digest != source["forward_receipts_sha256"]:
        raise ValueError("forward receipt SHA256 mismatch")
    plan = source["plan"]
    manifest = source.get("checkpoint_manifest", {})
    common = {
        "schema_version": RECORD_SCHEMA,
        "experiment_id": "INK-ATLAS-01",
        "split": "development",
        "training_eligible": False,
        "evidence_class": "engineering_development" if source["forwards_completed"] else "preflight_only",
        "run_status": source["status"],
        "receipt_sha256": hashlib.sha256(raw).hexdigest(),
        "forward_receipts_sha256": journal_digest,
        "runner_sha256": source["runner_sha256"],
        "transformers_commit": source["source_commit"],
        "transformers_modeling_blob": source.get("source_blob"),
        "checkpoint_manifest_sha256": manifest.get("sha256"),
        "checkpoint_sha256_verified": manifest.get("sha256") == plan["checkpoint_sha256_expected"],
        "independent_checkpoints": source["independent_checkpoints"],
        "basis": plan["basis"],
        "basis_sha256": plan["external_basis_sha256"],
        "basis_rank": plan["rank"],
        "factor_provenance_sha256": plan["factor_provenance_sha256"],
        "task_artifact_sha256": {key: plan[f"{key}_sha256"] for key in ("calibration", "evaluation")},
        "intervention": source["intervention"],
    }
    rows = [{**common, "record_type": "run",
             "failure_stage": source.get("failure", {}).get("stage"),
             "failure_type": source.get("failure", {}).get("type"),
             "forwards_completed": source["forwards_completed"],
             "forwards_attempted": source["forwards_attempted"],
             "basis_column_sha256": source.get("basis_column_sha256"),
             "direction_sha256": source.get("direction_sha256"),
             "selection": source.get("selection")}]
    for partition in ("calibration", "evaluation"):
        for root in source[partition]:
            root_id = root["root_id"]
            row = {**common, "record_type": partition, "root_id": root_id,
                   "family_id": root["family_id"], "task": source["task_tokens"][root_id]}
            if partition == "calibration":
                for key in ("full", "local", "cross", "independent_joint", "convergence",
                            "tied_sum_relative_error", "resolved", "scale"):
                    row[key] = root[key]
            else:
                row.update(clean=root["clean"], arms=compact_arms(root["arms"]))
            rows.append(row)
    out.parent.mkdir(parents=True, exist_ok=True)
    encoded = [json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) for row in rows]
    with out.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(encoded) + "\n")
    return len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(f"Exported {export(args.report, args.out)} records")


if __name__ == "__main__":
    main()
