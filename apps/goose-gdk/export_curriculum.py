"""Export replay-verified public BPD calibration QA for DataGoblin intake.

This is a candidate manifest, never a training admission receipt. Exclude
all rows and derived paraphrases from BPD-COL-01 and downstream evaluation.
No provider transcript, pretrained model output, or held-out data is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import bridge

FAMILY = "BPD-COL-01-public-calibration"
SCHEMA = "bpd.goose.curriculum.v1"


def encoded(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def build(packet):
    if (packet["profile"] != "collatz"
            or packet["evidence_class"] != "EXACT_FINITE_DEVELOPMENT"
            or packet["verification"] != "retained_receipt_replayed"
            or packet["held_out_access"] is not False):
        raise ValueError("require fresh exact public replay")
    s = packet["summary"]
    source = packet["source"]
    rows = []

    def add(task, prompt, answer):
        row = {"schema": SCHEMA, "family": FAMILY, "task": task,
               "scope": "public_development_only", "split": "candidate_train",
               "evaluation_exclusion": [FAMILY, "BPD-COL-01", "derived_observer_benchmarks"],
               "source_revision": source["revision"],
               "source_receipt_sha256": source["receipt_sha256"],
               "verification": "exact_finite_oracle_replayed",
               "messages": [{"role": "user", "content": prompt},
                            {"role": "assistant", "content": encoded(answer).decode()}]}
        row["id"] = digest(encoded(row["messages"]))
        rows.append(row)

    spec = ("For the finite split-Collatz map on odd n <= d, let c=3 if n=1 "
            "mod 4 and c=1 otherwise. Let F_d(n) be (c*n+d) divided by its "
            "largest power of 2 divisor. The branch observer is (q(n),c(n)), "
            "where q labels the <2,3> residue orbit. Use exact arithmetic. ")
    a = s["d13_fixture"]
    for h, rank in enumerate(a["one_hot_stacked_observer_ranks"]):
        add("one_hot_observability_rank", spec +
            f"At d=13, form the stacked categorical observation matrix on the odd "
            f"one-hot states from times 0 through {h}. What is its rank? Return JSON.",
            {"rank": rank})
    for h, cells in enumerate(a["partition_cells_by_horizon"]):
        add("observer_partition", spec +
            f"At d=13, partition odd states by identical branch-observer words "
            f"from time 0 through {h}. Return the number of classes as JSON.",
            {"classes": len(cells)})
    for k, observer in (("positive_donor", "branch"), ("delayed_donor", "branch"),
                        ("identity_control", "branch"), ("quotient_only_null", "quotient-only")):
        item = a[k]
        add("exact_donor_trace", spec +
            f"At d=13, compare recipient {item['recipient']} and donor {item['donor']} "
            f"under the {observer} categorical observer. Give the squared one-hot state "
            "displacement and squared readout difference at horizons 0,1,2,3,4 as JSON.",
            {"state_squared_dose": item["physical_squared_dose"],
             "readout_squared_difference": item["readout_squared_difference_by_horizon"]})
    c = s["control_fixtures"]["d73_matched_effect_and_sham"]
    for k in ("effect", "same_future_sham"):
        item = c[k]
        add("matched_control", spec +
            f"At d=73 compare recipient {item['recipient']} and donor {item['donor']}. "
            "Return the squared physical dose and branch readout squared differences "
            "at horizons 0 through 4.",
            {"state_squared_dose": item["physical_squared_dose"],
             "readout_squared_difference": item["readout_squared_difference_by_horizon"]})
    d29 = s["control_fixtures"]["d29_same_future_observation_distinct_basins"]
    add("closure_vs_basin", spec +
        "At d=29 compare states 5 and 9. Do their complete branch-observer traces "
        "agree, and what are their eventual cycle minima? Return JSON.",
        {"same_infinite_observer_trace": d29["same_infinite_observer_trace"],
         "basins": d29["basins"]})
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate curriculum row")
    payload = b"".join(encoded(row) + b"\n" for row in rows)
    manifest = {"schema": "bpd.goose.curriculum_manifest.v1", "family": FAMILY,
                "status": "CANDIDATE_ONLY", "rows": len(rows),
                "payload": "records.jsonl", "sha256": digest(payload),
                "source": source, "exporter_sha256": digest(Path(__file__).read_bytes()),
                "independent_training_roots": 0, "provider_generated_rows": 0,
                "training_tokens_claimed": 0, "admitted_rows": 0,
                "evaluation_exclusion": [FAMILY, "BPD-COL-01", "derived_observer_benchmarks"],
                "intake_requirements": ["repository license/provenance review",
                    "global semantic and exact deduplication", "tokenize with target tokenizer",
                    "exclude family and descendants from evaluation"]}
    return payload, encoded(manifest) + b"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out", type=Path)
    g.add_argument("--verify", type=Path)
    a = p.parse_args()
    path = (a.out or a.verify).resolve()
    if bridge.ROOT in (path, *path.parents):
        p.error("use an external directory")
    if bridge.run(["git", "status", "--porcelain", "--untracked-files=all", "--",
                   Path(__file__).relative_to(bridge.ROOT).as_posix()]):
        p.error("exporter checkout must be clean")
    payload, manifest = build(bridge.make_packet("collatz"))
    if a.verify:
        if ((path / "records.jsonl").read_bytes() != payload
                or (path / "manifest.json").read_bytes() != manifest):
            raise ValueError("curriculum replay mismatch")
    else:
        path.mkdir()
        (path / "records.jsonl").write_bytes(payload)
        (path / "manifest.json").write_bytes(manifest)
    print(json.dumps({"status": "PASS", "candidate_rows": len(payload.splitlines()),
                      "path": str(path), "admitted_rows": 0}))


if __name__ == "__main__":
    main()
