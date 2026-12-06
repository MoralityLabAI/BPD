"""Verify and assemble MGO-01 review candidates without admitting training rows."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from collate import dump_json, dump_rows, file_sha

TRM_COMMIT = "af43e48b1ed472eef88bedd0cfa8f4f8aefb49b5"
TRM_MANIFEST_GIT_BLOB = "50d6e8741489b3a434b80a94822fff0d5e5c458c"
TRM_EXPORT = "mechinterp/bpd/experiments/trm_curation/results/datagoblin_export"


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_curation(directory):
    path = directory / "manifest.json"
    raw = path.read_bytes()
    git_blob = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
    if git_blob != TRM_MANIFEST_GIT_BLOB:
        raise ValueError("TRM manifest is not the pinned Git blob")
    manifest = json.loads(raw)
    if manifest["train_only"] is not True or manifest["evaluation_rows_exported"] != 0:
        raise ValueError("TRM export lacks train-only custody")
    decision_name = "candidate_decisions.jsonl"
    pair_name = "curation_preferences.jsonl"
    for name in (decision_name, pair_name):
        if file_sha(directory / name) != manifest["files_sha256"][name]:
            raise ValueError(f"TRM receipt hash mismatch for {name}")
    decisions = read_rows(directory / decision_name)
    pairs = read_rows(directory / pair_name)
    by_id = {row["record_id"]: row for row in decisions}
    if not (
        len(by_id) == len(decisions) == manifest["total_candidate_decisions"]
        and len(pairs) == manifest["verified_preference_pairs"]
    ):
        raise ValueError("TRM receipt counts or uniqueness do not match")
    if any(row["split"] != "train" or row["evaluation_leakage"] is not False for row in decisions):
        raise ValueError("TRM source contains rows outside declared train custody")
    output, seen = [], set()
    for index, pair in enumerate(pairs, 1):
        if pair["split"] != "train" or pair["evaluation_leakage"] is not False:
            raise ValueError("TRM comparison is outside declared train custody")
        sides = []
        for key in ("chosen", "rejected"):
            side = pair[key]
            original = by_id[side["record_id"]]
            provenance = original["provenance"]
            if (
                original["input"] != side["input"]
                or original["mechanistic_features"] != side["mechanistic_features"]
                or original["outcome"]["realized_gain"] != side["realized_gain"]
                or any(pair[field] != provenance[field] for field in ("root", "window", "checkpoint_sha256"))
            ):
                raise ValueError(f"TRM comparison {index} is not matched to both action receipts")
            sides.append(side)
        chosen, rejected = sides
        margin = chosen["realized_gain"] - rejected["realized_gain"]
        signature = chosen["record_id"], rejected["record_id"]
        if (
            signature in seen or chosen["input"] == rejected["input"] or not margin > 0
            or not math.isclose(margin, pair["realized_margin"], rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError(f"TRM comparison {index} has an invalid preference")
        seen.add(signature)
        output.append({
            "id": f"trm-curation-{index:03d}", "kind": "matched_preference",
            "source": "BPD_train_fit_receipts", "source_exposure": "train_fit",
            "families": ["BPD", "TRM", "activation_intervention"],
            "campaign": "native-trm",
            "context": {
                "experiment": "BPD-TRM-CURATE-02", "root": pair["root"], "window": pair["window"],
                "checkpoint_sha256": pair["checkpoint_sha256"],
                "criterion": "realized gain on the same train feedback view",
            },
            "chosen": chosen["input"], "rejected": rejected["input"],
            "chosen_gain": chosen["realized_gain"], "rejected_gain": rejected["realized_gain"],
            "gain_margin": margin, "source_split": "train",
            "evidence": {
                "commit": TRM_COMMIT, "path": f"{TRM_EXPORT}/{pair_name}",
                "sha256": manifest["files_sha256"][pair_name], "source_line": index,
                "decision_sha256": manifest["files_sha256"][decision_name],
                "decision_ids": list(signature),
            },
            "review_status": "matched_source_receipts_verified",
            "training_admission": False,
        })
    return output


def reviewed_actions(trajectories, reviews):
    by_id = {row["id"]: row for row in trajectories}
    output, instructions = [], []
    action_signatures = set()
    for spec in reviews:
        trajectory = by_id[spec["session"]]
        pair, = [
            event for event in trajectory["events"]
            if event["kind"] == "tool_pair" and event["call"]["line"] == spec["call_line"]
        ]
        call, result = pair["call"], pair["result"]
        if (
            not call["call_id"] or call["call_id"] != result["call_id"]
            or call["truncated"] or result["truncated"]
            or call["line"] >= result["line"] or not re.search(spec["expect"], result["text"], re.I)
            or spec["action_excerpt"] not in call["text"]
        ):
            raise ValueError(f"reviewed action {spec['id']} no longer matches its observed receipt")
        digest = hashlib.sha256(result["text"].encode("utf-8")).hexdigest()
        # Deduplicate the target within a task. Repeated results can corroborate a
        # test without adding a second imitation target for the same command.
        signature = spec["campaign"], spec["action_excerpt"]
        if signature in action_signatures:
            raise ValueError(f"duplicate action target {spec['id']}")
        action_signatures.add(signature)
        provenance = {
            "source": trajectory["source"], "session": trajectory["id"],
            "source_sha256": trajectory["source_sha256"], "call_line": call["line"],
            "result_line": result["line"], "result_text_sha256": digest,
        }
        common = {
            "source": trajectory["source"], "source_exposure": "private_observed_operation",
            "families": spec["families"], "campaign": spec["campaign"],
            "provenance": provenance, "training_admission": False,
        }
        if "instruction" in spec:
            instructions.append({
                **common, "id": spec["id"] + "-instruction", "kind": "instruction_sft",
                "instruction": spec["instruction"], "response": spec["response"],
                "review_status": "checked_against_paired_observation",
            })
        output.append({
            **common, "id": spec["id"], "kind": "tool_action_imitation",
            "context": spec["context"],
            "target": {"tool": call["tool"], "observed_action_excerpt": spec["action_excerpt"]},
            "outcome": spec["outcome"],
            "review_status": "paired_tool_receipt_verified",
        })
    return output, instructions


def matched_recoveries(tools, reviews):
    by_id = {row["id"]: row for row in tools}
    pairs = []
    for spec in reviews:
        if "prefers_over" not in spec:
            continue
        chosen, rejected = by_id[spec["id"]], by_id[spec["prefers_over"]]
        cp, rp = chosen["provenance"], rejected["provenance"]
        if (
            cp["session"] != rp["session"] or cp["source_sha256"] != rp["source_sha256"]
            or cp["call_line"] <= rp["result_line"]
            or chosen["campaign"] != rejected["campaign"] or chosen["target"] == rejected["target"]
        ):
            raise ValueError("reviewed recovery does not share the failed action's task context")
        pairs.append({
            "id": chosen["id"] + "-pair", "kind": "matched_preference",
            "source": chosen["source"], "source_exposure": chosen["source_exposure"],
            "families": chosen["families"], "campaign": chosen["campaign"],
            "context": spec["matched_context"], "match_basis": spec["match_basis"],
            "chosen": chosen["target"], "rejected": rejected["target"],
            "observed_outcomes": {"chosen": chosen["outcome"], "rejected": rejected["outcome"]},
            "evidence": {"chosen": cp, "rejected": rp},
            "review_status": "matched_recovery_receipts_verified",
            "training_admission": False,
        })
    return pairs


def token_accounting(sft, tools, preferences, tokenizer_path=None, tokenizer_id=None):
    tokenizer = None
    if tokenizer_path:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    method = (
        "CPU proxy tokenizer; separate text fields, no special tokens or chat template"
        if tokenizer else "UTF-8 bytes divided by 4, rounded up per lane"
    )
    def total(texts):
        return sum(len(text.encode("utf-8")) for text in texts)

    def compact(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    lanes = {
        "instruction_sft": (
            [row["instruction"] for row in sft], [row["response"] for row in sft], len(sft),
        ),
        "tool_action_imitation": (
            [row["context"] for row in tools], [compact(row["target"]) for row in tools], len(tools),
        ),
        "matched_preference": (
            [compact(row["context"]) for row in preferences],
            [compact(row[key]) for row in preferences for key in ("chosen", "rejected")],
            len(preferences),
        ),
    }
    accounting = {}
    for lane, (context, targets, count) in lanes.items():
        context_bytes, target_bytes = total(context), total(targets)
        accounting[lane] = {
            "rows": count, "context_utf8_bytes": context_bytes, "target_utf8_bytes": target_bytes,
            "estimated_context_tokens": (
                sum(len(tokenizer.encode(text, add_special_tokens=False).ids) for text in context)
                if tokenizer else math.ceil(context_bytes / 4)
            ),
            "estimated_target_tokens": (
                sum(len(tokenizer.encode(text, add_special_tokens=False).ids) for text in targets)
                if tokenizer else math.ceil(target_bytes / 4)
            ),
        }
    return {
        "method": method,
        "scope": "Candidate payloads only; excludes dataset wrappers and result context.",
        "tokenizer": {"id": tokenizer_id, "sha256": file_sha(tokenizer_path)} if tokenizer else None,
        "preference_note": "Both alternatives count toward preference target volume, not an SFT quota.",
        "lanes": accounting,
        "estimated_candidate_target_tokens": sum(row["estimated_target_tokens"] for row in accounting.values()),
        "estimated_admitted_train_tokens": 0,
        "admitted_train_tokens": 0,
    }


def assemble(directory, curation, reviews, tokenizer_path=None, tokenizer_id=None):
    public = Path(__file__).with_name("reviewed_public_examples.jsonl")
    trajectory = read_rows(directory / "operation_trajectories.jsonl")
    public_examples = read_rows(public)
    review_inputs = read_rows(reviews)
    tools, logged_examples = reviewed_actions(trajectory, review_inputs)
    sft = public_examples + logged_examples
    preferences = load_curation(curation) + matched_recoveries(tools, review_inputs)
    datasets = {
        "instruction_sft_candidates.jsonl": sft,
        "tool_action_imitation_candidates.jsonl": tools,
        "matched_preference_candidates.jsonl": preferences,
    }
    for name, dataset in datasets.items():
        dump_rows(directory / name, dataset)

    # Keep the active split empty. Source-fit evidence cannot become independent evaluation.
    candidates = [
        {
            "id": row["id"], "file": name, "campaign": row["campaign"],
            "original_exposure": row["source_exposure"], "review_status": row["review_status"],
            "disposition": "QUARANTINE", "active_split": None, "training_admission": False,
        }
        for name, dataset in datasets.items() for row in dataset
    ]
    accounting = token_accounting(sft, tools, preferences, tokenizer_path, tokenizer_id)
    manifest = {
        "schema": "mgo.admission.v1",
        "training_admission": False, "admission_authority": "data_steward",
        "reasons": ["rights_and_provider_terms_unresolved", "steward_admission_pending",
                    "candidate_group_custody_unresolved", "target_tokenizer_unpinned"],
        "custody": {
            "active_rows_by_split": {},
            "historical_TRM_pairs_originate_in_train_fit_view": True,
            "prior_train_fit_pairs_are_ineligible_for_independent_evaluation": True,
            "protected_evaluation_included": False,
        },
        "candidate_counts_by_source": dict(Counter(
            row.get("source", "public_reports") for dataset in datasets.values() for row in dataset
        )),
        "candidate_counts_by_family": dict(Counter(
            family for dataset in datasets.values() for row in dataset for family in row["families"]
        )),
        "datasets": {
            name: {"rows": len(rows), "sha256": file_sha(directory / name)}
            for name, rows in datasets.items()
        },
        "candidates": candidates,
    }
    dump_json(directory / "admission_manifest.json", manifest)
    dump_json(directory / "token_accounting.json", accounting)
    print(json.dumps(accounting))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--trm-curation", type=Path, required=True)
    parser.add_argument("--reviewed-actions", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, help="Optional local tokenizer.json for offline counting")
    parser.add_argument("--tokenizer-id", help="Model identifier and immutable revision of the proxy")
    args = parser.parse_args()
    if bool(args.tokenizer) != bool(args.tokenizer_id):
        parser.error("--tokenizer and --tokenizer-id must be supplied together")
    assemble(args.bundle, args.trm_curation, args.reviewed_actions, args.tokenizer, args.tokenizer_id)
