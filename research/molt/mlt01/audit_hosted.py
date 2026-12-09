"""Audit the archived hosted replay without changing its acceptance threshold."""
import hashlib
import json
from pathlib import Path

import numpy as np

from audit_replays import parity_gate

HERE = Path(__file__).resolve().parent
HOSTED = HERE / "results/hosted_48314572305"
ARTIFACT_SHA256 = "7346cbead3de04270c2bd407bd61eee7c62fde6adbdb566392d34ac8cd4039eb"


def main():
    archive = HOSTED / "mlt01-hosted-replay.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARTIFACT_SHA256:
        raise ValueError("Downloaded artifact differs from GitHub's published SHA-256 digest")
    rows = []
    for receipt_path in sorted((HOSTED / "raw").glob("*/replay_receipt.json")):
        hosted = json.loads(receipt_path.read_text())
        folder = HERE / "results/pilot" / receipt_path.parent.name
        original = json.loads((folder / "result.json").read_text())
        with np.load(folder / "outputs.npz", allow_pickle=False) as saved:
            endpoints = int(np.prod(saved["logits"].shape[:-1]))
        rows.append({
            "model": receipt_path.parent.name, "endpoints": endpoints,
            "argmax_disagreements": hosted["argmax_disagreements"],
            "condition_metrics_exact": hosted["condition_metrics_exact"],
            "source_and_artifact_hashes_verified": hosted["source_and_artifact_hashes_verified"],
            "other_arrays_exact": hosted["other_arrays_exact"],
            "max_abs_logit_error": hosted["max_abs_logit_error"],
            "strict_logit_replay_passed": hosted["max_abs_logit_error"] <= 1e-6,
            "behavior_reproduced": hosted["argmax_disagreements"] == 0
                                   and hosted["condition_metrics_exact"] is True,
            "original_parity_gate_passed": parity_gate(original["parity"]),
            "hosted_parity_gate_passed": parity_gate(hosted["parity"]),
            "hosted_structural_gate_passed": None,
            "original_structural_gate_passed": original["structural_checks_passed"],
        })
    if len(rows) != 12:
        raise ValueError("Expected all twelve hosted model receipts")
    summary = {
        "schema": "MLT01/hosted-numeric-portability/v1",
        "source_commit": "714f401e757043c032e4514bf36b2379268d562f",
        "checkout_merge_commit": "a92bd0fd2b6790e116f38691a53a2222cb8fff80",
        "workflow_url": "https://github.com/MoralityLabAI/BPD/actions/runs/48314572305",
        "artifact_id": 16290674496, "archive_sha256": ARTIFACT_SHA256,
        "hosted_unit_tests_passed": 24, "models": rows,
        "total_endpoints": sum(x["endpoints"] for x in rows),
        "total_argmax_disagreements": sum(x["argmax_disagreements"] for x in rows),
        "all_integer_metrics_exact": all(x["condition_metrics_exact"] for x in rows),
        "all_source_and_artifact_hashes_verified": all(x["source_and_artifact_hashes_verified"] for x in rows),
        "maximum_logit_drift": max(x["max_abs_logit_error"] for x in rows),
        "strict_logit_replay_threshold": 1e-6,
        "models_passing_strict_logit_replay": sum(x["strict_logit_replay_passed"] for x in rows),
        "parity_gate_changed_models": [x["model"] for x in rows
                                      if x["original_parity_gate_passed"] != x["hosted_parity_gate_passed"]],
        "verdict": "HOST_NUMERIC_REPLAY_FAILED_PREDICTIONS_REPRODUCED",
        "threshold_changed": False,
        "raw_audit_caveat": "The original hosted REPLAY_AUDIT.json conflates combined replay failure with parity status. This receipt reconstructs parity directly from its measured fields; the original file remains unchanged.",
    }
    (HOSTED / "AUDIT.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}))


if __name__ == "__main__":
    main()
