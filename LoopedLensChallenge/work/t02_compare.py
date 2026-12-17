"""Recompute paired, root-level losses from the BPD-T02 public development archive."""

import hashlib
import itertools
import json
from pathlib import Path
import statistics
import sys


PROJECT = Path(__file__).resolve().parents[1]
INPUT_DIR = PROJECT / "work" / "t02"
OUTPUT_DIR = PROJECT / "outputs" / "tournament" / "t02"
ARCHIVE_REVISION = "f92ac307db91736a27c154b528da5ffd68012fbe"
ARMS = ("v1", "v2", "v2b", "v2c", "zero", "jacobian")
FILE_HASHES = {
    "package_bpd_t02_evidence.py": "d958d9ba5b9126f19901d3874e8c29d5e8a0d9c5d0de8f17650c377d75ccde58",
    "EVIDENCE_MANIFEST.json": "d8e5030569e423f251c55ba0147a93baa32c5893bd98ccc24225489c0e69631c",
    "evidence.npz": "ec5dec029718171b423e4c45d3abcd3303927e68d1c63591b82d8f43163ff7d1",
}


def loss(root, arm):
    if arm == "zero":
        return root["zero_effect_mse"]
    if arm == "jacobian":
        return root["local_jacobian_mse"]
    return root["mean_mse"][arm]


def compare_roots(roots):
    assert len(roots) == 4
    paired = {}
    for candidate, reference in itertools.combinations(ARMS, 2):
        deltas = [loss(root, reference) - loss(root, candidate) for root in roots]
        paired[f"{candidate} vs {reference}"] = {
            "wins": sum(delta > 0 for delta in deltas),
            "ties": deltas.count(0),
            "losses": sum(delta < 0 for delta in deltas),
            "mean_reference_minus_candidate_mse": statistics.mean(deltas),
            "ordered_root_deltas": deltas,
        }
    return {
        "model_roots": [root["root_id"] for root in roots],
        "mean_mse": {arm: statistics.mean(loss(root, arm) for root in roots) for arm in ARMS},
        "failed_predictions": {
            arm: sum(root["failed_predictions"][arm] for root in roots) for arm in ARMS[:4]
        },
        "paired_comparisons": paired,
    }


def write_json(filename, payload):
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    (OUTPUT_DIR / filename).write_bytes(data.encode("utf-8"))


def main():
    for name, expected in FILE_HASHES.items():
        observed = hashlib.sha256((INPUT_DIR / name).read_bytes()).hexdigest()
        if observed != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    sys.path.insert(0, str(INPUT_DIR))
    from package_bpd_t02_evidence import verify_archive

    replay, _, _ = verify_archive(INPUT_DIR / "evidence.npz", INPUT_DIR / "EVIDENCE_MANIFEST.json")
    comparison = [root for root in replay["roots"] if root["phase"] == "comparison"]
    assert replay["counts"]["roots_by_phase"] == {"calibration": 6, "comparison": 12}
    assert len(comparison) == 12 and replay["all_recorded_mse_recomputed"]
    tasks = sorted({root["task"] for root in comparison})
    paired = {task: compare_roots([root for root in comparison if root["task"] == task]) for task in tasks}
    result = {
        "repository": "https://github.com/MoralityLabAI/BPD/pull/248",
        "source": "58ee61fb5f6cb0623c6b20d0f403c22e1af9a0bf",
        "archive_revision": ARCHIVE_REVISION,
        "archive_url": f"https://github.com/MoralityLabAI/BPD/blob/{ARCHIVE_REVISION}/tournament/trm_ci/results/evidence.npz",
        "archive_sha256": FILE_HASHES["evidence.npz"],
        "archive_verifier_sha256": FILE_HASHES["package_bpd_t02_evidence.py"],
        "manifest_sha256": FILE_HASHES["EVIDENCE_MANIFEST.json"],
        "endpoint": "full-head finite-edit probability-effect mean squared error; smaller is better",
        "experimental_unit": "development TRM teacher root, all actions/horizons within root",
        "fresh_training_steps": 0,
        "comparison_family_predictions": sum(root["rows"] * 4 for root in comparison),
        "comparison": paired,
        "scope": "Four comparison teachers per task. Calibration teachers are excluded from all rankings. Native Jacobian has derivative access.",
        "scientific_winner": None,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json("replay.json", replay)
    write_json("comparison.json", result)
    print(f"Verified {replay['counts']['family_predictions']} predictions across {len(tasks)} tasks.")


if __name__ == "__main__":
    main()
