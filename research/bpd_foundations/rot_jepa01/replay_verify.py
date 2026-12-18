"""Same-host bit-exact determinism replay verifier for BPD-ROT-JEPA-01 (unmodified experiment functions)."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import time
from pathlib import Path

import torch

from research.bpd_foundations.rot_jepa01 import experiment as ex


def verify_replay(main_dir: Path, out_json: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    main_receipt = json.loads((main_dir / "receipt.json").read_text(encoding="utf-8"))
    t0 = time.monotonic()

    all_seeds = (*ex.TRAIN_SEEDS, *ex.TUNE_SEEDS, *ex.DEV_SEEDS)
    bundles = {sd: ex.build_root_bundle(sd, teacher_steps=128, bpd_steps=32) for sd in all_seeds}

    # Check 24/24 model weight SHA-256 identity
    inv = main_receipt["root_inventory"]
    expected_weights = {
        x["seed"]: x["weight_sha256"]
        for group in ("train_roots", "tune_roots", "dev_roots")
        for x in inv[group]
    }
    weight_mismatches = []
    for sd, b in bundles.items():
        if b["weight_sha256"] != expected_weights[sd]:
            weight_mismatches.append({"seed": sd, "main": expected_weights[sd], "replay": b["weight_sha256"]})

    tmp_dir = Path(tempfile.mkdtemp(prefix="rot_jepa01_replay_"))
    try:
        train_b = [bundles[s] for s in ex.TRAIN_SEEDS]
        tune_b = [bundles[s] for s in ex.TUNE_SEEDS]
        dev_b = [bundles[s] for s in ex.DEV_SEEDS]
        replay_lane, replay_raw_hashes = ex.run_lane(
            train_b,
            tune_b,
            dev_b,
            op_id=1,
            donor_mode="nearest_opp_l90",
            fit_steps=240,
            out_raw_dir=tmp_dir / "raw",
            save_raw=True,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    raw_mismatches = []
    for fname, expected_sha in main_receipt["raw_sha256"].items():
        got_sha = replay_raw_hashes.get(fname)
        if got_sha != expected_sha:
            raw_mismatches.append({"file": fname, "main": expected_sha, "replay": got_sha})

    metric_match_k1 = replay_lane["gap_1_primary"] == main_receipt["primary_lane"]["gap_1_primary"]
    metric_match_k3 = replay_lane["gap_3_unseen"] == main_receipt["primary_lane"]["gap_3_unseen"]
    tuning_match = replay_lane["within_root_tuning"] == main_receipt["primary_lane"]["within_root_tuning"]

    status = (
        "EXACT_SAME_HOST_REPLAY_PASS"
        if (not weight_mismatches and not raw_mismatches and metric_match_k1 and metric_match_k3 and tuning_match)
        else "REPLAY_MISMATCH"
    )
    report = {
        "status": status,
        "scope": "same-host bit-exact replay of all 24 roots, primary tuning, cross-root fit, and all 12 dev raw NPZs",
        "wall_seconds": time.monotonic() - t0,
        "weights_checked": len(expected_weights),
        "weight_mismatches": weight_mismatches,
        "raw_npz_checked": len(main_receipt["raw_sha256"]),
        "raw_mismatches": raw_mismatches,
        "tuning_exact_match": tuning_match,
        "primary_k1_exact_match": metric_match_k1,
        "secondary_k3_exact_match": metric_match_k3,
        "main_receipt_sha256": hashlib.sha256((main_dir / "receipt.json").read_bytes()).hexdigest(),
    }
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    if status != "EXACT_SAME_HOST_REPLAY_PASS":
        raise SystemExit(1)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("main_dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    verify_replay(a.main_dir, a.out)


if __name__ == "__main__":
    main()
