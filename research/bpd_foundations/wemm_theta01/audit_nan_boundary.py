"""Check native boundary calibration counts and the predetermined dose rule."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import require
from research.bpd_foundations.wemm_theta01.audit_nan_native_feedback import yes_no
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import prompts
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


FRACTIONS = (0.03, 0.12, 0.24, 0.36)


def audit(folder):
    status = json.loads((folder/"supervisor.json").read_text(encoding="utf-8"))
    out = folder/"worker"
    receipt = json.loads((out/"metrics.json").read_text(encoding="utf-8"))
    path = out/"boundary_calibration.npz"
    require(status["child_exit"] == 0 and not status["stop_reason"], "Incomplete boundary worker")
    require(sha256_file(path) == receipt["raw_sha256"], "Native boundary raw bundle altered")
    require(receipt["native_first_boundary_replay_full_logits_bitwise"], "Native zero-edit parity missing")
    rows = receipt["roster"]
    previous = {r["question"] for split in prompts().values() for r in split}
    require(len(rows) == 24 and not previous.intersection(row["question"] for row in rows),
            "One or more fit-only questions collide with the previous native development")
    valid = []
    margin_diagnostics = {}
    with np.load(path, allow_pickle=False) as raw:
        labels = raw["labels"]
        np.testing.assert_array_equal(labels, [yes_no(row) for row in rows])
        native = raw["native_ab"].astype(np.float64)
        clean = native.argmax(-1) == labels
        truth_sign = 1 - 2 * labels.astype(np.int64)
        native_margin = truth_sign * (native[:, 0] - native[:, 1])
        true_tokens = np.array(receipt["choice_ids"])[labels]
        require(int(clean.sum()) == receipt["doses"]["native"]["correct_ab"], "Native accuracy differs")
        require(int((raw["native_top"] == true_tokens).sum()) == receipt["doses"]["native"]["full_head_exact_token_correct"],
                "Native full head decision count differs")
        original = raw["original_boundary"].astype(np.float64)
        clean_radius = np.linalg.norm(original, axis=1)
        for fraction in FRACTIONS:
            key = str(fraction)
            logits = raw[f"{key}_ab"]
            patched = raw[f"{key}_site"].astype(np.float64)
            result = logits.argmax(-1) == labels
            chord = float(np.max(abs(np.linalg.norm(patched-original, axis=1)/(clean_radius*fraction) - 1)))
            radius = float(np.max(abs(np.linalg.norm(patched, axis=1)/clean_radius - 1)))
            broken = int((clean & ~result).sum())
            eligible = broken >= 3 and radius <= 0.005 and chord <= 0.03
            values = {"correct_ab": int(result.sum()), "clean_correct_broken": broken,
                      "clean_wrong_improved": int((~clean & result).sum()),
                      "full_head_exact_token_correct": int((raw[f"{key}_top"] == true_tokens).sum()),
                      "max_relative_chord_error": chord, "max_relative_radius_error": radius, "eligible": eligible}
            for name, value in values.items():
                np.testing.assert_allclose(value, receipt["doses"][key][name], atol=1e-12, rtol=0)
            ab = logits.astype(np.float64)
            margin_shift = truth_sign * (ab[:, 0] - ab[:, 1]) - native_margin
            positive = native_margin > 0
            margin_diagnostics[key] = {
                "max_abs_answer_margin_shift": float(np.max(abs(margin_shift))),
                "median_abs_answer_margin_shift": float(np.median(abs(margin_shift))),
                "originally_correct_turned_into_ties": int(((ab[:, 0] == ab[:, 1]) & positive).sum()),
                "largest_fraction_of_positive_margin_erased": float(
                    np.max(np.maximum(0.0, -margin_shift[positive]) / native_margin[positive])
                ) if positive.any() else None,
            }
            if eligible:
                valid.append(fraction)
    selected = min(valid) if valid else None
    require(selected == receipt["selected_chord_fraction"], "Reported dose does not match the frozen eligibility rule")
    return {"passed": True, "fit_only_cases": 24, "matched_boundary_writes_checked": 4 * 24,
            "eligible_chord_fractions": valid, "selected_chord_fraction": selected,
            "native_min_correct_answer_margin": float(np.min(native_margin[clean])) if clean.any() else None,
            "dose_margin_diagnostics": margin_diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = audit(args.directory)
    with args.out.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
