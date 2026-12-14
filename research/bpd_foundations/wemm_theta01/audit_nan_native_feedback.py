"""Audit native held-out conditional decisions, matched state writes and raw receipts."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import require, softmax
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


ARMS = ("clean", "lesion", "known_inverse", "initial", "wemm_clean", "wemm_task", "wemm_rotate_a", "wemm_rotate_b",
        "direct_clean", "direct_task", "qwen_clean", "wrong_clean")


def yes_no(row):
    integers = list(map(int, re.findall(r"\d+", row["question"])))
    yes = integers[0] > integers[1] if row["task"] == "compare" else integers[0] % 2 == 1
    return 0 if yes else 1


def audit(folder):
    supervisor = json.loads((folder / "supervisor.json").read_text(encoding="utf-8"))
    require(supervisor["started"] and supervisor["child_exit"] == 0 and supervisor["stop_reason"] is None,
            "The supervised native worker did not complete")
    data = folder / "worker"
    receipt = json.loads((data / "metrics.json").read_text(encoding="utf-8"))
    path = data / "readout.npz"
    require(sha256_file(path) == receipt["readout_sha256"], "Native raw readout hash mismatch")
    roster = receipt["roster"]["development"]
    fit = receipt["roster"]["fit"]
    require(len(roster) == 96 and len(fit) == 48 and len({row["id"] for row in roster + fit}) == 144,
            "Registered native case roster differs")
    require(set(receipt["readout"]) == set(ARMS), "Native readout omitted an arm")
    notes = {}
    max_chord = 0.0
    max_radius = 0.0
    with np.load(path, allow_pickle=False) as raw:
        labels = raw["labels"]
        np.testing.assert_array_equal(labels, [yes_no(row) for row in roster])
        choices = raw["choice_token_ids"]
        np.testing.assert_array_equal(choices, receipt["choice_token_ids"])
        clean = raw["clean_choices"]
        base_correct = clean.argmax(-1) == labels
        damaged = raw["lesion_choices"].argmax(-1) == labels
        inverse = raw["known_inverse_choices"].argmax(-1) == labels
        np.testing.assert_array_equal(inverse, base_correct)
        native_correct = raw["native_bf16_choices"].argmax(-1) == labels
        compare = np.array([row["task"] == "compare" for row in roster])
        arms = {}
        for name in ARMS:
            data_logits = raw[f"{name}_choices"]
            arm = receipt["readout"][name]
            correct = data_logits.argmax(-1) == labels
            rebuilt = {"correct": int(correct.sum()), "retained_initially_correct": int((base_correct & correct).sum()),
                       "recovered": int((base_correct & ~damaged & correct).sum()),
                       "corrupted": int((base_correct & damaged & ~correct).sum()),
                       "full_head_exact_token_correct": int((raw[f"{name}_native_top"] == choices[labels]).sum())}
            for metric, value in rebuilt.items():
                require(value == arm[metric], f"Readout count mismatch for {name}/{metric}")
            p = softmax(clean)
            q = softmax(data_logits)
            kl = float(np.mean((p * (np.log(p) - np.log(q))).sum(-1)))
            np.testing.assert_allclose(kl, arm["kl_to_clean_ab"], rtol=0, atol=1e-12)
            if name != "clean":
                reference = raw["clean_site" if name == "lesion" else "lesion_site"].astype(np.float64)
                patched = raw[f"{name}_site"].astype(np.float64)
                err = float(np.max(abs(np.linalg.norm(patched - reference, axis=1) / raw["dose"] - 1)))
                radius = float(np.max(abs(np.linalg.norm(patched, axis=1) / np.linalg.norm(reference, axis=1) - 1)))
                max_chord, max_radius = max(max_chord, err), max(max_radius, radius)
            arms[name] = correct
            notes[name] = {**rebuilt, "compare_correct": int((correct & compare).sum()),
                           "parity_correct": int((correct & ~compare).sum()),
                           "correct_token_top1_rank_median": float(np.median(raw[f"{name}_answer_rank"]))}
        primary = base_correct * (arms["wemm_clean"].astype(np.int8) - arms["wemm_task"])
        sham = base_correct * (arms["wemm_rotate_a"].astype(np.int8) - arms["wemm_rotate_b"])
    require(max(max_chord, max_radius) < 2e-5, "Native repaired states missed their matched physical dose")
    pilot = {"schema_version": 1, "experiment_id": "Nanbeige4.3-native-final-visit-Theta-feedback",
             "independent_unit": "independent arithmetic prompt conditional on one pretrained checkpoint",
             "alpha": "0.05", "scientific_min_effect": "0.10", "target_effect": "0.15",
             "measurement_resolution": "0.000002", "sham_quantile": "0.95", "sham_confidence": "0.95",
             "planned_comparisons": 1, "confirm_units_planned": 96,
             "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
             "pilot": [{"unit_id": row["id"], "paired_effect": str(int(a)), "sham_effects": [str(int(b))]}
                       for row, a, b in zip(roster, primary, sham, strict=True)]}
    return {"passed": True, "raw_readout_sha256": receipt["readout_sha256"],
            "matched_development_writes": 96 * (len(ARMS) - 1), "development_prompts": len(roster),
            "trained_checkpoints": 1, "bf16_native_choice_correct": int(native_correct.sum()),
            "clean_correct_broken_by_lesion": int((base_correct & ~damaged).sum()),
            "max_relative_chord_error": max_chord, "max_relative_radius_error": max_radius,
            "registered_effect": float(primary.mean()), "max_abs_observed_sham": int(abs(sham).max()),
            "all_case_outcomes": notes}, pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("preflight", type=Path)
    args = parser.parse_args()
    out, pilot = audit(args.directory)
    for filename, data in ((args.output, out), (args.preflight, pilot)):
        with filename.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
