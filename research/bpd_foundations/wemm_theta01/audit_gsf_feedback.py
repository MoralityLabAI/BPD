"""Independently verify GSF-10 raw delivery, full-head outcomes and preflight inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_recurrent_feedback import require, softmax


def audit(folder):
    receipt = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    pilot = json.loads((folder / "preflight_input.json").read_text(encoding="utf-8"))["pilot"]
    path = folder / "full_readout.npz"
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == receipt["raw_readout_sha256"],
                "Readout hash differs from the run receipt")
    roster = receipt["roster"]["development"]
    fit = receipt["roster"]["feedback"]
    profile = receipt.get("score_profile", {
        "proposals": ["initial", "qwen", "wemm", "wemm_wrong", "wemm_stale", "random_a", "random_b", "physical"],
        "primary": ["wemm", "qwen"], "shams": ["random_a", "random_b"],
    })
    require(set(receipt["development"]) == {"frozen", *profile["proposals"]},
            "Readout arms differ from their registered score profile")
    prefixes = {tuple(row["prefix"]) for row in roster + fit}
    require(len(prefixes) == 120, "Duplicate feedback or readout prefix")
    require([row["id"] for row in roster] == [row["unit_id"] for row in pilot],
            "Preflight pairing differs from the registered development roster")
    max_dose, max_radius = 0.0, 0.0
    final = {}
    case_changes = {}
    comparisons = 0
    with np.load(path, allow_pickle=False) as data:
        labels = data["labels"]
        periods = data["periods"]
        np.testing.assert_array_equal(labels, [row["prefix"][-row["period"]] for row in roster])
        np.testing.assert_array_equal(periods, [row["period"] for row in roster])
        np.testing.assert_array_equal(np.bincount(periods)[1:], [24, 24, 24])
        base = data["frozen_logits"]
        clean_correct = base[:, :, -1].argmax(-1) == labels[:, None]
        clean_radius = [np.linalg.norm(data[f"clean_site_{visit}"].astype(np.float64), axis=-1)
                        for visit in (1, 3)]
        np.testing.assert_allclose(data["dose"], np.minimum(*clean_radius) * receipt["state_dose_fraction"],
                                   atol=1e-12, rtol=0)
        for name, arms in receipt["development"].items():
            for stage, item in arms.items():
                if name == "frozen":
                    visit, logits, registered = None, base, item
                else:
                    visit = int(stage[-1])
                    logits = data[f"{name}_{stage}_logits"]
                    clean = data[f"clean_site_{visit}"].astype(np.float64)
                    patched = data[f"{name}_{stage}_site"].astype(np.float64)
                    radius = np.linalg.norm(patched, axis=-1) / np.linalg.norm(clean, axis=-1)
                    dose = np.linalg.norm(patched - clean, axis=-1) / data["dose"]
                    max_dose = max(max_dose, float(np.max(abs(dose - 1))))
                    max_radius = max(max_radius, float(np.max(abs(radius - 1))))
                    require(np.array_equal(logits[:, :visit-1], base[:, :visit-1]), "Earlier full heads changed")
                    require(np.array_equal(logits[:, :, :-1], base[:, :, :-1]), "Untouched token logits changed")
                    comparisons += logits.shape[0]
                    registered = item["metrics"]
                prob = softmax(logits[:, :, -1])
                prob = prob[np.arange(len(labels))[:, None], np.arange(prob.shape[1]), labels[:, None]]
                correct = logits[:, :, -1].argmax(-1) == labels[:, None]
                arrays = {"probability": prob, "nll": -np.log(prob), "correct": correct,
                          "recovered": correct & ~clean_correct, "corrupted": ~correct & clean_correct,
                          "delayed_recovery": ~clean_correct[:, 0] & correct[:, -1],
                          "later_corruption": clean_correct[:, 0] & ~correct[:, -1]}
                for label, group in registered.items():
                    selector = np.ones(len(labels), dtype=bool) if label == "all" else periods == int(label[-1])
                    require(group["cases"] == selector.sum(), "Period count differs from receipt")
                    for field, values in arrays.items():
                        table = values[selector]
                        expected = table.sum(0) if table.dtype == np.bool_ else table.mean(0)
                        np.testing.assert_allclose(group[field], expected, atol=1e-12, rtol=0)
                if visit == 3:
                    final[name] = prob[:, -1]
                if visit is not None:
                    case_changes[f"{name}_{stage}"] = {
                        "recoveries": np.flatnonzero(arrays["recovered"][:, -1]).tolist(),
                        "corruptions": np.flatnonzero(arrays["corrupted"][:, -1]).tolist(),
                    }
        clean_final = base[:, -1, -1].astype(np.float64)
        recoveries = {}
        for index in case_changes[f"{profile['primary'][0]}_visit_3"]["recoveries"]:
            label = int(labels[index])
            margin = float(clean_final[index, label] - np.delete(clean_final[index], label).max())
            recoveries[str(index)] = {"id": roster[index]["id"], "period": int(periods[index]),
                                      "clean_correct_token_logit_margin": margin}
    require(comparisons == 2 * len(profile["proposals"]) * 72, "Matched state audit missed an arm or prefix")
    require(max(max_dose, max_radius) <= receipt["physical_tolerance"], "Scaled physical error too large")
    effect = final[profile["primary"][0]] - final[profile["primary"][1]]
    sham = final[profile["shams"][0]] - final[profile["shams"][1]]
    np.testing.assert_allclose(effect, [float(row["paired_effect"]) for row in pilot], atol=5.1e-13, rtol=0)
    np.testing.assert_allclose(sham, [float(row["sham_effects"][0]) for row in pilot], atol=5.1e-13, rtol=0)
    return {"passed": True, "matched_state_writes_checked": comparisons,
            "max_relative_state_dose_error": max_dose, "max_relative_radius_error": max_radius,
            "full_head_untouched_logits_bitwise": True, "new_development_prefixes": len(roster),
            "trained_checkpoints": receipt["checkpoint_count"], "primary_mean_effect": float(effect.mean()),
            "worst_matched_sham": float(np.max(abs(sham))), "final_case_changes": case_changes,
            "wemm_visit_3_recovery_cases": recoveries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = audit(args.directory)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
