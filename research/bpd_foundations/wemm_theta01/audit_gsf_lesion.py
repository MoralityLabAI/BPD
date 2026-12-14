"""Independently score raw full-head outcomes and verify physical lesion/repair delivery."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import require, softmax


ROOTS = ("archived", "431", "659")
UPDATED = ("direct_late", "wemm_late", "qwen_late", "wrong_late", "wemm_random_a", "wemm_random_b")
FIXED = ("clean", "lesion", "known_inverse", "initial")
VISIT = 2


def validate_rosters(rosters, earlier_files=("gsf_feedback_metrics.json", "gsf_component_metrics.json")):
    all_ids, all_prefixes = set(), set()
    earlier = set()
    for name in earlier_files:
        previous = json.loads(Path(__file__).with_name(name).read_text(encoding="utf-8"))
        groups = [previous["roster"]] if "roster" in previous else previous["rosters"].values()
        earlier.update(tuple(row["prefix"]) for roster in groups for group in roster.values() for row in group)
    for root, groups in rosters.items():
        expected = {"fit": 64, "development": 96}
        if root != "archived":
            expected["train"] = 256
        require(set(groups) == set(expected), "Wrong roles for registered trained root")
        for role, rows in groups.items():
            require(len(rows) == expected[role], "Wrong prefix count for registered role")
            np.testing.assert_array_equal(np.bincount([row["period"] for row in rows])[1:],
                                          [expected[role] // 2, expected[role] // 2])
            for row in rows:
                prefix = tuple(row["prefix"])
                period = 1 + prefix[0] % 2
                require(row["period"] == period and row["target"] == prefix[-period], "Prefix task law changed")
                require(row["id"] not in all_ids and prefix not in all_prefixes and prefix not in earlier,
                        "Prefix or source ID reused across study roles")
                all_ids.add(row["id"])
                all_prefixes.add(prefix)
    return len(all_prefixes), len(earlier)


def recompute(logits, clean, damaged, labels):
    final = logits[:, -1, -1].astype(np.float64)
    correct = final.argmax(-1) == labels
    p = softmax(final)[np.arange(len(labels)), labels]
    counts = {
        "correct": correct.sum(), "clean_correct": clean.sum(),
        "lesion_induced_errors": (clean & ~damaged).sum(),
        "recovered_lesion_errors": (clean & ~damaged & correct).sum(),
        "corrupted_surviving_clean": (clean & damaged & ~correct).sum(),
        "improved_initially_wrong_vs_lesion": (~clean & ~damaged & correct).sum(),
        "retained_initially_correct": (clean & correct).sum(),
    }
    return {**counts, "correct_token_probability": p.mean(), "nll": -np.log(p).mean()}, correct


def check_writes(reference, written, dose):
    radius = np.linalg.norm(reference, axis=1)
    radius_error = np.max(abs(np.linalg.norm(written, axis=1) / radius - 1))
    dose_error = np.max(abs(np.linalg.norm(written - reference, axis=1) / dose - 1))
    require(max(radius_error, dose_error) <= 2e-5, "Matched state audit failed dose or radius")
    return float(dose_error), float(radius_error)


def inverse_geometry(raw, mask, checkpoint, digest, support=(0, 1, 2, 3), updated=UPDATED):
    import torch

    with checkpoint.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == digest, "Checkpoint hash mismatch for inverse audit")
    clean = torch.load(checkpoint, map_location="cpu", weights_only=True)["block.o.weight"].double().numpy().ravel()
    basis = raw["bpd_component_basis"].astype(np.float64)
    coefficients = basis.T @ clean
    support = list(support)
    true_inverse = 2 * basis[:, support] @ coefficients[support]
    overlap = sorted(set(mask) & set(support))
    alignment = {}
    for arm in updated:
        delta = raw[f"{arm}_weight_steps"].sum(0).ravel()
        alignment[arm] = float(delta @ true_inverse / (np.linalg.norm(delta) * np.linalg.norm(true_inverse)))
    return {"lesion_components_in_fit_mask": overlap,
            "inverse_weight_squared_fraction_in_fit_mask": float(
                np.square(coefficients[overlap]).sum() / np.square(coefficients[support]).sum()),
            "fitted_weight_step_sum_cosine_to_dense_inverse": alignment}


def root_audit(directory, receipt, rows, fraction, checkpoint, *, updated=UPDATED,
               primary=("wemm_late", "direct_late"), shams=("wemm_random_a", "wemm_random_b")):
    path = directory / f"root_{receipt['root']}.npz"
    with path.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == receipt["raw_sha256"],
                "Full readout hash differs from the root receipt")
    max_step_error, max_outside_mask, max_chord_error, max_radius_error = 0.0, 0.0, 0.0, 0.0
    observed = {}
    outcomes = {}
    geometry = None
    with np.load(path, allow_pickle=False) as raw:
        basis = raw["bpd_component_basis"].astype(np.float64)
        np.testing.assert_allclose(basis.T @ basis, np.eye(32), atol=2e-6, rtol=0)
        masks = receipt["fit_masks"]
        if "mask_component_gradients" in receipt:
            ordered = np.argsort(-abs(np.array(receipt["mask_component_gradients"])), kind="stable")[:8]
            np.testing.assert_array_equal(ordered, masks["late"])
        labels = raw["labels"]
        np.testing.assert_array_equal(labels, [row["target"] for row in rows])
        clean = raw["clean_logits"]
        lesion = raw["lesion_logits"]
        clean_site = raw["clean_site"].astype(np.float64)
        injured_site = raw["lesion_site"].astype(np.float64)
        dose = raw["state_dose"]
        np.testing.assert_allclose(dose, np.linalg.norm(clean_site, axis=1) * fraction, atol=1e-12, rtol=0)
        clean_correct = clean[:, -1, -1].argmax(-1) == labels
        damaged_correct = lesion[:, -1, -1].argmax(-1) == labels
        np.testing.assert_allclose(raw["known_inverse_logits"], clean, atol=2e-5, rtol=0)
        np.testing.assert_array_equal(raw["known_inverse_logits"].argmax(-1), clean.argmax(-1))
        for name in (*FIXED, *updated):
            logits = raw[f"{name}_logits"]
            expected = receipt["arms"][name]
            scores, correct = recompute(logits, clean_correct, damaged_correct, labels)
            for key, result in scores.items():
                np.testing.assert_allclose(result, expected[key], atol=1e-12, rtol=0)
            outcomes[name] = {"recovered_cases": np.flatnonzero(clean_correct & ~damaged_correct & correct).tolist(),
                              "corrupted_cases": np.flatnonzero(clean_correct & damaged_correct & ~correct).tolist()}
            observed[name] = scores
            if name != "clean":
                np.testing.assert_array_equal(logits[:, :VISIT], clean[:, :VISIT])
                np.testing.assert_array_equal(logits[:, :, :-1], clean[:, :, :-1])
                reference = clean_site if name == "lesion" else injured_site
                chord_error, radius_error = check_writes(reference, raw[f"{name}_site"].astype(np.float64), dose)
                max_chord_error = max(max_chord_error, chord_error)
                max_radius_error = max(max_radius_error, radius_error)
            if name in updated:
                steps = raw[f"{name}_weight_steps"].reshape(3, -1)
                length = np.linalg.norm(steps, axis=1)
                deltas = receipt["trajectory"][name]
                mask = masks[deltas["mask"]]
                require(len(set(mask)) == 8, "Wrong number of BPD components")
                chosen = basis[:, mask]
                residue = np.linalg.norm(steps - (steps @ chosen) @ chosen.T, axis=1)
                max_step_error = max(max_step_error, float(np.max(abs(
                    length / [step["weight_dose"] for step in deltas["steps"]] - 1
                ))))
                max_outside_mask = max(max_outside_mask, float(np.max(residue / length)))
                np.testing.assert_allclose(length, [step["actual_weight_dose"] for step in deltas["steps"]],
                                           atol=1e-12, rtol=0)
                require(expected["component_dense_max_logit_error"] <= 2e-4, "BPD dense parity exceeded the gate")
        require(max(max_outside_mask, max_step_error) <= 2e-5, "Raw weight delivery audit failed")
        require(observed["known_inverse"]["recovered_lesion_errors"] == observed["lesion"]["lesion_induced_errors"],
                "Exact inverse missed a damaged originally correct case")
        if checkpoint is not None:
            geometry = inverse_geometry(raw, masks["late"], *checkpoint, updated=updated)
    return {
        "root": receipt["root"], "matched_state_writes": 96 * (len(FIXED) + len(updated) - 1),
        "weight_updates": 3 * len(updated), "full_head_earlier_and_untouched_logits_exact": True,
        "max_relative_weight_dose_error": max_step_error, "max_update_outside_mask": max_outside_mask,
        "max_relative_state_chord_error": max_chord_error, "max_relative_state_radius_error": max_radius_error,
        "primary": float((observed[primary[0]]["retained_initially_correct"]
                          - observed[primary[1]]["retained_initially_correct"]) / 96),
        "sham": float((observed[shams[0]]["retained_initially_correct"]
                       - observed[shams[1]]["retained_initially_correct"]) / 96),
        "case_changes": outcomes, "posthoc_inverse_weight_geometry": geometry,
    }


def audit(directory, training=None, archive=None):
    receipt = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    pilot = json.loads((directory / "preflight_input.json").read_text(encoding="utf-8"))["pilot"]
    require(tuple(row["root"] for row in receipt["roots"]) == ROOTS, "Registered trained root coverage changed")
    require(tuple(row["unit_id"] for row in pilot) == ROOTS, "Preflight root roster differs")
    source_count, prior_count = validate_rosters(receipt["rosters"])
    outputs = []
    for row in receipt["roots"]:
        root = row["root"]
        checkpoint = None
        if training is not None:
            file = archive if root == "archived" else training / f"trained_{root}.pt"
            checkpoint = (file, receipt["training"]["roots"][root]["checkpoint_sha256"])
        outputs.append(root_audit(directory, row, receipt["rosters"][root]["development"],
                                  receipt["lesion_chord_fraction"], checkpoint))
    np.testing.assert_allclose([row["primary"] for row in outputs], [float(row["paired_effect"]) for row in pilot],
                               atol=5.1e-13, rtol=0)
    np.testing.assert_allclose([row["sham"] for row in outputs], [float(row["sham_effects"][0]) for row in pilot],
                               atol=5.1e-13, rtol=0)
    return {"passed": True, "trained_roots": len(outputs), "unique_new_prefixes": source_count,
            "earlier_pilot_prefixes_excluded": prior_count,
            "matched_state_writes": sum(row["matched_state_writes"] for row in outputs),
            "weight_updates": sum(row["weight_updates"] for row in outputs), "roots": outputs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trained", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    if (args.trained is None) != (args.checkpoint is None):
        parser.error("Supply both checkpoint locations to include the posthoc inverse geometry")
    result = audit(args.directory, args.trained, args.checkpoint)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
