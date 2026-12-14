"""Verify the native recurrent repair outcome, matched doses, and pilot input."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import require
from research.bpd_foundations.wemm_theta01.audit_nan_native_feedback import yes_no
from research.bpd_foundations.wemm_theta01.calibrate_nan_boundary import CHORD_TOLERANCE, RADIUS_TOLERANCE
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_boundary_repair import (
    ARMS, BASELINES, CALIBRATION_SHA, CHORD, COUNTS, STEPS, THETA_SHA, load_instrument, repair_roster,
)
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import DOSE_TOLERANCE


def log_softmax(values):
    values = values.astype(np.float64)
    return values - np.logaddexp.reduce(values, axis=1, keepdims=True)


def geometry(ref, state, expected):
    reference = ref.astype(np.float64)
    state = state.astype(np.float64)
    radius = np.linalg.norm(reference, axis=1)
    chord = np.linalg.norm(state - reference, axis=1)
    return float(abs(chord / expected - 1).max()), float(abs(np.linalg.norm(state, axis=1) / radius - 1).max())


def split_audit(raw, scores, split, roster, choices):
    key = f"{split}_"
    labels = raw[key + "labels"]
    np.testing.assert_array_equal(labels, [yes_no(row) for row in roster])
    compare = np.array([row["task"] == "compare" for row in roster])
    clean = raw[key + "clean_ab"]
    damage = raw[key + "lesion_ab"]
    before_state = raw[key + "clean_site"]
    lesion_state = raw[key + "lesion_site"]
    clean_correct = clean.argmax(1) == labels
    survived = damage.argmax(1) == labels
    broken = clean_correct & ~survived
    actual_chord = np.linalg.norm(lesion_state.astype(np.float64) - before_state.astype(np.float64), axis=1)
    np.testing.assert_allclose(actual_chord, raw[key + "chord"], atol=1e-12, rtol=0)
    requested = CHORD * np.linalg.norm(before_state.astype(np.float64), axis=1)
    full_tokens = choices[labels]
    log_clean = log_softmax(clean)
    inverse = before_state.astype(np.float64) - lesion_state.astype(np.float64)
    truth_sign = 1 - 2 * labels
    lesion_margin = truth_sign * (damage[:, 0].astype(np.float64) - damage[:, 1])
    outcomes, decisions = {}, {}
    max_chord, max_radius = 0.0, 0.0
    for name in (*BASELINES, *ARMS):
        logits, top, site = (raw[f"{key}{name}_{field}"] for field in ("ab", "top", "site"))
        correct = logits.argmax(1) == labels
        recovered = int((broken & correct).sum())
        corrupted = int((clean_correct & survived & ~correct).sum())
        log_current = log_softmax(logits)
        values = {"correct_ab": int(correct.sum()), "full_head_exact_token_correct": int((top == full_tokens).sum()),
                  "retained_clean_correct": int((clean_correct & correct).sum()),
                  "recovered": recovered, "corrupted": corrupted, "net_repair": (recovered - corrupted) / len(labels),
                  "kl_to_clean_ab": float((np.exp(log_clean) * (log_clean - log_current)).sum(1).mean())}
        for field, value in values.items():
            np.testing.assert_allclose(value, scores[name][field], atol=1e-12, rtol=0)
        if name == "inverse":
            for field in ("ab", "top", "site"):
                np.testing.assert_array_equal(raw[f"{key}inverse_{field}"], raw[f"{key}clean_{field}"])
        if name != "clean":
            if name == "lesion":
                chord_error, radius_error = geometry(before_state, site, requested)
            else:
                chord_error, radius_error = geometry(lesion_state, site, actual_chord)
            np.testing.assert_allclose([chord_error, radius_error],
                                       [scores[name]["max_chord_error"], scores[name]["max_radius_error"]],
                                       atol=1e-12, rtol=0)
            require(chord_error <= CHORD_TOLERANCE and radius_error <= RADIUS_TOLERANCE,
                    f"{split}/{name} failed its geometry check")
            max_chord, max_radius = max(max_chord, chord_error), max(max_radius, radius_error)
        decisions[name] = correct.astype(np.int8)
        outcomes[name] = {**values, "compare_ab": int((compare & correct).sum()),
                          "parity_ab": int((~compare & correct).sum()),
                          "recovered_ids": [roster[i]["id"] for i in np.flatnonzero(broken & correct)],
                          "corrupted_ids": [
                              roster[i]["id"] for i in np.flatnonzero(clean_correct & survived & ~correct)
                          ]}
        if broken.any():
            shift = truth_sign * (logits[:, 0].astype(np.float64) - logits[:, 1]) - lesion_margin
            outcomes[name]["broken_case_mean_margin_shift_from_lesion"] = float(shift[broken].mean())
            if name != "lesion":
                correction = site.astype(np.float64) - lesion_state.astype(np.float64)
                cosines = (correction * inverse).sum(1) / (np.linalg.norm(correction, axis=1) * actual_chord)
                outcomes[name]["broken_case_mean_state_inverse_cosine"] = float(cosines[broken].mean())
    notes = {"clean_correct_broken": int(broken.sum()), "max_relative_chord_error": max_chord,
             "max_relative_radius_error": max_radius, "broken_compare": int((compare & broken).sum()),
             "broken_parity": int((~compare & broken).sum()),
             "broken_by_truth_label": np.bincount(labels[broken], minlength=2).tolist(),
             "lesion_corrected_originally_wrong_by_truth_label": np.bincount(
                 labels[~clean_correct & survived], minlength=2,
             ).tolist(),
             "arms": outcomes}
    return notes, clean_correct, decisions


def audit(folder, calibration, preparation):
    status = json.loads((folder / "supervisor.json").read_text(encoding="utf-8"))
    require(status["child_exit"] == 0 and status["stop_reason"] is None, "Incomplete guarded repair run")
    out = folder / "worker"
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    path = out / "readout.npz"
    require(sha256_file(path) == metrics["raw_sha256"], "Native repair readout hash mismatch")
    require(metrics["calibration_sha256"] == CALIBRATION_SHA and metrics["theta_basis_sha256"] == THETA_SHA,
            "Native repair instrument is not the registered instrument")
    for flag in ("native_full_head_bitwise", "differentiable_clean_answer_logits_bitwise", "inverse_full_head_bitwise",
                 "development_scored_after_fit"):
        require(metrics[flag], f"Missing registered native repair guard {flag}")
    expected = repair_roster()
    start, window, damage, initial, dose, mask, components, bases = load_instrument(calibration, preparation)
    require(metrics["window_start"] == start and metrics["selected_components"] == mask,
            "Native window or component mask differs from calibration")
    component_matrix = components.numpy().astype(np.float64)
    choices = np.array(metrics["choice_ids"])
    require(choices.tolist() == [152378, 152400], "The context-encoded A/B choices differ from the fixed native template")
    with np.load(path, allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["window_clean"], window.numpy())
        np.testing.assert_array_equal(raw["window_lesion"], damage.numpy())
        np.testing.assert_array_equal(raw["window_initial"], initial.numpy())
        np.testing.assert_allclose(metrics["weight_step_dose"], dose, rtol=0, atol=1e-12)
        np.testing.assert_allclose(np.linalg.norm((initial - damage).numpy().astype(np.float64)), dose,
                                   rtol=DOSE_TOLERANCE, atol=0)
        max_step_error, max_off_span = 0.0, 0.0
        for name, (masked, theta, teacher) in ARMS.items():
            span = component_matrix if masked else bases[theta].numpy().astype(np.float64) if theta else None
            history = metrics["history"][name]
            require(history["teacher"] == teacher and history["objective"] == ("ab_nll" if teacher is None else "ab_kl"),
                    f"Unexpected teacher objective for {name}")
            require(len(history["steps"]) == STEPS, f"Missing optimization steps for {name}")
            previous = initial.numpy().astype(np.float64)
            for i, (current, receipt) in enumerate(zip(raw[f"trajectory_{name}"], history["steps"], strict=True), 1):
                require(receipt["step"] == i and np.isfinite(receipt["loss_before"]), f"Invalid fit receipt for {name}")
                change = (current.astype(np.float64) - previous).ravel()
                actual = np.linalg.norm(change)
                error = abs(actual / dose - 1)
                max_step_error = max(max_step_error, error)
                require(error <= DOSE_TOLERANCE, f"Failed weight step dose for {name}")
                np.testing.assert_allclose(actual, receipt["actual_weight_dose"], rtol=1e-7, atol=1e-9)
                if span is not None:
                    off_span = np.linalg.norm(change - span @ (span.T @ change)) / actual
                    require(off_span <= 2e-5, f"Weight update left the registered repair span for {name}")
                    max_off_span = max(max_off_span, float(off_span))
                previous = current
        verified = {}
        for split in COUNTS:
            roster = metrics["roster"][split]
            for row, original in zip(roster, expected[split], strict=True):
                require(all(row[key] == original[key] for key in ("id", "question", "target", "task", "nonce")),
                        f"The {split} roster differs from the disjoint registered roster")
            verified[split], baseline, decisions = split_audit(raw, metrics["scores"][split], split, roster, choices)
        primary = baseline * (decisions["wemm_clean"] - decisions["direct_masked"])
        sham = baseline * (decisions["wemm_rotate_a"] - decisions["wemm_rotate_b"])
    headroom = verified["development"]["clean_correct_broken"]
    require(headroom == metrics["headroom"], "Incorrect development headroom gate")
    pilot = {"schema_version": 1, "experiment_id": "Nanbeige4.3-native-first-boundary-direct-lesion-Theta-repair",
             "independent_unit": "disjoint arithmetic prompt conditional on one pretrained checkpoint",
             "alpha": "0.05", "scientific_min_effect": "0.10", "target_effect": "0.15",
             "measurement_resolution": "0.000002", "sham_quantile": "0.95", "sham_confidence": "0.95",
             "planned_comparisons": 1, "confirm_units_planned": 96, "pilot_from_development_only": True,
             "heldout_sealed": False, "units_independent": True,
             "pilot": [{"unit_id": row["id"], "paired_effect": str(int(a)), "sham_effects": [str(int(b))]}
                       for row, a, b in zip(expected["development"], primary, sham, strict=True)]}
    return {"passed": True, "matched_state_writes": (len(BASELINES) + len(ARMS) - 1) * sum(COUNTS.values()),
            "matched_weight_updates": len(ARMS) * STEPS, "max_weight_step_relative_error": max_step_error,
            "max_relative_off_span_weight_update": max_off_span, "headroom_threshold_met": headroom >= 3,
            "effect": float(primary.mean()), "observed_sham_max": int(abs(sham).max()),
            "nonzero_primary_pairs": int(np.count_nonzero(primary)), "nonzero_sham_pairs": int(np.count_nonzero(sham)),
            "favorable_primary_pairs": int((primary > 0).sum()), "unfavorable_primary_pairs": int((primary < 0).sum()),
            "splits": verified}, pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "calibration", "preparation", "output", "preflight"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result, pilot = audit(args.directory, args.calibration, args.preparation)
    write_json(args.output, result)
    write_json(args.preflight, pilot)


if __name__ == "__main__":
    main()
