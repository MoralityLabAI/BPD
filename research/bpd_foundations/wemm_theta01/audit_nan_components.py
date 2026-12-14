"""Recompute native fit-window, component mask and boundary dose diagnostics."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import require
from research.bpd_foundations.wemm_theta01.audit_nan_native_feedback import yes_no
from research.bpd_foundations.wemm_theta01.calibrate_nan_components import (
    FRACTIONS, NAMESPACE, RANK, SHAM_SEEDS, WINDOW,
)
from research.bpd_foundations.wemm_theta01.calibrate_nan_boundary import (
    CHORD_TOLERANCE, NAMESPACE as BOUNDARY_NAMESPACE, RADIUS_TOLERANCE,
)
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import prompts
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


def counts(logits, top, labels, true_tokens, initial_correct):
    correct = logits.argmax(-1) == labels
    return {"correct_ab": int(correct.sum()),
            "clean_correct_broken": int((initial_correct & ~correct).sum()),
            "clean_wrong_improved": int((~initial_correct & correct).sum()),
            "full_head_exact_token_correct": int((top == true_tokens).sum())}


def audit(folder):
    status = json.loads((folder / "supervisor.json").read_text(encoding="utf-8"))
    require(status["child_exit"] == 0 and not status["stop_reason"], "Incomplete native component worker")
    metrics = json.loads((folder / "worker/metrics.json").read_text(encoding="utf-8"))
    path = folder / "worker/readout.npz"
    require(sha256_file(path) == metrics["raw_sha256"], "Native component readout hash mismatch")
    require(metrics["native_full_head_replay_bitwise"] and metrics["differentiable_boundary_parity_bitwise"],
            "Native boundary parity missing")
    previous = [row["question"] for group in prompts().values() for row in group]
    previous.extend(row["question"] for row in prompts(
        BOUNDARY_NAMESPACE, {"calibration": 24}, previous,
    )["calibration"])
    expected = prompts(NAMESPACE, {"fit": 32}, previous)["fit"]
    for row, registered in zip(metrics["roster"], expected, strict=True):
        require(all(row[field] == registered[field] for field in ("id", "question", "target", "task", "nonce")),
                "Native fit prompt roster differs from the registered disjoint roster")

    fitted = metrics["fit"]
    selected = None
    gaps = {}
    rounded_weight_errors = {}
    maximum_chord, maximum_radius = 0.0, 0.0
    arms = ("selected", "sham_a", "sham_b", "direct", "oracle")
    with np.load(path, allow_pickle=False) as data:
        labels = data["labels"]
        np.testing.assert_array_equal(labels, [yes_no(row) for row in expected])
        true_tokens = np.asarray(metrics["choice_ids"])[labels]
        native = data["native_ab"].astype(np.float64)
        correct = native.argmax(-1) == labels
        require(counts(native, data["native_top"], labels, true_tokens, correct) == metrics["scores"]["native"],
                "Native fit condition counts differ")
        original = data["native_site"].astype(np.float64)
        radius = np.linalg.norm(original, axis=-1)
        native_margins = (1 - 2 * labels) * (native[:, 0] - native[:, 1])
        gradients = data["local_gradient"].astype(np.float64).ravel()
        norms = data["window_gradient_norms"]
        winner = int(norms.argmax())
        require(fitted["window_start"] == winner * WINDOW and fitted["window_rows"] == WINDOW,
                "Reported window did not maximize the registered gradient score")
        np.testing.assert_array_equal(norms, fitted["window_gradient_norms"])
        np.testing.assert_allclose(np.linalg.norm(gradients), norms[winner], atol=1e-12, rtol=1e-12)
        basis = data["basis"].astype(np.float64)
        weight = data["native_weight"].astype(np.float64).ravel()
        np.testing.assert_allclose(basis.T @ basis, np.eye(WINDOW), atol=2e-6, rtol=0)
        np.testing.assert_allclose(basis @ (basis.T @ weight), weight, atol=2e-6, rtol=0)
        coeff = basis.T @ gradients
        np.testing.assert_allclose(coeff, fitted["component_gradients"], atol=1e-5, rtol=1e-5)
        np.testing.assert_array_equal(np.argsort(-abs(coeff), kind="stable")[:RANK], fitted["masks"]["selected"])
        for name, seed in SHAM_SEEDS.items():
            draw = torch.randperm(WINDOW, generator=torch.Generator().manual_seed(seed))[:RANK]
            np.testing.assert_array_equal(draw.numpy(), fitted["masks"][name])
        weight_dose = 0.1 * np.linalg.norm(weight)
        for arm in arms[:-1]:
            if arm == "direct":
                direction = gradients
            else:
                mask = fitted["masks"][arm]
                direction = basis[:, mask] @ coeff[mask]
            proposed = weight + weight_dose * direction / np.linalg.norm(direction)
            rounded = torch.tensor(proposed, dtype=torch.float32).bfloat16().double().numpy()
            rounded_weight_errors[arm] = float(abs(np.linalg.norm(rounded - weight) / weight_dose - 1))

        for arm in arms:
            gaps[arm] = {}
            for fraction in FRACTIONS:
                slot = f"{arm}_{fraction}"
                logits = data[f"{slot}_ab"].astype(np.float64)
                site = data[f"{slot}_site"].astype(np.float64)
                chord_error = float(np.max(abs(np.linalg.norm(site - original, axis=1) / (radius * fraction) - 1)))
                radius_error = float(np.max(abs(np.linalg.norm(site, axis=1) / radius - 1)))
                recorded = metrics["scores"][arm][str(fraction)]
                require(chord_error <= CHORD_TOLERANCE and radius_error <= RADIUS_TOLERANCE,
                        f"Matched physical write failed for {slot}")
                np.testing.assert_allclose([chord_error, radius_error],
                                           [recorded["chord_error"], recorded["radius_error"]], atol=1e-12, rtol=0)
                actual = counts(logits, data[f"{slot}_top"], labels, true_tokens, correct)
                require(all(recorded[key] == value for key, value in actual.items()), f"Count mismatch for {slot}")
                if arm == "selected" and selected is None and actual["clean_correct_broken"] >= 3:
                    selected = fraction
                altered_margins = (1 - 2 * labels) * (logits[:, 0] - logits[:, 1])
                shifts = (altered_margins - native_margins)[correct]
                gaps[arm][str(fraction)] = {"mean_originally_correct_margin_change": float(shifts.mean()),
                                           "median_originally_correct_margin_change": float(np.median(shifts))}
                maximum_chord = max(maximum_chord, chord_error)
                maximum_radius = max(maximum_radius, radius_error)
    require(selected == fitted["selected_chord_fraction"], "The selected fit chord failed replay")
    return {"passed": True, "fit_prompts": len(expected), "writes_checked": len(expected) * len(arms) * len(FRACTIONS),
            "selected_chord_fraction": selected, "selected_window_start": winner * WINDOW,
            "selected_window_share_of_squared_gradient": float(norms[winner]**2 / np.sum(norms**2)),
            "reconstructed_bf16_weight_dose_relative_errors": rounded_weight_errors,
            "max_relative_chord_error": maximum_chord, "max_relative_radius_error": maximum_radius,
            "margin_change_diagnostics": gaps}


def audit_geometry(folder, theta):
    worker = folder / "worker"
    fitted = json.loads((worker / "metrics.json").read_text(encoding="utf-8"))["fit"]
    receipt = json.loads((theta / "metrics.json").read_text(encoding="utf-8"))
    native_path = worker / "readout.npz"
    theta_path = theta / "component_theta.npz"
    require(sha256_file(native_path) == receipt["native_readout_sha256"], "Theta provenance readout mismatch")
    require(sha256_file(theta_path) == receipt["theta_basis_bundle_sha256"], "Theta geometry bundle hash mismatch")
    out = {"passed": True, "arms": {}}
    with np.load(native_path, allow_pickle=False) as raw, np.load(theta_path, allow_pickle=False) as bases:
        basis = raw["basis"].astype(np.float64)
        components = basis[:, fitted["masks"]["selected"]]
        gradient = raw["local_gradient"].astype(np.float64).ravel()
        projected = components.T @ gradient
        denominator = np.linalg.norm(gradient)**2
        out["bpd_mask_fit_squared_gradient_fraction"] = float(np.linalg.norm(projected)**2 / denominator)
        out["full_bpd_fit_squared_gradient_fraction"] = float(np.linalg.norm(basis.T @ gradient)**2 / denominator)
        for name, record in receipt["arms"].items():
            emitted = bases[name].astype(np.float64)
            orthonormal, _ = np.linalg.qr(emitted)
            cross = components.T @ orthonormal
            np.testing.assert_allclose(np.linalg.svd(cross, compute_uv=False), record["theta_bpd_principal_cosines"],
                                       atol=1e-8, rtol=1e-5)
            ratio = np.linalg.norm(cross @ cross.T @ projected) / np.linalg.norm(projected)
            np.testing.assert_allclose(ratio, record["fraction_fit_gradient_norm_delivered_after_bpd_theta_bpd"],
                                       atol=1e-9, rtol=1e-5)
            out["arms"][name] = {
                "max_abs_original_theta_gram_error": float(np.max(abs(emitted.T @ emitted - np.eye(RANK)))),
                "independently_orthonormalized_gradient_ratio": float(ratio),
            }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--theta", type=Path)
    args = parser.parse_args()
    result = audit_geometry(args.directory, args.theta) if args.theta else audit(args.directory)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
