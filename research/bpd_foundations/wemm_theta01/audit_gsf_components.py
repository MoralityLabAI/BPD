"""Recompute the shared BPD component-step and native-state feedback audit."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import audit, require


EXPECTED_MASKS = {
    "direct_late": "late", "wemm_late": "late", "qwen_late": "late", "wrong_late": "late",
    "wemm_early": "early", "wemm_random_a": "random_a", "wemm_random_b": "random_b",
    "wemm_unrestricted": None,
}


def component_audit(directory):
    audited = audit(directory)
    result = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    profile = result["score_profile"]
    require(profile["primary"] == ["wemm_late", "direct_late"]
            and profile["shams"] == ["wemm_random_a", "wemm_random_b"]
            and set(profile["proposals"]) == {"initial", *EXPECTED_MASKS}, "Wrong component score profile")
    masks = result["fit_masks"]
    require(set(masks) == {"late", "early", "random_a", "random_b"} and all(
        len(set(mask)) == 8 and all(0 <= index < 32 for index in mask) for mask in masks.values()
    ), "Incorrect fixed component roster")
    for visit in ("late", "early"):
        causal_gradient = np.array(result["initial_component_gradients"][visit])
        np.testing.assert_array_equal(np.argsort(-abs(causal_gradient), kind="stable")[:8], masks[visit])
    expected_wrapped_arms = {f"{name}_visit_{v}" for name, mask in EXPECTED_MASKS.items() if mask is not None
                             for v in (1, 3)}
    parity = result["native_component_dense_parity"]
    require(set(parity) == expected_wrapped_arms and all(
        row["max_full_head_abs_error"] <= 2e-5 and row["dense_proposal_relative_span_residual"] <= 2e-5
        for row in parity.values()
    ), "Missing or failed native component parity")

    previous = json.loads(Path(__file__).with_name("gsf_feedback_metrics.json").read_text(encoding="utf-8"))["roster"]
    prior_prefixes = {tuple(row["prefix"]) for rows in previous.values() for row in rows}
    assert len(prior_prefixes) == 120
    for rows in result["roster"].values():
        require(not ({tuple(row["prefix"]) for row in rows} & prior_prefixes), "A previous GSF case was reused")

    max_span_error, max_dose_error = 0.0, 0.0
    with np.load(directory / "full_readout.npz", allow_pickle=False) as raw:
        basis = raw["bpd_component_basis"].astype(np.float64)
        np.testing.assert_allclose(basis.T @ basis, np.eye(32), atol=2e-6, rtol=0)
        for name, mask in EXPECTED_MASKS.items():
            trajectory = result["fit_trajectory"][name]
            require(trajectory["mask"] == mask, "Update used a different component mask")
            steps = raw[f"{name}_weight_steps"].reshape(3, -1)
            norms = np.linalg.norm(steps, axis=1)
            np.testing.assert_allclose(norms, [s["actual_weight_dose"] for s in trajectory["steps"]],
                                       atol=1e-12, rtol=0)
            max_dose_error = max(max_dose_error, float(np.max(abs(
                norms / [s["weight_dose"] for s in trajectory["steps"]] - 1
            ))))
            if mask is not None:
                factors = basis[:, masks[mask]]
                remainder = steps - (steps @ factors) @ factors.T
                max_span_error = max(max_span_error, float(np.max(np.linalg.norm(remainder, axis=1) / norms)))
    require(max(max_span_error, max_dose_error) <= result["physical_tolerance"],
            "Raw component updates failed their projection or norm requirement")
    return {**audited, "weight_updates_checked": 3 * len(EXPECTED_MASKS),
            "native_component_paths_checked": len(expected_wrapped_arms),
            "latest_vs_early_mask_overlap": len(set(masks["late"]) & set(masks["early"])),
            "max_update_outside_selected_component_span": max_span_error,
            "max_relative_weight_dose_error": max_dose_error,
            "previous_gsf_prefixes_checked_for_overlap": len(prior_prefixes),
            "max_component_dense_head_abs_error": max(row["max_full_head_abs_error"] for row in parity.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = component_audit(args.directory)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
