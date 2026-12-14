"""Audit clean-head targets and physically matched BPD repair on twelve roots."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import require
from research.bpd_foundations.wemm_theta01.audit_gsf_lesion import root_audit, validate_rosters
from research.bpd_foundations.wemm_theta01.prepare_gsf_clean_feedback import EARLIER, NAMESPACE, SEEDS
from research.bpd_foundations.wemm_theta01.prepare_gsf_localization import lesion_roster


ARMS = ("wemm_clean", "wemm_task", "wemm_rotate_a", "wemm_rotate_b", "direct_clean", "direct_task",
        "qwen_clean", "wrong_clean")
PRIMARY = ("wemm_clean", "wemm_task")
SHAMS = ("wemm_rotate_a", "wemm_rotate_b")


def log_softmax(head):
    x = head.astype(np.float64)
    normalized = x - x.max(axis=-1, keepdims=True)
    return normalized - np.log(np.exp(normalized).sum(axis=-1, keepdims=True))


def check_teacher_targets(raw, fit_rows):
    periods = np.array([row["period"] for row in fit_rows])
    np.testing.assert_array_equal(periods, raw["fit_period"])
    clean = raw["fit_teacher_clean"]
    calculated = log_softmax(raw["fit_clean_head"])
    np.testing.assert_allclose(clean, calculated, atol=4e-6, rtol=0)
    for name, offset in (("rotate_a", 1), ("rotate_b", 11)):
        permutation = np.arange(len(periods))
        for period in (1, 2):
            indices = np.flatnonzero(periods == period)
            permutation[indices] = np.roll(indices, offset)
        require(np.all(permutation != np.arange(len(periods))), "A teacher sham retained a paired clean head")
        np.testing.assert_array_equal(raw[f"fit_teacher_{name}"], clean[permutation])


def check_geometry_and_kl(directory, trained, report, locked, fit_rows):
    import torch

    checkpoint = trained / f"trained_{report['root']}.pt"
    with checkpoint.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == locked["checkpoint_sha256"],
                "Trained checkpoint differs from the verified seed receipt")
    clean_weight = torch.load(checkpoint, map_location="cpu", weights_only=True)["block.o.weight"].numpy()
    diagnostics = report["post_fit_inverse_diagnostics"]
    mask = report["fit_masks"]["paired"]
    order = np.argsort(-abs(np.array(report["mask_selection_scores"])), kind="stable")
    np.testing.assert_array_equal(mask, order[:8])
    support = report["lesion_components"]
    overlap = sorted(set(support) & set(mask))
    np.testing.assert_array_equal(overlap, diagnostics["overlap_by_mask"]["paired"])
    with np.load(directory / f"root_{report['root']}.npz", allow_pickle=False) as raw:
        check_teacher_targets(raw, fit_rows)
        np.testing.assert_array_equal(raw["clean_output_weight"], clean_weight)
        basis = raw["bpd_component_basis"].astype(np.float64)
        coefficients = basis.T @ clean_weight.astype(np.float64).ravel()
        inverse = 2 * basis[:, support] @ coefficients[support]
        coverage = np.square(coefficients[overlap]).sum() / np.square(coefficients[support]).sum()
        np.testing.assert_allclose(coverage, diagnostics["inverse_squared_weight_coverage"]["paired"], atol=1e-13, rtol=0)
        clean = log_softmax(raw["clean_logits"][:, -1, -1])
        for name, values in report["arms"].items():
            prediction = log_softmax(raw[f"{name}_logits"][:, -1, -1])
            kl = (np.exp(clean) * (clean - prediction)).sum(-1).mean()
            np.testing.assert_allclose(kl, values["kl_to_clean_head"], atol=1e-12, rtol=0)
            if name in ARMS:
                require(values["component_dense_max_logit_error"] <= 2e-4, "Component parity failed")
                step = raw[f"{name}_weight_steps"].sum(0).ravel()
                cosine = step @ inverse / (np.linalg.norm(step) * np.linalg.norm(inverse))
                np.testing.assert_allclose(cosine, diagnostics["fitted_net_step_cosine_to_dense_inverse"][name],
                                           atol=1e-13, rtol=0)
    return float(coverage)


def audit(directory, trained):
    receipt = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    pilot = json.loads((directory / "preflight_input.json").read_text(encoding="utf-8"))["pilot"]
    fixed_roots = tuple(map(str, SEEDS))
    require(tuple(row["root"] for row in receipt["roots"]) == fixed_roots and not receipt["failures"],
            "One or more registered roots failed or were omitted")
    require(tuple(row["unit_id"] for row in pilot) == fixed_roots, "Preflight root roster changed")
    require(receipt["lesion_schedule"] == lesion_roster(SEEDS, NAMESPACE), "Registered lesion schedule changed")
    prefixes, earlier = validate_rosters(receipt["rosters"], EARLIER)
    outcomes = []
    for root in receipt["roots"]:
        seed = root["root"]
        group = receipt["rosters"][seed]
        require(root["lesion_components"] == receipt["lesion_schedule"][seed]["components"], "Wrong lesion delivered")
        require(tuple(root["arms"])[4:] == ARMS, "Unexpected clean feedback arm roster")
        require({profile["mask"] for profile in root["trajectory"].values()} == {"paired"},
                "An update changed the fixed paired mask")
        physical = root_audit(directory, root, group["development"], receipt["lesion_chord_fraction"], None,
                              updated=ARMS, primary=PRIMARY, shams=SHAMS)
        coverage = check_geometry_and_kl(directory, trained, root, receipt["training"]["roots"][seed], group["fit"])
        outcomes.append({**physical, "inverse_squared_weight_coverage": coverage})
    np.testing.assert_allclose([row["primary"] for row in outcomes], [float(row["paired_effect"]) for row in pilot],
                               atol=5.1e-13, rtol=0)
    np.testing.assert_allclose([row["sham"] for row in outcomes], [float(row["sham_effects"][0]) for row in pilot],
                               atol=5.1e-13, rtol=0)
    return {"passed": True, "trained_roots": len(outcomes), "new_unique_prefixes": prefixes,
            "excluded_earlier_pilot_prefixes": earlier, "fit_teacher_pairing_and_rotations_verified": True,
            "matched_state_writes": sum(row["matched_state_writes"] for row in outcomes),
            "weight_updates": sum(row["weight_updates"] for row in outcomes), "roots": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit(args.directory, args.trained)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
