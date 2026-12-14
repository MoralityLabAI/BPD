"""Audit raw physical interventions, paired-head masks and checkpoint effects."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.bpd_foundations.wemm_theta01.audit_gsf_feedback import require
from research.bpd_foundations.wemm_theta01.audit_gsf_lesion import root_audit, validate_rosters
from research.bpd_foundations.wemm_theta01.prepare_gsf_localization import EARLIER, SEEDS, lesion_roster


ARMS = ("wemm_task", "wemm_paired", "wemm_shuffle_a", "wemm_shuffle_b", "direct_paired",
        "qwen_paired", "wrong_paired", "direct_known")
PRIMARY = ("wemm_paired", "wemm_task")
SHAMS = ("wemm_shuffle_a", "wemm_shuffle_b")


def audit_masks(directory, trained, root, locked):
    import torch

    checkpoint = trained / f"trained_{root['root']}.pt"
    with checkpoint.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == locked["checkpoint_sha256"],
                "Checkpoint hash differs from localization receipt")
    clean_weight = torch.load(checkpoint, map_location="cpu", weights_only=True)["block.o.weight"].numpy()
    support = root["lesion_components"]
    mask_receipt = root["fit_masks"]
    rankings = {}
    for name, values in root["mask_selection_scores"].items():
        rankings[name] = np.argsort(-abs(np.array(values)), kind="stable").tolist()
        np.testing.assert_array_equal(rankings[name][:8], mask_receipt[name])
    require(set(rankings) == {"task", "paired", "shuffle_a", "shuffle_b"}, "Wrong registered selector roster")
    known = support + [index for index in rankings["task"] if index not in support][:4]
    np.testing.assert_array_equal(mask_receipt["known"], known)
    require(all(len(set(mask)) == 8 for mask in mask_receipt.values()), "Component set is not rank eight")
    for arm in ARMS:
        require(root["arms"][arm]["component_dense_max_logit_error"] <= 2e-4,
                "A native BPD repair missed the dense-equivalent parity gate")
    with np.load(directory / f"root_{root['root']}.npz", allow_pickle=False) as raw:
        np.testing.assert_array_equal(raw["clean_output_weight"], clean_weight)
        basis = raw["bpd_component_basis"].astype(np.float64)
        coeff = basis.T @ clean_weight.astype(np.float64).ravel()
        inverse = 2 * basis[:, support] @ coeff[support]
        diagnostics = root["post_fit_inverse_diagnostics"]
        for name, mask in mask_receipt.items():
            common = sorted(set(mask) & set(support))
            np.testing.assert_array_equal(common, diagnostics["overlap_by_mask"][name])
            covered = np.square(coeff[common]).sum() / np.square(coeff[support]).sum()
            np.testing.assert_allclose(covered, diagnostics["inverse_squared_weight_coverage"][name], atol=1e-13, rtol=0)
        for arm in ARMS:
            step = raw[f"{arm}_weight_steps"].sum(0).ravel()
            cosine = step @ inverse / (np.linalg.norm(step) * np.linalg.norm(inverse))
            np.testing.assert_allclose(cosine, diagnostics["fitted_net_step_cosine_to_dense_inverse"][arm],
                                       atol=1e-13, rtol=0)
    return diagnostics["inverse_squared_weight_coverage"]


def audit(directory, trained):
    receipt = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    pilot = json.loads((directory / "preflight_input.json").read_text(encoding="utf-8"))["pilot"]
    expected = tuple(map(str, SEEDS))
    require(tuple(r["root"] for r in receipt["roots"]) == expected and not receipt["failures"],
            "Registered roots did not all complete")
    require(tuple(r["unit_id"] for r in pilot) == expected, "Preflight changed registered root order")
    require(receipt["lesion_schedule"] == lesion_roster(), "Lesion schedule differs")
    source_count, earlier_count = validate_rosters(receipt["rosters"], EARLIER)
    outcomes = []
    for root in receipt["roots"]:
        key = root["root"]
        require(root["lesion_components"] == receipt["lesion_schedule"][key]["components"], "Wrong delivered lesion")
        require(tuple(root["arms"])[4:] == ARMS, "Wrong readout arms or arm order")
        scores = root_audit(directory, root, receipt["rosters"][key]["development"], receipt["lesion_chord_fraction"],
                            None, updated=ARMS, primary=PRIMARY, shams=SHAMS)
        coverage = audit_masks(directory, trained, root, receipt["training"]["roots"][key])
        outcomes.append({**scores, "inverse_squared_weight_coverage": coverage})
    np.testing.assert_allclose([row["primary"] for row in outcomes], [float(row["paired_effect"]) for row in pilot],
                               atol=5.1e-13, rtol=0)
    np.testing.assert_allclose([row["sham"] for row in outcomes], [float(row["sham_effects"][0]) for row in pilot],
                               atol=5.1e-13, rtol=0)
    return {"passed": True, "trained_roots": len(outcomes), "new_unique_prefixes": source_count,
            "excluded_earlier_pilot_prefixes": earlier_count,
            "matched_state_writes": sum(row["matched_state_writes"] for row in outcomes),
            "weight_updates": sum(row["weight_updates"] for row in outcomes), "roots": outcomes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("trained", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = audit(args.directory, args.trained)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
