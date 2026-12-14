"""Use paired native heads to select BPD components for Theta feedback."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import THETA_FILES
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01 import run_gsf_components as components
from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as gsf
from research.bpd_foundations.wemm_theta01 import run_gsf_lesion as lesion
from research.bpd_foundations.wemm_theta01.prepare_gsf_feedback import KEYS, WEIGHT
from research.bpd_foundations.wemm_theta01.prepare_gsf_localization import COUNTS, NAMESPACE, SEEDS, lesion_roster, rosters
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import THETA_SOURCE, conditioning, load_theta


ARMS = {
    "wemm_task": ("task", "wemm"),
    "wemm_paired": ("paired", "wemm"),
    "wemm_shuffle_a": ("shuffle_a", "wemm"),
    "wemm_shuffle_b": ("shuffle_b", "wemm"),
    "direct_paired": ("paired", None),
    "qwen_paired": ("paired", "qwen"),
    "wrong_paired": ("paired", "wemm_wrong"),
    "direct_known": ("known", None),
}
PRIMARY = ("wemm_paired", "wemm_task")
SHAMS = ("wemm_shuffle_a", "wemm_shuffle_b")


def rotate_teacher(periods, offset):
    permutation = torch.arange(len(periods))
    for period in (1, 2):
        rows = torch.where(periods == period)[0]
        permutation[rows] = rows.roll(offset)
    if torch.equal(permutation, torch.arange(len(periods))) or (permutation == torch.arange(len(periods))).any():
        raise ValueError("Conditioned control must not retain any clean head on its original prefix")
    return permutation


def selection_gradients(target, damaged, weight, labels, periods):
    variable = weight.detach().requires_grad_(True)
    repaired, _ = lesion.dense_repair(target, damaged, variable)
    repaired_head = repaired[:, -1, -1]
    clean = damaged.clean.logits[:, -1, -1].softmax(-1)
    injured = damaged.logits[:, -1, -1].softmax(-1)
    teachers = {"paired": clean, "shuffle_a": clean[rotate_teacher(periods, 1)],
                "shuffle_b": clean[rotate_teacher(periods, 11)]}
    objectives = {"task": torch.nn.functional.cross_entropy(repaired_head, labels)}
    objectives.update({name: (repaired_head * (injured - teacher)).sum(-1).mean()
                       for name, teacher in teachers.items()})
    return {name: torch.autograd.grad(loss, variable, retain_graph=True)[0] for name, loss in objectives.items()}


def select_masks(basis, gradients, lesion_components):
    projections = {name: basis.T @ grad.flatten() for name, grad in gradients.items()}
    ranks = {name: value.abs().argsort(descending=True, stable=True) for name, value in projections.items()}
    masks = {name: rank[:8] for name, rank in ranks.items()}
    supplement = [index for index in ranks["task"].tolist() if index not in lesion_components][:4]
    masks["known"] = torch.tensor([*lesion_components, *supplement], dtype=torch.long)
    return masks, {name: projection.tolist() for name, projection in projections.items()}


def geometry(original, basis, masks, support, raw_deltas, specs=ARMS):
    atoms = basis.double()
    coeff = atoms.T @ original.double().flatten()
    squared = coeff[support].square().sum()
    inverse = 2 * atoms[:, support] @ coeff[support]
    overlaps = {name: sorted(set(mask.tolist()) & set(support)) for name, mask in masks.items()}
    alignment = {}
    for name in specs:
        steps = torch.from_numpy(raw_deltas[f"{name}_weight_steps"]).sum(0).flatten()
        alignment[name] = float(torch.nn.functional.cosine_similarity(steps, inverse, dim=0))
    return {
        "overlap_by_mask": overlaps,
        "inverse_squared_weight_coverage": {name: float(coeff[indices].square().sum() / squared)
                                            for name, indices in overlaps.items()},
        "fitted_net_step_cosine_to_dense_inverse": alignment,
    }


def run_root(seed, target, module, data, support, pipeline, vectors, budget, output):
    fit_tokens, fit_labels = gsf.inputs(data["fit"])
    dev_tokens, dev_labels = gsf.inputs(data["development"])
    periods = torch.tensor([row["period"] for row in data["fit"]])
    original, initial, dose, wrapper, basis, scales, fit_lesion, dev_lesion, parity, delivery = lesion.prep_for_root(
        seed, target, module, fit_tokens, dev_tokens, lesion_components=support,
    )
    gradients = selection_gradients(target, fit_lesion, initial, fit_labels, periods)
    masks, scores = select_masks(basis, gradients, support)

    def feedback(weight):
        return lesion.gradient(target, fit_lesion, fit_labels, weight)

    proposals, trajectory, deltas = components.optimize(
        pipeline, vectors, basis, initial, dose, budget, masks, ARMS, feedback,
    )
    deliver = components.ComponentDelivery(target, dev_lesion.clean, initial, module, wrapper, basis, scales, masks)
    arms, physical = lesion.readout(target, dev_lesion, dev_labels, proposals, masks, deliver, specs=ARMS)
    if not torch.equal(dict(target.named_parameters())[WEIGHT], original):
        raise ValueError("Localization mutated a frozen transformer weight")
    path = output / f"root_{seed}.npz"
    np.savez_compressed(path, **physical, **deltas, bpd_component_basis=basis.numpy(), clean_output_weight=original.numpy())
    report = {"root": seed, "lesion_components": support, "prefix_cache_logit_error": parity,
              "lesion_delivery": delivery, "fit_masks": {name: mask.tolist() for name, mask in masks.items()},
              "mask_selection_scores": scores, "trajectory": trajectory, "arms": arms,
              "post_fit_inverse_diagnostics": geometry(original, basis, masks, support, deltas),
              "raw_sha256": sha256_file(path)}
    write_json(output / f"root_{seed}.json", report)
    return report


def preflight(reports):
    def contrast(arms, keys):
        return (arms[keys[0]]["retained_initially_correct"] - arms[keys[1]]["retained_initially_correct"]) / COUNTS["development"]

    return {"schema_version": 1, "experiment_id": "GSF-10-paired-head-lesion-localization",
            "independent_unit": "independently trained GSF-10 model with a new damage support and disjoint task prefixes",
            "alpha": "0.05", "scientific_min_effect": "0.02", "target_effect": "0.04",
            "measurement_resolution": "0.00002", "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 1, "confirm_units_planned": 59,
            "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
            "pilot": [{"unit_id": row["root"], "paired_effect": f"{contrast(row['arms'], PRIMARY):.12f}",
                       "sham_effects": [f"{contrast(row['arms'], SHAMS):.12f}"]} for row in reports]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "trained", "theta-source", "theta-checkpoint", "wemm", "wemm-fit", "qwen", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    configure()
    torch.set_num_interop_threads(1)
    budget = HostBudget(min_available_bytes=components.HOST_FREE_FLOOR, max_rss_bytes=components.PROCESS_RSS_CAP)
    budget.check()
    started = time.monotonic()
    args.out.mkdir()
    gym, original = gsf.target_model(args.source, args.checkpoint)
    fresh, excluded = rosters(gym)
    training = json.loads((args.trained / "training.json").read_text(encoding="utf-8"))
    roster_path = args.trained / "rosters.json"
    lesion_path = args.trained / "lesions.json"
    schedule = lesion_roster()
    if (training["roster_sha256"] != sha256_file(roster_path) or training["lesions_sha256"] != sha256_file(lesion_path)
            or fresh != json.loads(roster_path.read_text(encoding="utf-8"))["roots"]
            or schedule != json.loads(lesion_path.read_text(encoding="utf-8"))):
        raise ValueError("A training, feedback, development, or lesion roster changed")
    module = components.bpd_source()
    vectors, receipt = conditioning(args.qwen, args.wemm, args.wemm_fit, keys=KEYS)
    pipeline = load_theta(args.theta_checkpoint.resolve(), args.theta_source.resolve())
    reports, failures = [], []
    for seed in map(str, SEEDS):
        budget.check()
        target = lesion.load_model(seed, args.trained, original, gym, training)
        try:
            reports.append(run_root(seed, target, module, fresh[seed], schedule[seed]["components"],
                                    pipeline, vectors, budget, args.out))
        except (RuntimeError, ValueError, AssertionError, FloatingPointError) as failure:
            entry = {"root": seed, "type": type(failure).__name__, "message": str(failure)}
            failures.append(entry)
            write_json(args.out / f"root_{seed}_failure.json", entry)
            print(f"Registered root {seed} failed: {failure}", flush=True)
    write_json(args.out / "metrics.json", {
        "experiment": "GSF-10 paired-head BPD lesion localization", "roster_namespace": NAMESPACE,
        "source_sha256": gsf.SOURCE_SHA256, "source_commit": gsf.SOURCE_COMMIT, "training": training,
        "condition_vectors": receipt, "bpd_source_sha256": components.BPD_HASHES,
        "bpd_source_commit": components.BPD_COMMIT, "theta_weights": THETA_FILES, "theta_source_commit": THETA_SOURCE,
        "rosters": fresh, "excluded_earlier_prefixes": excluded, "lesion_schedule": schedule,
        "lesion_chord_fraction": lesion.CHORD_FRACTION, "primary": PRIMARY, "shams": SHAMS,
        "roots": reports, "failures": failures, "torch": str(torch.__version__),
        "peak_sampled_rss_bytes": budget.peak_rss, "minimum_sampled_available_bytes": budget.min_available,
        "elapsed_seconds": time.monotonic() - started,
    })
    if failures:
        raise SystemExit(3)
    write_json(args.out / "preflight_input.json", preflight(reports))


if __name__ == "__main__":
    main()
