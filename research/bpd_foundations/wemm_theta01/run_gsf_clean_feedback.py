"""Compare clean-head KL with task NLL inside one shared BPD component mask."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import THETA_FILES
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01 import run_gsf_components as components
from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as gsf
from research.bpd_foundations.wemm_theta01 import run_gsf_lesion as lesion
from research.bpd_foundations.wemm_theta01 import run_gsf_localization as localization
from research.bpd_foundations.wemm_theta01.prepare_gsf_clean_feedback import EARLIER, NAMESPACE, SEEDS
from research.bpd_foundations.wemm_theta01.prepare_gsf_feedback import KEYS, WEIGHT
from research.bpd_foundations.wemm_theta01.prepare_gsf_localization import COUNTS, lesion_roster, rosters
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import THETA_SOURCE, conditioning, load_theta


ARMS = {
    "wemm_clean": ("paired", "wemm"),
    "wemm_task": ("paired", "wemm"),
    "wemm_rotate_a": ("paired", "wemm"),
    "wemm_rotate_b": ("paired", "wemm"),
    "direct_clean": ("paired", None),
    "direct_task": ("paired", None),
    "qwen_clean": ("paired", "qwen"),
    "wrong_clean": ("paired", "wemm_wrong"),
}
PRIMARY = ("wemm_clean", "wemm_task")
SHAMS = ("wemm_rotate_a", "wemm_rotate_b")
TASK_ARMS = frozenset({"wemm_task", "direct_task"})


def kl_loss(head, teacher_log):
    return F.kl_div(head.log_softmax(-1), teacher_log, log_target=True, reduction="batchmean")


def label_fit_objectives(trajectory):
    for arm, receipt in trajectory.items():
        if arm in TASK_ARMS:
            receipt["objective"] = "next_token_nll"
        else:
            receipt["objective"] = "kl_to_fit_teacher"
            if "fit_nll_after" in receipt:
                receipt["fit_kl_after"] = receipt.pop("fit_nll_after")
                for step in receipt["steps"]:
                    step["fit_kl_before"] = step.pop("fit_nll_before")


def select_paired_mask(target, damaged, initial, basis):
    weight = initial.detach().requires_grad_(True)
    repaired, _ = lesion.dense_repair(target, damaged, weight)
    clean_p = damaged.clean.logits[:, -1, -1].softmax(-1)
    damaged_p = damaged.logits[:, -1, -1].softmax(-1)
    contrast = (repaired[:, -1, -1] * (damaged_p - clean_p)).sum(-1).mean()
    gradient, = torch.autograd.grad(contrast, weight)
    scores = basis.T @ gradient.flatten()
    return {"paired": scores.abs().argsort(descending=True, stable=True)[:8]}, scores.tolist()


def teachers(clean_head, periods):
    clean = clean_head.log_softmax(-1).detach()
    return {
        "clean": clean, "rotate_a": clean[localization.rotate_teacher(periods, 1)],
        "rotate_b": clean[localization.rotate_teacher(periods, 11)],
    }


def teacher_feedback(target, damaged, teacher_log):
    def feedback(weight):
        variable = weight.detach().requires_grad_(True)
        logits, _ = lesion.dense_repair(target, damaged, variable)
        loss = kl_loss(logits[:, -1, -1], teacher_log)
        gradient, = torch.autograd.grad(loss, variable)
        return gradient, float(loss.detach())

    return feedback


def fit_arms(target, damaged, fit_labels, fit_periods, pipeline, vectors, basis, initial, weight_dose, budget, masks):
    fit_heads = teachers(damaged.clean.logits[:, -1, -1], fit_periods)
    clean_feedback = teacher_feedback(target, damaged, fit_heads["clean"])
    objectives = {
        "wemm_clean": clean_feedback, "direct_clean": clean_feedback, "qwen_clean": clean_feedback,
        "wrong_clean": clean_feedback,
        "wemm_rotate_a": teacher_feedback(target, damaged, fit_heads["rotate_a"]),
        "wemm_rotate_b": teacher_feedback(target, damaged, fit_heads["rotate_b"]),
    }

    def task_feedback(weight):
        return lesion.gradient(target, damaged, fit_labels, weight)

    return (*components.optimize(
        pipeline, vectors, basis, initial, weight_dose, budget, masks, ARMS, task_feedback,
        feedback_overrides=objectives,
    ), fit_heads)


def run_root(seed, target, module, data, support, pipeline, vectors, budget, output):
    fit_tokens, fit_labels = gsf.inputs(data["fit"])
    dev_tokens, dev_labels = gsf.inputs(data["development"])
    fit_periods = torch.tensor([row["period"] for row in data["fit"]])
    original, initial, dose, wrapper, basis, scales, fit_lesion, dev_lesion, parity, delivery = lesion.prep_for_root(
        seed, target, module, fit_tokens, dev_tokens, lesion_components=support,
    )
    masks, scores = select_paired_mask(target, fit_lesion, initial, basis)
    proposals, trajectory, deltas, fit_heads = fit_arms(
        target, fit_lesion, fit_labels, fit_periods, pipeline, vectors, basis, initial, dose, budget, masks,
    )
    label_fit_objectives(trajectory)
    deliver = components.ComponentDelivery(target, dev_lesion.clean, initial, module, wrapper, basis, scales, masks)
    arms, physical = lesion.readout(target, dev_lesion, dev_labels, proposals, masks, deliver, specs=ARMS)
    if not torch.equal(dict(target.named_parameters())[WEIGHT], original):
        raise ValueError("Clean-head feedback mutated the frozen native weights")
    clean_distribution = dev_lesion.clean.logits[:, -1, -1].double().log_softmax(-1)
    for arm, values in arms.items():
        logits = torch.from_numpy(physical[f"{arm}_logits"][:, -1, -1]).double()
        values["kl_to_clean_head"] = float(kl_loss(logits, clean_distribution))
    raw_path = output / f"root_{seed}.npz"
    frozen_fit_head = fit_lesion.clean.logits[:, -1, -1].numpy()
    np.savez_compressed(
        raw_path, **physical, **deltas, bpd_component_basis=basis.numpy(), clean_output_weight=original.numpy(),
        fit_clean_head=frozen_fit_head, fit_period=fit_periods.numpy(),
        **{f"fit_teacher_{name}": log.numpy() for name, log in fit_heads.items()},
    )
    receipt = {"root": seed, "lesion_components": support, "prefix_cache_logit_error": parity,
               "lesion_delivery": delivery, "fit_masks": {"paired": masks["paired"].tolist()},
               "mask_selection_scores": scores, "trajectory": trajectory, "arms": arms,
               "post_fit_inverse_diagnostics": localization.geometry(original, basis, masks, support, deltas, specs=ARMS),
               "raw_sha256": sha256_file(raw_path)}
    write_json(output / f"root_{seed}.json", receipt)
    return receipt


def planning(roots):
    def delta(row, contrast):
        arms = row["arms"]
        return (arms[contrast[0]]["retained_initially_correct"]
                - arms[contrast[1]]["retained_initially_correct"]) / COUNTS["development"]

    return {"schema_version": 1, "experiment_id": "GSF-10-clean-head-feedback-BPD-repair",
            "independent_unit": "independently trained GSF-10 model with disjoint task prefixes and new lesion support",
            "alpha": "0.05", "scientific_min_effect": "0.02", "target_effect": "0.04",
            "measurement_resolution": "0.00002", "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 1, "confirm_units_planned": 59,
            "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
            "pilot": [{"unit_id": row["root"], "paired_effect": f"{delta(row, PRIMARY):.12f}",
                       "sham_effects": [f"{delta(row, SHAMS):.12f}"]} for row in roots]}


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
    fresh, excluded = rosters(gym, SEEDS, NAMESPACE, EARLIER)
    schedule = lesion_roster(SEEDS, NAMESPACE)
    training = json.loads((args.trained / "training.json").read_text(encoding="utf-8"))
    roster_path = args.trained / "rosters.json"
    lesion_path = args.trained / "lesions.json"
    if (training["roster_sha256"] != sha256_file(roster_path) or training["lesions_sha256"] != sha256_file(lesion_path)
            or fresh != json.loads(roster_path.read_text(encoding="utf-8"))["roots"]
            or schedule != json.loads(lesion_path.read_text(encoding="utf-8"))):
        raise ValueError("Registered clean feedback inputs differ from their training or lesion lock")
    module = components.bpd_source()
    vectors, receipt = conditioning(args.qwen, args.wemm, args.wemm_fit, keys=KEYS)
    pipeline = load_theta(args.theta_checkpoint.resolve(), args.theta_source.resolve())
    roots, failures = [], []
    for seed in map(str, SEEDS):
        budget.check()
        target = lesion.load_model(seed, args.trained, original, gym, training)
        try:
            roots.append(run_root(seed, target, module, fresh[seed], schedule[seed]["components"],
                                  pipeline, vectors, budget, args.out))
        except (RuntimeError, ValueError, AssertionError, FloatingPointError) as failure:
            entry = {"root": seed, "type": type(failure).__name__, "message": str(failure)}
            failures.append(entry)
            write_json(args.out / f"root_{seed}_failure.json", entry)
            print(f"Registered root {seed} failed: {failure}", flush=True)
    write_json(args.out / "metrics.json", {
        "experiment": "GSF-10 clean-head feedback", "roster_namespace": NAMESPACE,
        "source_sha256": gsf.SOURCE_SHA256, "source_commit": gsf.SOURCE_COMMIT, "training": training,
        "condition_vectors": receipt, "bpd_source_sha256": components.BPD_HASHES,
        "bpd_source_commit": components.BPD_COMMIT, "theta_weights": THETA_FILES, "theta_source_commit": THETA_SOURCE,
        "rosters": fresh, "excluded_earlier_prefixes": excluded, "lesion_schedule": schedule,
        "lesion_chord_fraction": lesion.CHORD_FRACTION, "primary": PRIMARY, "shams": SHAMS,
        "roots": roots, "failures": failures, "torch": str(torch.__version__),
        "peak_sampled_rss_bytes": budget.peak_rss, "minimum_sampled_available_bytes": budget.min_available,
        "elapsed_seconds": time.monotonic() - started,
    })
    if failures:
        raise SystemExit(3)
    write_json(args.out / "preflight_input.json", planning(roots))


if __name__ == "__main__":
    main()
