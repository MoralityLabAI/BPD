"""Repair a sphere-matched BPD lesion with component-restricted Theta feedback."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import THETA_FILES
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01 import run_gsf_components as components
from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as gsf
from research.bpd_foundations.wemm_theta01.prepare_gsf_feedback import KEYS, SHAPE, WEIGHT
from research.bpd_foundations.wemm_theta01.prepare_gsf_lesion import DEV_COUNT, ROOTS, rosters
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import THETA_SOURCE, conditioning, load_theta


VISIT = 2
CHORD_FRACTION = 0.25
LESION_COMPONENTS = (0, 1, 2, 3)
ARMS = {name: spec for name, spec in components.ARMS.items() if name not in ("wemm_early", "wemm_unrestricted")}
PRIMARY = ("wemm_late", "direct_late")
SHAMS = ("wemm_random_a", "wemm_random_b")
STATE_CONTROL_ATOL = 2e-5
COMPONENT_DENSE_ATOL = 2e-4


@dataclass
class DamagedTrace:
    clean: gsf.Trace
    raw_site: torch.Tensor
    site: torch.Tensor
    dose: torch.Tensor
    logits: torch.Tensor


def site_checks(reference, patched, expected):
    radius = reference.double().norm(dim=-1)
    radius_error = float((patched.double().norm(dim=-1) / radius - 1).abs().max())
    chord = (patched.double() - reference.double()).norm(dim=-1)
    chord_error = float((chord / expected - 1).abs().max())
    if max(radius_error, chord_error) > gsf.PHYSICAL_TOLERANCE:
        raise ValueError("A lesion or repair failed its state radius or chord gate")
    return {"max_relative_radius_error": radius_error, "max_relative_chord_error": chord_error}


def cache_check(clean, cache):
    if any(not torch.equal(a, b) for a, b in zip(clean.kv[VISIT], cache, strict=True)):
        raise ValueError("An output projection change altered the current K/V cache")


def head_parity(left, right, atol):
    torch.testing.assert_close(left, right, atol=atol, rtol=0)
    if not torch.equal(left.argmax(-1), right.argmax(-1)):
        raise ValueError("The audited native and reference paths changed a full-head decision")
    return float((left - right).abs().max())


@torch.no_grad()
def apply_lesion(target, clean, module, wrapper, dense_weight, lesion_components=LESION_COMPONENTS):
    selected = torch.tensor(lesion_components, dtype=torch.long)
    changed, kv = components.component_block(
        target, clean, VISIT, module, wrapper, selected, wrapper.U, alpha=-2.0,
    )
    cache_check(clean, kv)
    reference = clean.after[VISIT][:, -1]
    chord = CHORD_FRACTION * reference.double().norm(dim=-1)
    raw = changed[:, -1]
    site = gsf.spherical_write(reference, raw - reference, chord)
    damage = gsf.continue_from_site(target, clean, site, VISIT, check=True)
    dense, dense_kv = functional_call(target.block, {"o.weight": dense_weight}, (clean.before[VISIT],))
    cache_check(clean, dense_kv)
    dense_site = gsf.spherical_write(reference, dense[:, -1] - reference, chord)
    dense_logits = gsf.continue_from_site(target, clean, dense_site, VISIT, check=True)
    measured = site_checks(reference, site, chord)
    measured["component_dense_max_logit_error"] = head_parity(damage, dense_logits, COMPONENT_DENSE_ATOL)
    return DamagedTrace(clean, raw, site, chord, damage), measured


def repair_at_site(target, damaged, raw_output, kv, *, check):
    site = gsf.spherical_write(damaged.site, raw_output[:, -1] - damaged.raw_site, damaged.dose)
    if check:
        cache_check(damaged.clean, kv)
    return gsf.continue_from_site(target, damaged.clean, site, VISIT, check=check), site


def dense_repair(target, damaged, weight, *, check=False):
    raw, kv = functional_call(target.block, {"o.weight": weight}, (damaged.clean.before[VISIT],))
    return repair_at_site(target, damaged, raw, kv, check=check)


def gradient(target, damaged, labels, weight):
    variable = weight.detach().requires_grad_(True)
    logits, _ = dense_repair(target, damaged, variable)
    loss = torch.nn.functional.cross_entropy(logits[:, -1, -1], labels)
    derivative, = torch.autograd.grad(loss, variable)
    return derivative, float(loss.detach())


def outcomes(logits, clean_logits, damaged_logits, labels):
    clean = clean_logits[:, -1, -1].argmax(-1) == labels
    damaged = damaged_logits[:, -1, -1].argmax(-1) == labels
    anchor = logits[:, -1, -1].double()
    correct = anchor.argmax(-1) == labels
    return {
        "correct": int(correct.sum()), "clean_correct": int(clean.sum()),
        "lesion_induced_errors": int((clean & ~damaged).sum()),
        "recovered_lesion_errors": int((clean & ~damaged & correct).sum()),
        "corrupted_surviving_clean": int((clean & damaged & ~correct).sum()),
        "improved_initially_wrong_vs_lesion": int((~clean & ~damaged & correct).sum()),
        "retained_initially_correct": int((correct & clean).sum()),
        "correct_token_probability": float(anchor.softmax(-1).gather(-1, labels[:, None]).mean()),
        "nll": float(-anchor.log_softmax(-1).gather(-1, labels[:, None]).mean()),
    }


@torch.no_grad()
def readout(target, damaged, labels, proposals, masks, deliver, specs=ARMS):
    clean = damaged.clean.logits
    reference = damaged.clean.after[VISIT][:, -1]
    inverse = gsf.spherical_write(damaged.site, reference - damaged.site, damaged.dose)
    inverse_logits = gsf.continue_from_site(target, damaged.clean, inverse, VISIT, check=True)
    inverse_parity = head_parity(inverse_logits, clean, STATE_CONTROL_ATOL)
    data = {"clean_logits": clean.numpy(), "clean_site": reference.numpy(),
            "lesion_logits": damaged.logits.numpy(), "lesion_site": damaged.site.numpy(),
            "known_inverse_logits": inverse_logits.numpy(), "known_inverse_site": inverse.numpy(),
            "state_dose": damaged.dose.numpy(), "labels": labels.numpy()}
    arms = {name: outcomes(logits, clean, damaged.logits, labels)
            for name, logits in (("clean", clean), ("lesion", damaged.logits), ("known_inverse", inverse_logits))}
    arms["known_inverse"].update(site_checks(damaged.site, inverse, damaged.dose))
    arms["known_inverse"]["clean_max_logit_error"] = inverse_parity
    for arm, weight in proposals.items():
        dense_logits, dense_site = dense_repair(target, damaged, weight, check=True)
        if arm == "initial":
            logits, site = dense_logits, dense_site
        else:
            mask = masks[specs[arm][0]]
            raw_output, kv, _ = deliver.proposed_block(weight, mask, VISIT)
            logits, site = repair_at_site(target, damaged, raw_output, kv, check=True)
        arms[arm] = {**outcomes(logits, clean, damaged.logits, labels),
                     **site_checks(damaged.site, site, damaged.dose),
                     "component_dense_max_logit_error": head_parity(logits, dense_logits, COMPONENT_DENSE_ATOL)}
        data[f"{arm}_logits"], data[f"{arm}_site"] = logits.numpy(), site.numpy()
    return arms, data


def prep_for_root(root, target, module, fit_tokens, dev_tokens, lesion_components=LESION_COMPONENTS):
    wrapper = module.TiedComponentLinear(target.block.o, c=SHAPE[0], max_passes=4).eval().requires_grad_(False)
    basis, scales = components.factor_basis(wrapper)
    original = wrapper.W_target.detach().clone()
    selected = torch.tensor(lesion_components, dtype=torch.long)
    change = basis[:, selected] @ scales[selected]
    lesioned = original - 2 * change.reshape_as(original)
    dose = gsf.WEIGHT_DOSE * float(original.double().norm())
    direction = torch.randn(SHAPE, generator=torch.Generator().manual_seed(78120))
    initial = lesioned + direction * (dose / direction.norm())
    fit_clean, fit_parity = gsf.native_trace(target, fit_tokens)
    dev_clean, dev_parity = gsf.native_trace(target, dev_tokens)
    fit_lesion, fit_receipt = apply_lesion(target, fit_clean, module, wrapper, lesioned, lesion_components)
    dev_lesion, dev_receipt = apply_lesion(target, dev_clean, module, wrapper, lesioned, lesion_components)
    print(f"Root {root}: native partial and full prefix paths verified", flush=True)
    return (original, initial, dose, wrapper, basis, scales, fit_lesion, dev_lesion,
            {"fit": fit_parity, "development": dev_parity}, {"fit": fit_receipt, "development": dev_receipt})


def run_root(root, target, module, group, pipeline, vectors, budget, output):
    fit_tokens, fit_labels = gsf.inputs(group["fit"])
    dev_tokens, dev_labels = gsf.inputs(group["development"])
    original, initial, dose, wrapper, basis, scales, fit_lesion, dev_lesion, parity, lesion_receipt = (
        prep_for_root(root, target, module, fit_tokens, dev_tokens)
    )

    def feedback(weight):
        return gradient(target, fit_lesion, fit_labels, weight)

    initial_gradient, _ = feedback(initial)
    masks, gains = components.select_masks(basis, initial_gradient, initial_gradient)
    masks.pop("early")
    proposals, trajectory, deltas = components.optimize(
        pipeline, vectors, basis, initial, dose, budget, masks, ARMS, feedback,
    )
    deliver = components.ComponentDelivery(target, dev_lesion.clean, initial, module, wrapper, basis, scales, masks)
    arms, data = readout(target, dev_lesion, dev_labels, proposals, masks, deliver)
    if not torch.equal(dict(target.named_parameters())[WEIGHT], original):
        raise ValueError("Lesion or repair mutated the frozen physical transformer")
    raw = output / f"root_{root}.npz"
    np.savez_compressed(raw, **data, **deltas, bpd_component_basis=basis.numpy())
    receipt = {"root": root, "prefix_cache_logit_error": parity, "lesion_delivery": lesion_receipt,
               "fit_masks": {key: mask.tolist() for key, mask in masks.items()},
               "mask_component_gradients": gains["late"], "trajectory": trajectory,
               "arms": arms, "raw_sha256": sha256_file(raw)}
    write_json(output / f"root_{root}.json", receipt)
    return receipt


def preflight(roots):
    def delta(record, contrast):
        return (record[contrast[0]]["retained_initially_correct"]
                - record[contrast[1]]["retained_initially_correct"]) / DEV_COUNT

    return {"schema_version": 1, "experiment_id": "GSF-10-reversible-BPD-lesion-repair",
            "independent_unit": "independently trained GSF-10 model with disjoint task prefixes",
            "alpha": "0.05", "scientific_min_effect": "0.02", "target_effect": "0.04",
            "measurement_resolution": "0.00002", "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 1, "confirm_units_planned": 59,
            "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
            "pilot": [{"unit_id": row["root"], "paired_effect": f"{delta(row['arms'], PRIMARY):.12f}",
                       "sham_effects": [f"{delta(row['arms'], SHAMS):.12f}"]} for row in roots]}


def load_model(root, prepare_folder, initial, gym, training):
    if root == "archived":
        return initial
    file = prepare_folder / f"trained_{root}.pt"
    expected = training["roots"][root]
    if sha256_file(file) != expected["checkpoint_sha256"]:
        raise ValueError(f"Trained checkpoint altered for seed {root}")
    target = gym.Target().eval().requires_grad_(False)
    target.load_state_dict(torch.load(file, map_location="cpu", weights_only=True), strict=True)
    if gym.weight_hash(target) != expected["weights_hash"]:
        raise ValueError(f"Trained state does not reproduce seed {root}")
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "trained", "theta-source", "theta-checkpoint", "wemm", "wemm-fit", "qwen", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    configure()
    torch.set_num_interop_threads(1)
    budget = HostBudget(min_available_bytes=components.HOST_FREE_FLOOR, max_rss_bytes=components.PROCESS_RSS_CAP)
    budget.check()
    start = time.monotonic()
    args.out.mkdir()
    gym, initial = gsf.target_model(args.source, args.checkpoint)
    new_roster, prior_count = rosters(gym)
    roster_path = args.trained / "rosters.json"
    saved = json.loads(roster_path.read_text(encoding="utf-8"))
    training = json.loads((args.trained / "training.json").read_text(encoding="utf-8"))
    if training["roster_sha256"] != sha256_file(roster_path) or new_roster != {
        root: {role: [{**row, "prefix": tuple(row["prefix"])} for row in rows]
               for role, rows in group.items()} for root, group in saved["roots"].items()
    }:
        raise ValueError("Checkpoint training or scoring roster differs from the registration")
    module = components.bpd_source()
    vectors, vector_meta = conditioning(args.qwen, args.wemm, args.wemm_fit, keys=KEYS)
    pipeline = load_theta(args.theta_checkpoint.resolve(), args.theta_source.resolve())
    reports = []
    for root in ROOTS:
        budget.check()
        model = load_model(root, args.trained, initial, gym, training)
        reports.append(run_root(root, model, module, new_roster[root], pipeline, vectors, budget, args.out))
    write_json(args.out / "metrics.json", {
        "roots": reports, "training": training, "rosters": new_roster, "excluded_earlier_prefixes": prior_count,
        "conditioning": vector_meta, "theta_source_commit": THETA_SOURCE, "theta_weights": THETA_FILES,
        "bpd_source_commit": components.BPD_COMMIT, "bpd_source_sha256": components.BPD_HASHES,
        "lesion_components": LESION_COMPONENTS, "lesion_chord_fraction": CHORD_FRACTION, "visit": VISIT + 1,
        "primary": PRIMARY, "shams": SHAMS, "torch": str(torch.__version__),
        "host_budget": {"minimum_free_bytes": components.HOST_FREE_FLOOR, "maximum_rss_bytes": components.PROCESS_RSS_CAP,
                        "minimum_sampled_available_bytes": budget.min_available, "peak_sampled_rss_bytes": budget.peak_rss},
        "elapsed_seconds": time.monotonic() - start,
    })
    write_json(args.out / "preflight_input.json", preflight(reports))


if __name__ == "__main__":
    main()
