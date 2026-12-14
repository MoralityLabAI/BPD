"""Test Theta feedback in pass-selected shared BPD components on GSF-10."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import torch
from torch.func import functional_call

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import THETA_FILES
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01 import run_gsf_feedback as gsf
from research.bpd_foundations.wemm_theta01.prepare_gsf_feedback import KEYS, SHAPE, WEIGHT
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import (
    THETA_SOURCE, conditioning, load_theta, theta_basis, update,
)


BPD_COMMIT = "6571a749e2b812a90d05908f33e35f8b63acbfae"
BPD_HASHES = {
    "config": "d5773cdac66f55b8a8c152030d679324f0270954dd3a081176a454d5dc6f1621",
    "components": "388cb539cccb87ae65d56e5fbae175d6aee138df24d1bab43cde755156b748a5",
}
NAMESPACE = "BPD/wemm-theta/gsf-shared-components/v1"
ARMS = {
    "direct_late": ("late", None),
    "wemm_late": ("late", "wemm"),
    "qwen_late": ("late", "qwen"),
    "wrong_late": ("late", "wemm_wrong"),
    "wemm_early": ("early", "wemm"),
    "wemm_random_a": ("random_a", "wemm"),
    "wemm_random_b": ("random_b", "wemm"),
    "wemm_unrestricted": (None, "wemm"),
}
PRIMARY = ("wemm_late", "direct_late")
SHAMS = ("wemm_random_a", "wemm_random_b")
BPD_PARITY_ATOL = 2e-5
HOST_FREE_FLOOR = 3 * 2**30
PROCESS_RSS_CAP = 3 * 2**30


def bpd_source():
    """Load two pinned repo modules without updating the sparse checkout."""
    root = Path(__file__).resolve().parents[3]
    for name, pin in BPD_HASHES.items():
        relative = f"mechinterp/bpd/{name}.py"
        data = subprocess.check_output(["git", "-C", str(root), "show", f"{BPD_COMMIT}:{relative}"])
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError(f"BPD source hash mismatch for {relative}")
        full_name = f"mechinterp.bpd.{name}"
        module = types.ModuleType(full_name)
        sys.modules[full_name] = module
        exec(compile(data, relative, "exec"), module.__dict__)
    return module


def initial_weight(target):
    original = dict(target.named_parameters())[WEIGHT].detach().clone()
    if tuple(original.shape) != SHAPE:
        raise ValueError("The native output matrix differs from the GSF registration")
    dose = float(original.double().norm()) * gsf.WEIGHT_DOSE
    step = torch.randn(SHAPE, generator=torch.Generator().manual_seed(78120))
    return original, original + step * (dose / step.norm()), dose


def factor_basis(wrapper, *, reduction_dtype=None):
    rank_one = torch.einsum("co,ic->coi", wrapper.U, wrapper.V).flatten(1).T
    accumulated = rank_one.to(dtype=reduction_dtype or rank_one.dtype)
    scales = accumulated.norm(dim=0)
    if not torch.isfinite(scales).all() or (scales < 1e-9).any():
        raise ValueError("Native BPD component writes must have finite full rank")
    basis = accumulated / scales
    torch.testing.assert_close(basis.T @ basis, torch.eye(wrapper.C, dtype=basis.dtype, device=basis.device),
                               atol=2e-6, rtol=0)
    torch.testing.assert_close(wrapper.reconstructed_weight(), wrapper.W_target, atol=2e-6, rtol=0)
    return basis.to(rank_one.dtype).detach(), scales.to(rank_one.dtype).detach()


def select_masks(basis, early, late):
    gains = {"early": basis.T @ early.flatten(), "late": basis.T @ late.flatten()}
    chosen = {name: values.abs().argsort(descending=True, stable=True)[:8] for name, values in gains.items()}
    for index, name in enumerate(SHAMS):
        generator = torch.Generator().manual_seed(71983 + index)
        chosen[name.removeprefix("wemm_")] = torch.randperm(basis.shape[1], generator=generator)[:8]
    if set(chosen["random_a"].tolist()) == set(chosen["random_b"].tolist()):
        raise ValueError("Matched component shams drew identical masks")
    return chosen, {name: values.tolist() for name, values in gains.items()}


def project(gradient, components, theta):
    """Apply the component/Theta preconditioner without filling out its range by QR."""
    if components is not None:
        gradient = components @ (components.T @ gradient)
    if theta is not None:
        gradient = theta @ (theta.T @ gradient)
        if components is not None:
            gradient = components @ (components.T @ gradient)
    return gradient


def fit(target, trace, labels, pipeline, vectors, basis, initial, dose, budget):
    early, _ = gsf.gradient(target, trace, initial, labels, visit=gsf.VISITS[0])
    late, _ = gsf.gradient(target, trace, initial, labels)
    masks, gains = select_masks(basis, early, late)
    def feedback(weight):
        return gsf.gradient(target, trace, weight, labels)

    proposals, receipts, deltas = optimize(pipeline, vectors, basis, initial, dose, budget, masks, ARMS, feedback)
    return proposals, masks, gains, receipts, deltas


def optimize(pipeline, vectors, basis, initial, dose, budget, masks, arms, feedback, *, feedback_overrides=None):
    proposals = {"initial": initial}
    receipts, deltas = {}, {}
    overrides = feedback_overrides or {}
    for name, (mask, condition) in arms.items():
        components = basis[:, masks[mask]] if mask is not None else None
        weight = initial
        steps, matrices = [], []
        arm_feedback = overrides.get(name, feedback)
        for round_index in range(gsf.ROUNDS):
            budget.check()
            gradient, loss = arm_feedback(weight)
            theta, singular = None, None
            if condition is not None:
                theta, _ = theta_basis(pipeline, weight, vectors["qwen"], vectors[condition],
                                       87103 + round_index, key=WEIGHT)
                if components is not None:
                    singular = torch.linalg.svdvals(components.T @ theta).tolist()
            flat = gradient.flatten()
            direct = project(flat, components, None)
            direction = project(flat, components, theta)
            cosine = torch.nn.functional.cosine_similarity(direction, direct, dim=0)
            new, _, norm = update(weight, direction.reshape_as(weight), None, dose)
            actual = new.double() - weight.double()
            if abs(float(actual.norm()) / dose - 1) > gsf.PHYSICAL_TOLERANCE:
                raise ValueError("A component-controlled feedback step failed its weight dose")
            steps.append({
                "round": round_index + 1, "fit_nll_before": loss, "weight_dose": dose,
                "actual_weight_dose": float(actual.norm()), "update_direction_norm": norm,
                "cosine_to_direct": float(cosine), "theta_in_component_span_singular_values": singular,
            })
            matrices.append(actual)
            weight = new
        _, loss = arm_feedback(weight)
        proposals[name] = weight
        receipts[name] = {"mask": mask, "theta_decoder": condition, "steps": steps, "fit_nll_after": loss}
        deltas[f"{name}_weight_steps"] = torch.stack(matrices).numpy()
        print(f"{name} finished feedback, fit loss {loss:.8f}", flush=True)
    return proposals, receipts, deltas


def component_block(target, trace, visit, module, wrapper, selected, scaled_u, alpha):
    wrapper.intervention = module.ComponentIntervention(
        tuple(selected.tolist()), frozenset({visit}), "add_alpha", scale=alpha,
    )
    wrapper.reset_pass_state(pass_offset=visit)

    def replace(_linear, args, _output):
        return functional_call(wrapper, {"U": scaled_u}, (args[0],))

    with target.block.o.register_forward_hook(replace):
        proposed, kv = target.block(trace.before[visit])
    if wrapper.calls != 1:
        raise ValueError("BPD selected more than one physical output-projection call")
    return proposed, kv


class ComponentDelivery:
    """Deliver selected signed component writes through the pinned BPD wrapper."""

    def __init__(self, target, trace, initial, module, wrapper, basis, scales, masks):
        self.target, self.trace, self.initial = target, trace, initial
        self.module, self.wrapper = module, wrapper
        self.basis, self.scales, self.masks = basis, scales, masks
        self.parity = {}
        self.wrapper.W_target.copy_(initial)

    def __call__(self, name, proposal, visit):
        dense = gsf.pulse(self.target, self.trace, proposal, visit, check=True)
        mask = ARMS.get(name, (None, None))[0]
        if mask is None:
            return dense
        proposed, kv, relative_residual = self.proposed_block(proposal, self.masks[mask], visit)
        physical = gsf.deliver_state(self.target, self.trace, proposed, kv, visit, check=True)
        torch.testing.assert_close(physical[0], dense[0], atol=BPD_PARITY_ATOL, rtol=0)
        if not torch.equal(physical[0].argmax(-1), dense[0].argmax(-1)):
            raise ValueError("Component and dense paths changed a complete-head decision")
        self.parity[f"{name}_visit_{visit+1}"] = {
            "max_full_head_abs_error": float((physical[0] - dense[0]).abs().max()),
            "max_state_abs_error": float((physical[1] - dense[1]).abs().max()),
            "dense_proposal_relative_span_residual": relative_residual,
        }
        return physical

    def proposed_block(self, proposal, selected, visit):
        span = self.basis[:, selected]
        shifted = (proposal.double() - self.initial.double()).flatten()
        coefficients = span.T.double() @ shifted
        reconstructed = span.double() @ coefficients
        relative_residual = float((shifted - reconstructed).norm() / shifted.norm())
        if relative_residual > gsf.PHYSICAL_TOLERANCE:
            raise ValueError("Theta feedback step escaped its registered BPD components")
        scale = torch.zeros_like(self.scales)
        scale[selected] = (coefficients / self.scales[selected]).float()
        proposed, kv = component_block(
            self.target, self.trace, visit, self.module, self.wrapper, selected,
            self.wrapper.U * scale[:, None], alpha=1.0,
        )
        return proposed, kv, relative_residual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "theta-source", "theta-checkpoint", "wemm", "wemm-fit", "qwen", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    configure()
    torch.set_num_interop_threads(1)
    budget = HostBudget(min_available_bytes=HOST_FREE_FLOOR, max_rss_bytes=PROCESS_RSS_CAP)
    budget.check()
    start = time.monotonic()
    args.out.mkdir()
    gym, target = gsf.target_model(args.source, args.checkpoint)
    old_roster, _ = gsf.rosters(gym)
    exposed = [tuple(row["prefix"]) for group in old_roster.values() for row in group]
    roster, prior_count = gsf.rosters(gym, NAMESPACE, exposed)
    fit_inputs, fit_labels = gsf.inputs(roster["feedback"])
    dev_inputs, dev_labels = gsf.inputs(roster["development"])
    periods = torch.tensor([row["period"] for row in roster["development"]])
    fit_trace, fit_parity = gsf.native_trace(target, fit_inputs)
    dev_trace, dev_parity = gsf.native_trace(target, dev_inputs)
    module = bpd_source()
    wrapper = module.TiedComponentLinear(target.block.o, c=SHAPE[0], max_passes=4).eval().requires_grad_(False)
    basis, scales = factor_basis(wrapper)
    original, initial, dose = initial_weight(target)
    vectors, vector_meta = conditioning(args.qwen, args.wemm, args.wemm_fit, keys=KEYS)
    pipeline = load_theta(args.theta_checkpoint.resolve(), args.theta_source.resolve())
    proposals, masks, gains, trajectory, deltas = fit(
        target, fit_trace, fit_labels, pipeline, vectors, basis, initial, dose, budget,
    )
    deliver = ComponentDelivery(target, dev_trace, initial, module, wrapper, basis, scales, masks)
    readout, raw, final = gsf.development(target, dev_trace, dev_labels, periods, proposals, deliver=deliver)
    if not torch.equal(dict(target.named_parameters())[WEIGHT], original):
        raise ValueError("BPD component delivery mutated the shared target weight")
    raw_path = args.out / "full_readout.npz"
    np.savez_compressed(raw_path, **raw, **deltas, bpd_component_basis=basis.numpy())
    write_json(args.out / "preflight_input.json", gsf.preflight(
        roster["development"], final, experiment="GSF-10-Theta-shared-BPD-component-feedback",
        primary=PRIMARY, sham=SHAMS,
    ))
    write_json(args.out / "metrics.json", {
        "score_profile": {"primary": PRIMARY, "shams": SHAMS, "proposals": list(proposals)},
        "bpd_source_commit": BPD_COMMIT, "bpd_source_sha256": BPD_HASHES,
        "source_commit": gsf.SOURCE_COMMIT, "source_sha256": gsf.SOURCE_SHA256,
        "checkpoint_sha256": gsf.CHECKPOINT_SHA256, "trained_state_sha256": gsf.STATE_SHA256,
        "theta_source_commit": THETA_SOURCE, "theta_weights": THETA_FILES,
        "roster_namespace": NAMESPACE, "roster": roster, "excluded_earlier_prefixes": prior_count,
        "checkpoint_count": 1, "full_native_logits_and_cache_bitwise": True,
        "prefix_cache_logits_max_error": {"feedback": fit_parity, "development": dev_parity},
        "state_dose_fraction": gsf.STATE_DOSE, "physical_tolerance": gsf.PHYSICAL_TOLERANCE,
        "conditioning": vector_meta, "fit_trajectory": trajectory, "development": readout,
        "fit_masks": {k: v.tolist() for k, v in masks.items()}, "initial_component_gradients": gains,
        "native_component_dense_parity": deliver.parity, "raw_readout_sha256": sha256_file(raw_path),
        "torch": str(torch.__version__),
        "host_budget": {"minimum_free_bytes": HOST_FREE_FLOOR, "maximum_rss_bytes": PROCESS_RSS_CAP,
                        "minimum_sampled_available_bytes": budget.min_available,
                        "peak_sampled_rss_bytes": budget.peak_rss},
        "elapsed_seconds": time.monotonic() - start,
    })


if __name__ == "__main__":
    main()
