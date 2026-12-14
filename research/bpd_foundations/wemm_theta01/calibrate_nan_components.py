"""Select native first-visit BPD components with a second-visit answer gradient."""

import argparse
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.func import functional_call
from torch.utils.checkpoint import checkpoint

from research.bpd_foundations.nan_theta01.cuda_guard import GPU_CAP_MIB
from research.bpd_foundations.nan_theta01.native_parity import (
    HostBudget, LOCK, load_model, materialize_rotary_frequency, verify_snapshot,
)
from research.bpd_foundations.wemm_theta01.calibrate_nan_boundary import (
    CHORD_TOLERANCE, RADIUS_TOLERANCE, calibration_roster, format_chat_roster, measure_logits,
)
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import LAYER, prompts
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_gsf_components import bpd_source, factor_basis
from research.bpd_foundations.wemm_theta01.run_gsf_feedback import spherical_write
from research.bpd_foundations.wemm_theta01.run_nan_native_feedback import (
    capture_native, load_preparation, materialize_weights, native_inputs,
)
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file


NAMESPACE = "BPD/nan43/answer-sensitive-boundary/v1"
WINDOW = 32
RANK = 8
FRACTIONS = (0.12, 0.24, 0.36, 0.48)
SHAM_SEEDS = {"sham_a": 24107, "sham_b": 24109}


def component_roster(snapshot):
    earlier = [row["question"] for split in prompts().values() for row in split]
    earlier.extend(row["question"] for row in calibration_roster(snapshot))
    return format_chat_roster(snapshot, prompts(NAMESPACE, {"fit": 32}, earlier)["fit"])


def analytical_components(weight, gradient):
    rows, width = weight.shape
    if rows % WINDOW:
        raise ValueError("Native V rows do not tile the registered fit windows")
    gradient = gradient.cpu().float()
    norms = gradient.double().reshape(-1, WINDOW * width).norm(dim=1)
    start = int(norms.argmax()) * WINDOW
    window = weight[start:start + WINDOW].cpu().float()
    local_gradient = gradient[start:start + WINDOW].flatten()
    source = bpd_source()
    linear = nn.Linear(width, WINDOW, bias=False)
    linear.weight = nn.Parameter(window, requires_grad=False)
    wrapper = source.TiedComponentLinear(linear, c=WINDOW, max_passes=2).eval().requires_grad_(False)
    basis, spectrum = factor_basis(wrapper, reduction_dtype=torch.float64)
    coeff = basis.T @ local_gradient
    masks = {"selected": coeff.abs().argsort(descending=True, stable=True)[:RANK]}
    for name, seed in SHAM_SEEDS.items():
        masks[name] = torch.randperm(WINDOW, generator=torch.Generator().manual_seed(seed))[:RANK]
    directions = {name: basis[:, mask] @ coeff[mask] for name, mask in masks.items()}
    directions["direct"] = local_gradient
    dose = 0.1 * window.double().norm()
    proposals = {}
    for name, direction in directions.items():
        if not torch.isfinite(direction).all() or direction.norm() <= 1e-12:
            raise ValueError(f"Missing finite fit direction for {name}")
        proposal = window + (direction * (dose / direction.double().norm())).reshape_as(window)
        torch.testing.assert_close((proposal - window).double().norm(), dose, rtol=2e-5, atol=0)
        proposals[name] = proposal
    return start, norms, basis, spectrum, coeff, masks, proposals


@contextmanager
def recompute_visit_backward(layers):
    forwards = [layer.forward for layer in layers]
    try:
        for layer, forward in zip(layers, forwards, strict=True):
            layer.forward = partial(checkpoint, forward, use_reentrant=False, preserve_rng_state=False)
        yield
    finally:
        for layer, forward in zip(layers, forwards, strict=True):
            layer.forward = forward


def fit_directions(model, trace, attention, native_logits, labels, choices):
    layer, norm = model.model.layers[LAYER], model.model.norm
    hidden, kwargs, first_raw = trace
    original_first = norm(first_raw)
    native_weight = layer.self_attn.v_proj.weight

    def resume(site, *, full):
        state = torch.cat((original_first[:, :-1], site[:, None]), dim=1)
        decoded = model.model(inputs_embeds=state, attention_mask=attention, use_cache=False).last_hidden_state
        logits = model.lm_head(decoded[:, -1:]).float()[:, 0]
        return logits if full else logits[:, choices]

    native_site = original_first[:, -1].detach()
    with torch.no_grad():
        resident = resume(native_site, full=True)
        if not torch.equal(resident, native_logits):
            direct = model.model(inputs_embeds=original_first, attention_mask=attention, use_cache=False).last_hidden_state
            baseline = model.lm_head(direct[:, -1:]).float()[:, 0]
            delta = float((resident - native_logits).abs().max())
            baseline_delta = float((baseline - native_logits).abs().max())
            raise ValueError(f"Resident recurrent BF16 parity failed, patched {delta}, unpatched {baseline_delta}")
    site = native_site.requires_grad_(True)
    with recompute_visit_backward(model.model.layers):
        answer_logits = resume(site, full=False)
        if not torch.equal(answer_logits, native_logits[:, choices]):
            raise ValueError("Differentiable visit-2 answer logits differ from native replay")
        correct = answer_logits.argmax(-1) == labels
        signs = 1 - 2 * labels
        margins = signs * (answer_logits[:, 0] - answer_logits[:, 1])
        site_gradient, = torch.autograd.grad(-margins.sum(), site)
    site = site.detach()
    weights = correct.float() / margins.detach().clamp_min(1.0)
    if not weights.any():
        raise ValueError("No clean-correct native state for fit selection")
    cotangent = (site_gradient.float() * (weights / weights.sum())[:, None]).bfloat16()

    def first_site(weight):
        output = functional_call(layer, {"self_attn.v_proj.weight": weight}, (hidden,), kwargs)[0]
        return norm(output[:, -1])

    weight_leaf = native_weight.detach().requires_grad_(True)
    origin = first_site(weight_leaf)
    if not torch.equal(origin, site):
        raise ValueError("Differentiable V replay differs from the native first-visit boundary")
    gradient, = torch.autograd.grad(origin, weight_leaf, grad_outputs=cotangent)
    return resume, first_site, native_weight, site, site_gradient, gradient


@torch.no_grad()
def score(model, trace, attention, native_logits, labels, choices):
    with torch.enable_grad():
        resume, first_site, native_weight, site, site_gradient, gradient = fit_directions(
            model, trace, attention, native_logits, labels, choices,
        )
    start, norms, basis, spectrum, coeff, masks, proposals = analytical_components(native_weight, gradient)
    correct = native_logits[:, choices].argmax(-1) == labels
    arms = {"oracle": site_gradient.float()}
    original = site.float()
    for name, proposal in proposals.items():
        weight = native_weight.clone()
        weight[start:start + WINDOW] = proposal.to(weight)
        arms[name] = first_site(weight).float() - original

    scores = {"native": measure_logits(native_logits, labels, choices, correct)}
    raw = {"native_ab": native_logits[:, choices].cpu().numpy(), "native_top": native_logits.argmax(-1).cpu().numpy(),
           "labels": labels.cpu().numpy(), "native_site": original.cpu().numpy(),
           "native_weight": native_weight[start:start + WINDOW].float().cpu().numpy(),
           "local_gradient": gradient[start:start + WINDOW].float().cpu().numpy(),
           "basis": basis.numpy(), "component_gradients": coeff.numpy(), "window_gradient_norms": norms.numpy()}
    radii = original.double().norm(dim=-1)
    selected = None
    for name, direction in arms.items():
        scores[name] = {}
        for fraction in FRACTIONS:
            requested = radii * fraction
            altered = spherical_write(original, direction, requested).bfloat16()
            logits = resume(altered, full=True)
            chord_error = float(((altered.double() - original.double()).norm(dim=-1) / requested - 1).abs().max())
            radius_error = float((altered.double().norm(dim=-1) / radii - 1).abs().max())
            if chord_error > CHORD_TOLERANCE or radius_error > RADIUS_TOLERANCE:
                raise ValueError(f"{name} crossed the registered matched-state tolerances")
            row = measure_logits(logits, labels, choices, correct)
            scores[name][str(fraction)] = {**row, "chord_error": chord_error, "radius_error": radius_error}
            raw[f"{name}_{fraction}_ab"] = logits[:, choices].cpu().numpy()
            raw[f"{name}_{fraction}_top"] = logits.argmax(-1).cpu().numpy()
            raw[f"{name}_{fraction}_site"] = altered.float().cpu().numpy()
            if name == "selected" and selected is None and row["clean_correct_broken"] >= 3:
                selected = fraction
        print(f"Scored {name}: {scores[name]}", flush=True)
    fit = {"window_start": start, "window_rows": WINDOW, "window_gradient_norms": norms.tolist(),
           "component_scales": spectrum.tolist(), "component_gradients": coeff.tolist(),
           "masks": {name: mask.tolist() for name, mask in masks.items()}, "selected_chord_fraction": selected}
    return fit, scores, raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "preparation", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get("NAN_NATIVE_GUARDED_GPU") != "1":
        parser.error("Run with the native GPU supervisor")
    args.out.mkdir()
    began = time.monotonic()
    budget = HostBudget()
    budget.check()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(GPU_CAP_MIB * 2**20 / torch.cuda.get_device_properties(device).total_memory,
                                               device)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_snapshot(args.snapshot, lock, with_weights=True)
    _, _, preparation = load_preparation(args.preparation)
    rows = component_roster(args.snapshot)
    ids, attention, choices = native_inputs(
        args.snapshot, rows, device, answers=("A", "B"), contextual_choices=True,
    )
    labels = torch.tensor([row["target"] for row in rows], device=device)
    model, tensors = load_model(args.snapshot, lock, fixture=False)
    model.requires_grad_(False)
    materialize_rotary_frequency(model, device)
    visits, _, native, streamed = capture_native(model, args.snapshot, tensors, budget, ids, attention, device)
    materialize_weights(model, args.snapshot, tensors, budget, device, ("model.layers.", "model.norm.", "lm_head."))
    model.config.num_loops = 1
    fitted, scores, raw = score(model, visits[0], attention, native, labels, choices)
    path = args.out / "readout.npz"
    np.savez_compressed(path, **raw)
    write_json(args.out / "metrics.json", {
        "scope": "fit-only answer-sensitive BPD window and recurrent-boundary calibration",
        "preparation_manifest_basis_sha256": preparation["bases_sha256"], "roster": rows,
        "choice_ids": choices.cpu().tolist(), "native_full_head_replay_bitwise": True,
        "differentiable_boundary_parity_bitwise": True, "fit": fitted, "scores": scores,
        "raw_sha256": sha256_file(path), "streamed_capture_bytes": streamed,
        "max_torch_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "sampled_host_rss_bytes": budget.peak_rss, "torch": str(torch.__version__),
        "elapsed_seconds": time.monotonic() - began,
    })


if __name__ == "__main__":
    main()
