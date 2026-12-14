"""Run native Nanbeige recurrent repair on disjoint fit and development prompts."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.func import functional_call
from torch.nn import functional as F

from research.bpd_foundations.nan_theta01.cuda_guard import GPU_CAP_MIB
from research.bpd_foundations.nan_theta01.native_parity import (
    HostBudget, LOCK, load_model, materialize_rotary_frequency, stream_module_weights, verify_snapshot,
)
from research.bpd_foundations.wemm_theta01.calibrate_nan_boundary import (
    CHORD_TOLERANCE, NAMESPACE as BOUNDARY_NAMESPACE, RADIUS_TOLERANCE, format_chat_roster,
)
from research.bpd_foundations.wemm_theta01.calibrate_nan_components import (
    NAMESPACE as COMPONENT_NAMESPACE, RANK, WINDOW, recompute_visit_backward,
)
from research.bpd_foundations.wemm_theta01.prepare_nan_native_feedback import LAYER, prompts
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_gsf_components import project
from research.bpd_foundations.wemm_theta01.run_gsf_feedback import spherical_write
from research.bpd_foundations.wemm_theta01.run_nan_native_feedback import (
    materialize_weights, native_inputs, teachers, trace_native,
)
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import update


NAMESPACE = "BPD/nan43/direct-lesion-boundary-repair/v1"
COUNTS = {"fit": 48, "development": 96}
CHORD = 0.24
SEED = 78261
STEPS = 3
BATCH = 16
CALIBRATION_SHA = "6f962428514d5390fdffdb13aa3e43f9adefa40cac92153f14b4742636bb33ae"
THETA_SHA = "b689ca5f78df315a2b9032638e58f777a94e45db7c452ca0efb62f476ffa0560"
ARMS = {
    "wemm_clean": (True, "wemm", "clean"), "direct_masked": (True, None, "clean"),
    "qwen_clean": (True, "qwen", "clean"), "wrong_clean": (True, "wrong", "clean"),
    "wemm_task": (True, "wemm", None), "wemm_rotate_a": (True, "wemm", "rotate_a"),
    "wemm_rotate_b": (True, "wemm", "rotate_b"), "direct_full": (False, None, "clean"),
    "wemm_full": (False, "wemm", "clean"),
}
BASELINES = ("clean", "lesion", "inverse", "initial")


def repair_roster():
    excluded = [row["question"] for group in prompts().values() for row in group]
    for namespace, count in ((BOUNDARY_NAMESPACE, {"calibration": 24}), (COMPONENT_NAMESPACE, {"fit": 32})):
        earlier = prompts(namespace, count, excluded)
        excluded.extend(row["question"] for group in earlier.values() for row in group)
    return prompts(NAMESPACE, COUNTS, excluded)


def load_instrument(calibration, preparation):
    lesion_file = calibration / "worker" / "readout.npz"
    theta_file = preparation / "component_theta.npz"
    if sha256_file(lesion_file) != CALIBRATION_SHA or sha256_file(theta_file) != THETA_SHA:
        raise ValueError("Frozen lesion or native Theta basis hash mismatch")
    with np.load(lesion_file, allow_pickle=False) as lesion, np.load(theta_file, allow_pickle=False) as theta:
        clean = torch.from_numpy(lesion["native_weight"].copy())
        start = int(lesion["window_gradient_norms"].argmax()) * WINDOW
        gradient = torch.from_numpy(lesion["local_gradient"].copy())
        scale = clean.double().norm()
        damaged = clean + gradient * (0.1 * scale / gradient.double().norm())
        mask = torch.from_numpy(lesion["component_gradients"].copy()).abs().argsort(descending=True, stable=True)[:RANK]
        components = torch.from_numpy(lesion["basis"].copy())[:, mask]
        positions = theta["positions"]
        expected_rows = torch.arange(start, start + WINDOW).repeat_interleave(clean.shape[1] // 256).numpy()
        if not np.array_equal(theta["weight"], clean.numpy()) or not np.array_equal(positions[:, 1], expected_rows):
            raise ValueError("The recorded Theta window differs from the native lesion window")
        bases = {name: torch.from_numpy(theta[name].copy()) for name in ("wemm", "qwen", "wrong")}
    dose = float(0.01 * scale)
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(SEED))
    initial = damaged + noise * (dose / noise.double().norm())
    return start, clean, damaged, initial, dose, mask.tolist(), components, bases


@dataclass
class BoundaryBatch:
    trace: tuple
    attention: torch.Tensor
    labels: torch.Tensor
    native: torch.Tensor
    first: torch.Tensor
    clean: torch.Tensor
    damaged: torch.Tensor
    damaged_origin: torch.Tensor
    chord: torch.Tensor


class NativeBoundary:
    def __init__(self, model, first_row, clean_weight, damaged_weight):
        self.model = model
        self.layer = model.model.layers[LAYER]
        self.norm = model.model.norm
        self.start = first_row
        self.end = first_row + clean_weight.shape[0]
        self.clean_weight = clean_weight
        self.damaged_weight = damaged_weight
        native_weight = self.layer.self_attn.v_proj.weight.detach()
        if not torch.equal(native_weight[self.start:self.end].float(), self.clean_weight):
            raise ValueError("Native V weights differ from the fit-calibration window")
        self.before = native_weight[:self.start]
        self.after = native_weight[self.end:]

    def first_site(self, trace, window):
        hidden, kwargs, _ = trace
        modified = torch.cat((self.before, window.bfloat16(), self.after))
        raw = functional_call(self.layer, {"self_attn.v_proj.weight": modified}, (hidden,), kwargs)[0]
        return self.norm(raw[:, -1])

    def read_full(self, first, site, attention):
        restored = torch.cat((first[:, :-1], site[:, None]), dim=1)
        decoded = self.model.model(inputs_embeds=restored, attention_mask=attention, use_cache=False).last_hidden_state
        return self.model.lm_head(decoded[:, -1:]).float()[:, 0]

    def repair(self, batch, proposal):
        signal = self.first_site(batch.trace, proposal).float() - batch.damaged_origin
        return spherical_write(batch.damaged.float(), signal, batch.chord).bfloat16()

    @torch.no_grad()
    def capture(self, ids, attention, labels, *, check_head):
        self.model.config.num_loops = 2
        visits, _, native = trace_native(self.model, ids, attention, check_head=check_head)
        first = self.norm(visits[0][2])
        clean = first[:, -1]
        if not torch.equal(self.first_site(visits[0], self.clean_weight), clean):
            raise ValueError("Materialized first-visit V replay differs at the clean boundary")
        self.model.config.num_loops = 1
        if not torch.equal(self.read_full(first, clean, attention), native):
            raise ValueError("Unedited recurrent continuation failed full-vocabulary parity")
        damaged_origin = self.first_site(visits[0], self.damaged_weight).float()
        requested = clean.double().norm(dim=1) * CHORD
        damaged = spherical_write(clean.float(), damaged_origin - clean.float(), requested).bfloat16()
        chord = (damaged.double() - clean.double()).norm(dim=1)
        return BoundaryBatch(visits[0], attention, labels, native, first, clean, damaged, damaged_origin, chord)


def capture_split(boundary, budget, snapshot, rows, fit):
    device = boundary.clean_weight.device
    ids, attention, choices = native_inputs(snapshot, rows, device, answers=("A", "B"), contextual_choices=True)
    labels = torch.tensor([row["target"] for row in rows], device=device)
    groups = []
    for i in range(0, len(rows), BATCH):
        group = boundary.capture(ids[i:i+BATCH], attention[i:i+BATCH], labels[i:i+BATCH], check_head=(i == 0))
        if fit:
            with recompute_visit_backward(boundary.model.model.layers):
                site = group.clean.detach().requires_grad_(True)
                differentiable = boundary.read_full(group.first, site, group.attention)[:, choices]
                if not torch.equal(differentiable, group.native[:, choices]):
                    raise ValueError("Differentiable unedited answer logits differ from the native replay")
        groups.append(group)
        budget.check()
    return groups, choices


def fit_arm(boundary, groups, choices, initial, components, theta, teacher, dose, budget):
    proposal = initial
    history = []
    trajectory = []
    n = sum(len(batch.labels) for batch in groups)
    model_layers = boundary.model.model.layers
    for step in range(STEPS):
        gradient = torch.zeros_like(proposal)
        losses = 0.0
        offset = 0
        for batch in groups:
            variable = proposal.detach().requires_grad_(True)
            state = boundary.repair(batch, variable)
            with recompute_visit_backward(model_layers):
                logits = boundary.read_full(batch.first, state, batch.attention)[:, choices]
                if teacher is None:
                    loss = F.cross_entropy(logits, batch.labels, reduction="sum") / n
                else:
                    target = teacher[offset:offset + len(batch.labels)]
                    loss = F.kl_div(logits.log_softmax(dim=1), target, reduction="sum", log_target=True) / n
                delta, = torch.autograd.grad(loss, variable)
            gradient += delta
            losses += float(loss.detach())
            offset += len(batch.labels)
            budget.check()
        selected = project(gradient.flatten(), components, theta).reshape_as(gradient)
        proposal, actual, norm = update(proposal, selected, None, dose)
        trajectory.append(proposal.detach().cpu().numpy())
        history.append({"step": step + 1, "loss_before": losses, "actual_weight_dose": actual,
                        "raw_gradient_norm": float(gradient.norm()), "delivered_gradient_norm": norm})
    return proposal, history, np.stack(trajectory)


def summarize(ab, top, labels, choices, clean, damaged):
    baseline = clean.argmax(1) == labels
    injury = damaged.argmax(1) == labels
    correct = ab.argmax(1) == labels
    recovered = int((baseline & ~injury & correct).sum())
    corrupted = int((baseline & injury & ~correct).sum())
    kl = F.kl_div(ab.double().log_softmax(1), clean.double().log_softmax(1), log_target=True, reduction="batchmean")
    return {"correct_ab": int(correct.sum()), "full_head_exact_token_correct": int((top == choices[labels]).sum()),
            "retained_clean_correct": int((baseline & correct).sum()), "recovered": recovered, "corrupted": corrupted,
            "net_repair": (recovered - corrupted) / len(labels), "kl_to_clean_ab": float(kl)}


@torch.no_grad()
def score_split(boundary, groups, choices, initial, proposals, split, raw):
    labels = torch.cat([group.labels for group in groups])
    raw[f"{split}_labels"] = labels.cpu().numpy()
    raw[f"{split}_chord"] = torch.cat([group.chord for group in groups]).cpu().numpy()
    scores = {}
    clean = lesion = None
    for name in (*BASELINES, *ARMS):
        values, tops, sites = [], [], []
        max_chord_error = max_radius_error = 0.0
        for group in groups:
            if name in ("clean", "inverse"):
                site = group.clean
            elif name == "lesion":
                site = group.damaged
            else:
                site = boundary.repair(group, initial if name == "initial" else proposals[name])
            logits = boundary.read_full(group.first, site, group.attention)
            if name in ("clean", "inverse") and not torch.equal(logits, group.native):
                raise ValueError(f"{name} failed full native inverse parity")
            if name != "clean":
                ref = group.clean if name == "lesion" else group.damaged
                radius = ref.double().norm(dim=1)
                chord = radius * CHORD if name == "lesion" else group.chord
                actual = (site.double() - ref.double()).norm(dim=1)
                max_chord_error = max(max_chord_error, float((actual / chord - 1).abs().max()))
                max_radius_error = max(max_radius_error, float((site.double().norm(dim=1) / radius - 1).abs().max()))
            values.append(logits[:, choices])
            tops.append(logits.argmax(1))
            sites.append(site.float().cpu().numpy())
        if max_chord_error > CHORD_TOLERANCE or max_radius_error > RADIUS_TOLERANCE:
            raise ValueError(f"{split}/{name} failed the matched state geometry")
        ab, top = torch.cat(values), torch.cat(tops)
        if name == "clean":
            clean, lesion = ab, ab
        if name == "lesion":
            lesion = ab
        scores[name] = {**summarize(ab, top, labels, choices, clean, lesion),
                        "max_chord_error": max_chord_error, "max_radius_error": max_radius_error}
        raw[f"{split}_{name}_ab"] = ab.cpu().numpy()
        raw[f"{split}_{name}_top"] = top.cpu().numpy()
        raw[f"{split}_{name}_site"] = np.concatenate(sites)
    # Re-evaluate the clean reference after the independent lesion has been scored.
    scores["clean"].update(summarize(clean, torch.from_numpy(raw[f"{split}_clean_top"]).to(labels.device),
                                     labels, choices, clean, lesion))
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "calibration", "preparation", "out"):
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
    cap = GPU_CAP_MIB * 2**20 / torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(cap, device)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    verify_snapshot(args.snapshot, lock, with_weights=True)
    start, clean, damaged, initial, dose, mask, components, bases = load_instrument(args.calibration, args.preparation)
    model, tensors = load_model(args.snapshot, lock, fixture=False)
    model.requires_grad_(False)
    materialize_rotary_frequency(model, device)
    materialize_weights(model, args.snapshot, tensors, budget, device, ("model.layers.", "model.norm.", "lm_head."))
    clean, damaged, initial, components = (x.to(device) for x in (clean, damaged, initial, components))
    bases = {name: value.to(device) for name, value in bases.items()}
    boundary = NativeBoundary(model, start, clean, damaged)
    print("Verified frozen checkpoint and direct lesion", flush=True)
    roster = repair_roster()
    fit = format_chat_roster(args.snapshot, roster["fit"])
    raw = {"window_clean": clean.cpu().numpy(), "window_lesion": damaged.cpu().numpy(),
           "window_initial": initial.cpu().numpy()}
    history, proposals = {}, {}
    scores = {}
    with ExitStack() as stack:
        embedding_reads = stream_module_weights(
            [("model.embed_tokens", model.model.embed_tokens)], stack, budget, device=device,
            dtype=torch.bfloat16, root=args.snapshot, tensors=tensors,
        )
        fit_groups, choices = capture_split(boundary, budget, args.snapshot, fit, True)
        fit_clean = torch.cat([group.native[:, choices] for group in fit_groups])
        task = torch.tensor([row["task"] == "parity" for row in fit], device=device)
        targets = teachers(fit_clean, task)
        print("Verified fit replay and differentiable parity", flush=True)
        for name, (masked, theta, teacher) in ARMS.items():
            proposal, steps, trajectory = fit_arm(
                boundary, fit_groups, choices, initial, components if masked else None,
                bases.get(theta), targets.get(teacher), dose, budget,
            )
            proposals[name] = proposal
            raw[f"trajectory_{name}"] = trajectory
            history[name] = {"objective": "ab_nll" if teacher is None else "ab_kl", "teacher": teacher, "steps": steps}
            print(f"Completed fit arm {name}: {steps[-1]}", flush=True)
        scores["fit"] = score_split(boundary, fit_groups, choices, initial, proposals, "fit", raw)
        del fit_groups
        development = format_chat_roster(args.snapshot, roster["development"])
        groups, dev_choices = capture_split(boundary, budget, args.snapshot, development, False)
        if not torch.equal(choices, dev_choices):
            raise ValueError("Fit and development use different A/B token IDs")
        scores["development"] = score_split(boundary, groups, choices, initial, proposals, "development", raw)
    archive = args.out / "readout.npz"
    np.savez_compressed(archive, **raw)
    development_scores = scores["development"]
    write_json(args.out / "metrics.json", {
        "scope": "native recurrent matched repair, one pretrained checkpoint",
        "native_full_head_bitwise": True, "differentiable_clean_answer_logits_bitwise": True,
        "inverse_full_head_bitwise": True, "development_scored_after_fit": True,
        "calibration_sha256": CALIBRATION_SHA, "theta_basis_sha256": THETA_SHA, "raw_sha256": sha256_file(archive),
        "roster": roster, "choice_ids": choices.cpu().tolist(), "batch_size": BATCH, "window_start": start,
        "selected_components": mask, "lesion_fraction": CHORD, "weight_step_dose": dose,
        "history": history, "scores": scores,
        "headroom": development_scores["clean"]["correct_ab"] - development_scores["lesion"]["retained_clean_correct"],
        "embedding_streamed_bytes": embedding_reads[0],
        "sampled_host_rss_bytes": budget.peak_rss, "max_torch_gpu_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "torch": str(torch.__version__), "elapsed_seconds": time.monotonic() - began,
    })


if __name__ == "__main__":
    main()
