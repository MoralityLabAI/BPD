"""Apply matched-radius, matched-displacement Theta feedback to a native looped transformer."""

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
import random
import time
import types

import numpy as np
import torch
from torch.func import functional_call

from research.bpd_foundations.nan_theta01.native_parity import HostBudget
from research.bpd_foundations.nan_theta01.theta_anchor import THETA_FILES
from research.bpd_foundations.theta01.probe import configure
from research.bpd_foundations.wemm_theta01.prepare_gsf_feedback import KEYS, SHAPE, WEIGHT
from research.bpd_foundations.wemm_theta01.prepare_recurrent_feedback import write_json
from research.bpd_foundations.wemm_theta01.run_nan_theta_wemm import sha256_file
from research.bpd_foundations.wemm_theta01.run_recurrent_feedback import (
    THETA_ARMS, THETA_SOURCE, conditioning, load_theta, seeded_basis, theta_basis, update,
)


SOURCE_COMMIT = "6a50a934857bab41257acaf5741c09b97fc5f4d2"
SOURCE_SHA256 = "fd65dcf86a519b69d8dce0641e9bbbfe01c8789fc5ecccd1962d9a16923f393d"
CHECKPOINT_SHA256 = "4bef677157b132368244b7c6e6bf349faae9641939abf401a86da4875d54c8a6"
STATE_SHA256 = "079ca861b6cafed70528b1153732fd18044261815db150fc126ce26230bf5368"
ROSTER_NAMESPACE = "BPD/wemm-theta/gsf-matched-state/v1"
FIT_COUNT = 48
DEV_COUNT = 72
VISITS = (0, 2)  # Public visit numbers are one-based.
STATE_DOSE = 0.03
WEIGHT_DOSE = 0.01
ROUNDS = 3
PHYSICAL_TOLERANCE = 0.00002
ARM_NAMES = (*THETA_ARMS, "random_a", "random_b", "physical")


@dataclass
class Trace:
    before: tuple
    after: tuple
    kv: tuple
    logits: torch.Tensor
    dose: torch.Tensor


def target_model(source, checkpoint):
    if sha256_file(source) != SOURCE_SHA256 or sha256_file(checkpoint) != CHECKPOINT_SHA256:
        raise ValueError("GSF-10 source or checkpoint differs from LF-DFLASH-01 pins")
    module = types.ModuleType("pinned_gsf10")
    exec(compile(source.read_bytes(), "pinned_gsf10/gym.py", "exec"), module.__dict__)
    model = module.Target().eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    if module.weight_hash(model) != STATE_SHA256 or (module.LOOPS, module.VOCAB, module.PREFIX) != (4, 11, 8):
        raise ValueError("Frozen state or registered architecture differs")
    return module, model


def rosters(gym, namespace=ROSTER_NAMESPACE, extra_prefixes=()):
    prior = {tuple(gym.world(split, i)["prefix"]) for split in gym.SPLITS for i in range(1024)}
    prior.update(extra_prefixes)
    seen = set(prior)
    output = {}
    for split, count in (("feedback", FIT_COUNT), ("development", DEV_COUNT)):
        rows = []
        for i in range(count):
            source = hashlib.sha256(f"{namespace}/{split}/{i}".encode()).hexdigest()
            rng = random.Random(int(source, 16))
            prefix = tuple(rng.randrange(gym.VOCAB) for _ in range(gym.PREFIX))
            if prefix in seen:
                raise ValueError("Registered prefix collides with an earlier or current case")
            seen.add(prefix)
            period = (i % 3) + 1
            target = gym.truth({"prefix": prefix, "period": period})[gym.PREFIX]
            rows.append({"id": source, "prefix": prefix, "period": period, "target": target})
        output[split] = rows
    return output, len(prior)


def inputs(rows):
    return (torch.tensor([row["prefix"] for row in rows], dtype=torch.long),
            torch.tensor([row["target"] for row in rows], dtype=torch.long))


@torch.no_grad()
def native_trace(target, tokens):
    source, keys_values = target(tokens)
    _, prefix_cache = target(tokens[:, :-1])
    tail, _ = target(tokens[:, -1:], prefix_cache)
    torch.testing.assert_close(source[:, :, -1], tail[:, :, -1], atol=2e-5, rtol=0)
    if not torch.equal(source[:, :, -1].argmax(-1), tail[:, :, -1].argmax(-1)):
        raise ValueError("Native prefix cache changes a full-head decision")

    state = target.embed(tokens, 0)
    before, after, cache = [], [], []
    for _ in keys_values:
        before.append(state)
        state, reached = target.block(state)
        after.append(state)
        cache.append(reached)
    logits = torch.stack([target.head(state) for state in after], dim=1)
    if not torch.equal(source, logits) or any(
        not torch.equal(x, y) for seq_a, seq_b in zip(cache, keys_values, strict=True)
        for x, y in zip(seq_a, seq_b, strict=True)
    ):
        raise ValueError("Captured native trace changed logits or cache")
    radius = torch.stack([after[visit][:, -1].double().norm(dim=-1) for visit in VISITS]).amin(0)
    return Trace(tuple(before), tuple(after), tuple(cache), logits, radius * STATE_DOSE), float(
        (source[:, :, -1] - tail[:, :, -1]).abs().max()
    )


def spherical_write(state, change, chord):
    state64, change64 = state.double(), change.double()
    radius = state64.norm(dim=-1, keepdim=True)
    unit = state64 / radius
    tangent = change64 - unit * (change64 * unit).sum(-1, keepdim=True)
    tangent_norm = tangent.norm(dim=-1, keepdim=True)
    ratio = chord[:, None] / radius
    if (not torch.isfinite(tangent_norm).all() or (tangent_norm <= 1e-12).any()
            or not ((ratio > 0) & (ratio < 2)).all()):
        raise ValueError("Cannot deliver the prescribed in-plane state displacement")
    cosine = 1 - ratio.square() / 2
    sine = ratio * (1 - ratio.square() / 4).sqrt()
    return (cosine * state64 + sine * radius * tangent / tangent_norm).to(state.dtype)


def pulse(target, trace, proposal, visit, *, check=False):
    proposed, kv = functional_call(target.block, {"o.weight": proposal}, (trace.before[visit],))
    return deliver_state(target, trace, proposed, kv, visit, check=check)


def deliver_state(target, trace, proposed, kv, visit, *, check):
    if check and any(not torch.equal(a, b) for a, b in zip(kv, trace.kv[visit], strict=True)):
        raise ValueError("A counterfactual output projection changed the current K/V cache")
    unedited = trace.after[visit]
    site = spherical_write(unedited[:, -1], proposed[:, -1] - unedited[:, -1], trace.dose)
    return continue_from_site(target, trace, site, visit, check=check), site


def continue_from_site(target, trace, site, visit, *, check):
    unedited = trace.after[visit]
    state = torch.cat((unedited[:, :-1], site[:, None]), dim=1)
    logits = [target.head(state)]
    for _ in range(visit + 1, len(trace.before)):
        state, _ = target.block(state)
        logits.append(target.head(state))
    combined = torch.cat((trace.logits[:, :visit], torch.stack(logits, dim=1)), dim=1)
    if check and (
        not torch.equal(combined[:, :visit], trace.logits[:, :visit])
        or not torch.equal(combined[:, :, :-1], trace.logits[:, :, :-1])
    ):
        raise ValueError("A single-position pulse changed an untouched logit")
    return combined


def gradient(target, trace, weight, labels, visit=VISITS[-1]):
    variable = weight.detach().requires_grad_(True)
    logits, _ = pulse(target, trace, variable, visit)
    loss = torch.nn.functional.cross_entropy(logits[:, -1, -1], labels)
    derivative, = torch.autograd.grad(loss, variable)
    return derivative, float(loss.detach())


def fit_proposals(target, fit, labels, pipeline, vectors, budget):
    original = dict(target.named_parameters())[WEIGHT].detach().clone()
    if tuple(original.shape) != SHAPE:
        raise ValueError("GSF output projection shape differs from registration")
    dose = float(original.double().norm()) * WEIGHT_DOSE
    starting_step = torch.randn(SHAPE, generator=torch.Generator().manual_seed(78120))
    initial = original + starting_step * (dose / starting_step.norm())
    proposals = {"initial": initial}
    trajectories = {}
    stale, _ = gradient(target, fit, initial, labels)
    for arm in ARM_NAMES:
        weight = initial
        steps = []
        for step in range(ROUNDS):
            budget.check()
            seed = 87103 + step
            chosen, loss = gradient(target, fit, weight, labels)
            if arm == "wemm_stale":
                chosen = stale
            basis, singular = None, None
            if arm in THETA_ARMS:
                basis, singular = theta_basis(pipeline, weight, vectors["qwen"], vectors[THETA_ARMS[arm]],
                                              seed, key=WEIGHT)
            elif arm in ("random_a", "random_b"):
                basis = seeded_basis(weight.numel(), seed + (1000 if arm == "random_a" else 2000))
            new, _, projected_norm = update(weight, chosen, basis, dose)
            delta = (new.double() - weight.double()).norm().item()
            if abs(delta / dose - 1) > PHYSICAL_TOLERANCE:
                raise ValueError("Proposal weight dose differs from prescription")
            steps.append({"step": step + 1, "loss_before": loss, "dose": dose, "weight_displacement": delta,
                          "projected_gradient_norm": projected_norm, "decoder_singular_values": singular})
            weight = new
        _, final_loss = gradient(target, fit, weight, labels)
        trajectories[arm] = {"steps": steps, "final_fit_nll": final_loss,
                             "net_weight_displacement": float((weight.double() - original.double()).norm())}
        proposals[arm] = weight
        print(f"{arm} finished feedback, fit NLL {final_loss:.8f}", flush=True)
    if not torch.equal(dict(target.named_parameters())[WEIGHT], original):
        raise ValueError("Proposal generation mutated the frozen transformer")
    return proposals, trajectories


def scores(logits, baseline, labels):
    at_anchor = logits[:, :, -1].double()
    correct_index = labels[:, None, None].expand(-1, at_anchor.shape[1], 1)
    probability = at_anchor.softmax(-1).gather(-1, correct_index).squeeze(-1)
    nll = -at_anchor.log_softmax(-1).gather(-1, correct_index).squeeze(-1)
    correct = at_anchor.argmax(-1) == labels[:, None]
    base_correct = baseline[:, :, -1].argmax(-1) == labels[:, None]
    return {"probability": probability, "nll": nll, "correct": correct,
            "recovered": correct & ~base_correct, "corrupted": ~correct & base_correct,
            "delayed_recovery": ~base_correct[:, 0] & correct[:, -1],
            "later_corruption": base_correct[:, 0] & ~correct[:, -1]}


def summary(cases, periods):
    data = {}
    for period in (None, 1, 2, 3):
        indices = torch.ones_like(periods, dtype=torch.bool) if period is None else periods == period
        key = "all" if period is None else f"period_{period}"
        data[key] = {"cases": int(indices.sum()), **{
            name: (values[indices].sum(0) if values.dtype == torch.bool else values[indices].mean(0)).tolist()
            for name, values in cases.items()
        }}
    return data


@torch.no_grad()
def development(target, trace, labels, periods, proposals, deliver=None):
    if deliver is None:
        def deliver(_name, proposal, visit):
            return pulse(target, trace, proposal, visit, check=True)
    references = {visit: trace.after[visit][:, -1] for visit in VISITS}
    raw = {"frozen_logits": trace.logits.numpy(), "labels": labels.numpy(), "periods": periods.numpy(),
           "dose": trace.dose.numpy()}
    raw.update({f"clean_site_{visit+1}": reference.numpy() for visit, reference in references.items()})
    baseline = scores(trace.logits, trace.logits, labels)
    output = {"frozen": {"metrics": summary(baseline, periods)}}
    final_scores = {}
    for name, proposal in proposals.items():
        output[name] = {}
        for visit, reference in references.items():
            logits, site = deliver(name, proposal, visit)
            distance = (site.double() - reference.double()).norm(dim=-1)
            radius = reference.double().norm(dim=-1)
            dose_error = float((distance / trace.dose - 1).abs().max())
            radius_error = float((site.double().norm(dim=-1) / radius - 1).abs().max())
            if max(dose_error, radius_error) > PHYSICAL_TOLERANCE:
                raise ValueError("Readout write failed the physical exposure gate")
            cases = scores(logits, trace.logits, labels)
            suffix = f"visit_{visit+1}"
            output[name][suffix] = {"metrics": summary(cases, periods), "max_relative_dose_error": dose_error,
                                    "max_relative_radius_error": radius_error}
            raw[f"{name}_{suffix}_logits"] = logits.numpy()
            raw[f"{name}_{suffix}_site"] = site.numpy()
            if visit == VISITS[-1]:
                final_scores[name] = cases["probability"][:, -1]
    return output, raw, final_scores


def preflight(rows, final, *, experiment="GSF-10-state-matched-Theta-feedback",
              primary=("wemm", "qwen"), sham=("random_a", "random_b")):
    effects = (final[primary[0]] - final[primary[1]]).tolist()
    shams = (final[sham[0]] - final[sham[1]]).tolist()
    return {"schema_version": 1, "experiment_id": experiment,
            "independent_unit": "independently generated prefix, conditional on one trained checkpoint",
            "alpha": "0.05", "scientific_min_effect": "0.02", "target_effect": "0.04",
            "measurement_resolution": "0.00002", "sham_quantile": "0.95", "sham_confidence": "0.95",
            "planned_comparisons": 1, "confirm_units_planned": 72,
            "pilot_from_development_only": True, "heldout_sealed": False, "units_independent": True,
            "pilot": [{"unit_id": row["id"], "paired_effect": f"{effect:.12f}", "sham_effects": [f"{sham:.12f}"]}
                      for row, effect, sham in zip(rows, effects, shams, strict=True)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "checkpoint", "theta-source", "theta-checkpoint", "wemm", "wemm-fit", "qwen", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    configure()
    torch.set_num_interop_threads(1)
    budget = HostBudget()
    budget.check()
    start = time.monotonic()
    args.out.mkdir()
    gym, target = target_model(args.source, args.checkpoint)
    roster, prior_count = rosters(gym)
    fit_inputs, fit_labels = inputs(roster["feedback"])
    dev_inputs, dev_labels = inputs(roster["development"])
    periods = torch.tensor([row["period"] for row in roster["development"]])
    fit_trace, fit_parity = native_trace(target, fit_inputs)
    dev_trace, dev_parity = native_trace(target, dev_inputs)
    vectors, vector_meta = conditioning(args.qwen, args.wemm, args.wemm_fit, keys=KEYS)
    pipeline = load_theta(args.theta_checkpoint.resolve(), args.theta_source.resolve())
    proposals, fit_receipt = fit_proposals(target, fit_trace, fit_labels, pipeline, vectors, budget)
    out, raw, final = development(target, dev_trace, dev_labels, periods, proposals)
    raw_path = args.out / "full_readout.npz"
    np.savez_compressed(raw_path, **raw)
    write_json(args.out / "preflight_input.json", preflight(roster["development"], final))
    write_json(args.out / "metrics.json", {
        "source_commit": SOURCE_COMMIT, "source_sha256": SOURCE_SHA256, "checkpoint_sha256": CHECKPOINT_SHA256,
        "trained_state_sha256": STATE_SHA256, "theta_source_commit": THETA_SOURCE, "theta_weights": THETA_FILES,
        "roster_namespace": ROSTER_NAMESPACE, "roster": roster, "excluded_historical_prefixes": prior_count,
        "checkpoint_count": 1, "full_native_logits_and_cache_bitwise": True,
        "prefix_cache_logits_max_error": {"feedback": fit_parity, "development": dev_parity},
        "state_dose_fraction": STATE_DOSE, "physical_tolerance": PHYSICAL_TOLERANCE,
        "conditioning": vector_meta, "fit_trajectory": fit_receipt, "development": out,
        "raw_readout_sha256": sha256_file(raw_path), "torch": str(torch.__version__),
        "peak_sampled_host_rss_bytes": budget.peak_rss, "elapsed_seconds": time.monotonic() - start,
    })


if __name__ == "__main__":
    main()
