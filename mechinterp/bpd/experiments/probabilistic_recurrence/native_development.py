"""Bounded development comparisons on the frozen Sudoku TRM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import torch
from torch.func import grad, vmap

from mechinterp.loopscope02.scripts.trm_sudoku import PureSudokuTRM, encode_questions
from .native_attention import NativeAttentionJVP
from .native_ops import hadamard_factor, transition_jvp, transition_vjp

CHECKPOINT = "932b5e0df4e90021c21a064d4e716154086c46fda7afa676ea294484a30e38c3"
DEPTH = 3
SITES = (1, 2)
DOSE = 2.0


def load_checkpoint(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != CHECKPOINT or torch.__version__ != "2.15.0+cpu":
        raise ValueError("unregistered checkpoint or runtime")
    torch.set_num_threads(4)
    model = PureSudokuTRM.from_state_dict(
        torch.load(path, map_location="cpu", weights_only=False), dtype=torch.float32)
    return model.requires_grad_(False).eval()


def join(state):
    return torch.cat([value.flatten() for value in state])


def split(vector, state):
    return tuple(value.reshape_as(template) for value, template in
                 zip(vector.split([v.numel() for v in state]), state, strict=True))


def push(step, state, factor, reference):
    """Batch only tangent columns, with a bounded working buffer."""
    columns = []
    for chunk in factor.T.split(4):
        tangents = split_batch(chunk, state)
        with NativeAttentionJVP():
            primal, derivatives = vmap(
                lambda *tangent: transition_jvp(step, state, tangent),
                out_dims=(None, 0),
            )(*tangents)
        if not all(torch.equal(a, b) for a, b in zip(primal, reference, strict=True)):
            raise RuntimeError("native batched JVP primal diverged")
        columns.append(torch.cat([d.flatten(1) for d in derivatives], dim=1))
    return torch.cat(columns).T


def split_batch(matrix, state):
    return tuple(value.reshape(matrix.shape[0], *template.shape) for value, template in
                 zip(matrix.split([v.numel() for v in state], dim=1), state, strict=True))


def measure(model, row, rank):
    start = time.perf_counter()
    question = row["question"]
    gold = torch.tensor([int(d) - 1 for d in row["answer"]])
    mask = torch.tensor([d == "." for d in question])
    x_emb = model.encode_inputs(encode_questions([question], "cpu"))
    seed = int(row["id"][:15], 16) ^ rank
    rng = torch.Generator().manual_seed(seed)
    operations = {"primal": 0, "jvp_directions": 0, "vjp": 0, "readout_grad": 0}

    def step(h, l):
        return model.act_step(h, l, x_emb, grad_last_only=False)

    def advance(state):
        operations["primal"] += 1
        return step(*state)

    def logits(state):
        return model.digit_logits(state[0])[0]

    def score(logit):
        # Model-only confidence margin, with no gold digits in selector or direction.
        top = logit[mask].topk(2).values
        return (top[:, 0] - top[:, 1]).mean()

    def local_grad(state):
        operations["readout_grad"] += 1
        return grad(lambda h, l: score(logits((h, l))), argnums=(0, 1))(*state)

    states = [model.init_states(1)]
    for _ in range(DEPTH):
        states.append(advance(states[-1]))
    clean = logits(states[-1])
    terminal_grad = local_grad(states[-1])
    pullbacks = {DEPTH: terminal_grad}
    for site in reversed(SITES):
        primal, pullbacks[site] = transition_vjp(step, states[site], pullbacks[site+1])
        operations["vjp"] += 1
        if not all(torch.equal(a, b) for a, b in zip(primal, states[site+1], strict=True)):
            raise RuntimeError("native VJP primal diverged")
    dimension = sum(state.numel() for state in states[1])
    factors = {site: hadamard_factor(dimension, rank, seed + site, dtype=torch.float32)
               / dimension**0.5 for site in SITES}
    propagated = push(step, states[1], factors[1], states[2])
    operations["jvp_directions"] += rank
    stacked = torch.cat((propagated, factors[2]), dim=1)
    # Truncate the exact rank-2r concatenation using only its small Gram matrix.
    energies, vectors = torch.linalg.eigh(stacked.T @ stacked)
    covariance = {1: factors[1], 2: stacked @ vectors[:, -rank:]}
    discarded = float(energies[:-rank].clamp_min(0).sum())
    # First update of the diagonal recursion, E[(J U)^2] estimates diag(J D J^T).
    diagonals = {1: factors[1].square().sum(dim=1), 2: stacked.square().sum(dim=1)}
    priorities = {key: {} for key in ("credit", "entropy", "displacement", "diagonal", "covariance")}
    diagnostic = {}
    for site in SITES:
        current = join(local_grad(states[site]))
        delayed = join(pullbacks[site])
        factor = factors[site]
        priorities["credit"][site] = float((factor.T @ delayed).square().sum())
        log_probability = logits(states[site])[mask].log_softmax(dim=-1)
        priorities["entropy"][site] = float(-(log_probability.exp()*log_probability).sum(-1).mean())
        priorities["displacement"][site] = float((join(states[site])-join(states[site-1])).norm())
        priorities["diagonal"][site] = float(current.square() @ diagonals[site])
        priorities["covariance"][site] = float((covariance[site].T @ current).square().sum())
        diagnostic[site] = {
            "current_local_sensitivity": float((factor.T @ current).square().sum()),
            "delayed_local_sensitivity": priorities["credit"][site],
            "forward_covariance_trace": float(covariance[site].square().sum()),
            "forward_covariance_current_score_variance": priorities["covariance"][site],
            "forward_covariance_terminal_score_variance": float((covariance[site].T @ delayed).square().sum()),
        }
    selected = {name: max(SITES, key=values.__getitem__) for name, values in priorities.items()}
    selected["shuffled_credit"] = next(site for site in SITES if site != selected["credit"])
    selected["random_site"] = SITES[int(torch.randint(2, (), generator=rng))]
    selection_seconds = time.perf_counter() - start
    evidence = {}

    def intervention(site, direction, coefficients=None):
        branch_start = time.perf_counter()
        if direction == "zero":
            delta = torch.zeros(dimension)
        else:
            factor = factors[site]
            if coefficients is None:
                coefficients = factor.T @ join(pullbacks[site])
            delta = factor @ coefficients
            raw_norm = float(delta.double().norm())
            if not torch.isfinite(delta).all() or raw_norm == 0:
                raise RuntimeError("non-finite or degenerate edit")
            delta = delta * (DOSE / raw_norm)
        def edit(state):
            return tuple(v+d for v, d in zip(state, split(delta, state), strict=True))
        original = states[site]
        edited = edit(original)
        actual = join(edited)-join(original)
        replay_state = model.init_states(1)
        for index in range(DEPTH):
            if index == site:
                replay_state = edit(replay_state)
            replay_state = advance(replay_state)
        for _ in range(site, DEPTH):
            edited = advance(edited)
        result = logits(edited)
        if not all(torch.equal(a, b) for a, b in zip(edited, replay_state, strict=True)):
            raise RuntimeError("native intervention replay diverged")
        dose = float(actual.double().norm())
        if abs(dose - (0 if direction == "zero" else DOSE)) > 1e-4:
            raise RuntimeError("delivered dose mismatch")
        prediction = result.argmax(dim=-1)
        return {
            "site": site, "direction": direction, "delivered_state_norm": dose,
            "continuation_seconds": time.perf_counter()-branch_start,
            "delivered_z_h_norm": float(actual[:original[0].numel()].double().norm()),
            "delivered_z_l_norm": float(actual[original[0].numel():].double().norm()),
            "edit_sha256": hashlib.sha256(actual.numpy().tobytes()).hexdigest(),
            "pre_edit_state_norm": float(join(original).double().norm()),
            "exact": bool(torch.equal(prediction, gold)), "correct_cells": int((prediction == gold).sum()),
            "recovered_cells": int(((clean.argmax(-1) != gold) & (prediction == gold)).sum()),
            "corrupted_cells": int(((clean.argmax(-1) == gold) & (prediction != gold)).sum()),
            "exact_replay": True, "replay_max_logit_error": 0.0,
            "prediction": "".join(str(i+1) for i in prediction.tolist()),
            "predicted_change": float(actual @ join(pullbacks[site])),
            "observed_change": float(score(result)-score(clean)),
        }

    for site in SITES:
        evidence[str(site)] = intervention(site, "backward")
    arms = {name: evidence[str(site)] for name, site in selected.items()}
    site = selected["credit"]
    c = factors[site].T @ join(pullbacks[site])
    arms["sign_reversed"] = intervention(site, "sign_reversed", -c)
    arms["shuffled_direction"] = intervention(site, "shuffled_direction", c.roll(1))
    arms["random_direction"] = intervention(site, "random_direction", torch.randn(rank, generator=rng))
    arms["zero_edit"] = intervention(site, "zero", None)
    if arms["zero_edit"]["observed_change"] != 0 or arms["zero_edit"]["prediction"] != "".join(str(i+1) for i in clean.argmax(-1).tolist()):
        raise RuntimeError("zero edit changed the baseline")
    arms["fixed_depth"] = arms["zero_edit"].copy()
    terminal_logp = clean[mask].log_softmax(dim=-1)
    return {
        "root_id": row["id"], "rank": rank, "factor_seed": seed,
        "arms": arms, "selector_scores": priorities, "site_interventions": evidence,
        "sensitivity": diagnostic, "discarded_covariance_trace": discarded,
        "selection_seconds": selection_seconds, "seconds": time.perf_counter()-start,
        "operations": operations, "baseline_predictions": [
            "".join(str(i+1) for i in logits(state).argmax(-1).tolist()) for state in states[1:]],
        "baseline_blank_entropy": float(-(terminal_logp.exp()*terminal_logp).sum(-1).mean()),
    }


def extra_depth(model, row, budget):
    start = time.perf_counter()
    x_emb = model.encode_inputs(encode_questions([row["question"]], "cpu"))
    left, right = model.init_states(1), model.init_states(1)
    depth = 0
    worst_pair = 0.0
    # Two unedited trajectories certify identical native logits. Charge both.
    while depth < 32 and (depth < DEPTH or time.perf_counter() - start + worst_pair <= budget):
        before = time.perf_counter()
        left = model.act_step(*left, x_emb)
        right = model.act_step(*right, x_emb)
        worst_pair = max(worst_pair, time.perf_counter() - before)
        depth += 1
    logit = model.digit_logits(left[0])
    if not torch.equal(logit, model.digit_logits(right[0])):
        raise RuntimeError("extra-depth native replay diverged")
    pred = "".join(str(i+1) for i in logit[0].argmax(-1).tolist())
    return {"exact": pred == row["answer"], "prediction": pred, "depth": depth,
            "exact_replay": True, "primal": 2*depth, "budget_seconds": budget,
            "seconds": time.perf_counter()-start,
            "correct_cells": sum(a == b for a, b in zip(pred, row["answer"], strict=True))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--rank", required=True, type=int, choices=(4,8,16))
    parser.add_argument("--extra-budget", type=float)
    args = parser.parse_args()
    model = load_checkpoint(args.checkpoint)
    print("READY " + CHECKPOINT, flush=True)
    row = json.loads(args.root.read_text())
    with torch.no_grad():
        result = (measure(model, row, args.rank) if args.extra_budget is None
                  else extra_depth(model, row, args.extra_budget))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
