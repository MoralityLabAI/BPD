"""Collect permitted discovery transitions and audit physical native edits."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch

from .surrogates import NativeCorpus
from .teacher import capture_boundary, full_probabilities
from .v1_adapter import NativeEdge


ACTION_DOSES = {"clean": (0.0, 0.0), "component_plus": (0.5, 0.0),
                "component_minus": (-0.5, 0.0), "random_plus": (0.0, 0.5),
                "random_minus": (0.0, -0.5)}
EDIT_ACTIONS = tuple(name for name in ACTION_DOSES if name != "clean")


def seed_for(*parts):
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:4], "big")


def flat_state(x_emb, z_h, z_l):
    return torch.cat([value.detach().reshape(-1) for value in (x_emb, z_h, z_l)]).cpu().numpy().astype(np.float64)


@dataclass
class StateProjection:
    matrix: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    seed: int

    @classmethod
    def fit(cls, raw_states, seed, dimensions=16, scale_floor=0.05):
        data = np.stack(raw_states)
        matrix = np.random.default_rng(seed).normal(size=(data.shape[1], dimensions)) / math.sqrt(data.shape[1])
        projected = data @ matrix
        return cls(matrix, projected.mean(0), np.maximum(projected.std(0), scale_floor), seed)

    def transform(self, value):
        value = np.asarray(value, dtype=np.float64)
        projected = (value @ self.matrix - self.mean) / self.scale
        return np.concatenate([projected, np.ones((*projected.shape[:-1], 1))], axis=-1)

    def export_state(self):
        return {"seed": self.seed, "matrix": self.matrix.tolist(), "mean": self.mean.tolist(),
                "scale": self.scale.tolist(), "normalizer_parameters": 2 * len(self.mean),
                "input": "complete x_emb, z_H, z_L at outer-loop boundary; phase fixed at zero",
                "matrix_is_fixed_random": True}


@torch.no_grad()
def action_directions(model, seed, dose=0.5, h_energy_fraction=0.2):
    """Use left output singular vectors; protect every present H-head logit."""
    weight = model.layers[0].o_proj.weight.detach().double()
    u, _, _ = torch.linalg.svd(weight, full_matrices=False)
    head = model.lm_head.weight.detach().double()
    _, singular, vh = torch.linalg.svd(head, full_matrices=False)
    rank = int((singular > singular[0] * 1e-10).sum())
    null = torch.eye(model.hidden_size, dtype=torch.float64) - vh[:rank].T @ vh[:rank]
    positions = torch.arange(model.total_len, dtype=torch.float64)
    profile = torch.sin((positions + 1) * math.sqrt(2.0))
    profile[:model.puzzle_emb_len] = 0
    h = profile[:, None] * (null @ u[:, 1])[None, :]
    l = profile[:, None] * u[:, 0][None, :]
    h = h / h.norm() * math.sqrt(h_energy_fraction)
    l = l / l.norm() * math.sqrt(1 - h_energy_fraction)
    generator = torch.Generator().manual_seed(seed)
    random_h = torch.randn(h.shape, generator=generator, dtype=torch.float64) @ null
    random_l = torch.randn(l.shape, generator=generator, dtype=torch.float64)
    random_h[:model.puzzle_emb_len] = 0
    random_l[:model.puzzle_emb_len] = 0
    # Match H and L energy separately, preserving the complete protected span.
    random_h -= (random_h * h).sum() / h.square().sum() * h
    random_l -= (random_l * l).sum() / l.square().sum() * l
    random_h = random_h / random_h.norm() * math.sqrt(h_energy_fraction)
    random_l = random_l / random_l.norm() * math.sqrt(1 - h_energy_fraction)
    component = (h.float() * dose, l.float() * dose)
    random_direction = (random_h.float() * dose, random_l.float() * dose)
    result = {"clean": (torch.zeros_like(component[0]), torch.zeros_like(component[1]))}
    for prefix, pair in (("component", component), ("random", random_direction)):
        result[prefix + "_plus"] = pair
        result[prefix + "_minus"] = tuple(-value for value in pair)
    return result, {"full_head_rank": rank, "full_head_width": len(head),
                    "direction_source": "left singular vectors of trained native attention output weight",
                    "random_seed": seed, "dose": dose, "h_energy_fraction": h_energy_fraction,
                    "match": "global H+L displacement, H/L energy, protected full-head span, boundary",
                    "signed_output_jacobian_response_matched": False,
                    "direction_cosine": float(sum((a * b).sum() for a, b in zip(component, random_direction)) / dose**2)}


@torch.no_grad()
def audit_dose(model, states, deltas, case_ids, tolerance=1e-6):
    _, h, l = states
    before = model.lm_head(h).softmax(-1)
    rows = []
    for action in EDIT_ACTIONS:
        dh, dl = deltas[action]
        edited_h, edited_l = h + dh, l + dl
        after = model.lm_head(edited_h).softmax(-1)
        parity = (after - before).abs().flatten(1).amax(1)
        delivered_h, delivered_l = edited_h - h, edited_l - l
        dose = (delivered_h.square().flatten(1).sum(1) + delivered_l.square().flatten(1).sum(1)).sqrt()
        for i, case_id in enumerate(case_ids):
            row = {"case_id": case_id, "action": action, "full_head_max_abs_error": float(parity[i]),
                   "delivered_l2": float(dose[i]), "h_displacement_l2": float(delivered_h[i].norm()),
                   "l_displacement_l2": float(delivered_l[i].norm()),
                   "h_radius_before": float(h[i].norm()), "l_radius_before": float(l[i].norm()),
                   "h_radius_after": float(edited_h[i].norm()), "l_radius_after": float(edited_l[i].norm())}
            row["passed"] = row["full_head_max_abs_error"] <= tolerance and abs(row["delivered_l2"] - 0.5) <= 5e-6
            rows.append(row)
    return {"head_coordinates": list(range(11)), "includes_all_positions_and_prefix": True,
            "state_shape": list(h.shape[1:]), "all_passed": all(row["passed"] for row in rows), "rows": rows}


@torch.no_grad()
def collect_discovery(model, batch, deltas, root_id, config, projection_seed):
    if batch.split != "discovery":
        raise ValueError("only discovery batches may supply surrogate fitting targets")
    states = capture_boundary(model, batch, config["boundary_depth"])
    raw, next_raw, probabilities, next_probabilities, actions, edges = [], [], [], [], [], []
    trajectories, regression_rows = {}, []
    horizon = max(config["fit_horizons"])
    calls = config["boundary_depth"] * len(batch)
    for i, case_id in enumerate(batch.case_ids):
        single = batch.select([i])
        x, initial_h, initial_l = (value[i:i+1] for value in states)
        trajectories[i] = {}
        for first_action in ACTION_DOSES:
            h, l = initial_h.clone(), initial_l.clone()
            trajectory = {}
            for step in range(1, horizon + 1):
                action = first_action if step == 1 else "clean"
                dh, dl = deltas[action]
                next_h, next_l = model.act_step(h + dh, l + dl, x)
                prob = full_probabilities(model, h, single)[0]
                next_prob = full_probabilities(model, next_h, single)[0]
                raw.append(flat_state(x, h, l))
                next_raw.append(flat_state(x, next_h, next_l))
                probabilities.append(prob.flatten().numpy().astype(np.float64))
                next_probabilities.append(next_prob.flatten().numpy().astype(np.float64))
                actions.append(action)
                edges.append(NativeEdge(inputs=batch.inputs[i].clone(), z_h=h[0].clone(), z_l=l[0].clone(),
                                        action=action, next_h=next_h[0].clone(), next_l=next_l[0].clone(),
                                        next_prob=next_prob.clone(), query_positions=batch.query_positions))
                if step in config["fit_horizons"]:
                    trajectory[step] = next_prob.flatten().numpy().astype(np.float64)
                h, l = next_h, next_l
                calls += 1
            trajectories[i][first_action] = trajectory
    projection = StateProjection.fit(raw + next_raw, projection_seed, config["projection_dimensions"],
                                     config["projection_scale_floor"])
    for i, case_id in enumerate(batch.case_ids):
        initial = projection.transform(flat_state(*(value[i:i+1] for value in states)))
        for action in ACTION_DOSES:
            for horizon in config["fit_horizons"]:
                regression_rows.append({"root_id": root_id, "case_id": case_id, "initial_features": initial,
                                        "doses": ACTION_DOSES[action], "horizon": horizon,
                                        "response": trajectories[i][action][horizon] - trajectories[i]["clean"][horizon]})
    corpus = NativeCorpus(states=projection.transform(np.stack(raw)), next_states=projection.transform(np.stack(next_raw)),
                          probabilities=np.stack(probabilities), next_probabilities=np.stack(next_probabilities),
                          actions=actions, regression_examples=regression_rows,
                          action_names=tuple(ACTION_DOSES), action_doses=ACTION_DOSES, probability_group_size=11)
    return corpus, edges, projection, {"native_outer_example_calls": calls,
          "native_physical_example_calls": calls * 2, "edges": len(edges),
          "response_examples": len(regression_rows), "case_ids": list(batch.case_ids),
          "group_ids": list(batch.group_ids), "data": batch.metadata,
          "dose_audit": audit_dose(model, states, deltas, batch.case_ids, config["full_head_parity_tolerance"])}


def local_jacobian_effects(model, x, h, l, deltas, query_positions, horizons):
    """Differentiate the entire future probability vector in each edit direction."""
    positions = torch.tensor(query_positions) + model.puzzle_emb_len
    outputs = {}
    # The math attention backend supports the second backward used by jvp.
    from torch.nn.attention import SDPBackend, sdpa_kernel
    with sdpa_kernel(SDPBackend.MATH):
        for horizon in horizons:
            def future(zh, zl):
                for _ in range(horizon):
                    zh, zl = model.act_step(zh, zl, x)
                return model.lm_head(zh[:, positions]).softmax(-1).reshape(-1)
            for action in ("component_plus", "random_plus"):
                dh, dl = deltas[action]
                _, tangent = torch.autograd.functional.jvp(future, (h, l),
                                                           (dh[None].expand_as(h), dl[None].expand_as(l)), strict=False)
                effect = tangent.detach().numpy().astype(np.float64)
                # Keep the baseline within the same bounded effect reporting contract.
                outputs[(action, horizon)] = np.clip(effect, -1, 1)
                outputs[(action.replace("plus", "minus"), horizon)] = np.clip(-effect, -1, 1)
    return outputs


@torch.no_grad()
def target_effects(model, batch, states, deltas, horizons):
    """Called only after method predictions and their commitment are on disk."""
    x, initial_h, initial_l = states
    trajectories = {}
    for action in ACTION_DOSES:
        dh, dl = deltas[action]
        h, l = initial_h + dh, initial_l + dl
        trajectory = {}
        for step in range(1, max(horizons) + 1):
            h, l = model.act_step(h, l, x)
            if step in horizons:
                trajectory[step] = full_probabilities(model, h, batch).numpy().astype(np.float64)
        trajectories[action] = trajectory
    return {(action, horizon): (trajectories[action][horizon] - trajectories["clean"][horizon],
                                trajectories["clean"][horizon], trajectories[action][horizon])
            for action in EDIT_ACTIONS for horizon in horizons}
