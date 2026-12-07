"""Native recurrent uncertainty and equal-dose paired Sudoku interventions."""

import numpy as np
import torch
from torch.func import jvp

from .native import DEVELOPMENT_SEED, DOSE_RATIO, VISITS, bases, root, rollout, sha
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions


def direction(b, coordinates):
    return (coordinates.to(b) @ b.flatten(1)).reshape(b.shape[1:])


def covariance_error(observed, predicted):
    """Relative Frobenius covariance error without building a feature covariance."""
    a, b = observed.double(), predicted.double()
    norm_b = (b @ b.T).square().sum()
    sq = (a @ a.T).square().sum() + norm_b - 2 * (a @ b.T).square().sum()
    return float(sq.clamp_min(0).sqrt() / norm_b.sqrt().clamp_min(1e-20))


@torch.no_grad()
def jvp_probe(model, weight, factor, calibration, index, noise_arm):
    record, q, _ = root(DEVELOPMENT_SEED, index)
    tokens = encode_questions([q], "cpu")
    basis, _ = bases(factor, weight, calibration["seed"], calibration["rank"])
    cov = torch.tensor(calibration["summaries"]["bpd"]["covariance"], dtype=torch.float64)
    eigenvalues, vectors = torch.linalg.eigh(cov)
    sqrt = vectors * eigenvalues.clamp_min(0).sqrt()
    n = len(sqrt)
    # These antithetic axis pairs reproduce the fitted covariance up to one global dose scale.
    coords = n**0.5 * sqrt.T
    coords = (coords * weight.norm() / cov.trace().sqrt()).float()
    rng = torch.Generator().manual_seed(876323 + index)

    def response(schedule):
        _, _, captured = rollout(
            model, tokens, lambda v: weight + direction(basis["bpd"], schedule[v - 1]),
            max(VISITS), VISITS,
        )
        return tuple(x.flatten() for visit in VISITS for x in captured[visit])

    measurements = {}
    for arm in ((noise_arm,) if noise_arm else ("shared", "resampled")):
        tangents = []
        scales = (0.0001, 0.0005, 0.002)
        observed = {a: [] for a in scales}
        doses = {}
        for sample in range(n):
            if arm == "shared":
                schedule = coords[sample].expand(max(VISITS), -1).contiguous()
            else:
                indices = torch.randint(n, (max(VISITS),), generator=rng)
                signs = 2 * torch.randint(2, (max(VISITS), 1), generator=rng) - 1
                schedule = (coords[indices] * signs).contiguous()
            _, tangent = jvp(response, (torch.zeros_like(schedule),), (schedule,))
            tangents.append(tangent)
            doses[sample] = {}
            for a in scales:
                plus, minus = response(a * schedule), response(-a * schedule)
                observed[a].append(tuple((x - y) / (2 * a) for x, y in zip(plus, minus)))
                doses[sample][str(a)] = [
                    [float(((weight + a * d) - weight).norm()),
                     float(((weight - a * d) - weight).norm())]
                    for d in (direction(basis["bpd"], c) for c in schedule)
                ]
        predicted = [
            {channel: torch.stack([r[j * 3 + k] for r in tangents])
             for k, channel in enumerate(("high", "low", "full_logits"))}
            for j in range(len(VISITS))
        ]
        measurements[arm] = {"physical_norms_plus_minus": doses, "visits": []}
        for j, visit in enumerate(VISITS):
            channels = {}
            for k, (channel, expected) in enumerate(predicted[j].items()):
                sigma = expected.double().square().mean(0).sqrt()
                supported = sigma > 0
                normal_limit = 1.6448536269514722 * sigma[supported]
                widths = None
                if supported.any():
                    widths = torch.quantile(normal_limit, torch.tensor([.5, .9], dtype=torch.float64))
                channels[channel] = {
                    "predicted_covariance_trace_per_unit_amplitude_squared": float(expected.square().sum() / n),
                    "scales": {},
                }
                for amplitude in scales:
                    finite = torch.stack([row[j * 3 + k] for row in observed[amplitude]])
                    channels[channel]["scales"][str(amplitude)] = {
                        "covariance_error": covariance_error(finite, expected),
                        "relative_directional_error": float((finite - expected).norm() / expected.norm().clamp_min(1e-20)),
                        "finite_covariance_trace_per_unit_amplitude_squared": float(finite.square().sum() / n),
                        "linear_gaussian_90pct_halfwidth_p50_p90": None if widths is None else (amplitude * widths).tolist(),
                        "cubature_coverage_on_nonzero_marginals": None if widths is None else float(
                            (finite[:, supported].abs() <= normal_limit).float().mean()
                        ),
                    }
            measurements[arm]["visits"].append({"visit": visit, "channels": channels})
    return {"root": record, "fit_seed": calibration["seed"], "measurements": measurements,
            "calibration_directions": n,
            "readouts_source_sha256": sha(__file__),
            "resampled_scope": "matched antithetic finite schedule ensemble; four draws per root",
            "uncertainty_scope": "fit covariance shape normalized to weight Frobenius RMS; projected gradients"}


def repair_directions(basis, weight, fit):
    cov_dirs = {}
    for arm, subspace in basis.items():
        cov = torch.tensor(fit["summaries"][arm]["covariance"], dtype=torch.float64)
        cov_dirs[arm] = direction(subspace, torch.linalg.eigh(cov).eigenvectors[:, -1])
    b = basis["bpd"]
    alignment = (b.flatten(1) @ weight.flatten()).abs()
    h = torch.tensor(fit["mean_hessian"]["bpd"], dtype=torch.float64)
    eigen, vectors = torch.linalg.eigh(h)
    return {
        "covariance": cov_dirs["bpd"], "magnitude": b[alignment.argmax()],
        "curvature": direction(b, vectors[:, eigen.abs().argmax()]),
        "shuffled_bpd": cov_dirs["shuffled"], "random": cov_dirs["random"],
        "no_op": torch.zeros_like(weight),
    }


@torch.no_grad()
def repair(model, weight, factor, calibration, start, count):
    roots = [root(DEVELOPMENT_SEED, i) for i in range(start, start + count)]
    tokens = encode_questions([q for _, q, _ in roots], "cpu")
    truth = torch.tensor([[int(c) - 1 for c in s] for _, _, s in roots])
    blank = tokens == 1
    b, _ = bases(factor, weight, calibration["seed"], calibration["rank"])
    dose = float(weight.norm()) * DOSE_RATIO
    arms = repair_directions(b, weight, calibration)
    high, _, captured = rollout(model, tokens, weight, 42, (21,))
    logits = model.digit_logits(high)
    clean = logits.argmax(-1)
    old = captured[21][2][..., 2:11]
    confident_wrong = blank & (clean != truth) & (clean == old.argmax(-1))
    confident_wrong &= (logits.softmax(-1).amax(-1) >= 0.9) & (old.softmax(-1).amax(-1) >= 0.9)
    rows = [
        r | {"clean_wrong_cells": int((clean[i] != truth[i]).sum()),
             "clean_correct": bool((clean[i] == truth[i]).all()),
             "stable_confident_wrong_blank_cells": confident_wrong[i].nonzero().flatten().tolist(),
             "arms": {}}
        for i, (r, _, _) in enumerate(roots)
    ]
    matched = True
    for arm, vector in arms.items():
        for sign in (-1, 1):
            edited_weight = weight + (sign * dose / vector.norm().clamp_min(1e-20)) * vector
            delivered = float((edited_weight - weight).norm())
            high, _, _ = rollout(model, tokens, edited_weight, 42)
            edited_logits = model.digit_logits(high)
            edited = edited_logits.argmax(-1)
            same = float((edited_logits - logits).abs().max()) if arm == "no_op" else None
            matched &= same <= 1e-5 if arm == "no_op" else abs(delivered / dose - 1) < 0.002
            recovered = (clean != truth) & (edited == truth)
            corrupted = (clean == truth) & (edited != truth)
            for i, row in enumerate(rows):
                row["arms"].setdefault(arm, []).append({
                    "sign": sign, "delivered_norm": delivered,
                    "correct": bool((edited[i] == truth[i]).all()),
                    "recovered_cells": int(recovered[i].sum()), "corrupted_cells": int(corrupted[i].sum()),
                    "confident_wrong_recovered": int((recovered[i] & confident_wrong[i]).sum()),
                    "no_op_max_abs_logit_difference": same,
                })
    return {"roots": rows, "requested_frobenius_dose": dose, "dose_relative_to_weight": DOSE_RATIO,
            "fit_seed": calibration["seed"], "forward_budget_per_arm": 2,
            "clean_reference_forwards": 1, "passed": matched, "endpoint_visit": 42}
