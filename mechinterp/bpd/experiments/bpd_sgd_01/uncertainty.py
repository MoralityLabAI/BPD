"""Development-only uncertainty calibration against whole-board error labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from .native import DEVELOPMENT_SEED, DOSE_RATIO, SITE, bpd_basis, load, root, rollout, sha
from .readouts import direction
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions


@torch.no_grad()
def measure(args):
    fit = json.loads(args.fit.read_text())
    seed = fit["seed"] if args.cohort == "fit" else DEVELOPMENT_SEED
    rows = []
    with sdpa_kernel(SDPBackend.MATH):
        model, factors, _ = load(args.checkpoint, args.factors)
        weight = model.get_submodule(SITE).weight
        basis, _ = bpd_basis(factors[SITE], fit["rank"])
        cov = torch.tensor(fit["summaries"]["bpd"]["covariance"], dtype=torch.float64)
        axis = direction(basis, torch.linalg.eigh(cov).eigenvectors[:, -1])
        delta = DOSE_RATIO * weight.norm() * axis / axis.norm()
        for i in range(args.index, args.index + args.count):
            record, q, solution = root(seed, i)
            tokens = encode_questions([q], "cpu")
            blank = tokens[0] == 1
            reference = torch.tensor([int(c) - 1 for c in solution])
            probabilities = []
            for sign in (0, -1, 1):
                high, _, _ = rollout(model, tokens, weight + sign * delta, 42)
                probabilities.append(model.digit_logits(high)[0].softmax(-1))
            clean, minus, plus = probabilities
            rows.append(record | {
                "wrong": int(bool((clean.argmax(-1) != reference).any())),
                "mean_blank_digit_uncertainty": float(1 - clean[blank].amax(-1).mean()),
                "rms_covariance_axis_response": float(((plus[blank] - minus[blank]) / 2).square().mean().sqrt()),
            })
    return {"rows": rows, "fit_seed": fit["seed"], "cohort": args.cohort, "fit_sha256": sha(args.fit),
            "source_sha256": sha(__file__), "dose_relative_to_weight": DOSE_RATIO, "endpoint_visit": 42}


def logistic_fit(x, y):
    offset, spread = x.mean(), max(x.std(), 1e-12)
    features = np.column_stack((np.ones(len(x)), (x - offset) / spread))
    # One half-observation per class regularizes both all-correct and all-wrong fits.
    penalty = np.diag([0.5, 1.0])
    beta = np.zeros(2)
    for _ in range(30):
        prob = 1 / (1 + np.exp(-np.clip(features @ beta, -40, 40)))
        gradient = features.T @ (prob - y) + penalty @ beta
        hessian = (features.T * (prob * (1 - prob))) @ features + penalty
        change = np.linalg.solve(hessian, gradient)
        beta -= change
        if np.linalg.norm(change) < 1e-10:
            break
    return offset, spread, beta


def score(fit, development):
    if {r["question_sha256"] for r in fit} & {r["question_sha256"] for r in development}:
        raise ValueError("calibration and assessment roots overlap")
    columns = ("mean_blank_digit_uncertainty", "rms_covariance_axis_response")
    base = (0.5 + sum(r["wrong"] for r in fit)) / (len(fit) + 1)
    for row in development:
        row["forecast"] = {"fit_rate": base}
    for name in columns:
        offset, spread, beta = logistic_fit(
            np.array([r[name] for r in fit]), np.array([r["wrong"] for r in fit]),
        )
        for row in development:
            score = beta[0] + beta[1] * (row[name] - offset) / spread
            row["forecast"][name] = float(1 / (1 + np.exp(-np.clip(score, -30, 30))))
    return development


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "fit", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--cohort", choices=("fit", "development"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.out.write_text(json.dumps(measure(args), allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
