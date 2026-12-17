"""Compare finite-time forecasts with changing AdamW moments on fresh TRM roots."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .native import SITE, bpd_basis, load, root, rollout, sha
from .readouts import direction
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions

STREAM_SEED = 269_104_007


def restart(model, weight, basis, schedule, row):
    z = torch.nn.Parameter(torch.zeros(len(basis)))
    optimizer = torch.optim.AdamW([z], lr=row["lr"], betas=(row["beta1"], row["beta2"]),
                                  eps=row["eps"], weight_decay=row["weight_decay"], foreach=False)
    history = []
    for record, q, solution in schedule:
        tokens = encode_questions([q], "cpu")
        mask = tokens[0] == 1
        target = torch.tensor([int(c) - 1 for c in solution])[mask]
        high, _, _ = rollout(model, tokens, weight + direction(basis, z), 7)
        loss = F.cross_entropy(model.digit_logits(high)[0, mask], target)
        z.grad, = torch.autograd.grad(loss, z)
        optimizer.step()
        state = optimizer.state[z]
        history.append({
            "root": record, "loss": float(loss.detach()), "step": int(state["step"]),
            "coordinates": z.detach().tolist(), "momentum": state["exp_avg"].tolist(),
            "second_moment": state["exp_avg_sq"].tolist(),
        })
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "fit", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--count", type=int, default=2)
    args = parser.parse_args()
    config = json.loads(args.fit.read_text())
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with sdpa_kernel(SDPBackend.MATH):
        model, factors, _ = load(args.checkpoint, args.factors)
        weight = model.get_submodule(SITE).weight
        basis, _ = bpd_basis(factors[SITE], config["rank"])
        predictions = config["adamw_prediction"]["bpd"]
        trajectories = []
        for index in range(args.index, args.index + args.count):
            schedule = [root(STREAM_SEED, 4 * index + i) for i in range(4)]
            trajectories.append({"restart": index, "runs": [
                {"lr": prediction["lr"], "clock": prediction["clock"],
                 "steps": restart(model, weight, basis, schedule[:len(prediction["rows"])], prediction)}
                for prediction in predictions
            ]})
    result = {"trajectories": trajectories, "fit_seed": config["seed"], "fit_sha256": sha(args.fit),
              "source_sha256": sha(__file__), "scope": "AdamW over rank-four physical BPD coordinates"}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
