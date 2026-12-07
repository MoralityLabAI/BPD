"""CPU workers for the registered visit-42 tied-weight experiment."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.func import functional_call
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.bpd.experiments.bpd_sgd_01.native import CHECKPOINT_SHA, FACTORS_SHA, SITE, load, rollout, sha
from mechinterp.bpd.experiments.bpd_sgd_02.design import read_json, write_json
from mechinterp.bpd.experiments.bpd_sgd_02.native import PARITY_ATOL, example_loss, score_worker, screen_pair
from mechinterp.bpd.experiments.bpd_sgd_02.subspace import delivered_edit
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions

from .endpoint import state_cycles
from .protocol import audit_agrees

VISIT = 42


def checkpointed_rollout(model, tokens, weight):
    """Exact reserve path. Each segment spans the same six low and one high updates."""
    embedded = model.encode_inputs(tokens)
    high, low = model.init_states(len(tokens))
    visits_per_cycle = model.l_cycles + 1
    if VISIT % visits_per_cycle:
        raise ValueError("checkpoint segments do not divide the endpoint")

    def level(x, tied_weight):
        x = functional_call(model.layers[0], {"o_proj.weight": tied_weight}, (x, model.cos, model.sin))
        for block in model.layers[1:]:
            x = block(x, model.cos, model.sin)
        return x

    def cycle(high, low, tied_weight):
        for _ in range(model.l_cycles):
            low = level(low + (high + embedded), tied_weight)
        return level(high + low, tied_weight), low

    return state_cycles(cycle, high, low, weight, VISIT // visits_per_cycle, remat=True)[0]


def endpoint_loss(model, tokens, answer, w, remat=False):
    if remat:
        high = checkpointed_rollout(model, tokens, w)
    else:
        high, _, _ = rollout(model, tokens, w, VISIT)
    return example_loss(high, model, tokens, answer)


def endpoint_gradient(model, weight, row, remat=False):
    token = encode_questions([row["question"]], "cpu")
    param = weight.detach().requires_grad_()
    loss = endpoint_loss(model, token, row["solution"], param, remat)
    grad, = torch.autograd.grad(loss, param)
    g = grad.detach().flatten().numpy()
    value = float(loss.detach())
    if g.dtype != np.float32 or not np.isfinite(g).all() or not np.isfinite(value):
        raise ValueError("nonfinite or non-FP32 endpoint derivative")
    return value, g


def write_gradient(model, weight, job, directory):
    loss, g = endpoint_gradient(model, weight, job["root"], job.get("remat", False))
    path = directory / "gradient.npy"
    np.save(path, g, allow_pickle=False)
    receipt = {
        "fit_seed": job["fit_seed"], "root": job["root"]["id"], "visit": VISIT,
        "checkpointed": job.get("remat", False), "loss": loss,
        "gradient_sha256": sha(path), "gradient_norm": float(np.linalg.norm(g.astype(np.float64))),
        "weight_norm": float(np.linalg.norm(weight.numpy().astype(np.float64))),
    }
    write_json(directory / "gradient.json", receipt)
    return receipt, g


def audit_worker(model, weight, job, directory):
    construction = directory / job["construction"]
    if sha(construction) != job["construction_sha256"]:
        raise ValueError("audit edits changed after they were frozen")
    if "gradient" in job:
        reference = directory / job["gradient"]
        if sha(reference) != job["gradient_sha256"]:
            raise ValueError("retained audit gradient fingerprint mismatch")
        g = np.load(reference, allow_pickle=False)
    else:
        _, g = write_gradient(model, weight, job, directory)
    w = weight.numpy()
    epsilon = 0.0005 * float(np.linalg.norm(w.astype(np.float64)))
    token = encode_questions([job["root"]["question"]], "cpu")
    with np.load(construction, allow_pickle=False) as edits, torch.inference_mode():
        for i, arm in enumerate(job["arms"]):
            direction = edits[f"edit_{arm}"].astype(np.float64)
            unit = direction / np.linalg.norm(direction)
            tangent = float(g.astype(np.float64) @ unit)
            losses, doses, dose_checks = [], [], []
            for sign in (1, -1):
                edit, delivered, ok = delivered_edit(w, (sign * epsilon * unit).reshape(w.shape), epsilon)
                losses.append(float(endpoint_loss(model, token, job["root"]["solution"], torch.from_numpy(edit))))
                doses.append(delivered)
                dose_checks.append(ok)
            finite = (losses[0] - losses[1]) / (2 * epsilon)
            write_json(directory / f"unit-{i:03}.json", {
                "arm": arm, "fit_seed": job["fit_seed"], "root": job["root"]["id"], "epsilon": epsilon,
                "delivered_doses_plus_minus": doses, "losses_plus_minus": losses,
                "autodiff": tangent, "finite_difference": finite, "absolute_error": abs(finite - tangent),
                "tolerance": max(0.005, 0.05 * abs(tangent)),
                "passed": all(dose_checks) and audit_agrees(tangent, finite),
            })
    return {"fit_seed": job["fit_seed"], "audited_arms": job["arms"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "job", "results"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("BPD_SGD03_WORKER") != "bounded":
        parser.error("requires the CPU-only bounded launcher")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        job = read_json(args.job)
        with sdpa_kernel(SDPBackend.MATH):
            model, _, _ = load(args.checkpoint, args.factors)
            w = model.get_submodule(SITE).weight
            stage = job["stage"]
            if stage == "fit":
                receipt, _ = write_gradient(model, w, job, args.results)
            elif stage == "audit":
                receipt = audit_worker(model, w, job, args.results)
            elif stage == "screen":
                for i, pair in enumerate(job["pairs"]):
                    rows = screen_pair(model, w, pair)
                    write_json(args.results / f"unit-{i:03}.json", rows)
                    if any(max(row["parity_max_abs_by_visit"]) > PARITY_ATOL for row in rows):
                        raise ValueError("screen zero-edit parity failed")
                receipt = {"screen_batches": len(job["pairs"])}
            elif stage == "score":
                receipt = score_worker(model, w, job, args.results)
            else:
                raise ValueError(f"unknown worker stage {stage}")
        write_json(args.results / "worker.json", receipt | {
            "stage": stage, "source_sha256": sha(__file__), "job_sha256": sha(args.job),
            "checkpoint_sha256": CHECKPOINT_SHA, "factors_sha256": FACTORS_SHA,
            "torch_threads": torch.get_num_threads(), "torch_version": str(torch.__version__),
            "site": SITE + ".weight", "endpoint_visit": VISIT,
        })
    except Exception as error:
        write_json(args.results / "error.json", {"type": type(error).__name__, "reason": str(error)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
