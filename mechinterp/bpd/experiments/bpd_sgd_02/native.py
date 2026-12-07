"""Native SGD-02 workers. Launch exclusively through the SGD-01 supervisor."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from mechinterp.bpd.experiments.bpd_sgd_01.native import (
    CHECKPOINT_SHA, DOSE_RATIO, FACTORS_SHA, SITE, bases, load, rollout, sha,
)
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions

from .subspace import delivered_edit, oriented_qr

VISITS = (7, 21, 42)
PARITY_ATOL = 1e-5


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8", newline="\n")
    temp.replace(path)


def example_loss(high, model, q, answer):
    digits = model.digit_logits(high)
    target = torch.tensor([[int(c) - 1 for c in answer]], dtype=torch.long)
    mask = q == 1
    return F.cross_entropy(digits[mask], target[mask])


def hessian_action(model, weight, row, directions):
    tokens = encode_questions([row["question"]], "cpu")
    param = weight.detach().requires_grad_()
    h, _, _ = rollout(model, tokens, param, 7)
    loss = example_loss(h, model, tokens, row["solution"])
    grad, = torch.autograd.grad(loss, param, create_graph=len(directions.T) > 0)
    columns = []
    for i, column in enumerate(directions.T):
        v = torch.from_numpy(column.astype(np.float32)).reshape_as(param)
        action, = torch.autograd.grad(grad, param, v, retain_graph=i + 1 < directions.shape[1])
        columns.append(action.detach().flatten().numpy())
    action = np.column_stack(columns) if columns else np.empty((param.numel(), 0), dtype=np.float32)
    return float(loss.detach()), grad.detach().flatten().numpy(), action


def fit_worker(model, weight, factor, job, directory):
    if job["save_controls"]:
        controls, details = bases(factor, weight, job["fit_seed"], 8)
        matrices = {name: tensor.flatten(1).T.numpy() for name, tensor in controls.items()}
        p = oriented_qr(matrices["bpd"][:, -4:])
        np.savez_compressed(directory / "controls.npz", p=p, **matrices)
        fit_meta = {"map": details, "control_arrays_sha256": sha(directory / "controls.npz")}
    else:
        # The other fit worker uses the locked construction basis of this fit.
        controls_path = directory / job["controls"]
        if sha(controls_path) != job["controls_sha256"]:
            raise ValueError("construction basis does not match the preceding fit worker")
        with np.load(controls_path, allow_pickle=False) as controls:
            p = controls["p"]
        fit_meta = {"control_arrays_sha256": job["controls_sha256"]}
    loss, g, action = hessian_action(model, weight, job["root"], p)
    np.savez_compressed(directory / "arrays.npz", gradient=g, action=action)
    return fit_meta | {
        "fit_seed": job["fit_seed"], "root": job["root"]["id"], "loss_visit_7": loss,
        "gradient_norm": float(np.linalg.norm(g)),
        "weight_norm": float(np.linalg.norm(weight.numpy().astype(np.float64))),
        "arrays_sha256": sha(directory / "arrays.npz"),
    }


def audit_worker(model, weight, job, directory):
    construction_path = directory / job["construction"]
    if sha(construction_path) != job["construction_sha256"]:
        raise ValueError("construction manifest changed before audit")
    with np.load(construction_path, allow_pickle=False) as fit:
        e = fit["basis"]
    columns = range(job["block_start"], min(job["block_stop"], e.shape[1]))
    loss, g, action = hessian_action(model, weight, job["root"], e[:, list(columns)])
    np.savez_compressed(directory / "arrays.npz", gradient=g, action=action)
    return {
        "fit_seed": job["fit_seed"], "root": job["root"]["id"], "columns": list(columns),
        "loss_visit_7": loss, "arrays_sha256": sha(directory / "arrays.npz"),
    }


def full_heads(model, high):
    return model.lm_head(high)[:, model.puzzle_emb_len:], model.q_head(high[:, 0])


def root_batch(rows):
    rows = [*rows, rows[0]] if len(rows) == 1 else rows
    q = encode_questions([row["question"] for row in rows], "cpu")
    targets = torch.tensor([[int(c) - 1 for c in row["solution"]] for row in rows])
    return q, targets


def scalar_losses(logits, q, truth):
    scores = F.cross_entropy(logits[..., 2:11].transpose(1, 2), truth, reduction="none")
    blank = q == 1
    return ((scores * blank).sum(dim=-1) / blank.sum(dim=-1)).tolist()


def fingerprint(logits):
    return hashlib.sha256(logits.detach().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def screen_pair(model, weight, rows):
    q, truth = root_batch(rows)
    _, _, instrument = rollout(model, q, weight + torch.zeros_like(weight), 42, range(1, 43))
    high, low = model.init_states(len(q))
    embedding = model.encode_inputs(q)
    errors, logits_at = [], {}
    for v in range(1, 43):
        if v % (model.l_cycles + 1) == 0:
            high = model.run_l_level(high, low)
        else:
            low = model.run_l_level(low, high + embedding)
        h, l, logits = instrument[v]
        head, halt = full_heads(model, high)
        differences = [(a - b).abs().flatten(1).amax(-1) for a, b in (
            (h, high), (l, low), (logits, head), (model.q_head(h[:, 0]), halt),
        )]
        errors.append(torch.stack(differences).amax(0))
        if v in VISITS:
            logits_at[v] = head
    pred = {v: tensor[..., 2:11].argmax(-1) for v, tensor in logits_at.items()}
    p = {v: logits_at[v][..., 2:11].softmax(-1).amax(-1) for v in (21, 42)}
    stable = (q == 1) & (pred[42] != truth) & (pred[21] == pred[42]) & (p[21] >= .9) & (p[42] >= .9)
    losses = {str(v): scalar_losses(logits_at[v], q, truth) for v in (7, 42)}
    return [{
        "id": row["id"], "correct": bool((pred[42][i] == truth[i]).all()),
        "prediction": "".join(str(int(c) + 1) for c in pred[42][i]),
        "loss": {v: values[i] for v, values in losses.items()},
        "stable_wrong_cells": stable[i].nonzero().flatten().tolist(),
        "parity_max_abs_by_visit": [float(item[i]) for item in errors],
        "logits42_sha256": fingerprint(logits_at[42][i]),
        "full_logits42": logits_at[42][i].flatten().tolist(),
    } for i, row in enumerate(rows)]


@torch.inference_mode()
def score_worker(model, weight, job, directory):
    if sha(directory / job["freeze"]) != job["freeze_sha256"]:
        raise ValueError("assessment freeze changed after admission")
    construction_path = directory / job["construction"]
    if sha(construction_path) != job["construction_sha256"]:
        raise ValueError("direction arrays changed after freezing")
    weight_np = weight.numpy()
    with np.load(construction_path, allow_pickle=False) as construction:
        for i, task in enumerate(job["tasks"]):
            arm, sign = task["arm"], task["sign"]
            delta = construction["edit_" + arm]
            edited, actual, dose_ok = delivered_edit(
                weight_np, sign * delta.reshape(weight_np.shape), task["expected_dose"],
            )
            rows = [job["roots"][id] for id in task["roots"]]
            q, truth = root_batch(rows)
            _, _, capture = rollout(model, q, torch.from_numpy(edited), 42, (7, 42))
            head = capture[42][2]
            pred = head[..., 2:11].argmax(-1)
            losses = {str(v): scalar_losses(capture[v][2], q, truth) for v in (7, 42)}
            outcomes = []
            for j, row in enumerate(rows):
                baseline = job["clean"][row["id"]]
                clean = torch.tensor([int(c) - 1 for c in baseline["prediction"]])
                recovered = (clean != truth[j]) & (pred[j] == truth[j])
                corrupted = (clean == truth[j]) & (pred[j] != truth[j])
                zero_error = None
                if arm == "no_op":
                    expected = torch.tensor(baseline["full_logits42"], dtype=torch.float32)
                    zero_error = float((head[j].flatten() - expected).abs().max())
                outcomes.append({
                    "root": row["id"], "correct": bool((pred[j] == truth[j]).all()),
                    "prediction": "".join(str(int(c) + 1) for c in pred[j]),
                    "newly_correct_cells": int(recovered.sum()),
                    "newly_wrong_cells": int(corrupted.sum()),
                    "stable_wrong_cells_recovered": int(recovered[baseline["stable_wrong_cells"]].sum()),
                    "loss": {v: values[j] for v, values in losses.items()},
                    "loss_change": {v: values[j] - baseline["loss"][v] for v, values in losses.items()},
                    "no_op_logit_max_abs": zero_error,
                    "logits42_sha256": fingerprint(head[j]),
                })
            write_json(directory / f"unit-{i:03}.json", task | {
                "delivered_dose": actual, "delivery_passed": dose_ok,
                "zero_parity_passed": all(
                    r["no_op_logit_max_abs"] is None or r["no_op_logit_max_abs"] <= PARITY_ATOL
                    for r in outcomes
                ),
                "outcomes": outcomes, "fit_seed": job["fit_seed"],
            })
    return {"tasks_complete": len(job["tasks"]), "fit_seed": job["fit_seed"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "factors", "job", "results"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("BPD_SGD02_WORKER") != "bounded":
        parser.error("use the bounded, CPU-only continuation launcher")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    try:
        job = json.loads(args.job.read_text(encoding="utf-8"))
        with sdpa_kernel(SDPBackend.MATH):
            model, factors, _ = load(args.checkpoint, args.factors)
            w = model.get_submodule(SITE).weight
            stage = job["stage"]
            if stage == "fit":
                receipt = fit_worker(model, w, factors[SITE], job, args.results)
            elif stage == "audit":
                receipt = audit_worker(model, w, job, args.results)
            elif stage == "screen":
                receipt = {}
                for k, rows in enumerate(job["pairs"]):
                    output = screen_pair(model, w, rows)
                    write_json(args.results / f"unit-{k:03}.json", output)
                    if any(max(x["parity_max_abs_by_visit"]) > PARITY_ATOL for x in output):
                        raise RuntimeError("screened-root zero-hook parity failed")
                receipt["pairs_complete"] = len(job["pairs"])
            elif stage == "score":
                receipt = score_worker(model, w, job, args.results)
            else:
                raise ValueError(f"Unknown native stage {stage}")
        write_json(args.results / "worker.json", receipt | {
            "stage": stage, "job_sha256": sha(args.job), "source_sha256": sha(__file__),
            "checkpoint_sha256": CHECKPOINT_SHA, "factors_sha256": FACTORS_SHA,
            "torch_version": str(torch.__version__), "torch_threads": torch.get_num_threads(),
            "site": SITE + ".weight", "dose_rule": DOSE_RATIO,
        })
    except Exception as error:
        write_json(args.results / "error.json", {"type": type(error).__name__, "reason": str(error)})
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
