"""Native fit primitives for SGD-03; invoke only inside a bounded CPU worker."""
import numpy as np
import torch
import torch.nn.functional as F

from mechinterp.bpd.experiments.bpd_sgd_01.native import rollout
from mechinterp.loopscope02.scripts.trm_sudoku import encode_questions

START = 35
END = 42


def schedule(weight, edited, start=START):
    """Reuse one physical edit throughout the final seven visits."""
    if not 0 <= start < END:
        raise ValueError("invalid edit window")
    return lambda visit: weight if visit <= start else edited


def inputs(row):
    q = encode_questions([row["question"]], "cpu")
    truth = torch.tensor([[int(c)-1 for c in row["solution"]]], dtype=torch.long)
    return q, truth


def fit_gradients(model, weight, row, expected_correct):
    """Use only fit-root solutions. Prefix is clean and frozen for late loss.

    For an incorrect root return the early and late loss gradients. For a
    correct root return the gradient of its weakest terminal digit margin.
    The baseline determines the margin cell and competitor, never edited logits.
    """
    if weight.device.type != "cpu" or weight.dtype != torch.float32 or weight.requires_grad:
        raise ValueError("expected frozen CPU FP32 weight")
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("freeze all model parameters")
    q, truth = inputs(row)
    with torch.no_grad():
        h, _, _ = rollout(model, q, weight, END)
        clean = model.digit_logits(h)
        correct = bool((clean.argmax(-1) == truth).all())
        if correct != bool(expected_correct):
            raise ValueError("fit root failed frozen clean eligibility")
        other = clean.scatter(-1, truth[..., None], -torch.inf).argmax(-1)
        gap = clean.gather(-1,truth[...,None]).squeeze(-1) - clean.gather(-1,other[...,None]).squeeze(-1)
        cell = int(gap.flatten().argmin())
        competitor = int(other.flatten()[cell])
    w = weight.detach().clone().requires_grad_()
    h, _, _ = rollout(model, q, schedule(weight,w), END)
    logits = model.digit_logits(h)
    if correct:
        loss = logits[0,cell,int(truth[0,cell])] - logits[0,cell,competitor]
        grad, = torch.autograd.grad(loss,w)
        return {"margin_gradient":grad.detach().flatten().numpy(),
                "cell":cell,"competitor":competitor,"baseline_margin":float(gap.flatten()[cell]),
                "objective_value":float(loss.detach())}
    blank = q == 1
    loss = F.cross_entropy(logits[blank],truth[blank])
    grad, = torch.autograd.grad(loss,w)
    late = grad.detach().flatten().numpy()
    late_loss = float(loss.detach())
    h, _, _ = rollout(model,q,w,7)
    early_loss = F.cross_entropy(model.digit_logits(h)[blank],truth[blank])
    grad, = torch.autograd.grad(early_loss,w)
    return {"late_gradient":late,"early_gradient":grad.detach().flatten().numpy(),
            "late_loss":late_loss,"early_loss":float(early_loss.detach())}


@torch.no_grad()
def score_window(model, weight, delta, rows, start=START):
    """One fixed direction for every root; labels used for scoring only."""
    q = encode_questions([row["question"] for row in rows], "cpu")
    truth = torch.tensor([[int(c)-1 for c in row["solution"]] for row in rows])
    edited = weight + torch.as_tensor(delta,dtype=weight.dtype,device=weight.device).reshape_as(weight)
    high, _, captured = rollout(model,q,schedule(weight,edited,start),END,(7,35,42))
    logits = model.digit_logits(high)
    pred = logits.argmax(-1)
    scores = F.cross_entropy(logits.transpose(1,2),truth,reduction="none")
    blank = q == 1
    return {
        "dose":float((edited-weight).norm()),
        "start_after":start,
        "outcomes":[{"id":row["id"],"correct":bool((pred[i]==truth[i]).all()),
                     "prediction":"".join(str(int(c)+1) for c in pred[i]),
                     "blank_loss":float(scores[i,blank[i]].mean()),
                     "full_logits42":captured[42][2][i].flatten().tolist()}
                    for i,row in enumerate(rows)]
    }
