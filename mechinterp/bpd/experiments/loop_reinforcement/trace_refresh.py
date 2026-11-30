"""Refresh engineering on the easier verified trace curriculum.

Separate from the frozen final-answer BPD-LOOP-SLM-02 cohort. Executes only
selected recurrent visits at evaluation and compares the result to full
counterfactual replay. No native pretrained language model claim.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch
from torch import nn

from .checkpoint_credit import CreditBank, model_digest, one_core_step
from .credit import causal_policy_loss
from .decoder_pilot import SITE, complete, load_decoder, response_loss
from .native_pilot import NODES, PASSES, VISIT, WIDTH
from .refresh_pilot import (
    BATCH, BANK_ROOTS, CYCLES, DEPTHS, GATE_STEPS,
    qualified, q_for, refresh, roots, variance,
)

ARMS = ("scalar", "depth_cv", "delayed", "shuffled")
TOTAL_COST = torch.tensor(DEPTHS, dtype=torch.float32) * 0.025 + 0.15
WARM_STEPS = 1600


def make_data():
    seen = set()
    train = roots(2048, seen, 701001, 3, 3)
    dev = roots(128, seen, 701002, 3, 3)
    test = roots(192, seen, 701003, 3, 3)
    for d in (train, dev, test):
        for tokens, path in zip(d.x, d.visit_targets, strict=True):
            graph = {int((v-NODES)//NODES): int((v-NODES)%NODES) for v in tokens[:-2]}
            cursor = int(tokens[-1])
            expected = []
            for _ in range(PASSES):
                cursor = graph[cursor]
                expected.append(cursor)
            if expected != path.tolist():
                raise AssertionError("trace oracle mismatch")
    return train, dev, test


@torch.no_grad()
def trace_bank(core, bpd, trainer, d):
    clean = trainer.run_clean_rollout(d.x)
    teacher = clean.readouts[PASSES-1][:, -1].argmax(-1)
    logits = [clean.readouts[i][:, -1] for i in range(PASSES)]
    w = bpd.wrappers[SITE]
    order = (w.V.norm(dim=0) * w.U.norm(dim=1)).argsort(descending=True, stable=True).tolist()
    groups = [order[:8], order[8:16]]
    for group in groups:
        with bpd.intervene(SITE, group, passes={VISIT}, mode="ablate"):
            alt, _, _, _ = trainer.rollout_adapter(d.x, PASSES)
        if float((alt[VISIT-1]-clean.readouts[VISIT-1]).abs().max()) > 1e-6:
            raise AssertionError("pre-action readout changed")
        logits.append(alt[PASSES-1][:, -1])
    logits = torch.stack(logits, 1)
    q = logits.softmax(-1).gather(2, teacher[:, None, None].expand(-1, len(DEPTHS), 1)).squeeze(-1)
    q = q - TOTAL_COST
    depth_q = q.clone()
    depth_q[:, 3:] = depth_q[:, 2:3]
    traces = torch.stack([complete(core, d.x, first=logits[:, a].argmax(-1)) for a in range(len(DEPTHS))], 1)
    reward = traces.eq(d.visit_targets[:, None, :]).all(-1).float() - TOTAL_COST
    prefix = core(d.x, depth_visits=1).visit_outputs[-1][:, -1]
    return {"checkpoint": model_digest(core), "prefix": prefix,
            "delayed": q, "depth_cv": depth_q, "rewards": reward,
            "traces": traces, "groups": groups}


@torch.no_grad()
def dispatch(core, bpd, gate, tokens, groups):
    """Run prefix once and resume only the selected action's remaining visits."""
    mask = torch.ones(tokens.shape[1], tokens.shape[1], device=tokens.device, dtype=torch.bool).triu(1)
    state = core.block_at(0)(core.embed(tokens), causal_mask=mask)
    actions = gate(state[:, -1]).argmax(-1)
    first = torch.empty(len(tokens), dtype=torch.long, device=tokens.device)
    visits = len(tokens)
    for action, depth in enumerate(DEPTHS):
        idx = (actions == action).nonzero(as_tuple=True)[0]
        if not len(idx):
            continue
        h = state[idx]
        if action >= 3:
            with bpd.intervene(SITE, groups[action-3], passes={VISIT}, mode="ablate", pass_offset=VISIT):
                for v in range(1, depth):
                    h = bpd.target_model.block_at(v)(h, causal_mask=mask)
        else:
            for v in range(1, depth):
                h = core.block_at(v)(h, causal_mask=mask)
        first[idx] = core.lens(h[:, -1]).argmax(-1)
        visits += len(idx) * (depth-1)
    # Remaining two response tokens each execute the dense three-visit core.
    return complete(core, tokens, first=first), actions, visits + len(tokens)*6


@torch.no_grad()
def measure(core, bpd, trainer, gate, d):
    b = trace_bank(core, bpd, trainer, d)
    expected_actions = gate(b["prefix"]).argmax(-1)
    expected_trace = b["traces"][torch.arange(len(d.ids)), expected_actions]
    actual, actions, visits = dispatch(core, bpd, gate, d.x, b["groups"])
    if not torch.equal(actions, expected_actions) or not torch.equal(actual, expected_trace):
        raise AssertionError("selected-execution parity failed")
    dense = complete(core, d.x)
    dense_seconds, selected_seconds = [], []
    for i in range(5):
        def selected():
            return dispatch(core, bpd, gate, d.x, b["groups"])
        def baseline():
            return complete(core, d.x)
        order = ((baseline, dense_seconds), (selected, selected_seconds))
        for fn, times in (order if i % 2 == 0 else reversed(order)):
            begin = time.process_time()
            fn()
            times.append(time.process_time()-begin)
    correct = actual.eq(d.visit_targets).all(-1).float()
    reward = correct - TOTAL_COST[actions]
    return {
        "accuracy": float(correct.mean()), "dense_accuracy": float(dense.eq(d.visit_targets).all(-1).float().mean()),
        "utility": float(reward.mean()), "dense_utility": float(dense.eq(d.visit_targets).all(-1).float().mean()-0.225),
        "executed_row_visits": visits, "dense_row_visits": len(d.ids)*9,
        "action_counts": torch.bincount(actions, minlength=len(DEPTHS)).tolist(),
        "selected_trace_parity": True, "dense_cpu_seconds": dense_seconds, "selected_cpu_seconds": selected_seconds,
    }


def train_arm(initial, train, dev, test, arm, seed, batches):
    core = copy.deepcopy(initial).eval()
    gate = nn.Linear(WIDTH, len(DEPTHS))
    nn.init.zeros_(gate.weight)
    nn.init.zeros_(gate.bias)
    opt = torch.optim.AdamW([{"params": core.parameters(), "lr": 0.0003},
                             {"params": gate.parameters(), "lr": 0.01}])
    receipts = []
    begin = time.process_time()
    for epoch, idx in enumerate(batches):
        d = train.take(idx)
        bpd, trainer, fit, meta = refresh(core, train, dev, seed+5000+epoch)
        if not qualified(fit):
            return {"arm": arm, "status": "HOLD_refresh", "cycles": receipts, "failed_refresh": meta}
        b = trace_bank(core, bpd, trainer, d)
        g = torch.Generator().manual_seed(seed+6000+epoch)
        perm = torch.randperm(len(d.ids), generator=g)
        q = q_for(arm, b, perm)
        for _ in range(GATE_STEPS):
            ix = torch.randint(len(d.ids), (BATCH,), generator=g)
            z = gate(b["prefix"][ix])
            a = torch.multinomial(z.detach().softmax(-1), 1, generator=g).squeeze(1)
            r = b["rewards"][ix].gather(1, a[:, None]).squeeze(1)
            opt.zero_grad(set_to_none=True)
            causal_policy_loss(z, a, r, q[ix]).backward()
            opt.step()
        m = d.take(torch.arange(BATCH))
        cb = CreditBank(b["checkpoint"], m.ids, q[:BATCH], b["rewards"][:BATCH])
        live = core(m.x, depth_visits=1).visit_outputs[-1][:, -1]
        receipt = one_core_step(core, gate, cb, m.ids, live, response_loss(core, m.x, m.visit_targets), opt, g)
        if receipts and receipts[-1]["update"]["after"] != receipt["before"]:
            raise AssertionError("broken checkpoint chain")
        receipts.append({"cycle": epoch, "refresh": meta, "update": receipt,
                         "variance": {a: variance(q_for(a, b, perm), b["rewards"]) for a in ARMS}})
    train_cpu = time.process_time()-begin
    bpd, trainer, fit, meta = refresh(core, train, dev, seed+5000+len(batches))
    if not qualified(fit):
        return {"arm": arm, "status": "HOLD_final_refresh", "cycles": receipts, "failed_refresh": meta}
    if meta["core_sha256"] != receipts[-1]["update"]["after"]:
        raise AssertionError("stale evaluation decomposition")
    return {"arm": arm, "status": "completed", "cycles": receipts, "final_refresh": meta,
            "train_cpu_seconds": train_cpu, "test": measure(core, bpd, trainer, gate, test)}


def run(checkout, seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train, dev, test = make_data()
    core = load_decoder(checkout)
    opt = torch.optim.AdamW(core.parameters(), lr=0.002)
    g = torch.Generator().manual_seed(seed+100)
    for _ in range(WARM_STEPS):
        d = train.take(torch.randperm(len(train.ids), generator=g)[:BATCH])
        loss = response_loss(core, d.x, d.visit_targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
    core.eval()
    warm = float(complete(core, dev.x).eq(dev.visit_targets).all(-1).float().mean())
    result = {"campaign": "BPD-LOOP-SLM-02T", "seed": seed, "warm_dev_exact_trace": warm,
              "graph_overlap": 0, "warmup_updates": WARM_STEPS,
              "scope": "separate trace engineering qualification; no replacement of failed final-answer seeds",
              "arms": []}
    if warm < 0.75:
        return {**result, "status": "HOLD_core_competence"}
    batches = [torch.randperm(len(train.ids), generator=g)[:BANK_ROOTS] for _ in range(CYCLES)]
    for arm in ARMS:
        row = train_arm(core, train, dev, test, arm, seed, batches)
        result["arms"].append(row)
        print("TRACE_ARM="+json.dumps({k:v for k,v in row.items() if k != "cycles"}), flush=True)
    result["status"] = "completed" if all(a["status"] == "completed" for a in result["arms"]) else "HOLD_partial"
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--looped-checkout", type=Path, required=True)
    p.add_argument("--seed", type=int, default=83)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = run(a.looped_checkout, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2)+"\n")
    print("TRACE_REFRESH_SUMMARY="+json.dumps({**result, "arms":[{k:v for k,v in row.items() if k!="cycles"} for row in result["arms"]]}), flush=True)


if __name__ == "__main__":
    main()
