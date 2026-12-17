"""Repeated native BPD refresh and response-SFT / gate-RL continuation.

Engineering protocol on graph-disjoint synthetic pointer tasks. Final-answer
SFT never sees an intermediate answer token. Auxiliary visit targets are
independently checked and identically enabled for every arm.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .checkpoint_credit import CreditBank, model_digest, one_core_step
from .credit import causal_policy_loss, verified_root_sft
from .decoder_pilot import LOOPED_REVISION, SITE, fit_bpd, load_decoder
from .native_pilot import NODES, PASSES, VISIT, WIDTH

SEEDS = (149, 151, 157, 163)
CYCLES = 4
WARM_STEPS = 1800
FACTOR_STEPS = 24
GATE_STEPS = 12
BATCH = 32
BANK_ROOTS = 128
BETA = 0.2
ARM_NAMES = ("scalar", "depth_cv", "delayed", "shuffled", "delayed_weight", "shuffled_weight")
# All three-visit actions pay the same cost: masking is dense, not acceleration.
DEPTHS = (1, 2, 3, 3, 3)
COST = torch.tensor(DEPTHS, dtype=torch.float32) * 0.025
COMPETENCE = 0.50
MAX_REINVEST_STEPS = 4096


@dataclass
class Data:
    x: Tensor
    y: Tensor
    visit_targets: Tensor
    depth: Tensor
    ids: tuple[str, ...]

    def take(self, index: Tensor) -> Data:
        return Data(self.x[index], self.y[index], self.visit_targets[index],
                    self.depth[index], tuple(self.ids[i] for i in index.tolist()))


def roots(count: int, seen: set[tuple[int, ...]], seed: int, lo: int, hi: int) -> Data:
    """Unique graphs, not merely unique prompt presentations, across every split."""
    rng = torch.Generator().manual_seed(seed)
    xs, ys, aux, depths, ids = [], [], [], [], []
    while len(xs) < count:
        graph = tuple(torch.randperm(NODES, generator=rng).tolist())
        if graph in seen:
            continue
        seen.add(graph)
        order = torch.randperm(NODES, generator=rng).tolist()
        start = int(torch.randint(NODES, (), generator=rng))
        depth = lo + len(xs) % (hi - lo + 1)
        # Edge codes start at NODES. The position before the start encodes
        # hop count as a token in 1..6; it is part of the input, not the answer.
        x = [NODES + NODES * i + graph[i] for i in order] + [depth, start]
        cur, path = start, []
        for _ in range(max(depth, PASSES)):
            cur = graph[cur]
            path.append(cur)
        decoded = {int((t - NODES) // NODES): int((t - NODES) % NODES) for t in x[:-2]}
        other = x[-1]
        for _ in range(x[-2]):
            other = decoded[other]
        if other != path[depth - 1]:
            raise AssertionError("independent graph verifier mismatch")
        xs.append(x)
        ys.append(other)
        aux.append([path[min(k + 1, depth) - 1] for k in range(PASSES)])
        depths.append(depth)
        ids.append("graph:" + ",".join(map(str, graph)))
    return Data(torch.tensor(xs), torch.tensor(ys), torch.tensor(aux),
                torch.tensor(depths), tuple(ids))


def dataset():
    seen: set[tuple[int, ...]] = set()
    train = roots(3072, seen, 981000, 1, 3)
    dev = roots(192, seen, 981100, 1, 3)
    test = roots(192, seen, 981200, 1, 3)
    ood = roots(192, seen, 981300, 4, 6)
    assert len(seen) == sum(len(d.ids) for d in (train, dev, test, ood))
    return train, dev, test, ood


def supervised(core, d: Data, weights: Tensor | None = None) -> Tensor:
    out = core(d.x)
    final = out.logits[:, -1]
    nll = F.cross_entropy(final, d.y, reduction="none")
    if weights is not None:
        final_loss = verified_root_sft(nll, d.ids, torch.ones_like(d.y, dtype=torch.bool), weights)
    else:
        final_loss = nll.mean()
    aux = torch.stack([core.lens(s[:, -1]) for s in out.visit_outputs[:-1]], dim=1)
    aux_loss = F.cross_entropy(aux.reshape(-1, final.shape[-1]), d.visit_targets[:, :-1].reshape(-1))
    return final_loss + 0.25 * aux_loss


def sft_step(core, opt, d):
    loss = supervised(core, d)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(core.parameters(), 1.0)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def dense_scores(core, data):
    logits = core(data.x).logits[:, -1]
    correct = logits.argmax(-1).eq(data.y)
    return {"accuracy": float(correct.float().mean()),
            "nll": float(F.cross_entropy(logits, data.y)),
            "utility": float(correct.float().mean()) - float(COST[2]),
            "mean_visits": 3.0}


@torch.no_grad()
def bank(core, bpd, trainer, data):
    """Five legal actions, all measured on the current frozen core.

    The gate observes the first visit only. Depth-only CV uses the dense
    teacher; delayed BPD replaces the mask-action estimates with true
    full-continuation native component edits. No gold enters either qhat.
    """
    w = bpd.wrappers[SITE]
    order = (w.V.norm(dim=0) * w.U.norm(dim=1)).argsort(descending=True, stable=True).tolist()
    groups = [order[:8], order[8:16]]
    clean = trainer.run_clean_rollout(data.x)
    teacher = clean.readouts[PASSES - 1][:, -1].argmax(-1)
    logits = [clean.readouts[i][:, -1] for i in range(PASSES)]
    with bpd.intervene(SITE, groups[0], passes={VISIT}, mode="scale", scale=1.0):
        sham, _, _, _ = trainer.rollout_adapter(data.x, PASSES)
    sham_err = float((sham[PASSES - 1] - clean.readouts[PASSES - 1]).abs().max())
    if sham_err > 1e-5:
        raise AssertionError("identity sham mismatch")
    for group in groups:
        with bpd.intervene(SITE, group, passes={VISIT}, mode="ablate"):
            altered, _, _, _ = trainer.rollout_adapter(data.x, PASSES)
        if float((altered[VISIT - 1] - clean.readouts[VISIT - 1]).abs().max()) > 1e-6:
            raise AssertionError("future intervention changed gate input")
        logits.append(altered[PASSES - 1][:, -1])
    all_logits = torch.stack(logits, dim=1)
    q = all_logits.softmax(-1).gather(2, teacher[:, None, None].expand(-1, len(DEPTHS), 1)).squeeze(-1)
    q = q - COST
    depth_q = q.clone()
    depth_q[:, 3:] = depth_q[:, 2:3]
    reward = all_logits.argmax(-1).eq(data.y[:, None]).float() - COST
    prefix = core(data.x, depth_visits=1).visit_outputs[-1][:, -1]
    # Root weighting is causal fragility of the teacher, detached from updates.
    fragility = (q[:, 2:3] - q[:, 3:]).clamp_min(0).mean(-1)
    weight = (1 + fragility / (fragility.mean() + 1e-4)).clamp(0.5, 2)
    return {"checkpoint": model_digest(core), "prefix": prefix,
            "delayed": q, "depth_cv": depth_q, "rewards": reward, "weights": weight,
            "groups": groups, "sham_error": sham_err,
            "root_count": len(data.ids), "diagnostic_site_rollouts": 4,
            "diagnostic_row_visits": 13 * len(data.ids)}


def q_for(arm, b, perm):
    if arm == "scalar":
        return torch.full_like(b["delayed"], 0.5)
    if arm == "depth_cv":
        return b["depth_cv"]
    if arm == "shuffled":
        return b["depth_cv"] + (b["delayed"] - b["depth_cv"])[perm]
    return b["delayed"]


def variance(q, reward):
    # Exact conditional logit-gradient variance at the shared uniform policy.
    q, reward = q.double(), reward.double()
    p = torch.full_like(q, 1 / q.shape[-1])
    eye = torch.eye(q.shape[-1], dtype=q.dtype)
    target = p * (reward - (p * reward).sum(-1, keepdim=True))
    g = (reward - q)[:, :, None] * (eye[None] - p[:, None])
    g += (p * (q - (p * q).sum(-1, keepdim=True)))[:, None]
    err = float((g.mean(1) - target).abs().max())
    if err > 1e-12:
        raise AssertionError("biased action control variate")
    return float((g - target[:, None]).square().sum(-1).mean())


@torch.no_grad()
def policy_scores(gate, b, data):
    a = gate(b["prefix"]).argmax(-1)
    r = b["rewards"].gather(1, a[:, None]).squeeze(1)
    correct = r + COST[a] > 0.5
    return {"accuracy": float(correct.float().mean()), "utility": float(r.mean()),
            "mean_visits": float(torch.tensor(DEPTHS)[a].float().mean()),
            "action_counts": torch.bincount(a, minlength=len(DEPTHS)).tolist(),
            "dense_utility": float(b["rewards"][:, 2].mean()),
            "oracle_utility": float(b["rewards"].max(-1).values.mean()),
            "mask_fraction": float(a.ge(3).float().mean()),
            "accuracy_by_depth": {str(int(k)): float(correct[data.depth == k].float().mean())
                                  for k in data.depth.unique()}}


def qualified(receipt):
    return (math.isfinite(receipt["relative_weight_residual"])
            and receipt["relative_weight_residual"] <= 0.10
            and math.isfinite(receipt["development_reconstruction"]["final_kl"])
            and receipt["development_reconstruction"]["final_kl"] <= 0.50)


def refresh(core, train, dev, seed):
    start = time.process_time()
    before = model_digest(core)
    torch.manual_seed(seed)
    bpd, trainer, fit = fit_bpd(core, train.x, dev.x, FACTOR_STEPS, seed)
    if before != model_digest(core):
        raise AssertionError("native factor refresh mutated live core")
    metrics = {k: v for k, v in fit.items() if k != "factor_fit_history"}
    metrics.update({"core_sha256": before, "factor_sha256": model_digest(bpd),
                    "fit_cpu_seconds": time.process_time() - start,
                    "factor_optimizer_steps": FACTOR_STEPS})
    return bpd, trainer, fit, metrics


def gate_arm(initial, train, dev, test, ood, seed, arm, cycle_indices):
    core = copy.deepcopy(initial).eval()
    gate = nn.Linear(WIDTH, len(DEPTHS))
    nn.init.zeros_(gate.weight)
    nn.init.zeros_(gate.bias)
    gopt = torch.optim.AdamW(gate.parameters(), lr=0.01)
    opt = torch.optim.AdamW([{"params": core.parameters(), "lr": 0.0003},
                             {"params": gate.parameters(), "lr": 0.003}])
    # All gate arms receive identical batches and random draw streams.
    records = []
    start = time.process_time()
    for epoch, index in enumerate(cycle_indices):
        d = train.take(index)
        bpd, trainer, fit, meta = refresh(core, train, dev, seed + 5000 + epoch)
        if not qualified(fit):
            return {"arm": arm, "status": "HOLD_refresh", "cycles": records,
                    "failed_refresh": meta, "train_cpu_seconds": time.process_time() - start}
        bstart = time.process_time()
        b = bank(core, bpd, trainer, d)
        bank_seconds = time.process_time() - bstart
        perm = torch.randperm(len(d.ids), generator=torch.Generator().manual_seed(seed + 6000 + epoch))
        q = q_for(arm, b, perm)
        common_variance = {a: variance(q_for(a, b, perm), b["rewards"])
                           for a in ("scalar", "depth_cv", "delayed", "shuffled")}
        g = torch.Generator().manual_seed(seed + 7000 + epoch)
        for _ in range(GATE_STEPS):
            ix = torch.randint(len(d.ids), (BATCH,), generator=g)
            z = gate(b["prefix"][ix])
            a = torch.multinomial(z.detach().softmax(-1), 1, generator=g).squeeze(1)
            r = b["rewards"][ix].gather(1, a[:, None]).squeeze(1)
            loss = causal_policy_loss(z, a, r, q[ix])
            gopt.zero_grad(set_to_none=True)
            loss.backward()
            gopt.step()
        m = d.take(torch.arange(BATCH))
        weight = None
        if arm == "delayed_weight":
            weight = b["weights"][:BATCH]
        elif arm == "shuffled_weight":
            weight = b["weights"][perm][:BATCH]
        cb = CreditBank(b["checkpoint"], m.ids, q[:BATCH], b["rewards"][:BATCH])
        if meta["core_sha256"] != cb.checkpoint:
            raise AssertionError("factor/credit checkpoint mismatch")
        live = core(m.x, depth_visits=1).visit_outputs[-1][:, -1]
        update = one_core_step(core, gate, cb, m.ids, live, supervised(core, m, weight),
                               opt, g, beta=BETA)
        if records and records[-1]["update"]["after"] != update["before"]:
            raise AssertionError("checkpoint chain broke between refreshes")
        records.append({"cycle": epoch, "refresh": meta, "update": update,
                        "bank_cpu_seconds": bank_seconds, "bank_root_count": len(d.ids),
                        "group_indices": b["groups"], "sham_error": b["sham_error"],
                        "diagnostic_row_visits": b["diagnostic_row_visits"],
                        "conditional_variance": common_variance,
                        "weight_mean": float(weight.mean()) if weight is not None else 1.0,
                        "gate_only_updates": GATE_STEPS,
                        "sampled_return_reads": BATCH * (GATE_STEPS + 1)})
    train_cpu = time.process_time() - start
    # The last bank is stale after the last update. Refit once more for evaluation.
    estart = time.process_time()
    bpd, trainer, fit, meta = refresh(core, train, dev, seed + 5000 + len(cycle_indices))
    if not qualified(fit):
        return {"arm": arm, "status": "HOLD_final_refresh", "cycles": records,
                "failed_refresh": meta, "train_cpu_seconds": train_cpu}
    if meta["core_sha256"] != records[-1]["update"]["after"]:
        raise AssertionError("evaluation factor is not bound to final checkpoint")
    results = {}
    for name, d in (("test", test), ("ood", ood)):
        b = bank(core, bpd, trainer, d)
        results[name] = policy_scores(gate, b, d)
        results[name]["dense_accuracy"] = dense_scores(core, d)["accuracy"]
    return {"arm": arm, "status": "completed", "cycles": records, "final_refresh": meta,
            "results": results, "train_cpu_seconds": train_cpu,
            "eval_cpu_seconds": time.process_time() - estart,
            "core_optimizer_updates": len(records),
            "gate_optimizer_updates": len(records) * GATE_STEPS,
            "factor_refreshes_in_training": len(records),
            "final_core_sha256": model_digest(core)}


def sft_arm(initial, train, test, ood, seed, cycle_indices, cpu_budget=None):
    core = copy.deepcopy(initial).eval()
    opt = torch.optim.AdamW(core.parameters(), lr=0.0003)
    g = torch.Generator().manual_seed(seed + 8000)
    start = time.process_time()
    updates = 0
    for idx in cycle_indices:
        sft_step(core, opt, train.take(idx[:BATCH]))
        updates += 1
    if cpu_budget is not None:
        while time.process_time() - start < cpu_budget and updates < MAX_REINVEST_STEPS:
            idx = torch.randperm(len(train.ids), generator=g)[:BATCH]
            sft_step(core, opt, train.take(idx))
            updates += 1
    spent = time.process_time() - start
    return {"arm": "sft_equal" if cpu_budget is None else "sft_reinvest", "status": "completed",
            "core_optimizer_updates": updates, "train_cpu_seconds": spent,
            "target_cpu_seconds": cpu_budget, "hit_update_cap": updates == MAX_REINVEST_STEPS,
            "results": {"test": dense_scores(core, test), "ood": dense_scores(core, ood)},
            "final_core_sha256": model_digest(core)}


def run(checkout, seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    train, dev, test, ood = dataset()
    initial = load_decoder(checkout)
    opt = torch.optim.AdamW(initial.parameters(), lr=0.002, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 1000)
    start = time.process_time()
    for _ in range(WARM_STEPS):
        index = torch.randperm(len(train.ids), generator=rng)[:BATCH]
        sft_step(initial, opt, train.take(index))
    warm = dense_scores(initial, dev)
    warm_seconds = time.process_time() - start
    result = {"campaign": "BPD-LOOP-SLM-02", "seed": seed, "upstream": LOOPED_REVISION,
              "warmup_updates": WARM_STEPS, "warmup_cpu_seconds": warm_seconds,
              "warmup_dev": warm, "initial_sha256": model_digest(initial),
              "roots": {"train": len(train.ids), "dev": len(dev.ids),
                        "test": len(test.ids), "ood": len(ood.ids)}, "graph_overlap": 0,
              "registered": {"seeds": list(SEEDS), "cycles": CYCLES, "factor_steps": FACTOR_STEPS,
                             "gate_steps": GATE_STEPS, "competence_floor": COMPETENCE,
                             "action_depths": list(DEPTHS), "cost_per_visit": 0.025},
              "scope": "public synthetic graph-disjoint development, not pretrained Baby Goblin"}
    if warm["accuracy"] < COMPETENCE:
        return {**result, "status": "HOLD_core_competence", "arms": []}
    g = torch.Generator().manual_seed(seed + 2000)
    cycle_indices = [torch.randperm(len(train.ids), generator=g)[:BANK_ROOTS] for _ in range(CYCLES)]
    arms = []
    # Rotate order by seed to limit systematic process-order effects.
    offset = SEEDS.index(seed)
    names = ARM_NAMES[offset:] + ARM_NAMES[:offset]
    for arm in names:
        a = gate_arm(initial, train, dev, test, ood, seed, arm, cycle_indices)
        arms.append(a)
        print("ARM_SUMMARY=" + json.dumps({k: v for k, v in a.items()
                                            if k not in ("cycles", "final_refresh", "failed_refresh")}), flush=True)
    arms.append(sft_arm(initial, train, test, ood, seed, cycle_indices))
    delayed = next(a for a in arms if a["arm"] == "delayed")
    if delayed["status"] == "completed":
        arms.append(sft_arm(initial, train, test, ood, seed, cycle_indices, delayed["train_cpu_seconds"]))
    result["arms"] = arms
    result["status"] = "completed" if all(a["status"] == "completed" for a in arms) else "HOLD_partial"
    return result


def compact(result):
    out = {k: v for k, v in result.items() if k != "arms"}
    arms = []
    for a in result["arms"]:
        row = {k: v for k, v in a.items() if k not in ("cycles", "final_refresh", "failed_refresh")}
        if a.get("cycles"):
            row["cycle_receipts"] = [
                {"cycle": c["cycle"], "before": c["update"]["before"], "after": c["update"]["after"],
                 "stale_rejected": c["update"]["stale_bank_rejected"],
                 "gradient_norm": c["update"]["gate_gradient_core_norm"],
                 "refresh_cpu": c["refresh"]["fit_cpu_seconds"],
                 "bank_cpu": c["bank_cpu_seconds"], "variance": c["conditional_variance"],
                 "weight_mean": c["weight_mean"]}
                for c in a["cycles"]]
        arms.append(row)
    return {**out, "arms": arms}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--looped-checkout", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    result = run(a.looped_checkout, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print("REFRESH_SUMMARY=" + json.dumps(compact(result)), flush=True)


if __name__ == "__main__":
    main()
