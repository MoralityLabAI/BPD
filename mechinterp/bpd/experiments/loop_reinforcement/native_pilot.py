"""Native BPDTrainer qualification and frozen-credit shared-core policy update.

CPU-only synthetic pointer chase. No proprietary model, external endpoint or sealed test data.
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mechinterp.bpd import BPDConfig, BPDModel, BPDTrainer, CIConfig
from mechinterp.bpd.adapters.looped_chase import LoopedChaseBPDAdapter, sample_pointer_chase_batch
from mechinterp.bpd.config import AdversaryConfig, NullCalibrationConfig
from mechinterp.loopscope01.scripts.loopscope_toy import LoopedChase
from .checkpoint_credit import CreditBank, model_digest, one_core_step
from .credit import causal_policy_loss

SITE = "core.0.fc2"
NODES = 8
PASSES = 3
VISIT = 1
WIDTH = 32
COMPONENTS = 32
ACTION_COST = (0.06, 0.045, 0.045)
ROOT_SEED = 294001


def root_key(tokens: Tensor) -> str:
    # Canonicalize the graph; edge presentation order cannot cross splits.
    edges = tokens[:2 * NODES].reshape(NODES, 2)
    perm = edges[edges[:, 0].argsort(), 1]
    return "".join(str(int(v)) for v in perm) + ":" + str(int(tokens[-1]))


def verified_roots(n: int, seen: set[str], seed: int) -> tuple[Tensor, Tensor, tuple[str, ...]]:
    xs, ys, ids = [], [], []
    attempt = 0
    while len(xs) < n:
        x, y = sample_pointer_chase_batch(
            n_nodes=NODES, batch_size=256, max_depth=PASSES, seed=seed + attempt
        )
        attempt += 1
        for a, b in zip(x, y, strict=True):
            key = root_key(a)
            if key in seen:
                continue
            # Independent deterministic verifier, rather than trusting generator targets.
            edges = a[:2 * NODES].reshape(NODES, 2)
            mapping = {int(src): int(dst) for src, dst in edges}
            cur = int(a[-1])
            hops = []
            for _ in range(PASSES):
                cur = mapping[cur]
                hops.append(cur)
            if hops != b.tolist():
                raise AssertionError("pointer-chase oracle mismatch")
            seen.add(key)
            xs.append(a)
            ys.append(b)
            ids.append(key)
            if len(xs) == n:
                break
    return torch.stack(xs), torch.stack(ys), tuple(ids)


def final_logits(model: LoopedChase, tokens: Tensor) -> Tensor:
    return model.readout(model(tokens, PASSES)[-1])


@torch.no_grad()
def accuracy(model: LoopedChase, tokens: Tensor, labels: Tensor) -> float:
    return float((final_logits(model, tokens).argmax(-1) == labels[:, -1]).float().mean())


def fit_core(seed: int, steps: int, x: Tensor, y: Tensor) -> tuple[LoopedChase, dict]:
    torch.manual_seed(seed)
    core = LoopedChase(NODES, d=WIDTH, layers=1, heads=4)
    opt = torch.optim.AdamW(core.parameters(), lr=0.002, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 11)
    losses = []
    for _ in range(steps):
        i = torch.randint(len(x), (32,), generator=rng)
        logits = core.readout(core(x[i], PASSES))
        loss = F.cross_entropy(logits.reshape(-1, NODES), y[i].T.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    return core.eval(), {
        "optimizer_steps": steps, "first_loss": losses[0],
        "last_loss": losses[-1], "parameter_count": sum(p.numel() for p in core.parameters()),
    }


def fit_factors(core: LoopedChase, x: Tensor, steps: int, seed: int):
    # BPDModel freezes and wraps its target; it never receives the live core.
    frozen = copy.deepcopy(core).eval()
    dense_hash = model_digest(core)
    adapter = LoopedChaseBPDAdapter(frozen)
    cfg = BPDConfig(
        c_per_module={SITE: COMPONENTS}, n_passes=PASSES, n_steps=steps, batch_size=8,
        seq_len=NODES + 1, seed=seed, rollout_mode="closed_loop",
        faithfulness_warmup_steps=8, coeff_faith=1000.0, main_lr=0.001,
        ci=CIConfig(d_model=32, n_blocks=1, n_heads=4, mlp_hidden=64,
                    max_passes=PASSES, max_seq_len=NODES + 1),
        adversary=AdversaryConfig(inner_steps=1),
        null_calibration=NullCalibrationConfig(n_rotations_train=2, calibrate_every=0),
    )
    bpd = BPDModel(frozen, {SITE: COMPONENTS}, max_passes=PASSES, ablation=cfg.ablation)
    trainer = BPDTrainer(bpd, cfg, adapter.rollout, visible_dim=adapter.visible_dim,
                         prompt_dim=adapter.prompt_dim, device="cpu")
    clean = trainer.run_clean_rollout(x[:16])
    parity = float((clean.readouts[PASSES - 1][:, -1] - final_logits(core, x[:16])).abs().max().detach())
    if parity > 1e-5:
        raise AssertionError("native BPD clean forward parity failed")
    wrapper = bpd.wrappers[SITE]
    v0, u0 = wrapper.V.detach().clone(), wrapper.U.detach().clone()
    trainer.run_faithfulness_warmup()
    trainer.calibrate_baselines(x[:16])
    rng = torch.Generator().manual_seed(seed + 19)
    history = []
    for step in range(steps):
        i = torch.randint(len(x), (8,), generator=rng)
        history.append(asdict(trainer.train_step(x[i], step)))
    # Recalibrate final factor coordinates using only training data.
    wrapper.calibrated_passes.zero_()
    tolerances = trainer.calibrate_baselines(x[:32])
    residual = float((wrapper.weight_delta().norm() / wrapper.W_target.norm().clamp_min(1e-12)).detach())
    displacement = float((wrapper.V.detach() - v0).norm() + (wrapper.U.detach() - u0).norm())
    if displacement <= 0 or not torch.isfinite(wrapper.V).all() or not torch.isfinite(wrapper.U).all():
        raise AssertionError("BPD factors did not receive finite training updates")
    if dense_hash != model_digest(core):
        raise AssertionError("BPD fitting changed the live core")
    return bpd, trainer, {
        "source_checkpoint": dense_hash, "factor_checkpoint": model_digest(bpd),
        "clean_parity_max_abs": parity, "relative_weight_residual": residual,
        "factor_displacement": displacement, "bpd_optimizer_steps": steps,
        "pass_tolerances": tolerances, "history": history,
    }


@torch.no_grad()
def rollout_bank(core, bpd, trainer, x, y, ids):
    """The critic is teacher fidelity minus a fixed symbolic group cost.

    The exact verifier supplies each action return separately. All three actions
    are evaluated for this small offline pilot. Test banks are created only after
    gate fitting, and are used solely for evaluation.
    """
    adapter = trainer.rollout_adapter
    wrapper = bpd.wrappers[SITE]
    strength = wrapper.V.norm(dim=0) * wrapper.U.norm(dim=1)
    order = strength.argsort(descending=True, stable=True).tolist()
    groups = [order[:8], order[8:16]]
    clean = trainer.run_clean_rollout(x)
    teacher_now = clean.readouts[VISIT][:, -1].argmax(-1)
    teacher_end = clean.readouts[PASSES - 1][:, -1].argmax(-1)
    immediate, delayed, rewards = [], [], []
    costs = ACTION_COST
    # The identity intervention is a native, pass-specific sham.
    with bpd.intervene(SITE, groups[0], passes={VISIT}, mode="scale", scale=1.0):
        sham, _, _, _ = adapter(x, PASSES, 0, None)
    sham_error = float((sham[PASSES - 1] - clean.readouts[PASSES - 1]).abs().max())
    if sham_error > 1e-5:
        raise AssertionError("identity intervention changed the answer")
    for a in range(3):
        if a == 0:
            out = clean.readouts
        else:
            with bpd.intervene(SITE, groups[a - 1], passes={VISIT}, mode="ablate"):
                out, _, _, _ = adapter(x, PASSES, 0, None)
        earlier_error = float((out[VISIT - 1] - clean.readouts[VISIT - 1]).abs().max())
        if earlier_error > 1e-6:
            raise AssertionError("intervention changed pre-action output")
        now = out[VISIT][:, -1].softmax(-1)
        end = out[PASSES - 1][:, -1].softmax(-1)
        immediate.append(now.gather(1, teacher_now[:, None]).squeeze(1) - costs[a])
        delayed.append(end.gather(1, teacher_end[:, None]).squeeze(1) - costs[a])
        rewards.append((end.argmax(-1) == y[:, -1]).float() - costs[a])
    prefix = core(x, VISIT)[-1]
    return {
        "ids": ids, "checkpoint": model_digest(core), "prefix": prefix,
        "immediate": torch.stack(immediate, 1), "delayed": torch.stack(delayed, 1),
        "rewards": torch.stack(rewards, 1), "groups": groups, "sham_error": sham_error,
    }


def gradient_variance(q: Tensor, reward: Tensor) -> tuple[float, float]:
    """Exact categorical enumeration at the uniform initial policy."""
    p = torch.full_like(q, 1 / q.shape[1])
    eye = torch.eye(q.shape[1], dtype=q.dtype)
    target = p * (reward - (p * reward).sum(-1, keepdim=True))
    g = (reward - q)[:, :, None] * (eye[None] - p[:, None])
    g += (p * (q - (p * q).sum(-1, keepdim=True)))[:, None, :]
    error = (g.mean(1) - target).abs().max()
    variance = (g - target[:, None]).square().sum(-1).mean()
    return float(variance), float(error)


def fit_gate(bank, arm: str, steps: int, seed: int):
    torch.manual_seed(seed)
    gate = nn.Linear(WIDTH, 3)
    nn.init.zeros_(gate.weight)
    nn.init.zeros_(gate.bias)
    opt = torch.optim.AdamW(gate.parameters(), lr=0.01)
    rng = torch.Generator().manual_seed(seed + 29)
    q = bank["delayed"].clone()
    if arm == "scalar":
        q = torch.full_like(q, 0.5)
    elif arm == "immediate":
        q = bank["immediate"]
    elif arm == "shuffled":
        # Shuffle teacher fidelity across roots, retaining action costs.
        q = q[torch.randperm(len(q), generator=torch.Generator().manual_seed(seed + 31))]
    variance, error = gradient_variance(q, bank["rewards"])
    if error > 1e-6:
        raise AssertionError("categorical correction mismatch")
    for _ in range(steps):
        i = torch.randint(len(q), (32,), generator=rng)
        z = gate(bank["prefix"][i])
        a = torch.multinomial(z.detach().softmax(-1), 1, generator=rng).squeeze(1)
        r = bank["rewards"][i].gather(1, a[:, None]).squeeze(1)
        loss = causal_policy_loss(z, a, r, q[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return gate.eval(), {"arm": arm, "initial_gradient_variance": variance,
                         "max_estimator_bias": error, "sampled_verifier_returns": 32 * steps}


@torch.no_grad()
def evaluate_gate(gate, bank):
    a = gate(bank["prefix"]).argmax(-1)
    r = bank["rewards"].gather(1, a[:, None]).squeeze(1)
    return {"utility": float(r.mean()), "accuracy": float((r > 0).float().mean()),
            "dense_utility": float(bank["rewards"][:, 0].mean()),
            "oracle_utility": float(bank["rewards"].max(-1).values.mean()),
            "action_counts": torch.bincount(a, minlength=3).tolist()}


def run(seed: int, train_steps: int, factor_steps: int, gate_steps: int, roots: int) -> dict:
    start = time.perf_counter()
    torch.set_num_threads(2)
    seen = set()
    x, y, ids = verified_roots(roots, seen, ROOT_SEED)
    dx, dy, dids = verified_roots(128, seen, ROOT_SEED + 100000)
    tx, ty, tids = verified_roots(128, seen, ROOT_SEED + 200000)
    core, sft = fit_core(seed, train_steps, x, y)
    dev_accuracy = accuracy(core, dx, dy)
    result = {"campaign": "BPD-LOOP-RL-03", "seed": seed, "sft": sft,
              "dev_accuracy": dev_accuracy, "train_roots": len(ids), "dev_roots": len(dids),
              "test_roots": len(tids), "semantic_root_overlap": 0,
              "scope": "native synthetic pointer chase; fixed public roots; no native SLM claim"}
    if dev_accuracy < 0.50:
        return {**result, "status": "HOLD_core_competence", "wall_seconds": time.perf_counter() - start}
    bpd, trainer, fit_receipt = fit_factors(core, x, factor_steps, seed)
    result["factor_fit"] = fit_receipt
    metrics, _, _ = trainer.evaluate(dx[:16])
    result["factor_development_metrics"] = metrics
    if fit_receipt["relative_weight_residual"] > 0.10 or metrics["final_kl"] > 0.50:
        return {**result, "status": "HOLD_factor_fidelity", "wall_seconds": time.perf_counter() - start}
    train_bank = rollout_bank(core, bpd, trainer, x[:256], y[:256], ids[:256])
    gates = {arm: fit_gate(train_bank, arm, gate_steps, seed) for arm in
             ("scalar", "immediate", "delayed", "shuffled")}
    # One exact-checkpoint update per arm; no use of post-update stale BPD estimates.
    updates = {}
    for arm, (gate, _) in gates.items():
        live = copy.deepcopy(core)
        live_gate = copy.deepcopy(gate)
        m = 32
        q = train_bank["delayed"][:m]
        if arm == "scalar":
            q = torch.full_like(q, 0.5)
        elif arm == "immediate":
            q = train_bank["immediate"][:m]
        elif arm == "shuffled":
            q = train_bank["delayed"].roll(1, 0)[:m]
        cb = CreditBank(train_bank["checkpoint"], ids[:m], q, train_bank["rewards"][:m])
        opt = torch.optim.AdamW([*live.parameters(), *live_gate.parameters()], lr=1e-4)
        prefix = live(x[:m], VISIT)[-1]
        demo = F.cross_entropy(final_logits(live, x[:m]), y[:m, -1])
        updates[arm] = one_core_step(live, live_gate, cb, ids[:m], prefix, demo, opt,
                                     torch.Generator().manual_seed(seed + 42))
        updates[arm]["post_update_dev_accuracy"] = accuracy(live, dx, dy)
    result["joint_updates"] = updates
    test_bank = rollout_bank(core, bpd, trainer, tx, ty, tids)
    result["frozen_gate_results"] = {a: {**r, **evaluate_gate(g, test_bank)} for a, (g, r) in gates.items()}
    result["status"] = "development_completed"
    result["wall_seconds"] = time.perf_counter() - start
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--train-steps", type=int, default=1200)
    p.add_argument("--factor-steps", type=int, default=64)
    p.add_argument("--gate-steps", type=int, default=128)
    p.add_argument("--roots", type=int, default=2048)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.roots < 256 or min(a.train_steps, a.factor_steps, a.gate_steps) < 1:
        raise ValueError("require fresh output, >=256 roots and positive training steps")
    receipt = run(a.seed, a.train_steps, a.factor_steps, a.gate_steps, a.roots)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "factor_fit"}, indent=2))


if __name__ == "__main__":
    main()
