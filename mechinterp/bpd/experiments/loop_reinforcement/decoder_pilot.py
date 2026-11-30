"""BPD credit on the upstream LoopedDecoderLM using actual response-token SFT.

The task is a three-token verified pointer-chase trace. This is a tiny synthetic
causal LM, not a pretrained Baby Goblin checkpoint or a natural-language result.
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mechinterp.bpd import BPDConfig, BPDModel, BPDTrainer, CIConfig
from mechinterp.bpd.config import AdversaryConfig, NullCalibrationConfig
from .checkpoint_credit import CreditBank, model_digest, one_core_step
from .native_pilot import (
    ACTION_COST, COMPONENTS, NODES, PASSES, VISIT, WIDTH,
    evaluate_gate, fit_gate, verified_roots,
)

LOOPED_REVISION = "68eb6f1c2cca99809e83142f6802c429decb6d3a"
SITE = "blocks.0.mlp.2"
VOCAB = NODES + NODES * NODES + 1
DELIMITER = VOCAB - 1
PROMPT_LEN = NODES + 2
ROOT_SEED = 510901


def load_decoder(checkout: Path):
    import sys
    checkout = checkout.resolve()
    sha = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if sha != LOOPED_REVISION:
        raise ValueError("LoopedTransformers revision mismatch")
    subprocess.run(["git", "-C", str(checkout), "diff", "--quiet", "HEAD", "--", "research_gym", "lsa"],
                   check=True)
    sys.path.insert(0, str(checkout))
    from research_gym.neural.looped_decoder import LoopedDecoderLM
    model = LoopedDecoderLM(
        vocab_size=VOCAB, hidden_size=WIDTH, num_heads=4, physical_modules=1,
        expanded_visits=PASSES, tying="fully_tied", parameter_visits=frozenset(range(PASSES)),
        retained_state_edges=frozenset(range(PASSES - 1)), supervision_points=(PASSES - 1,),
        alpha=1.0, beta=1.0, normalization="pre", carry_policy="reset",
        module_word=(0,) * PASSES, use_sinusoidal_positions=True, attention="explicit",
        activation_checkpointing=False,
    )
    nn.init.normal_(model.embedding.weight, std=WIDTH ** -0.5)
    return model


def pack_prompt(x: Tensor) -> Tensor:
    edges = x[:, :2 * NODES].reshape(len(x), NODES, 2)
    edge_token = NODES + edges[:, :, 0] * NODES + edges[:, :, 1]
    sep = torch.full((len(x), 1), DELIMITER, dtype=torch.long)
    return torch.cat((edge_token, sep, x[:, -1:]), dim=1)


def response_loss(model, prompt: Tensor, answer: Tensor) -> Tensor:
    """True causal next-token NLL on answer tokens only (not the prompt)."""
    tokens = torch.cat((prompt, answer[:, :-1]), dim=1)
    logits = model(tokens).logits[:, PROMPT_LEN - 1:]
    if logits.shape[:2] != answer.shape:
        raise AssertionError("response-mask alignment failure")
    return F.cross_entropy(logits.reshape(-1, VOCAB), answer.reshape(-1))


@torch.no_grad()
def complete(model, prompt: Tensor, first: Tensor | None = None) -> Tensor:
    tokens = prompt
    for step in range(PASSES):
        token = first if step == 0 and first is not None else model(tokens).logits[:, -1].argmax(-1)
        tokens = torch.cat((tokens, token[:, None]), dim=1)
    return tokens[:, PROMPT_LEN:]


@torch.no_grad()
def score(model, x, y):
    result = complete(model, x)
    return {"exact_trace": float(result.eq(y).all(-1).float().mean()),
            "final_answer": float(result[:, -1].eq(y[:, -1]).float().mean()),
            "response_nll": float(response_loss(model, x, y))}


class DecoderRollout:
    def __init__(self, model):
        self.model = model

    def __call__(self, batch, n_passes, pass_offset=0, init_state=None):
        if pass_offset or init_state is not None:
            raise ValueError("closed-loop adapter only")
        output = self.model(batch, depth_visits=n_passes)
        if len(output.visit_outputs) != n_passes:
            raise ValueError("unexpected visit count")
        states = dict(enumerate(output.visit_outputs))
        reads = {i: self.model.lens(state[:, -1:]) for i, state in states.items()}
        return reads, states, None, None


def fit_bpd(core, prompt, dev, steps, seed):
    frozen = copy.deepcopy(core).eval()
    adapter = DecoderRollout(frozen)
    cfg = BPDConfig(
        c_per_module={SITE: COMPONENTS}, n_passes=PASSES, n_steps=steps,
        batch_size=8, seq_len=PROMPT_LEN, seed=seed, rollout_mode="closed_loop",
        faithfulness_warmup_steps=8, coeff_faith=1000.0, main_lr=0.001,
        ci=CIConfig(d_model=32, n_blocks=1, n_heads=4, mlp_hidden=64,
                    max_passes=PASSES, max_seq_len=PROMPT_LEN),
        adversary=AdversaryConfig(inner_steps=1),
        null_calibration=NullCalibrationConfig(n_rotations_train=2, calibrate_every=0),
    )
    bpd = BPDModel(frozen, cfg.c_per_module, max_passes=PASSES, ablation=cfg.ablation)
    trainer = BPDTrainer(bpd, cfg, adapter, device="cpu")
    clean = trainer.run_clean_rollout(prompt[:16])
    parity = float((clean.readouts[PASSES - 1][:, -1] - core(prompt[:16]).logits[:, -1]).abs().max().detach())
    if parity > 1e-5:
        raise AssertionError("BPD wrapping changed the clean logits")
    wrapper = bpd.wrappers[SITE]
    v0, u0 = wrapper.V.detach().clone(), wrapper.U.detach().clone()
    trainer.run_faithfulness_warmup()
    trainer.calibrate_baselines(prompt[:16])
    rng = torch.Generator().manual_seed(seed + 7)
    history = []
    for step in range(steps):
        idx = torch.randint(len(prompt), (8,), generator=rng)
        history.append(asdict(trainer.train_step(prompt[idx], step)))
    wrapper.calibrated_passes.zero_()
    tolerances = trainer.calibrate_baselines(prompt[:32])
    metrics, _, _ = trainer.evaluate(dev[:16])
    displacement = float((wrapper.V.detach() - v0).norm() + (wrapper.U.detach() - u0).norm())
    residual = float((wrapper.weight_delta().norm() / wrapper.W_target.norm().clamp_min(1e-12)).detach())
    if displacement <= 0:
        raise AssertionError("no learned factor change")
    return bpd, trainer, {"clean_parity_max_abs": parity, "factor_displacement": displacement,
                          "relative_weight_residual": residual, "pass_tolerances": tolerances,
                          "factor_fit_history": history, "development_reconstruction": metrics}


@torch.no_grad()
def bank(core, bpd, trainer, x, y, ids):
    """Only the first answer token receives the chosen recurrent intervention.

    The remainder is generated autoregressively by the original dense model.
    The verifier scores the full generated response, not teacher-forced tokens.
    BPD estimates use clean first-token fidelity; they never see the answer.
    """
    w = bpd.wrappers[SITE]
    order = (w.V.norm(dim=0) * w.U.norm(dim=1)).argsort(descending=True, stable=True).tolist()
    groups = [order[:8], order[8:16]]
    clean = trainer.run_clean_rollout(x)
    adapter = trainer.rollout_adapter
    teacher_now = clean.readouts[VISIT][:, -1].argmax(-1)
    teacher_end = clean.readouts[PASSES - 1][:, -1].argmax(-1)
    with bpd.intervene(SITE, groups[0], passes={VISIT}, mode="scale", scale=1.0):
        sham, _, _, _ = adapter(x, PASSES)
    sham_error = float((sham[PASSES - 1] - clean.readouts[PASSES - 1]).abs().max())
    if sham_error > 1e-5:
        raise AssertionError("sham changed clean logits")
    immediate, delayed, rewards = [], [], []
    for a in range(3):
        if a == 0:
            out = clean.readouts
        else:
            with bpd.intervene(SITE, groups[a - 1], passes={VISIT}, mode="ablate"):
                out, _, _, _ = adapter(x, PASSES)
        if float((out[VISIT - 1] - clean.readouts[VISIT - 1]).abs().max()) > 1e-6:
            raise AssertionError("intervention changed pre-action output")
        now = out[VISIT][:, -1].softmax(-1)
        end = out[PASSES - 1][:, -1].softmax(-1)
        first = end.argmax(-1)
        trace = complete(core, x, first=first)
        immediate.append(now.gather(1, teacher_now[:, None]).squeeze(1) - ACTION_COST[a])
        delayed.append(end.gather(1, teacher_end[:, None]).squeeze(1) - ACTION_COST[a])
        rewards.append(trace.eq(y).all(-1).float() - ACTION_COST[a])
    prefix = core(x, depth_visits=VISIT).visit_outputs[-1][:, -1]
    return {"ids": ids, "checkpoint": model_digest(core), "prefix": prefix,
            "immediate": torch.stack(immediate, 1), "delayed": torch.stack(delayed, 1),
            "rewards": torch.stack(rewards, 1), "groups": groups, "sham_error": sham_error}


def run(checkout, seed, steps, factor_steps):
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    seen = set()
    x0, y, ids = verified_roots(2048, seen, ROOT_SEED)
    dx0, dy, dids = verified_roots(128, seen, ROOT_SEED + 100000)
    tx0, ty, tids = verified_roots(128, seen, ROOT_SEED + 200000)
    x, dx, tx = map(pack_prompt, (x0, dx0, tx0))
    core = load_decoder(checkout)
    opt = torch.optim.AdamW(core.parameters(), lr=0.002, weight_decay=0.01)
    rng = torch.Generator().manual_seed(seed + 9)
    losses = []
    for _ in range(steps):
        i = torch.randint(len(x), (32,), generator=rng)
        loss = response_loss(core, x[i], y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.detach()))
    core.eval()
    dev = score(core, dx, dy)
    result = {
        "campaign": "BPD-LOOP-SLM-01", "seed": seed, "looped_revision": LOOPED_REVISION,
        "parameters": sum(p.numel() for p in core.parameters()), "sft_updates": steps,
        "response_tokens": steps * 32 * PASSES, "first_loss": losses[0], "last_loss": losses[-1],
        "dev": dev, "roots": [len(ids), len(dids), len(tids)], "semantic_root_overlap": 0,
        "scope": "synthetic causal-token SLM, response-only SFT; public development roots; no pretrained LM",
    }
    if dev["exact_trace"] < 0.50:
        return {**result, "status": "HOLD_core_competence"}
    bpd, trainer, receipt = fit_bpd(core, x, dx, factor_steps, seed)
    result["factor_fit"] = receipt
    if receipt["relative_weight_residual"] > 0.10 or receipt["development_reconstruction"]["final_kl"] > 0.50:
        return {**result, "status": "HOLD_factor_fidelity"}
    training = bank(core, bpd, trainer, x[:256], y[:256], ids[:256])
    arms = ("scalar", "immediate", "delayed", "shuffled")
    gates = {a: fit_gate(training, a, 128, seed) for a in arms}
    updates = {}
    for a, (gate, _) in gates.items():
        live, live_gate = copy.deepcopy(core), copy.deepcopy(gate)
        q = training["delayed"][:32]
        if a == "scalar":
            q = torch.full_like(q, 0.5)
        elif a == "immediate":
            q = training["immediate"][:32]
        elif a == "shuffled":
            q = training["delayed"].roll(1, 0)[:32]
        cb = CreditBank(training["checkpoint"], ids[:32], q, training["rewards"][:32])
        opt = torch.optim.AdamW([*live.parameters(), *live_gate.parameters()], lr=1e-4)
        prefix = live(x[:32], depth_visits=VISIT).visit_outputs[-1][:, -1]
        demo = response_loss(live, x[:32], y[:32])
        updates[a] = one_core_step(live, live_gate, cb, ids[:32], prefix, demo, opt,
                                   torch.Generator().manual_seed(seed + 42))
        updates[a]["post_update_dev"] = score(live, dx, dy)
    test = bank(core, bpd, trainer, tx, ty, tids)
    result["joint_updates"] = updates
    result["frozen_gate_results"] = {a: {**r, **evaluate_gate(g, test)} for a, (g, r) in gates.items()}
    result["dense_test"] = score(core, tx, ty)
    result["status"] = "development_completed"
    result["wall_seconds"] = time.perf_counter() - started
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--looped-checkout", type=Path, required=True)
    p.add_argument("--seed", type=int, default=83)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--factor-steps", type=int, default=64)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or min(a.steps, a.factor_steps) < 1:
        raise ValueError("fresh output and positive budgets required")
    result = run(a.looped_checkout, a.seed, a.steps, a.factor_steps)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print("SLM_SUMMARY=" + json.dumps({k: v for k, v in result.items() if k != "factor_fit"}), flush=True)


if __name__ == "__main__":
    main()
