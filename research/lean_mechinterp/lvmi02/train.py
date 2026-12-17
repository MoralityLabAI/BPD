"""Deterministic CPU-only float64 STE trainer for LVMI02 integer transformers.

Trains:
- v1_causal_iit: clean trajectory loss over all 12 ops + Visit-1 narrow subspace
  auxiliary and interchange loss (Token 3 coords [0, 1]). Zero Visit-2 intervention loss.
- task_only: clean trajectory loss only (preserving the LVMI-01 clean-vs-intervention split).
Supports depth=3 (tied, untied) and depth=2 (tied 2-visit extrapolation diagnostic).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import platform
import sys
import time
from typing import Any

from model import (
    ARCHITECTURES,
    TREATMENTS,
    audit_torch_parity,
    build_torch_model,
    sha256_json,
    write_json,
)
from task import (
    OP_NAMES,
    SCALE,
    apply_op,
    apply_seq,
    embed_init,
    embed_op,
    state_xy,
)


def _source_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {
        name: hashlib.sha256((here / name).read_bytes()).hexdigest()
        for name in ("task.py", "model.py", "train.py")
    }


def train_model(
    architecture: str,
    treatment: str,
    seed: int,
    output_dir: str | Path,
    *,
    depth: int = 3,
    steps: int = 2400,
    learning_rate: float = 0.02,
    scale: int = SCALE,
    aux_weight: float = 1.0,
    iit_weight: float = 2.0,
    clean_batch_size: int = 128,
    v1_iit_batch_size: int = 96,
    gradient_clip_norm: float = 2.0,
    reversible_sample_prob: float = 0.85,
    phase: str = "development",
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if architecture not in ARCHITECTURES or treatment not in TREATMENTS:
        raise ValueError("unsupported architecture or treatment")
    if depth not in (2, 3) or (architecture == "untied" and depth != 3):
        raise ValueError("invalid depth for architecture")
    if type(seed) is not int or type(steps) is not int or steps < 1:
        raise ValueError("integer seed and positive steps required")

    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite nonempty training dir: {out}")
    out.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    model = build_torch_model(architecture, seed, scale=scale, depth=depth)
    initial = model.export()
    init_shared = {
        "block0": initial["blocks"][0],
        "head_weight": initial["head_weight"],
        "head_bias": initial["head_bias"],
        "scale": scale,
    }
    config = {
        "schema": "LVMI02/training-root/v1",
        "phase": phase,
        "architecture": architecture,
        "depth": depth,
        "treatment": treatment,
        "seed": seed,
        "steps": steps,
        "learning_rate": learning_rate,
        "optimizer": "AdamW",
        "lr_schedule": "cosine_to_0p05_lr",
        "weight_decay": 0.0,
        "gradient_clip_norm": gradient_clip_norm,
        "reversible_sample_prob": reversible_sample_prob,
        "scale": scale,
        "aux_weight": aux_weight if treatment == "v1_causal_iit" else 0.0,
        "iit_weight": iit_weight if treatment == "v1_causal_iit" else 0.0,
        "visit2_intervention_loss_weight": 0.0,
        "clean_batch_size": clean_batch_size,
        "v1_iit_batch_size": v1_iit_batch_size if treatment == "v1_causal_iit" else 0,
        "device": "cpu",
        "dtype": "float64",
        "torch_threads": 1,
        "deterministic_algorithms": True,
        "initialization_shared_sha256": sha256_json(init_shared),
        "initial_model_sha256": sha256_json(initial),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "source_sha256": _source_hashes(),
    }
    write_json(out / "config.json", config)
    write_json(out / "initial_model.json", initial)

    # Precompute integer embedding lookup tables (all 12 ops, all 8 init states, all 4 state_xy)
    init_table = torch.tensor(
        [embed_init(s0, nu, scale) for s0 in range(4) for nu in range(2)],
        dtype=torch.float64,
    )  # (8, 4, 8)
    op_table = torch.tensor([embed_op(op, scale) for op in OP_NAMES], dtype=torch.float64)  # (12, 8)
    xy_table = torch.tensor(
        [[state_xy(s, scale)[0] / scale, state_xy(s, scale)[1] / scale] for s in range(4)],
        dtype=torch.float64,
    )  # (4, 2)
    transition_table = torch.tensor(
        [[apply_op(s, op) for op in OP_NAMES] for s in range(4)],
        dtype=torch.long,
    )  # (4, 12)

    from task import OP_BY_NAME
    n_ops = len(OP_NAMES)
    n_rev = sum(1 for op in OP_NAMES if OP_BY_NAME[op].a != 0)
    n_rst = n_ops - n_rev
    op_probs = torch.tensor(
        [reversible_sample_prob / n_rev if OP_BY_NAME[op].a != 0 else (1.0 - reversible_sample_prob) / n_rst for op in OP_NAMES],
        dtype=torch.float64,
    )
    gen = torch.Generator().manual_seed(seed * 10007 + 31 + depth * 997)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=learning_rate * 0.05)
    history = []
    start = time.perf_counter()

    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True)

        # Clean batch (balanced reversible/reset sampling across all 12 ops)
        init_idx = torch.randint(0, 8, (clean_batch_size,), generator=gen)
        s0 = init_idx // 2
        ops = [torch.multinomial(op_probs, clean_batch_size, replacement=True, generator=gen) for _ in range(depth)]
        h0 = init_table[init_idx]
        op_embs = [op_table[o] for o in ops]

        h1 = model.step(h0, op_embs[0], 0)
        s1 = transition_table[s0, ops[0]]
        h_cur = h1
        s_cur = s1
        for v in range(1, depth):
            h_cur = model.step(h_cur, op_embs[v], v)
            s_cur = transition_table[s_cur, ops[v]]
        clean_logits = model.readout(h_cur) / scale
        task_loss = F.cross_entropy(clean_logits, s_cur)

        if treatment == "v1_causal_iit":
            aux_loss = F.mse_loss(h1[:, 3, 0:2] / scale, xy_table[s1])

            # Visit-1 narrow-subspace causal interchange batch (ZERO Visit-2 IIT!)
            b_init = torch.randint(0, 8, (v1_iit_batch_size,), generator=gen)
            d_init = torch.randint(0, 8, (v1_iit_batch_size,), generator=gen)
            b_op1 = torch.multinomial(op_probs, v1_iit_batch_size, replacement=True, generator=gen)
            d_op1 = torch.multinomial(op_probs, v1_iit_batch_size, replacement=True, generator=gen)
            suffix_ops = [torch.multinomial(op_probs, v1_iit_batch_size, replacement=True, generator=gen) for _ in range(depth - 1)]

            h1_base = model.step(init_table[b_init], op_table[b_op1], 0)
            h1_donor = model.step(init_table[d_init], op_table[d_op1], 0)
            s1_donor = transition_table[d_init // 2, d_op1]

            # Patch ONLY Token 3 coords [0, 1] without in-place mutation
            patched_t3 = torch.cat([h1_donor[:, 3, 0:2], h1_base[:, 3, 2:]], dim=-1)
            h_patch = torch.stack([h1_base[:, 0, :], h1_base[:, 1, :], h1_base[:, 2, :], patched_t3], dim=1)
            s_cf = s1_donor
            for idx_s, sop in enumerate(suffix_ops):
                h_patch = model.step(h_patch, op_table[sop], idx_s + 1)
                s_cf = transition_table[s_cf, sop]
            cf_logits = model.readout(h_patch) / scale
            iit_loss = F.cross_entropy(cf_logits, s_cf)
            loss = task_loss + aux_weight * aux_loss + iit_weight * iit_loss
        else:
            aux_loss = torch.zeros((), dtype=torch.float64)
            iit_loss = torch.zeros((), dtype=torch.float64)
            loss = task_loss

        if not torch.isfinite(loss):
            write_json(out / "failure.json", {"step": step, "reason": "nonfinite training loss"})
            raise RuntimeError("nonfinite training loss")

        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        scheduler.step()

        if step == 1 or step % 300 == 0 or step == steps:
            clean_acc = float((clean_logits.argmax(dim=-1) == s_cur).to(torch.float64).mean())
            history.append({
                "step": step,
                "loss": float(loss.detach()),
                "task_loss": float(task_loss.detach()),
                "aux_loss": float(aux_loss.detach()),
                "iit_loss": float(iit_loss.detach()),
                "clean_batch_acc": clean_acc,
                "grad_norm_before_clip": float(grad_norm),
            })

    elapsed = time.perf_counter() - start
    final_dir = out / "final"
    exported = model.export()
    parity = audit_torch_parity(model)
    if not parity["exact_equality"]:
        write_json(final_dir / "parity_failure.json", parity)
        raise RuntimeError("float64 STE forward diverged from exported integer model")

    write_json(final_dir / "model.json", exported)
    write_json(final_dir / "execution_parity.json", parity)
    write_json(final_dir / "continuous_parameters.json", {
        "schema": "LVMI02/continuous-training-parameters/v1",
        "step": steps,
        "parameters": model.continuous_state(),
    })
    write_json(out / "history.json", history)

    summary = {
        "schema": "LVMI02/training-summary/v1",
        "phase": phase,
        "architecture": architecture,
        "depth": depth,
        "treatment": treatment,
        "seed": seed,
        "steps": steps,
        "learning_rate": learning_rate,
        "iit_weight": config["iit_weight"],
        "aux_weight": config["aux_weight"],
        "parameter_count": config["parameter_count"],
        "model_sha256": sha256_json(exported),
        "initialization_shared_sha256": config["initialization_shared_sha256"],
        "parity_exact_equality": parity["exact_equality"],
        "parity_n_compared": parity["n_compared"],
        "max_integer_sum_bound": parity["max_sum_absolute_integer_products_or_terms"],
        "elapsed_seconds": elapsed,
        "final_loss": history[-1]["loss"],
        "final_clean_batch_acc": history[-1]["clean_batch_acc"],
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": "cpu",
        "cuda_used": False,
    }
    write_json(out / "summary.json", summary)
    return summary
