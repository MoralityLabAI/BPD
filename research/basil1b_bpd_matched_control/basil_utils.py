"""Self-contained Basil-1B block-diffusion utilities & deterministic task generators for research/basil1b-bpd-matched-control.

Eliminates any dependency on unmerged research branches so this bundle runs cleanly from `main`.
"""
from __future__ import annotations

import random
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .benchmarks import ensure_paths

ensure_paths()

from datagoblin.research.basil_gauntlet import GauntletTask  # noqa: E402
from mechinterp.basil_loopscope.runtime import import_basil_core  # noqa: E402


def build_block_diffusion_mask(seq_len: int, block_size: int, device: torch.device) -> torch.Tensor:
    """Exact `(1, 1, 2*S, 2*S)` boolean mask matching Basil-1B's native block diffusion."""
    assert seq_len % block_size == 0, f"seq_len {seq_len} not multiple of block_size {block_size}"
    b = torch.arange(seq_len, device=device) // block_size
    m_x0_x0 = b[:, None] >= b[None, :]
    m_x0_xt = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
    m_xt_x0 = b[:, None] > b[None, :]
    m_xt_xt = b[:, None] == b[None, :]
    top = torch.cat([m_x0_x0, m_x0_xt], dim=1)
    bot = torch.cat([m_xt_x0, m_xt_xt], dim=1)
    return torch.cat([top, bot], dim=0)[None, None]


def prepare_sft_example(
    tok,
    prompt: str,
    reasoning: str,
    answer: str,
    *,
    block_size: int = 32,
    think: bool = True,
    max_total_len: int = 256,
) -> dict[str, Any]:
    """Format one SFT example using Basil's exact `format_sft`, right-padded to a block boundary."""
    _, _, formatting = import_basil_core()
    doc = formatting.format_sft(
        tok, prompt, reasoning if think else "", answer, align_block=block_size, drop=not think
    )
    tokens = list(doc.tokens)
    labels = list(doc.labels)
    if len(tokens) > max_total_len:
        tokens = tokens[:max_total_len]
        labels = labels[:max_total_len]
        tokens[-1] = tok.ids["im_end"]
        labels[-1] = tok.ids["im_end"]
    rem = (-len(tokens)) % block_size
    if rem > 0:
        tokens.extend([tok.pad_id] * rem)
        labels.extend([tok.pad_id] * rem)
    return {
        "tokens": tokens,
        "labels": labels,
        "seq_len": len(tokens),
        "n_blocks": len(tokens) // block_size,
        "n_scored": sum(1 for x in labels if x != formatting.IGNORE_INDEX),
    }


def sample_corrupted_batch(
    example: dict[str, Any],
    vocab_size: int,
    block_size: int,
    noise_module,
    rng_gen: torch.Generator,
    device: torch.device,
    *,
    t_min: float = 0.05,
    t_max: float = 0.99,
    t_center: float | None = None,
    t_jitter: float = 0.08,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create one (x0, labels, t_blocks, xt) uniform-diffusion sample on `device`."""
    x0 = torch.tensor([example["tokens"]], dtype=torch.long, device=device)
    labels = torch.tensor([example["labels"]], dtype=torch.long, device=device)
    n_blocks = example["n_blocks"]
    if t_center is not None:
        lo = max(t_min, float(t_center) - float(t_jitter))
        hi = min(t_max, float(t_center) + float(t_jitter))
    else:
        lo, hi = t_min, t_max
    u = torch.rand((1, n_blocks), generator=rng_gen, device=device, dtype=torch.float32)
    t_blocks = lo + (hi - lo) * u
    alpha_b = noise_module.alpha_t(t_blocks)  # (1, n_blocks)
    alpha_tok = alpha_b.repeat_interleave(block_size, dim=1)  # (1, S)
    keep = torch.rand(x0.shape, generator=rng_gen, device=device, dtype=torch.float32) < alpha_tok
    keep = keep | (labels == -100)  # never corrupt prompt context tokens
    rand_toks = torch.randint(0, vocab_size, x0.shape, generator=rng_gen, device=device, dtype=torch.long)
    xt = torch.where(keep, x0, rand_toks)
    return x0, labels, t_blocks, xt


def backbone_forward_checkpointed(
    backbone: nn.Module,
    hidden: torch.Tensor,
    positions: torch.Tensor,
    cond: torch.Tensor,
    attn_mask: torch.Tensor,
    cond_index: torch.Tensor,
    *,
    n_loops: int = 4,
    use_checkpoint: bool = True,
    noise_seed: int | None = None,
    return_latent: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of `DiTBackbone.forward` (uncached packed path) with activation checkpointing."""
    rotary_cos_sin = backbone.rotary_emb(positions, dtype=hidden.dtype)
    schedule, n_loops_eff = backbone._schedule(n_loops)
    base_cond = None if cond is None else F.silu(cond)
    loop_conds = backbone._loop_conditioning(cond, n_loops_eff)
    write_src = hidden if backbone.loop_injection == "embed" else None

    gen = None
    if noise_seed is not None:
        gen = torch.Generator(device=hidden.device).manual_seed(int(noise_seed))

    for index, iteration in schedule:
        if iteration is None:
            c = base_cond
        else:
            if backbone.loop_write is not None and index == backbone.loop_layers[0]:
                if write_src is None:
                    write_src = hidden
                if iteration == 0 and backbone.loop_state_init == "noise":
                    s0 = (
                        torch.randn(hidden.shape, dtype=hidden.dtype, device=hidden.device, generator=gen)
                        if gen is not None
                        else torch.randn_like(hidden)
                    )
                    hidden = s0 * (backbone.hidden_size ** -0.5)
                hidden = backbone.loop_write(hidden, write_src)
            c = base_cond if loop_conds is None else loop_conds[iteration]

        blk = backbone.layers[str(index)]
        if use_checkpoint and (hidden.requires_grad or any(p.requires_grad for p in blk.parameters())):
            def _run_blk(h_in, c_in, blk_ref=blk, iter_ref=iteration):
                ao = getattr(blk_ref, "attn_out", None)
                if iter_ref is not None and ao is not None and hasattr(ao, "_explicit_tau"):
                    prev = ao._explicit_tau
                    ao._explicit_tau = int(iter_ref)
                    try:
                        return blk_ref(h_in, rotary_cos_sin, c=c_in, attn_mask=attn_mask, cond_index=cond_index)
                    finally:
                        ao._explicit_tau = prev
                return blk_ref(h_in, rotary_cos_sin, c=c_in, attn_mask=attn_mask, cond_index=cond_index)

            hidden = grad_checkpoint(_run_blk, hidden, c, use_reentrant=False)
        else:
            ao = getattr(blk, "attn_out", None)
            if iteration is not None and ao is not None and hasattr(ao, "_explicit_tau"):
                prev = ao._explicit_tau
                ao._explicit_tau = int(iteration)
                try:
                    hidden = blk(hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index)
                finally:
                    ao._explicit_tau = prev
            else:
                hidden = blk(hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index)

    out = backbone.norm(hidden, base_cond, cond_index)
    return (out, hidden) if return_latent else out


def make_storyworld_instance(idx: int, seed: int, *, split: str) -> tuple[GauntletTask, str, str]:
    settings = ("orbital relay", "harbor lock", "reactor valve", "archive vault", "glacier probe", "signal tower")
    distractors = (
        "The crew cheered loudly because the morning briefing looked optimistic.",
        "An outdated memo on the wall claimed approval had always been routine.",
        "Everyone in the corridor assumed launch clearance was already guaranteed.",
        "A supervisor remarked that delays would hurt morale.",
    )
    rng = random.Random(seed)
    setting = settings[idx % len(settings)]
    avail = rng.randint(2, 6)
    req = rng.randint(3, 7)
    safe = bool(rng.randint(0, 1))
    fresh = bool(rng.randint(0, 1))
    trace = [f"Init: avail={avail}, req={req}, safe={safe}, fresh={fresh}."]
    beats = [f"At the {setting}, initial status: available={avail}, required={req}, safety_approved={safe}, source_fresh={fresh}."]
    d1 = rng.randint(1, 3)
    avail += d1
    beats.append(f"Event 1: A supply transfer adds {d1} to available.")
    trace.append(f"E1: avail={avail}.")
    beats.append(f"Note: {distractors[idx % len(distractors)]}")
    if rng.random() < 0.5:
        d2 = rng.randint(1, 3)
        avail = max(0, avail - d2)
        beats.append(f"Event 2: Calibration consumes {d2} from available.")
        trace.append(f"E2: avail={avail}.")
    else:
        d2 = rng.randint(1, 2)
        req += d2
        beats.append(f"Event 2: New load increases required by {d2}.")
        trace.append(f"E2: req={req}.")
    if rng.random() < 0.5:
        safe = not safe
        beats.append(f"Event 3: Safety audit sets safety_approved to {safe}.")
        trace.append(f"E3: safe={safe}.")
    else:
        fresh = not fresh
        beats.append(f"Event 3: Telemetry check sets source_fresh to {fresh}.")
        trace.append(f"E3: fresh={fresh}.")
    if idx % 3 == 0:
        avail = req + 1
        safe = True
        fresh = True
        beats.append(f"Event 4: Emergency override sets available={avail}, safety_approved=True, source_fresh=True.")
        trace.append(f"E4: override avail={avail}, safe=True, fresh=True.")
    else:
        d4 = rng.randint(0, 2)
        avail += d4
        beats.append(f"Event 4: Reserve bank adds {d4} to available.")
        trace.append(f"E4: avail={avail}.")
    action = "deploy" if (avail >= req and safe and fresh) else "hold"
    trace.append(f"Final: avail={avail}, req={req}, safe={safe}, fresh={fresh} -> {action}.")
    prompt = (
        "\n".join(beats)
        + "\nRule: Action is `deploy` if and only if final available >= required AND safety_approved is True "
        "AND source_fresh is True; otherwise action is `hold`.\n"
        "Output ONLY \\boxed{deploy} or \\boxed{hold}."
    )
    task = GauntletTask(
        task_id=f"mc_story_{split}_{idx:03d}",
        domain="storyworld_hidden_state",
        split=split,
        root_index=idx,
        prompt=prompt,
        verifier_payload={"final_state": {"available": avail, "required": req, "safety_approved": safe, "source_fresh": fresh}, "gold_action": action},
        provenance={"generator": "basil1b_bpd_matched_control.storyworld.v1", "seed": seed},
        difficulty_tag=action,
    )
    return task, " ".join(trace), f"\\boxed{{{action}}}"


def make_fsm_instance(idx: int, seed: int, *, split: str) -> tuple[GauntletTask, str, str]:
    ops = ("add", "subtract", "multiply", "if_even_add")
    rng = random.Random(seed)
    init_val = rng.randint(1, 15)
    n_steps = 4 + (idx % 4)
    steps: list[dict[str, Any]] = []
    val = init_val
    lines = [f"Start with register x = {init_val}. Execute these steps in order:"]
    compact: list[str] = []
    for s_i in range(n_steps):
        op = ops[rng.randrange(len(ops))]
        operand = rng.randint(2, 4) if op == "multiply" else rng.randint(1, 9)
        steps.append({"op": op, "operand": operand})
        prev = val
        if op == "add":
            val += operand
            lines.append(f"{s_i + 1}. x = x + {operand}")
            compact.append(f"{prev}+{operand}={val}")
        elif op == "subtract":
            val -= operand
            lines.append(f"{s_i + 1}. x = x - {operand}")
            compact.append(f"{prev}-{operand}={val}")
        elif op == "multiply":
            val *= operand
            lines.append(f"{s_i + 1}. x = x * {operand}")
            compact.append(f"{prev}*{operand}={val}")
        else:
            if val % 2 == 0:
                val += operand
                compact.append(f"{prev}(even)+{operand}={val}")
            else:
                compact.append(f"{prev}(odd,keep)")
            lines.append(f"{s_i + 1}. if x is even, set x = x + {operand}; otherwise keep x unchanged")
    lines.append("Put the final integer value of x inside \\boxed{}.")
    prompt = "\n".join(lines)
    ans = ", ".join(compact) + f"\n\\boxed{{{val}}}"
    task = GauntletTask(
        task_id=f"mc_fsm_{split}_{idx:03d}_s{n_steps}",
        domain="algorithmic_fsm",
        split=split,
        root_index=idx,
        prompt=prompt,
        verifier_payload={"initial": init_val, "steps": steps, "final_x": val},
        provenance={"generator": "basil1b_bpd_matched_control.fsm.v1", "seed": seed},
        difficulty_tag=f"steps_{n_steps}",
    )
    return task, "", ans
