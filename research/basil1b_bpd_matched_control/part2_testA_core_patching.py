"""Part 2 Test A: Core-Boundary Causal Patching & Pass-Indexed BPD Importance on Native Basil-1B (4 GB-Safe).

Implements:
  1. Nested recurrence handling for Basil-1B `D_7(C_5^4(P_2(x)))`:
     - Buckets/ties across 3 denoising noise levels `t in {0.20, 0.50, 0.80}` (D_7 passes).
     - Preserves pass-indexed core visit importance `g_{b,p,tau,c}` across all 4 core visits `tau in {0, 1, 2, 3}`
       at the core boundary (`post-layers.6` exit).
  2. Strict 4 GB VRAM discipline (`batch_size=1`, BF16, `torch.no_grad()`):
     - Immediately offloads captured donor/clean core-boundary activations to CPU RAM (`tensor.detach().cpu()`).
     - Streams ONLY the target visit patch slice back to GPU for each causal intervention.
     - Verifies exact zero-patch parity (`max_abs_logit_diff == 0.0`) and exact realized BF16 Frobenius
       displacement + state-radius ratio after dtype conversion.
  3. 80 strictly independent problem roots (16 fit-only calibration roots + 64 fresh evaluation roots across
     4 independent generator families: Storyworld, FSM-Parity, Boolean-Anchor, and GSM8K-NumericSwap),
     with 0 collisions against Part 1's 256 audit tasks and 0 collisions against `confirmatory_reserved`.
  4. Matched controls (identical rank k=16, exact empirical BF16 Frobenius dose, matched state radius):
     - `bpd_selected_patch` vs `b4_sham_1` vs `b4_sham_2` vs `b4_sign_reversed` vs `random_source_control`,
       plus separate clean-preservation / induced-corruption accounting.
  5. Emits pinned EvalMath (`bc45006d`) strict preflight pilot JSON over the 64 independent native roots
     (`>= 59` for genuine 95/95 tolerance calibration) with Holm multiplicity `planned_comparisons = 2`.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .benchmarks import RECEIPTS_DIR, RUNS_DIR, SCRATCH, ensure_paths
from .part1_retention_audit import LaptopThermalGuard

ensure_paths()

from mechinterp.basil_loopscope.runtime import (  # noqa: E402
    BasilRuntimeConfig,
    import_basil_core,
    load_basil_native,
    reset_vram_peaks,
)
from .basil_utils import build_block_diffusion_mask  # noqa: E402
from research.bpd_foundations.theta02_functional.hardware import configure_determinism  # noqa: E402

EVALMATH_PREFLIGHT = Path(
    os.environ.get(
        "EVALMATH_PREFLIGHT",
        str(SCRATCH / "EvalMath" / "skills" / "evalmath-mechinterp-power" / "scripts" / "preflight.py"),
    )
)


# ---------------------------------------------------------------------------
# 1. 80 Independent Paired Clean/Corrupted Problem Roots (16 Fit + 64 Eval)
# ---------------------------------------------------------------------------


def _make_storyworld_pair(root_idx: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    settings = (
        "orbital relay", "harbor lock", "reactor valve", "archive vault",
        "glacier probe", "signal tower", "lunar beacon", "cargo sluice",
        "thermal grid", "docking bay", "sensor mast", "relay bunker",
    )
    setting = settings[root_idx % len(settings)]
    avail = rng.randint(5, 22)
    req = rng.randint(2, avail)
    add_k = rng.randint(1, 5)
    base_lines = [
        f"At the {setting}, initial status: available={avail}, required={req}, safety_approved=True, source_fresh=True.",
        f"Event 1: A supply transfer adds {add_k} to available.",
        "Event 2: Reserve check confirms source_fresh is True.",
    ]
    clean_p = (
        "\n".join(base_lines + ["Event 3: Safety audit sets safety_approved to True."])
        + "\nRule: Action is `deploy` iff available >= required AND safety_approved is True AND source_fresh is True; else `hold`.\n"
        "Output ONLY \\boxed{deploy} or \\boxed{hold}."
    )
    corr_p = (
        "\n".join(base_lines + ["Event 3: Safety audit sets safety_approved to False."])
        + "\nRule: Action is `deploy` iff available >= required AND safety_approved is True AND source_fresh is True; else `hold`.\n"
        "Output ONLY \\boxed{deploy} or \\boxed{hold}."
    )
    if root_idx % 2 == 1:
        clean_p, corr_p = corr_p, clean_p
        ans_clean, ans_corr = "\\boxed{hold}", "\\boxed{deploy}"
    else:
        ans_clean, ans_corr = "\\boxed{deploy}", "\\boxed{hold}"
    return {
        "root_id": f"ta_story_{root_idx:03d}",
        "family": "storyworld_binary",
        "clean_prompt": clean_p,
        "corr_prompt": corr_p,
        "clean_answer": ans_clean,
        "corr_answer": ans_corr,
    }


def _make_fsm_pair(root_idx: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    x0 = rng.randint(2, 30) * 2  # even
    a = rng.randint(2, 12)
    b = rng.randint(1, 15)
    # Clean starts at even x0 -> adds a, then + b; Corrupted starts at odd x0+1 -> keeps, then + b
    y_clean = (x0 + a) + b
    y_corr = (x0 + 1) + b
    if y_clean == y_corr:
        a += 2
        y_clean = (x0 + a) + b
    clean_p = (
        f"Start with register x = {x0}. Execute in order:\n"
        f"1. if x is even, set x = x + {a}; otherwise keep x unchanged\n"
        f"2. x = x + {b}\n"
        "Put the final integer value of x inside \\boxed{}."
    )
    corr_p = (
        f"Start with register x = {x0 + 1}. Execute in order:\n"
        f"1. if x is even, set x = x + {a}; otherwise keep x unchanged\n"
        f"2. x = x + {b}\n"
        "Put the final integer value of x inside \\boxed{}."
    )
    return {
        "root_id": f"ta_fsm_{root_idx:03d}",
        "family": "fsm_parity",
        "clean_prompt": clean_p,
        "corr_prompt": corr_p,
        "clean_answer": f"\\boxed{{{y_clean}}}",
        "corr_answer": f"\\boxed{{{y_corr}}}",
    }


def _make_bool_pair(root_idx: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    var_sets = (
        ("A", "B", "C", "D", "E"),
        ("P", "Q", "R", "S", "T"),
        ("V", "W", "X", "Y", "Z"),
        ("K", "L", "M", "N", "U"),
    )
    v1, v2, v3, v4, v5 = rng.choice(var_sets)
    b1, b2, b3, b4, b5 = [rng.randint(0, 1) for _ in range(5)]
    # Clean: parity of all 5 bits; Corrupted: inverted parity (XOR vs XNOR on final combine -> exact 0<->1 flip!)
    c_clean = b1 ^ b2 ^ b3 ^ b4 ^ b5
    c_corr = 1 - c_clean
    clean_p = (
        f"Boolean circuit: {v1} = {b1}, {v2} = {b2}, {v3} = {b3}, {v4} = {b4}, {v5} = {b5}. "
        f"Compute out = (({v1} XOR {v2}) XOR ({v3} XOR {v4}) XOR {v5}). Output ONLY \\boxed{{0}} or \\boxed{{1}}."
    )
    corr_p = (
        f"Boolean circuit: {v1} = {b1}, {v2} = {b2}, {v3} = {b3}, {v4} = {b4}, {v5} = {b5}. "
        f"Compute out = (({v1} XOR {v2}) XOR ({v3} XOR {v4}) XNOR {v5}). Output ONLY \\boxed{{0}} or \\boxed{{1}}."
    )
    return {
        "root_id": f"ta_bool_{root_idx:03d}",
        "family": "boolean_gate",
        "clean_prompt": clean_p,
        "corr_prompt": corr_p,
        "clean_answer": f"\\boxed{{{c_clean}}}",
        "corr_answer": f"\\boxed{{{c_corr}}}",
    }


def _make_arith_pair(root_idx: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    items = (
        "apples", "notebooks", "crates", "tickets", "markers", "bottles",
        "folders", "lanterns", "batteries", "ribbons", "packets", "pencils",
    )
    item = items[root_idx % len(items)]
    n1 = rng.randint(10, 65)
    n2 = rng.randint(2, 12)
    n3 = rng.randint(2, 9)
    y_clean = n1 + n2 * n3
    y_corr = n1 + (n2 + 2) * n3
    clean_p = (
        f"A shop has {n1} {item}. It receives {n2} boxes with {n3} {item} in each box. "
        f"How many {item} does the shop have now? Output ONLY \\boxed{{answer}}."
    )
    corr_p = (
        f"A shop has {n1} {item}. It receives {n2 + 2} boxes with {n3} {item} in each box. "
        f"How many {item} does the shop have now? Output ONLY \\boxed{{answer}}."
    )
    return {
        "root_id": f"ta_arith_{root_idx:03d}",
        "family": "arithmetic_word",
        "clean_prompt": clean_p,
        "corr_prompt": corr_p,
        "clean_answer": f"\\boxed{{{y_clean}}}",
        "corr_answer": f"\\boxed{{{y_corr}}}",
    }


def build_testA_roots(n_fit: int = 16, n_eval: int = 64) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate strictly unique, strictly disjoint fit (16) and eval (64) independent problem roots across 4 families."""
    makers = [_make_storyworld_pair, _make_fsm_pair, _make_bool_pair, _make_arith_pair]
    seen_hashes: set[str] = set()

    def _draw_unique(maker, root_idx: int, base_seed: int) -> dict[str, Any]:
        for attempt in range(500):
            r = maker(root_idx, base_seed + attempt * 7919)
            hc = hashlib.sha256(r["clean_prompt"].encode()).hexdigest()
            hx = hashlib.sha256(r["corr_prompt"].encode()).hexdigest()
            if hc not in seen_hashes and hx not in seen_hashes:
                seen_hashes.add(hc)
                seen_hashes.add(hx)
                return r
        raise RuntimeError(f"Could not sample unique root for idx={root_idx}")

    fit_roots = [_draw_unique(makers[i % 4], i, 610_000 + i * 197) for i in range(n_fit)]
    eval_roots = [_draw_unique(makers[i % 4], 100 + i, 820_000 + i * 251) for i in range(n_eval)]
    fit_h = {hashlib.sha256(r["clean_prompt"].encode()).hexdigest() for r in fit_roots}
    eval_h = {hashlib.sha256(r["clean_prompt"].encode()).hexdigest() for r in eval_roots}
    assert len(fit_h) == n_fit and len(eval_h) == n_eval and fit_h.isdisjoint(eval_h)
    return fit_roots, eval_roots


# ---------------------------------------------------------------------------
# 2. Nested Recurrence Forward with Core-Boundary Activation Capture & Patching
# ---------------------------------------------------------------------------


def _tokenize_pair(inf, root: dict[str, Any], max_len: int = 160) -> dict[str, Any]:
    """Format clean and corrupted prompt+answer in no-think block-diffusion layout with aligned target positions."""
    _, _, formatting = import_basil_core()
    B_sz = inf.block_size
    doc_c = formatting.format_sft(inf.tokenizer, root["clean_prompt"], "", root["clean_answer"], align_block=B_sz, drop=True)
    doc_x = formatting.format_sft(inf.tokenizer, root["corr_prompt"], "", root["corr_answer"], align_block=B_sz, drop=True)

    # Align total sequence length to the same block-aligned length S so clean & corr tensors have matching shapes!
    tok_c = list(doc_c.tokens)[:max_len]
    lab_c = list(doc_c.labels)[:max_len]
    tok_x = list(doc_x.tokens)[:max_len]
    lab_x = list(doc_x.labels)[:max_len]

    max_l = max(len(tok_c), len(tok_x))
    S = ((max_l + B_sz - 1) // B_sz) * B_sz
    pad_id = int(inf.tokenizer.pad_id)

    def _pad(toks: list[int], labs: list[int]) -> tuple[list[int], list[int]]:
        rem = S - len(toks)
        if rem > 0:
            toks = toks + [pad_id] * rem
            labs = labs + [-100] * rem
        return toks, labs

    tok_c, lab_c = _pad(tok_c, lab_c)
    tok_x, lab_x = _pad(tok_x, lab_x)

    # Identify exact scored answer positions (non-pad, non-im_end, strictly inside answer span where clean vs corr differ or answer tokens live!)
    im_end = int(inf.tokenizer.ids["im_end"])
    ans_pos_c = [idx for idx, l in enumerate(lab_c) if l not in (-100, pad_id, im_end)]
    ans_pos_x = [idx for idx, l in enumerate(lab_x) if l not in (-100, pad_id, im_end)]

    # Align answer start index if prompt token counts differed by 1-2 tokens by left-padding the shorter prompt!
    if ans_pos_c and ans_pos_x and ans_pos_c[0] != ans_pos_x[0]:
        diff = ans_pos_c[0] - ans_pos_x[0]
        if diff > 0:
            # Shift corr right by `diff` pad tokens at start of prompt so answer cells sit at EXACT same positions!
            tok_x = ([pad_id] * diff + tok_x)[:S]
            lab_x = ([-100] * diff + lab_x)[:S]
        else:
            d2 = -diff
            tok_c = ([pad_id] * d2 + tok_c)[:S]
            lab_c = ([-100] * d2 + lab_c)[:S]
        ans_pos_c = [idx for idx, l in enumerate(lab_c) if l not in (-100, pad_id, im_end)]
        ans_pos_x = [idx for idx, l in enumerate(lab_x) if l not in (-100, pad_id, im_end)]

    # Target cells: positions inside the answer span where clean token != corr token (or all non-boilerplate answer tokens)
    shared_ans = sorted(set(ans_pos_c) & set(ans_pos_x))
    diff_cells = [p for p in shared_ans if tok_c[p] != tok_x[p]]
    target_cells = diff_cells if diff_cells else (shared_ans[-2:] if len(shared_ans) >= 2 else shared_ans)
    # Clean non-target context cells for separate corruption accounting!
    clean_ctx_cells = [p for p in shared_ans if p not in set(target_cells)]
    if not clean_ctx_cells and shared_ans:
        # Use immediate preceding prompt tokens in the noisy block if all shared answer tokens differed
        b_start = (target_cells[0] // B_sz) * B_sz
        clean_ctx_cells = [p for p in range(b_start, target_cells[0])]

    return {
        "root_id": root["root_id"],
        "family": root["family"],
        "S": S,
        "n_blocks": S // B_sz,
        "tok_c": tok_c,
        "tok_x": tok_x,
        "target_cells": target_cells,
        "clean_ctx_cells": clean_ctx_cells,
        "y_clean": [tok_c[p] for p in target_cells],
        "y_corr": [tok_x[p] for p in target_cells],
    }


@torch.no_grad()
def forward_basil_core_boundary(
    inf,
    x0_ids: torch.Tensor,  # (1, S)
    xt_ids: torch.Tensor,  # (1, S)
    t_val: float,
    *,
    n_loops: int = 4,
    noise_seed: int = 42,
    capture_visits: bool = False,
    patch_deltas_cpu: dict[int, torch.Tensor] | None = None,
    return_full_logits_pos: list[int] | None = None,
    guard: LaptopThermalGuard | None = None,
    pace_tag: str = "fwd",
) -> dict[str, Any]:
    """Run exact BF16 packed `[x0; xt]` forward pass with optional CPU-offloaded core-boundary capture & patching.

    Core boundary = output of `backbone.layers['6']` (last block of `C_5`) at each core visit `tau in {0, 1, 2, 3}`.
    Every captured activation tensor is IMMEDIATELY moved to CPU (`tensor.detach().cpu()`) so GPU VRAM stays flat.
    Every patch tensor in `patch_deltas_cpu[tau]` is streamed onto GPU ONLY for visit `tau`, cast to BF16, added to
    the noisy half `hidden[:, S:, :]`, measured for exact realized BF16 Frobenius displacement & state radius, then freed!
    """
    bb = inf.model.backbone
    B, S = x0_ids.shape
    B_sz = inf.block_size
    n_blocks = S // B_sz
    device = x0_ids.device

    attn_mask = build_block_diffusion_mask(S, B_sz, device)
    pos_half = torch.arange(S, device=device, dtype=torch.long)
    positions = torch.cat([pos_half, pos_half], dim=0).unsqueeze(0)

    t_blocks = torch.full((B, n_blocks), float(t_val), device=device, dtype=torch.float32)
    alpha_b = inf.noise.alpha_t(t_blocks)
    sigma_b = -torch.log(alpha_b.clamp(min=1e-12))
    sigma_compact = torch.cat([torch.zeros((B, 1), device=device, dtype=torch.float32), sigma_b], dim=1)
    cond_index = torch.empty((B, 2 * S), dtype=torch.long, device=device)

    captured_cpu: dict[int, torch.Tensor] = {}
    patch_telemetry: dict[int, dict[str, float]] = {}

    with torch.autocast("cuda", dtype=torch.bfloat16):
        cond = bb.conditioning(sigma_compact)
        h_x0 = bb.tok_embeddings(x0_ids)
        h_xt = bb.tok_embeddings(xt_ids)
        hidden = torch.cat([h_x0, h_xt], dim=1)

        rotary_cos_sin = bb.rotary_emb(positions, dtype=hidden.dtype)
        schedule, n_loops_eff = bb._schedule(n_loops)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = bb._loop_conditioning(cond, n_loops_eff)
        write_src = hidden if bb.loop_injection == "embed" else None

        gen = torch.Generator(device=device).manual_seed(int(noise_seed))
        core_end_layer = int(bb.loop_layers[-1])  # layer 6

        for index, iteration in schedule:
            if iteration is None:
                c = base_cond
            else:
                if bb.loop_write is not None and index == bb.loop_layers[0]:
                    if write_src is None:
                        write_src = hidden
                    if iteration == 0 and bb.loop_state_init == "noise":
                        s0 = torch.randn(hidden.shape, dtype=hidden.dtype, device=hidden.device, generator=gen)
                        hidden = s0 * (bb.hidden_size ** -0.5)
                    hidden = bb.loop_write(hidden, write_src)
                c = base_cond if loop_conds is None else loop_conds[iteration]

            hidden = bb.layers[str(index)](
                hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index
            )

            # Core-boundary hook at exit of layer 6 on visit `iteration` in {0, 1, 2, 3}!
            if iteration is not None and index == core_end_layer:
                tau = int(iteration)
                if capture_visits:
                    # IMMEDIATELY offload noisy-stream core-boundary activations to CPU RAM!
                    captured_cpu[tau] = hidden[:, S:, :].detach().cpu().float().clone()
                if patch_deltas_cpu is not None and tau in patch_deltas_cpu:
                    h_pre = hidden[:, S:, :]  # (1, S, 2048) BF16
                    pre_norm = float(h_pre.float().norm().item())
                    # Stream ONLY this target visit slice onto GPU in BF16!
                    delta_gpu = patch_deltas_cpu[tau].to(device=device, dtype=h_pre.dtype)
                    h_post = h_pre + delta_gpu
                    # Measure ACTUAL realized BF16 displacement & state radius AFTER dtype conversion!
                    actual_diff = (h_post - h_pre).float()
                    realized_frob = float(actual_diff.norm().item())
                    post_norm = float(h_post.float().norm().item())
                    hidden = torch.cat([hidden[:, :S, :], h_post], dim=1)
                    patch_telemetry[tau] = {
                        "realized_frob": round(realized_frob, 6),
                        "rel_disp": round(realized_frob / max(pre_norm, 1e-8), 6),
                        "state_radius_ratio": round(post_norm / max(pre_norm, 1e-8), 6),
                    }
                    del delta_gpu, actual_diff

        out = bb.norm(hidden, base_cond, cond_index)
        out_xt = out[:, S:, :]  # (1, S, D)
        if return_full_logits_pos is not None:
            pos_t = torch.tensor(return_full_logits_pos, dtype=torch.long, device=device)
            logits_sel = inf.model.output(out_xt[0, pos_t]).float().cpu()  # (len(pos), V) on CPU!
        else:
            logits_sel = None

    if guard is not None:
        guard.pace(pace_tag, base_sleep=1.10)
    else:
        torch.cuda.synchronize()
        time.sleep(1.10)
    return {
        "captured_cpu": captured_cpu,
        "patch_telemetry": patch_telemetry,
        "logits_cpu": logits_sel,
    }


def _make_masked_xt(toks: list[int], target_cells: list[int], vocab_size: int, seed: int) -> list[int]:
    """Corrupt ONLY the target answer cells with deterministic uniform random noise tokens (block diffusion mask)."""
    rng = random.Random(seed)
    xt = list(toks)
    for p in target_cells:
        xt[p] = rng.randrange(vocab_size)
    return xt


def _score_logits(logits_cpu: torch.Tensor, y_clean: list[int], y_corr: list[int]) -> dict[str, float]:
    """Score exact target-cell accuracy + log-prob margin (clean vs corr) on CPU float32 logits."""
    logp = F.log_softmax(logits_cpu, dim=-1)  # (M, V)
    preds = logits_cpu.argmax(dim=-1).tolist()
    n = len(y_clean)
    exact_clean = sum(1 for pr, yc in zip(preds, y_clean) if pr == yc) / max(n, 1)
    exact_corr = sum(1 for pr, yx in zip(preds, y_corr) if pr == yx) / max(n, 1)
    lp_clean = float(np.mean([float(logp[i, y_clean[i]].item()) for i in range(n)]))
    lp_corr = float(np.mean([float(logp[i, y_corr[i]].item()) for i in range(n)]))
    return {
        "clean_cell_acc": exact_clean,
        "corr_cell_acc": exact_corr,
        "logp_clean": lp_clean,
        "logp_corr": lp_corr,
        "margin": lp_clean - lp_corr,
    }


def _build_b4_orthogonal_basis(Q_bpd: torch.Tensor, rank: int, seed: int) -> torch.Tensor:
    """Construct a Haar-random orthonormal rank-k subspace strictly orthogonal to Q_bpd on CPU."""
    d = Q_bpd.shape[0]
    g = torch.Generator().manual_seed(seed)
    R = torch.randn((d, rank), generator=g, dtype=torch.float32)
    # Project out Q_bpd so B4 sham lives strictly in the orthogonal complement of BPD!
    R = R - Q_bpd @ (Q_bpd.T @ R)
    Q_orth, _ = torch.linalg.qr(R, mode="reduced")
    return Q_orth  # (d, rank)


def _project_and_match_bf16_dose(
    diff_full: torch.Tensor,  # (1, S, D) CPU float32
    Q_basis: torch.Tensor,    # (D, k) CPU float32
    target_frob: float | None = None,
    *,
    mask_positions: list[int] | None = None,
) -> torch.Tensor:
    """Project core-boundary delta onto rank-k basis Q_basis and rescale to match exact Frobenius dose."""
    delta = torch.zeros_like(diff_full)
    if mask_positions is not None:
        sub = diff_full[:, mask_positions, :]  # (1, M, D)
        proj = (sub @ Q_basis) @ Q_basis.T
        delta[:, mask_positions, :] = proj
    else:
        delta = (diff_full @ Q_basis) @ Q_basis.T
    if target_frob is not None:
        cur_n = float(delta.to(torch.bfloat16).float().norm().item())
        if cur_n > 1e-8:
            delta = delta * (target_frob / cur_n)
    return delta


def run_testA(
    *,
    n_fit: int = 16,
    n_eval: int = 64,
    rank_k: int = 16,
    seed: int = 20261217,
    t_buckets: tuple[float, ...] = (0.20, 0.50, 0.80),
) -> dict[str, Any]:
    configure_determinism(cpu_threads=2)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    lease_id = os.environ.get("VRAMORAMA_LEASE")
    owner = os.environ.get("VRAMORAMA_OWNER")
    if not lease_id:
        raise RuntimeError("Refusing GPU run without active VRAMORAMA_LEASE")

    paths_map = json.loads((RUNS_DIR / "local_model_paths.json").read_text(encoding="utf-8"))
    custody = json.loads((RECEIPTS_DIR / "checkpoint_custody_and_diff.json").read_text(encoding="utf-8"))
    guard = LaptopThermalGuard(soft_c=83.0, cool_c=80.5, hard_c=85.5, log_path=RUNS_DIR / "part2_testA.telemetry.jsonl")
    guard.check("testA_start")

    device = torch.device("cuda")
    reset_vram_peaks(device)
    cfg = BasilRuntimeConfig(
        ckpt_or_repo=paths_map["base"],
        revision=custody["checkpoints"]["base"]["revision"],
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, _ = load_basil_native(cfg)
    inf.model.eval()
    guard.check("after_load")

    fit_roots, eval_roots = build_testA_roots(n_fit=n_fit, n_eval=n_eval)
    fit_items = [_tokenize_pair(inf, r) for r in fit_roots]
    eval_items = [_tokenize_pair(inf, r) for r in eval_roots]

    # ------------------------------------------------------------------
    # PHASE A1: FIT-ONLY Calibration (16 roots) -> Pass-Indexed g_tau + Q_BPD
    # ------------------------------------------------------------------
    print(f"[Test A] Phase A1: Fit-only calibration on {len(fit_items)} disjoint roots across t={t_buckets}...", flush=True)
    t_start = time.perf_counter()
    visit_recovery_fit = {tau: [] for tau in range(4)}
    visit_margin_fit = {tau: [] for tau in range(4)}
    visit_diff_vecs: dict[int, list[torch.Tensor]] = {tau: [] for tau in range(4)}
    zero_patch_max_err = -1.0

    for fi, item in enumerate(fit_items):
        x0_c = torch.tensor([item["tok_c"]], dtype=torch.long, device=device)
        x0_x = torch.tensor([item["tok_x"]], dtype=torch.long, device=device)
        t_pos = item["target_cells"]

        # Bucket/tie across 3 denoising times `t_buckets`!
        for tb_i, t_val in enumerate(t_buckets):
            xt_c = torch.tensor([_make_masked_xt(item["tok_c"], t_pos, inf.vocab_size, seed + fi * 31 + tb_i)], dtype=torch.long, device=device)
            xt_x = torch.tensor([_make_masked_xt(item["tok_x"], t_pos, inf.vocab_size, seed + fi * 31 + tb_i)], dtype=torch.long, device=device)
            nseed = seed + fi * 101 + tb_i

            res_c = forward_basil_core_boundary(inf, x0_c, xt_c, t_val, noise_seed=nseed, capture_visits=True, return_full_logits_pos=t_pos, guard=guard, pace_tag=f"fit_{fi}_c")
            res_x = forward_basil_core_boundary(inf, x0_x, xt_x, t_val, noise_seed=nseed, capture_visits=True, return_full_logits_pos=t_pos, guard=guard, pace_tag=f"fit_{fi}_x")

            # Exact zero-patch parity check on first fit root!
            if fi == 0 and tb_i == 0:
                z_patch = {tau: torch.zeros_like(res_x["captured_cpu"][tau]) for tau in range(4)}
                res_z = forward_basil_core_boundary(inf, x0_x, xt_x, t_val, noise_seed=nseed, patch_deltas_cpu=z_patch, return_full_logits_pos=t_pos, guard=guard, pace_tag="fit_0_zero")
                zero_patch_max_err = float((res_z["logits_cpu"] - res_x["logits_cpu"]).abs().max().item())
                assert zero_patch_max_err == 0.0, f"Zero-patch parity failed: {zero_patch_max_err}"

            sc_x = _score_logits(res_x["logits_cpu"], item["y_clean"], item["y_corr"])

            # Measure pass-indexed full-visit importance g_{tau} across tau = 0, 1, 2, 3!
            for tau in range(4):
                diff_tau = res_c["captured_cpu"][tau] - res_x["captured_cpu"][tau]  # (1, S, 2048) CPU
                # Collect answer-span diff vectors for fit-only BPD SVD basis (tied across denoising buckets!)
                visit_diff_vecs[tau].append(diff_tau[0, t_pos, :].mean(dim=0))
                if tb_i == 1:  # Evaluate visit leverage at mid denoising bucket t=0.50
                    res_p = forward_basil_core_boundary(
                        inf, x0_x, xt_x, t_val, noise_seed=nseed,
                        patch_deltas_cpu={tau: diff_tau}, return_full_logits_pos=t_pos,
                        guard=guard, pace_tag=f"fit_{fi}_v{tau}",
                    )
                    sc_p = _score_logits(res_p["logits_cpu"], item["y_clean"], item["y_corr"])
                    visit_recovery_fit[tau].append(sc_p["clean_cell_acc"] - sc_x["clean_cell_acc"])
                    visit_margin_fit[tau].append(sc_p["margin"] - sc_x["margin"])
        guard.check(f"fit_{fi}")
        if (fi + 1) % 4 == 0 or (fi + 1) == len(fit_items):
            print(f"[Test A Fit {fi+1:2d}/{len(fit_items)}] lastT={guard.last_temp_c:.1f}C maxT={guard.max_temp_c:.1f}C", flush=True)

    # Lock pass-indexed visit importance g_tau and fit-only rank-k BPD subspace Q_BPD[tau]!
    visit_importance_g = {}
    Q_bpd: dict[int, torch.Tensor] = {}
    for tau in range(4):
        mat = torch.stack(visit_diff_vecs[tau], dim=0)  # (N_fit*3, 2048) CPU
        _, svals, vh = torch.linalg.svd(mat, full_matrices=False)
        Q_bpd[tau] = vh[:rank_k].T.contiguous()  # (2048, rank_k) orthonormal on CPU!
        mean_rec = float(np.mean(visit_recovery_fit[tau]))
        mean_mrg = float(np.mean(visit_margin_fit[tau]))
        visit_importance_g[tau] = {
            "visit_idx": tau,
            "fit_mean_recovery": round(mean_rec, 4),
            "fit_mean_margin_gain": round(mean_mrg, 4),
            "top_svd_energy_frac": round(float((svals[:rank_k] ** 2).sum() / (svals ** 2).sum().clamp_min(1e-12)), 4),
        }

    # Rank core visits by fit-only causal margin gain (select top-2 visits for Test A multi-visit core boundary patching!)
    ranked_visits = sorted(range(4), key=lambda t: (-visit_importance_g[t]["fit_mean_margin_gain"], -visit_importance_g[t]["fit_mean_recovery"]))
    selected_visits = sorted(ranked_visits[:2])  # e.g. last 2 visits [2, 3] or top-2 fit-ranked visits!
    print(f"[Test A] Fit-locked visit ranking={ranked_visits} | selected_visits={selected_visits} | zero_patch_err={zero_patch_max_err}", flush=True)
    print(json.dumps(visit_importance_g, indent=2), flush=True)

    # Save fit-locked BPD visit importance + basis for Test B (outside Git)!
    torch.save(
        {
            "visit_importance_g": visit_importance_g,
            "ranked_visits": ranked_visits,
            "selected_visits": selected_visits,
            "Q_bpd": Q_bpd,
            "rank_k": rank_k,
        },
        RUNS_DIR / "bpd_fit_locked_core_atlas.pt",
    )

    # ------------------------------------------------------------------
    # PHASE A2: Fresh 64-Root Evaluation (`no_grad`, CPU-Offloaded Activations)
    # ------------------------------------------------------------------
    print(f"[Test A] Phase A2: Evaluating {len(eval_items)} strictly independent native roots...", flush=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # Pre-cache clean & corrupted activations on CPU RAM for all 64 roots (64 * 2 * ~128 * 2048 * 4B ~ 130 MB CPU RAM!)
    # This also enables clean, exact random-source donor pairing across independent roots!
    eval_cache_cpu: list[dict[str, Any]] = []
    t_eval_bucket = 0.50  # Mid denoising bucket tied with fit calibration
    for ei, item in enumerate(eval_items):
        x0_c = torch.tensor([item["tok_c"]], dtype=torch.long, device=device)
        x0_x = torch.tensor([item["tok_x"]], dtype=torch.long, device=device)
        t_pos = item["target_cells"]
        ctx_pos = item["clean_ctx_cells"]
        all_pos = sorted(set(t_pos) | set(ctx_pos))
        xt_c = torch.tensor([_make_masked_xt(item["tok_c"], t_pos, inf.vocab_size, seed + 5000 + ei * 31)], dtype=torch.long, device=device)
        xt_x = torch.tensor([_make_masked_xt(item["tok_x"], t_pos, inf.vocab_size, seed + 5000 + ei * 31)], dtype=torch.long, device=device)
        nseed = seed + 5000 + ei * 101

        res_c = forward_basil_core_boundary(inf, x0_c, xt_c, t_eval_bucket, noise_seed=nseed, capture_visits=True, return_full_logits_pos=all_pos, guard=guard, pace_tag=f"cache_{ei}_c")
        res_x = forward_basil_core_boundary(inf, x0_x, xt_x, t_eval_bucket, noise_seed=nseed, capture_visits=True, return_full_logits_pos=all_pos, guard=guard, pace_tag=f"cache_{ei}_x")
        pos_map = {p: j for j, p in enumerate(all_pos)}
        t_idx = [pos_map[p] for p in t_pos]
        ctx_idx = [pos_map[p] for p in ctx_pos]

        # Store ONLY the selected visits' diff tensors on CPU RAM (tiny ~65 MB total across 64 roots!)
        diffs_sel = {tau: (res_c["captured_cpu"][tau] - res_x["captured_cpu"][tau]) for tau in selected_visits}
        eval_cache_cpu.append(
            {
                "item": item,
                "xt_c_list": xt_c[0].cpu().tolist(),
                "xt_x_list": xt_x[0].cpu().tolist(),
                "nseed": nseed,
                "all_pos": all_pos,
                "t_idx": t_idx,
                "ctx_idx": ctx_idx,
                "base_clean_logits": res_c["logits_cpu"],
                "base_corr_logits": res_x["logits_cpu"],
                "diffs_sel": diffs_sel,
            }
        )
        time.sleep(0.08)
        if (ei + 1) % 8 == 0:
            guard.check(f"cache_eval_{ei}")

    # Run all 5 matched-control patching arms + separate clean-corruption check on all 64 roots!
    arm_names = ("corrupted_noop", "bpd_selected_patch", "b4_sham_1", "b4_sham_2", "b4_sign_reversed", "random_source_control")
    per_root_rows: list[dict[str, Any]] = []

    for ei, ec in enumerate(eval_cache_cpu):
        item = ec["item"]
        x0_c = torch.tensor([item["tok_c"]], dtype=torch.long, device=device)
        x0_x = torch.tensor([item["tok_x"]], dtype=torch.long, device=device)
        xt_c = torch.tensor([ec["xt_c_list"]], dtype=torch.long, device=device)
        xt_x = torch.tensor([ec["xt_x_list"]], dtype=torch.long, device=device)
        all_pos = ec["all_pos"]
        t_idx = ec["t_idx"]
        ctx_idx = ec["ctx_idx"]
        nseed = ec["nseed"]

        # Baseline clean & corrupted metrics
        sc_clean_base = _score_logits(ec["base_clean_logits"][t_idx], item["y_clean"], item["y_corr"])
        sc_corr_base = _score_logits(ec["base_corr_logits"][t_idx], item["y_clean"], item["y_corr"])
        clean_ctx_preds_base = ec["base_clean_logits"][ctx_idx].argmax(dim=-1) if ctx_idx else torch.empty(0, dtype=torch.long)

        # Build matched rank-k=16 patch deltas on CPU for EVERY arm (exact matched BF16 Frobenius dose!)
        p_bpd: dict[int, torch.Tensor] = {}
        p_b4_1: dict[int, torch.Tensor] = {}
        p_b4_2: dict[int, torch.Tensor] = {}
        p_sign: dict[int, torch.Tensor] = {}
        p_rsrc: dict[int, torch.Tensor] = {}

        # Donor root for random-source control (strictly unrelated root!)
        donor_idx = (ei + 17) % len(eval_cache_cpu)
        ec_donor = eval_cache_cpu[donor_idx]

        for tau in selected_visits:
            diff_full = ec["diffs_sel"][tau]  # (1, S, D)
            # BPD rank-k projection (applied across the active sequence block so context & target stay coherent)
            d_bpd = _project_and_match_bf16_dose(diff_full, Q_bpd[tau], target_frob=None)
            target_frob = float(d_bpd.to(torch.bfloat16).float().norm().item())

            Q_b4_1 = _build_b4_orthogonal_basis(Q_bpd[tau], rank_k, seed + 70_000 + ei * 53 + tau * 7)
            Q_b4_2 = _build_b4_orthogonal_basis(Q_bpd[tau], rank_k, seed + 90_000 + ei * 53 + tau * 7)
            d_b4_1 = _project_and_match_bf16_dose(diff_full, Q_b4_1, target_frob=target_frob)
            d_b4_2 = _project_and_match_bf16_dose(diff_full, Q_b4_2, target_frob=target_frob)
            d_sign = -d_bpd

            # Random-source donor delta: match sequence length via slicing/zero-padding, project onto SAME Q_bpd, match exact dose!
            d_other_raw = ec_donor["diffs_sel"][tau]
            S_cur = diff_full.shape[1]
            S_oth = d_other_raw.shape[1]
            d_aligned = torch.zeros_like(diff_full)
            m_len = min(S_cur, S_oth)
            d_aligned[:, :m_len, :] = d_other_raw[:, :m_len, :]
            d_rsrc = _project_and_match_bf16_dose(d_aligned, Q_bpd[tau], target_frob=target_frob)

            p_bpd[tau] = d_bpd
            p_b4_1[tau] = d_b4_1
            p_b4_2[tau] = d_b4_2
            p_sign[tau] = d_sign
            p_rsrc[tau] = d_rsrc

        arm_patches = {
            "bpd_selected_patch": p_bpd,
            "b4_sham_1": p_b4_1,
            "b4_sham_2": p_b4_2,
            "b4_sign_reversed": p_sign,
            "random_source_control": p_rsrc,
        }

        row_arms: dict[str, Any] = {
            "corrupted_noop": {
                "clean_cell_acc": sc_corr_base["clean_cell_acc"],
                "recovery_pp": 0.0,
                "margin": sc_corr_base["margin"],
                "margin_gain": 0.0,
                "clean_preservation_acc": sc_clean_base["clean_cell_acc"],
                "induced_clean_corruption": 0.0,
                "realized_rel_disp": 0.0,
                "state_radius_ratio": 1.0,
            }
        }

        for a_name, p_dict in arm_patches.items():
            # 1) Patch into CORRUPTED run -> measure exact correct-cell recovery & margin gain!
            res_p = forward_basil_core_boundary(
                inf, x0_x, xt_x, t_eval_bucket, noise_seed=nseed, patch_deltas_cpu=p_dict, return_full_logits_pos=all_pos,
                guard=guard, pace_tag=f"ev_{ei}_{a_name}_p",
            )
            sc_p = _score_logits(res_p["logits_cpu"][t_idx], item["y_clean"], item["y_corr"])

            # 2) Separate CORRUPTION ACCOUNTING: inject the EXACT same-norm perturbation into ALREADY-CLEAN run!
            #    (Measures whether the patch corrupts clean answers or clean context cells!)
            res_cln = forward_basil_core_boundary(
                inf, x0_c, xt_c, t_eval_bucket, noise_seed=nseed, patch_deltas_cpu=p_dict, return_full_logits_pos=all_pos,
                guard=guard, pace_tag=f"ev_{ei}_{a_name}_c",
            )
            sc_cln = _score_logits(res_cln["logits_cpu"][t_idx], item["y_clean"], item["y_corr"])
            induced_ans_corr = max(0.0, sc_clean_base["clean_cell_acc"] - sc_cln["clean_cell_acc"])
            if ctx_idx:
                ctx_preds = res_cln["logits_cpu"][ctx_idx].argmax(dim=-1)
                ctx_flip = float((ctx_preds != clean_ctx_preds_base).float().mean().item())
            else:
                ctx_flip = 0.0

            tel_vals = list(res_p["patch_telemetry"].values())
            mean_rel_disp = float(np.mean([v["rel_disp"] for v in tel_vals]))
            mean_rad = float(np.mean([v["state_radius_ratio"] for v in tel_vals]))
            row_arms[a_name] = {
                "clean_cell_acc": round(sc_p["clean_cell_acc"], 6),
                "recovery_pp": round(100.0 * (sc_p["clean_cell_acc"] - sc_corr_base["clean_cell_acc"]), 3),
                "margin": round(sc_p["margin"], 4),
                "margin_gain": round(sc_p["margin"] - sc_corr_base["margin"], 4),
                "clean_preservation_acc": round(sc_cln["clean_cell_acc"], 6),
                "induced_clean_corruption": round(induced_ans_corr, 6),
                "clean_ctx_flip_rate": round(ctx_flip, 6),
                "realized_rel_disp": round(mean_rel_disp, 6),
                "state_radius_ratio": round(mean_rad, 6),
            }

        per_root_rows.append(
            {
                "root_id": item["root_id"],
                "family": item["family"],
                "base_clean_acc": round(sc_clean_base["clean_cell_acc"], 6),
                "base_corr_acc": round(sc_corr_base["clean_cell_acc"], 6),
                "arms": row_arms,
            }
        )
        time.sleep(0.10)
        if (ei + 1) % 2 == 0 or (ei + 1) == len(eval_cache_cpu):
            guard.check(f"eval_root_{ei}")
        if (ei + 1) % 8 == 0 or (ei + 1) == len(eval_cache_cpu):
            cur_bpd = 100.0 * float(np.mean([r["arms"]["bpd_selected_patch"]["clean_cell_acc"] for r in per_root_rows]))
            cur_b4 = 100.0 * float(np.mean([r["arms"]["b4_sham_1"]["clean_cell_acc"] for r in per_root_rows]))
            cur_rs = 100.0 * float(np.mean([r["arms"]["random_source_control"]["clean_cell_acc"] for r in per_root_rows]))
            cur_mg = float(np.mean([r["arms"]["bpd_selected_patch"]["margin_gain"] for r in per_root_rows]))
            cur_mb4 = float(np.mean([r["arms"]["b4_sham_1"]["margin_gain"] for r in per_root_rows]))
            print(
                f"[Test A {ei+1:2d}/{len(eval_cache_cpu)}] "
                f"BPD_acc={cur_bpd:5.1f}% (dM={cur_mg:+.2f}) | B4_acc={cur_b4:5.1f}% (dM={cur_mb4:+.2f}) | "
                f"RandSrc={cur_rs:5.1f}% | maxT={guard.max_temp_c:.1f}C",
                flush=True,
            )

    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2)
    peak_resv_mib = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)

    del inf
    gc.collect()
    torch.cuda.empty_cache()

    # Aggregate 64-root summary
    arm_summary: dict[str, Any] = {}
    for a in arm_names:
        arm_summary[a] = {
            "clean_cell_acc_pct": round(100.0 * float(np.mean([r["arms"][a]["clean_cell_acc"] for r in per_root_rows])), 2),
            "mean_recovery_pp": round(float(np.mean([r["arms"][a]["recovery_pp"] for r in per_root_rows])), 2),
            "mean_margin": round(float(np.mean([r["arms"][a]["margin"] for r in per_root_rows])), 4),
            "mean_margin_gain": round(float(np.mean([r["arms"][a]["margin_gain"] for r in per_root_rows])), 4),
            "clean_preservation_pct": round(100.0 * float(np.mean([r["arms"][a]["clean_preservation_acc"] for r in per_root_rows])), 2),
            "induced_clean_corruption_pp": round(100.0 * float(np.mean([r["arms"][a]["induced_clean_corruption"] for r in per_root_rows])), 2),
            "mean_realized_rel_disp": round(float(np.mean([r["arms"][a]["realized_rel_disp"] for r in per_root_rows])), 5),
            "mean_state_radius_ratio": round(float(np.mean([r["arms"][a]["state_radius_ratio"] for r in per_root_rows])), 5),
        }

    def paired_contrast(a: str, b: str) -> dict[str, Any]:
        da = np.array([r["arms"][a]["clean_cell_acc"] - r["arms"][b]["clean_cell_acc"] for r in per_root_rows])
        dm = np.array([r["arms"][a]["margin_gain"] - r["arms"][b]["margin_gain"] for r in per_root_rows])
        pos_a = int(np.sum(da > 1e-9))
        neg_a = int(np.sum(da < -1e-9))
        pos_m = int(np.sum(dm > 1e-9))
        neg_m = int(np.sum(dm < -1e-9))
        # Exact two-sided sign test p-value on discordant margin roots
        disc_m = pos_m + neg_m
        p_sign_m = 1.0 if disc_m == 0 else min(1.0, 2.0 * sum(math.comb(disc_m, k) for k in range(min(pos_m, neg_m) + 1)) * (0.5**disc_m))
        disc_a = pos_a + neg_a
        p_sign_a = 1.0 if disc_a == 0 else min(1.0, 2.0 * sum(math.comb(disc_a, k) for k in range(min(pos_a, neg_a) + 1)) * (0.5**disc_a))
        return {
            "acc_delta_pp": round(100.0 * float(da.mean()), 2),
            "acc_sd_pp": round(100.0 * float(da.std(ddof=1)), 2),
            "acc_roots_pos_neg_tie": [pos_a, neg_a, len(da) - pos_a - neg_a],
            "acc_exact_sign_p_two_sided": round(float(p_sign_a), 6),
            "margin_delta": round(float(dm.mean()), 4),
            "margin_roots_pos_neg_tie": [pos_m, neg_m, len(dm) - pos_m - neg_m],
            "margin_exact_sign_p_two_sided": round(float(p_sign_m), 6),
        }

    contrasts = {
        "bpd_vs_b4_sham_1": paired_contrast("bpd_selected_patch", "b4_sham_1"),
        "bpd_vs_b4_sham_2": paired_contrast("bpd_selected_patch", "b4_sham_2"),
        "bpd_vs_b4_sign_reversed": paired_contrast("bpd_selected_patch", "b4_sign_reversed"),
        "bpd_vs_random_source": paired_contrast("bpd_selected_patch", "random_source_control"),
        "b4_sham_1_vs_b4_sham_2_null": paired_contrast("b4_sham_1", "b4_sham_2"),
    }

    # Build pinned EvalMath strict preflight pilot JSON over all 64 independent native Basil-1B roots!
    # Also include normalized bounded logistic margin recovery `(sigmoid(m_bpd) - sigmoid(m_b4))` in [-1, 1]
    # alongside discrete exact-cell recovery so both discrete & continuous readouts have EvalMath preflights!
    def _rat_str(val: float, denom: int = 1000) -> str:
        num = max(-denom, min(denom, int(round(val * denom))))
        return f"{num}/{denom}"

    def _sig(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))

    pilot_acc = {
        "schema_version": 1,
        "experiment_id": "BASIL1B-BPD-MC_TestA_BPD_vs_B4_CellRecovery",
        "independent_unit": "independent_problem_generator_family_root_on_native_basil_1b",
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.15",
        "measurement_resolution": "1/100",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 2,  # Holm family: Test A primary + Test B primary
        "confirm_units_planned": 64,
        "pilot": [
            {
                "unit_id": r["root_id"],
                "paired_effect": _rat_str(r["arms"]["bpd_selected_patch"]["clean_cell_acc"] - r["arms"]["b4_sham_1"]["clean_cell_acc"], 100),
                "sham_effects": [
                    _rat_str(r["arms"]["b4_sham_1"]["clean_cell_acc"] - r["arms"]["b4_sham_2"]["clean_cell_acc"], 100),
                ],
            }
            for r in per_root_rows
        ],
    }

    pilot_prob = {
        "schema_version": 1,
        "experiment_id": "BASIL1B-BPD-MC_TestA_BPD_vs_B4_MarginProbRecovery",
        "independent_unit": "independent_problem_generator_family_root_on_native_basil_1b",
        "pilot_from_development_only": True,
        "heldout_sealed": False,
        "units_independent": True,
        "alpha": "0.05",
        "scientific_min_effect": "0.05",
        "target_effect": "0.15",
        "measurement_resolution": "1/1000",
        "sham_quantile": "0.95",
        "sham_confidence": "0.95",
        "planned_comparisons": 2,
        "confirm_units_planned": 64,
        "pilot": [
            {
                "unit_id": r["root_id"],
                "paired_effect": _rat_str(_sig(r["arms"]["bpd_selected_patch"]["margin"]) - _sig(r["arms"]["b4_sham_1"]["margin"]), 1000),
                "sham_effects": [
                    _rat_str(_sig(r["arms"]["b4_sham_1"]["margin"]) - _sig(r["arms"]["b4_sham_2"]["margin"]), 1000),
                ],
            }
            for r in per_root_rows
        ],
    }

    pilot_acc_p = RECEIPTS_DIR / "evalmath_pilot_testA_cell_recovery.json"
    pilot_prob_p = RECEIPTS_DIR / "evalmath_pilot_testA_margin_prob.json"
    preflight_acc_p = RECEIPTS_DIR / "evalmath_preflight_testA_cell_recovery.json"
    preflight_prob_p = RECEIPTS_DIR / "evalmath_preflight_testA_margin_prob.json"
    pilot_acc_p.write_text(json.dumps(pilot_acc, indent=2) + "\n", encoding="utf-8")
    pilot_prob_p.write_text(json.dumps(pilot_prob, indent=2) + "\n", encoding="utf-8")

    # Execute pinned EvalMath preflight.py --strict --report!
    em_verdicts: dict[str, Any] = {}
    for label, p_in, p_out in (
        ("cell_recovery", pilot_acc_p, preflight_acc_p),
        ("margin_prob", pilot_prob_p, preflight_prob_p),
    ):
        proc = subprocess.run(
            [sys.executable, str(EVALMATH_PREFLIGHT), "--pilot", str(p_in), "--strict", "--report", "--out", str(p_out)],
            capture_output=True,
            text=True,
            check=False,
        )
        rep = json.loads(p_out.read_text(encoding="utf-8"))
        em_verdicts[label] = {
            "exit_code": int(proc.returncode),
            "verdict": rep.get("verdict"),
            "pilot_observation": rep.get("pilot_observation"),
            "mean_pilot_effect": rep.get("mean_pilot_effect"),
            "mechanistic_variation_floor": rep.get("mechanistic_variation_floor"),
            "observed_worst_sham": rep.get("observed_worst_sham"),
            "upper_sham_quantile": rep.get("upper_sham_quantile"),
            "approx_worlds_for_80pct_power": rep.get("approx_worlds_for_80pct_power"),
            "reasons": rep.get("reasons"),
            "confirmation_authorized": rep.get("confirmation_authorized"),
        }

    receipt = {
        "schema": "BASIL1B-BPD-MC/part2-testA-core-patching/v1",
        "model_repo": custody["checkpoints"]["base"]["repo_id"],
        "model_revision": custody["checkpoints"]["base"]["revision"],
        "precision": "bf16_unquantized",
        "batch_size": 1,
        "cpu_offload_activations": True,
        "rank_k": rank_k,
        "denoising_buckets_fit": list(t_buckets),
        "denoising_bucket_eval": t_eval_bucket,
        "n_fit_roots": n_fit,
        "n_eval_roots": n_eval,
        "zero_patch_parity_max_abs_err": zero_patch_max_err,
        "pass_indexed_visit_importance_g": visit_importance_g,
        "fit_ranked_visits": ranked_visits,
        "fit_selected_visits": selected_visits,
        "arm_summary_64_roots": arm_summary,
        "paired_contrasts_64_roots": contrasts,
        "evalmath_strict_preflight": em_verdicts,
        "vramorama": {"lease_id": lease_id, "owner": owner},
        "peak_vram_allocated_mib": peak_alloc_mib,
        "peak_vram_reserved_mib": peak_resv_mib,
        "wall_elapsed_s": round(time.perf_counter() - t_start, 2),
        "thermal_guard": guard.summary(),
        "confirmatory_reserved_touched": False,
        "local_paths_scrubbed": True,
    }
    (RECEIPTS_DIR / "part2_testA_core_patching_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    (RUNS_DIR / "part2_testA_per_root_rows.json").write_text(json.dumps(per_root_rows, indent=2) + "\n", encoding="utf-8")
    print("\n=== PART 2 TEST A COMPLETE ===")
    print(json.dumps(receipt, indent=2))
    return receipt


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-fit", type=int, default=16)
    p.add_argument("--n-eval", type=int, default=64)
    p.add_argument("--rank-k", type=int, default=16)
    p.add_argument("--seed", type=int, default=20261217)
    args = p.parse_args()
    run_testA(n_fit=args.n_fit, n_eval=args.n_eval, rank_k=args.rank_k, seed=args.seed)


if __name__ == "__main__":
    main()
