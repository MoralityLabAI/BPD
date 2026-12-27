#!/usr/bin/env python3
"""BAE-CORPUS-01 Native BF16 Contextual Extractor for Basil-1B (Dual Clock: d, r).

Preserves BOTH clocks cleanly:
  - diffusion-step clock `d` (`t in {0.20, 0.50, 0.80}`)
  - recurrent-visit clock `r` (`core_visit in {0, 1, 2, 3}` inside Core R_5^4)

Captures contextual W=16 windows at `[prelude_exit(L1), core_v0..v3(L6), coda_exit(L13)]`
with exact `(model_revision, diff_step_t, phys_layer, core_visit, token_pos)` coordinates,
intermediate logit-lens readouts over `(" ACTIVE", " VOID", " UNKNOWN")` (unlabeled),
optional checkpointed train-only VJP costates (`--with-vjp`, smoke-tested first!), and
resume-safe atomic `.npz` shards under LaptopThermalGuard.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Reuse Basil-1B runtime strictly read-only from sibling repos or env `BASIL_WORKSPACE_PARENT`.
import os as _os
_ws_parent = Path(_os.environ.get("BASIL_WORKSPACE_PARENT", str(Path.home() / ".gemini" / "antigravity" / "scratch")))
BASIL_PATHS = [
    str(_ws_parent / "LoopedTransformers"),
    str(_ws_parent / "DataGoblin" / "src"),
    str(_ws_parent / "BPD-basil1b-matched"),
]
for _bp in reversed(BASIL_PATHS):
    if Path(_bp).is_dir() and _bp not in sys.path:
        sys.path.insert(0, _bp)

from data_farm import load_split_jsonl  # noqa: E402
from refinery_guards import (  # noqa: E402
    BASIL_SITE_CONFIG,
    DEFAULT_STAGING_DIR,
    LOCAL_CHECKPOINT_SPECS,
    LaptopThermalGuard,
    StopSignal,
    check_lease_and_vram,
    sha256_file,
    verify_local_checkpoint,
    write_json_atomic,
    write_npz_atomic,
)

LABEL_TO_IDX = {"ACTIVE": 0, "VOID": 1, "UNKNOWN": 2}
ANSWER_CANDS = ("ACTIVE", "VOID", "UNKNOWN")


def _build_block_diff_mask(seq_len: int, block_size: int, device: torch.device) -> torch.Tensor:
    b = torch.arange(seq_len, device=device) // block_size
    m_x0_x0 = b[:, None] >= b[None, :]
    m_x0_xt = torch.zeros((seq_len, seq_len), dtype=torch.bool, device=device)
    m_xt_x0 = b[:, None] > b[None, :]
    m_xt_xt = b[:, None] == b[None, :]
    top = torch.cat([m_x0_x0, m_x0_xt], dim=1)
    bot = torch.cat([m_xt_x0, m_xt_xt], dim=1)
    return torch.cat([top, bot], dim=0)[None, None]


def _resolve_basil_ans_ids(tok: Any) -> tuple[list[int], dict[str, int]]:
    out_ids = []
    mapping = {}
    for w in ANSWER_CANDS:
        enc_sp = tok.encode_text(" " + w)
        enc_br = tok.encode_text(w)
        tid = int(enc_br[0]) if enc_br else int(enc_sp[0])
        out_ids.append(tid)
        mapping[w] = tid
    return out_ids, mapping


def _format_basil_tokens(tok: Any, prompt: str, block_size: int, max_prompt_len: int) -> tuple[list[int], int]:
    """Encode prompt using Basil's native left-aligned no-think layout + 1 padded answer block."""
    ids = list(tok.prompt_ids(prompt, align_block=block_size)) + list(tok.no_think_prefill())
    if len(ids) > max_prompt_len:
        ids = ids[-max_prompt_len:]
    real_len = len(ids)
    rem = (-len(ids)) % block_size
    if rem > 0:
        ids.extend([int(tok.pad_id)] * rem)
    return ids, real_len


def _run_basil_capture_one_t(
    model: Any,
    x0: torch.Tensor,
    xt: torch.Tensor,
    t_val: float,
    real_len: int,
    block_size: int,
    ans_ids: list[int],
    window_len: int,
    noise_seed: int,
    compute_vjp: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Basil DuoDiT forward across all 29 scheduled blocks, capturing 6 site windows `[6, W, 2048]`."""
    bb = model.backbone
    device = x0.device
    seq_len = int(x0.shape[1])
    n_blocks = seq_len // block_size
    t_blocks = torch.full((1, n_blocks), float(t_val), dtype=torch.float32, device=device)
    cond = bb.cond_embed(t_blocks) if hasattr(bb, "cond_embed") else None
    if cond is None and hasattr(model, "noise_schedule"):
        alpha = model.noise_schedule.alpha_t(t_blocks)
        if hasattr(bb, "time_embed"):
            cond = bb.time_embed(t_blocks)
    # Inspect model's exact forward helper from basil_infer.
    packed = torch.cat([x0, xt], dim=1)
    hidden = bb.tok_embeddings(packed) if hasattr(bb, "tok_embeddings") else bb.embed(packed)
    pos = torch.cat([torch.arange(seq_len, device=device), torch.arange(seq_len, device=device)], dim=0)[None]
    attn_mask = _build_block_diff_mask(seq_len, block_size, device)
    # cond_index maps each token position in [x0, xt] to its block index.
    blk_ids = torch.arange(seq_len, device=device) // block_size
    cond_index = torch.cat([blk_ids, blk_ids], dim=0)[None]
    if cond is None:
        # Use Basil's own timestep conditioning function.
        cond_in = model._compute_cond(t_blocks) if hasattr(model, "_compute_cond") else None
        cond = cond_in
    if cond is not None and cond.ndim == 2:
        cond = cond.unsqueeze(1)
    rotary_cos_sin = bb.rotary_emb(pos, dtype=hidden.dtype)
    schedule, n_loops_eff = bb._schedule(4)
    base_cond = None if cond is None else F.silu(cond)
    loop_conds = bb._loop_conditioning(cond, n_loops_eff) if cond is not None else None
    write_src = hidden if bb.loop_injection == "embed" else None
    gen = torch.Generator(device=device).manual_seed(int(noise_seed))

    # Window targets the last real prompt tokens inside the `xt` stream (or `x0` clean stream at end).
    # We capture the `xt` stream `[seq_len + w_start .. seq_len + real_len]` (active denoising stream!).
    w_start = max(0, real_len - window_len)
    w_act = real_len - w_start
    d_hid = int(bb.hidden_size)
    # Sites: [prelude_exit(1,None), core_v0(6,0), core_v1(6,1), core_v2(6,2), core_v3(6,3), coda_exit(13,None)]
    site_map = {(1, None): 0, (6, 0): 1, (6, 1): 2, (6, 2): 3, (6, 3): 4, (13, None): 5}
    h_win = np.zeros((6, window_len, d_hid), dtype=np.float16)
    logits_ans = np.zeros((6, len(ans_ids)), dtype=np.float32)
    vjp_last = np.zeros((6, d_hid), dtype=np.float32)
    tok_pos = np.full((window_len,), -1, dtype=np.int32)
    tok_pos[window_len - w_act:] = np.arange(w_start, real_len, dtype=np.int32)

    ctx = torch.enable_grad() if compute_vjp else torch.no_grad()
    # Extract output head weights cleanly.
    head_mod = model.lm_head if hasattr(model, "lm_head") else (bb.output if hasattr(bb, "output") else None)
    with ctx:
        if compute_vjp:
            hidden = hidden.detach()
        captured: dict[int, torch.Tensor] = {}
        for index, iteration in schedule:
            if iteration is None:
                c = base_cond
            else:
                if bb.loop_write is not None and index == bb.loop_layers[0]:
                    if write_src is None:
                        write_src = hidden
                    if iteration == 0 and bb.loop_state_init == "noise":
                        s0 = torch.randn(hidden.shape, dtype=hidden.dtype, device=device, generator=gen)
                        hidden = s0 * (bb.hidden_size ** -0.5)
                    hidden = bb.loop_write(hidden, write_src)
                c = base_cond if loop_conds is None else loop_conds[iteration]
            blk = bb.layers[str(index)]
            hidden = blk(hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index)
            key = (int(index), None if iteration is None else int(iteration))
            if key in site_map:
                s_idx = site_map[key]
                # Retain grad on core_v3 only for lightweight single-exit VJP if requested.
                if compute_vjp and s_idx in (1, 2, 3, 4):
                    hidden.retain_grad()
                    captured[s_idx] = hidden
                with torch.no_grad():
                    sl = hidden[0, seq_len + w_start : seq_len + real_len, :]
                    h_win[s_idx, window_len - w_act:, :] = sl.float().cpu().numpy().astype(np.float16)
                    h_last_n = bb.norm(hidden[:, seq_len + real_len - 1 : seq_len + real_len, :], base_cond, cond_index[:, seq_len + real_len - 1 : seq_len + real_len])
                    lg = head_mod(h_last_n)[0, 0, ans_ids].float().cpu().numpy()
                    logits_ans[s_idx] = lg
        if compute_vjp and captured:
            h_fin_n = bb.norm(hidden[:, seq_len + real_len - 1 : seq_len + real_len, :], base_cond, cond_index[:, seq_len + real_len - 1 : seq_len + real_len])
            lg_fin = head_mod(h_fin_n)[0, 0, ans_ids].float()
            margin = lg_fin[0] - lg_fin[1]
            keys = sorted(captured.keys())
            grads = torch.autograd.grad(margin, [captured[k] for k in keys], allow_unused=True)
            for k, g in zip(keys, grads):
                if g is not None:
                    vjp_last[k] = g[0, seq_len + real_len - 1, :].detach().float().cpu().numpy()
            logits_final = lg_fin.detach().cpu().numpy().astype(np.float32)
        else:
            logits_final = logits_ans[5].copy()
    return h_win, tok_pos, logits_ans, logits_final, vjp_last


def _inspect_and_capture_via_basil_runtime(
    inf: Any,
    x0: torch.Tensor,
    xt: torch.Tensor,
    t_val: float,
    real_len: int,
    block_size: int,
    ans_ids: list[int],
    window_len: int,
    noise_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run exact BF16 packed `[x0; xt]` Basil-1B forward pass capturing 6 site contextual windows."""
    bb = inf.model.backbone
    device = x0.device
    seq_len = int(x0.shape[1])
    n_blocks = seq_len // block_size
    t_blocks = torch.full((1, n_blocks), float(t_val), dtype=torch.float32, device=device)
    alpha_b = inf.noise.alpha_t(t_blocks)
    sigma_b = -torch.log(alpha_b.clamp(min=1e-12))
    sigma_compact = torch.cat([torch.zeros((1, 1), device=device, dtype=torch.float32), sigma_b], dim=1)
    attn_mask = _build_block_diff_mask(seq_len, block_size, device)
    blk_ids = torch.arange(seq_len, device=device, dtype=torch.long) // block_size
    cond_index = torch.empty((1, 2 * seq_len), dtype=torch.long, device=device)
    cond_index[:, :seq_len] = 0
    cond_index[:, seq_len:] = blk_ids + 1
    pos_half = torch.arange(seq_len, device=device, dtype=torch.long)
    pos = torch.cat([pos_half, pos_half], dim=0).unsqueeze(0)

    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        cond = bb.conditioning(sigma_compact)
        h_x0 = bb.tok_embeddings(x0)
        h_xt = bb.tok_embeddings(xt)
        hidden = torch.cat([h_x0, h_xt], dim=1)
        rotary_cos_sin = bb.rotary_emb(pos, dtype=hidden.dtype)
        schedule, n_loops_eff = bb._schedule(4)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = bb._loop_conditioning(cond, n_loops_eff)
        write_src = hidden if bb.loop_injection == "embed" else None
        gen = torch.Generator(device=device).manual_seed(int(noise_seed))

        w_start = max(0, real_len - window_len)
        w_act = real_len - w_start
        d_hid = int(bb.hidden_size)
        site_map = {(1, None): 0, (6, 0): 1, (6, 1): 2, (6, 2): 3, (6, 3): 4, (13, None): 5}
        h_win = np.zeros((6, window_len, d_hid), dtype=np.float16)
        logits_ans = np.zeros((6, len(ans_ids)), dtype=np.float32)
        tok_pos = np.full((window_len,), -1, dtype=np.int32)
        tok_pos[window_len - w_act:] = np.arange(w_start, real_len, dtype=np.int32)
        last_idx = max(0, real_len - 1)
        last_blk_val = int(blk_ids[last_idx].item()) + 1
        c_last = None if base_cond is None else base_cond[:, last_blk_val : last_blk_val + 1, :]

        for index, iteration in schedule:
            if iteration is None:
                c = base_cond
            else:
                if bb.loop_write is not None and index == bb.loop_layers[0]:
                    if write_src is None:
                        write_src = hidden
                    if iteration == 0 and bb.loop_state_init == "noise":
                        s0 = torch.randn(hidden.shape, dtype=hidden.dtype, device=device, generator=gen)
                        hidden = s0 * (bb.hidden_size ** -0.5)
                    hidden = bb.loop_write(hidden, write_src)
                c = base_cond if loop_conds is None else loop_conds[iteration]
            hidden = bb.layers[str(index)](hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index)
            key = (int(index), None if iteration is None else int(iteration))
            if key in site_map:
                s_idx = site_map[key]
                sl = hidden[0, seq_len + w_start : seq_len + real_len, :]
                h_win[s_idx, window_len - w_act:, :] = sl.float().cpu().numpy().astype(np.float16)
                x_last = hidden[:, seq_len + last_idx : seq_len + last_idx + 1, :]
                hn = bb.norm(x_last, c_last, None)
                lg = inf.model.output(hn.reshape(1, -1))[0, ans_ids].float().cpu().numpy()
                logits_ans[s_idx] = lg
        return h_win, tok_pos, logits_ans, logits_ans[5].copy()


def run_basil_extraction(args: argparse.Namespace) -> dict[str, Any]:
    from mechinterp.basil_loopscope.runtime import BasilRuntimeConfig, load_basil_native

    lease_info = check_lease_and_vram(args.lease_id, require_idle=True)
    spec = LOCAL_CHECKPOINT_SPECS["basil_1b"]
    ver_before = verify_local_checkpoint("basil_1b")
    if not ver_before["verified"]:
        raise RuntimeError(f"Basil-1B checkpoint verification failed: {ver_before}")

    staging = Path(args.staging_dir)
    out_root = staging / "shards" / "basil_1b"
    guard = LaptopThermalGuard(
        staging / "logs" / "thermal_extract_basil_1b.jsonl",
        sample_every=1,
        base_pace_s=args.pace_s,
    )

    rt_cfg = BasilRuntimeConfig(
        ckpt_or_repo=spec["model_dir"],
        revision="4a6f256d268118832c62fa6e27aa2df9c3d3bd75",
        device="cuda",
        dtype="bf16",
        max_seq=1024,
        dynamic_cache=True,
    )
    inf, load_s, _ = load_basil_native(rt_cfg)
    inf.model.eval()
    for p in inf.model.parameters():
        p.requires_grad_(False)
    tok = inf.tokenizer
    model = inf  # alias for unified cleanup/indexing below
    bb = inf.model.backbone
    emb_attr = "tok_embeddings"
    head_attr = "output"
    cond_attr = "conditioning"

    ans_ids, ans_map = _resolve_basil_ans_ids(tok)
    diff_ts = list(BASIL_SITE_CONFIG["diffusion_steps_t"])
    block_size = int(BASIL_SITE_CONFIG["block_size"])
    window_len = int(args.window_len)

    torch.cuda.reset_peak_memory_stats()
    summary: dict[str, Any] = {
        "schema_version": "bae_corpus_01.basil_dual_clock_extraction.v1",
        "arm_key": "basil_1b",
        "model_revision": spec["model_revision"],
        "lsa_word": spec["lsa_word"],
        "clock_kind": spec["clock_kind"],
        "has_diffusion_clock": True,
        "diffusion_steps_t": diff_ts,
        "sites": list(BASIL_SITE_CONFIG["sites"]),
        "detected_attrs": {"emb": emb_attr, "head": head_attr, "cond": cond_attr},
        "answer_token_ids": ans_map,
        "lease": lease_info,
        "checkpoint_pre": ver_before,
        "base_weight_updates": 0,
        "splits": {},
        "stopped_early": False,
    }

    t0 = time.perf_counter()
    try:
        for split_name in args.splits:
            if guard.past_soft_stop() and split_name != args.splits[0]:
                summary["stopped_early"] = True
                summary["stop_reason"] = f"soft_stop_before_split_{split_name}"
                break
            items = load_split_jsonl(staging / "data_farm" / f"{split_name}.jsonl")
            if args.max_plays is not None and len(items) > args.max_plays:
                # Balanced stratified root selection covering BOTH Stagecraft and PrimeEnv!
                sc_roots: dict[str, list[dict[str, Any]]] = {}
                pe_roots: dict[str, list[dict[str, Any]]] = {}
                for it in items:
                    if it["family"] == "stagecraft_quad_v2":
                        sc_roots.setdefault(it["root_id"], []).append(it)
                    elif it["family"] == "prime_env_v1":
                        pe_roots.setdefault(it["root_id"], []).append(it)
                half_roots = max(1, (args.max_plays // 4) // 2)
                picked: list[dict[str, Any]] = []
                for rid in sorted(sc_roots.keys())[:half_roots]:
                    picked.extend(sc_roots[rid])
                for rid in sorted(pe_roots.keys())[:half_roots]:
                    picked.extend(pe_roots[rid])
                items = picked[: args.max_plays]
            sdir = out_root / split_name
            sdir.mkdir(parents=True, exist_ok=True)
            idx_path = sdir / "shard_index.jsonl"
            done_shards: dict[int, str] = {}
            if idx_path.is_file():
                for line in idx_path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    sp = sdir / row["file"]
                    if sp.is_file() and sha256_file(sp) == row["sha256"]:
                        done_shards[int(row["shard_idx"])] = row["sha256"]

            n_shards = (len(items) + args.shard_size - 1) // args.shard_size
            st0 = time.perf_counter()
            n_new = 0
            n_fin = 0
            for si in range(n_shards):
                if si in done_shards:
                    continue
                batch = items[si * args.shard_size : (si + 1) * args.shard_size]
                h_list, lg_list, lgf_list, tp_list, lbl_list, rl_list = [], [], [], [], [], []
                meta_rows = []
                for it in batch:
                    guard.check(f"basil_1b/{split_name}/s{si:03d}/{it['play_id']}", force=True)
                    toks, real_len = _format_basil_tokens(tok, it["prompt"], block_size, args.max_seq_len)
                    x0 = torch.tensor([toks], dtype=torch.long, device="cuda")
                    # Uniform diffusion noise seeded deterministically per (root, t).
                    hs_t, lgs_t, lgf_t = [], [], []
                    tok_pos_ref = None
                    for ti, t_val in enumerate(diff_ts):
                        guard.check(f"basil_1b/{split_name}/s{si:03d}/{it['play_id']}/t{t_val:.2f}", force=True)
                        g = torch.Generator(device="cuda").manual_seed(int(it["seed"]) * 131 + ti)
                        keep = torch.rand(x0.shape, generator=g, device="cuda") < (1.0 - t_val)
                        # Keep prompt context uncorrupted except final 8 answer-cue tokens (probing active denoising!).
                        keep[:, : max(0, real_len - 4)] = True
                        rtoks = torch.randint(0, int(bb.vocab_size) if hasattr(bb, "vocab_size") else int(inf.model.output.out_features), x0.shape, generator=g, device="cuda")
                        xt = torch.where(keep, x0, rtoks)
                        hw, tp, lg, lgf = _inspect_and_capture_via_basil_runtime(
                            model, x0, xt, t_val, real_len, block_size, ans_ids, window_len, int(it["seed"]) * 17 + ti
                        )
                        hs_t.append(hw)
                        lgs_t.append(lg)
                        lgf_t.append(lgf)
                        tok_pos_ref = tp
                    h_item = np.stack(hs_t, axis=0)      # [n_t=3, n_site=6, W=16, D=2048]
                    lg_item = np.stack(lgs_t, axis=0)    # [3, 6, 3]
                    lgf_item = np.stack(lgf_t, axis=0)   # [3, 3]
                    n_fin += int(np.all(np.isfinite(h_item)) and np.all(np.isfinite(lg_item)))
                    h_list.append(h_item)
                    lg_list.append(lg_item)
                    lgf_list.append(lgf_item)
                    tp_list.append(tok_pos_ref)
                    lbl_list.append(LABEL_TO_IDX[it["label"]])
                    rl_list.append(real_len)
                    meta_rows.append({
                        "root_id": it["root_id"],
                        "play_id": it["play_id"],
                        "seed": it["seed"],
                        "family": it["family"],
                        "subtask": it["subtask"],
                        "slot": it["slot"],
                        "is_rewrite": it["is_rewrite"],
                        "label": it["label"],
                        "item_sha256": it["item_sha256"],
                        "real_len": real_len,
                        "model_revision": spec["model_revision"],
                        "intermediate_has_semantic_label": False,
                    })
                    n_new += 1

                packed = {
                    "h_win_tr": np.stack(h_list, axis=0),          # [B, T=3, S=6, W, D=2048]
                    "logits_ans_tr": np.stack(lg_list, axis=0),    # [B, 3, 6, 3]
                    "logits_ans_final_t": np.stack(lgf_list, axis=0),
                    "tok_pos": np.stack(tp_list, axis=0),
                    "label_idx": np.asarray(lbl_list, dtype=np.int32),
                    "real_len": np.asarray(rl_list, dtype=np.int32),
                    "diffusion_steps_t": np.asarray(diff_ts, dtype=np.float32),
                    "site_phys_layers": np.asarray([s["phys_layer"] for s in BASIL_SITE_CONFIG["sites"]], dtype=np.int32),
                    "site_core_visits": np.asarray([s["core_visit"] for s in BASIL_SITE_CONFIG["sites"]], dtype=np.int32),
                }
                fname = f"shard_{si:04d}.npz"
                fsha = write_npz_atomic(sdir / fname, packed, compressed=False)
                mname = f"shard_{si:04d}.meta.json"
                msha = write_json_atomic(sdir / mname, {"rows": meta_rows, "shard_npz_sha256": fsha, "arm_key": "basil_1b", "split": split_name, "shard_idx": si})
                with idx_path.open("a", encoding="utf-8", newline="\n") as f:
                    f.write(json.dumps({"shard_idx": si, "file": fname, "sha256": fsha, "meta_file": mname, "meta_sha256": msha, "n_plays": len(batch), "bytes": (sdir / fname).stat().st_size}, sort_keys=True) + "\n")
                done_shards[si] = fsha
                gc.collect()
            sw = time.perf_counter() - st0
            summary["splits"][split_name] = {
                "n_items_target": len(items),
                "n_shards_total": n_shards,
                "n_shards_verified": len(done_shards),
                "n_new_plays_this_run": n_new,
                "n_finite_ok_this_run": n_fin,
                "wall_s_this_run": round(sw, 2),
                "ms_per_new_play": round(1000.0 * sw / max(1, n_new), 2) if n_new else None,
            }
    except StopSignal as exc:
        summary["stopped_early"] = True
        summary["stop_reason"] = str(exc)
    finally:
        peak_alloc_mib = float(torch.cuda.max_memory_allocated() / (1024 ** 2))
        peak_res_mib = float(torch.cuda.max_memory_reserved() / (1024 ** 2))
        del model
        gc.collect()
        torch.cuda.empty_cache()

    ver_after = verify_local_checkpoint("basil_1b")
    summary["checkpoint_post"] = ver_after
    summary["weights_unchanged"] = (ver_before["sha256"] == ver_after["sha256"])
    summary["peak_vram_allocated_mib"] = round(peak_alloc_mib, 2)
    summary["peak_vram_reserved_mib"] = round(peak_res_mib, 2)
    summary["total_wall_s"] = round(time.perf_counter() - t0, 2)
    summary["thermal_guard"] = guard.summary()
    summary["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    rec_name = f"extract_basil_1b_{args.smoke_tag}.json" if args.smoke_tag else "extract_basil_1b.json"
    write_json_atomic(staging / "receipts" / rec_name, summary)
    print(json.dumps({
        "arm": "basil_1b",
        "peak_alloc_mib": summary["peak_vram_allocated_mib"],
        "peak_res_mib": summary["peak_vram_reserved_mib"],
        "max_temp_c": summary["thermal_guard"]["max_temp_c"],
        "weights_unchanged": summary["weights_unchanged"],
        "stopped_early": summary["stopped_early"],
        "splits": summary["splits"],
    }, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lease-id", required=True)
    ap.add_argument("--staging-dir", default=str(DEFAULT_STAGING_DIR))
    ap.add_argument("--splits", nargs="+", default=["train", "cal", "dev"])
    ap.add_argument("--window-len", type=int, default=16)
    ap.add_argument("--shard-size", type=int, default=8)
    ap.add_argument("--max-plays", type=int, default=None)
    ap.add_argument("--max-seq-len", type=int, default=224)
    ap.add_argument("--pace-s", type=float, default=0.5)
    ap.add_argument("--smoke-tag", default="")
    args = ap.parse_args()
    run_basil_extraction(args)


if __name__ == "__main__":
    main()
